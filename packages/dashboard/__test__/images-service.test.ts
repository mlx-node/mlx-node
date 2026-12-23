import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { rm, writeFile } from 'node:fs/promises';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MessageChannel } from 'node:worker_threads';

import { fileIdentityStamp, MAX_EDIT_IMAGES, MAX_INPUT_IMAGE_BYTES } from '@mlx-node/image/catalog';
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import type { InferenceEndpoint } from '../src/chat/agent/endpoint.js';
import { ImagesService, type ImagesServiceOptions, MAX_IMAGE_RUNS, partRoles } from '../src/images/service.js';
import { ImageStore } from '../src/images/store.js';
import { ImageTimings } from '../src/images/timings.js';
import type { ImageRunInput, ImagesEvent, ImagesState } from '../src/images/types.js';
import { createRemoteScopedRuntime, type PeerRuntime } from '../src/remote/scope.js';
import { createRpcClient } from '../src/rpc/client.js';
import { serveRuntimeOverPort, type RpcRuntime } from '../src/rpc/host.js';
import { bindEventTargetPort } from '../src/rpc/port.js';
import { createDashboardRuntime } from '../src/runtime.js';
import { jpeg, PART_FILES, png, writeFiles } from './helpers/image-fixtures.js';

const GIB = 1024 ** 3;
const MAC = { platform: 'darwin' as const, arch: 'arm64', memoryBytes: 64 * GIB };

/** One request the fake engine got; the test answers it. */
interface Drawing {
  path: string;
  apiKey: string | undefined;
  body: Record<string, unknown>;
  /** Settles when the host closes the connection. */
  closed: Promise<void>;
  status(
    status: 'waiting' | 'loading' | 'rewriting' | 'encoding',
    extra?: { width?: number; height?: number; revised_prompt?: string },
  ): void;
  step(step: number, total: number, preview?: string): void;
  done(picture: Buffer, fields?: Record<string, unknown>): void;
  raw(text: string): void;
  refuse(status: number, code: string, message: string): void;
  hangUp(): void;
}

let root: string;
let modelsDir: string;
let dir: string;
let clock: number;
let server: Server;
let endpoint: InferenceEndpoint | null;
let drawings: Drawing[];
let drawn: ((drawing: Drawing) => void)[];
let resident: string | null;
let residentTasks: ('create' | 'edit')[] | undefined;
let residentFailedProjector: string | undefined;
let residentPromptRewriter: { model: string; task: 'create' | 'edit' } | null;
let onUnload: (() => Promise<void>) | null;
let trashed: string[];
const services: ImagesService[] = [];

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'dash-images-'));
  modelsDir = join(root, 'models');
  dir = join(root, 'images');
  mkdirSync(modelsDir);
  writeFiles(modelsDir, PART_FILES);
  clock = new Date(2026, 11, 16, 9, 0, 0).getTime();
  drawings = [];
  drawn = [];
  resident = null;
  residentTasks = undefined;
  residentFailedProjector = undefined;
  residentPromptRewriter = null;
  onUnload = null;
  trashed = [];
  server = createServer(onRequest);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  endpoint = {
    version: 1,
    pid: process.pid,
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    token: 'secret',
    models: [],
  };
});

afterEach(async () => {
  for (const service of services.splice(0)) await service.close();
  server.closeAllConnections();
  await new Promise<void>((resolve) => server.close(() => resolve()));
  rmSync(root, { recursive: true, force: true });
});

function onRequest(req: IncomingMessage, res: ServerResponse): void {
  const chunks: Buffer[] = [];
  req.on('data', (chunk: Buffer) => chunks.push(chunk));
  req.on('end', () => {
    const json = (status: number, body: unknown): void => {
      res.writeHead(status, { 'content-type': 'application/json' }).end(JSON.stringify(body));
    };
    if (req.url === '/v1/images/state') {
      return json(200, {
        resident:
          resident === null
            ? null
            : {
                model: resident,
                ...(residentTasks === undefined ? {} : { tasks: residentTasks }),
                ...(residentFailedProjector === undefined ? {} : { failed_projector: residentFailedProjector }),
              },
        ...(residentPromptRewriter === null ? {} : { prompt_rewriter: residentPromptRewriter }),
        running: false,
        waiting: 0,
      });
    }
    if (req.url === '/v1/images/unload') {
      const finishUnload = (): void => {
        const unloaded =
          resident !== null ? [resident] : residentPromptRewriter !== null ? [residentPromptRewriter.model] : [];
        resident = null;
        residentPromptRewriter = null;
        json(200, { unloaded });
      };
      if (onUnload !== null) {
        void onUnload().then(finishUnload);
      } else {
        finishUnload();
      }
      return;
    }
    const send = (event: object): void => {
      if (!res.headersSent) res.writeHead(200, { 'content-type': 'text/event-stream' });
      const { type } = event as { type: string };
      res.write(`event: ${type}\ndata: ${JSON.stringify(event)}\n\n`);
    };
    const apiKey = req.headers['x-api-key'];
    const drawing: Drawing = {
      path: req.url ?? '',
      apiKey: typeof apiKey === 'string' ? apiKey : undefined,
      body: JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>,
      closed: new Promise((resolve) => res.once('close', () => resolve())),
      status: (status, extra) => send({ type: 'image_generation.status', status, ...extra }),
      step: (step, total, preview) =>
        send({
          type: 'image_generation.step',
          step,
          total_steps: total,
          ...(preview === undefined ? {} : { preview_b64: preview, preview_width: 384, preview_height: 288 }),
        }),
      done: (picture, fields) => {
        send({
          type: 'image_generation.completed',
          b64_json: picture.toString('base64'),
          thumbnail_b64: Buffer.from('thumb').toString('base64'),
          width: picture.readUInt32BE(16),
          height: picture.readUInt32BE(20),
          seed: drawing.body.seed,
          steps: 20,
          speed: drawing.body.speed,
          model: drawing.body.model,
          timings: { load_ms: 30_000, encode_ms: 500, denoise_ms: 8000, decode_ms: 500 },
          ...fields,
        });
        res.end();
      },
      raw: (text) => {
        if (!res.headersSent) res.writeHead(200, { 'content-type': 'text/event-stream' });
        res.write(text);
      },
      refuse: (status, code, message) => json(status, { error: { code, message, type: 'error' } }),
      hangUp: () => res.destroy(),
    };
    const waiting = drawn.shift();
    if (waiting === undefined) drawings.push(drawing);
    else waiting(drawing);
  });
}

/** The next request the engine gets. */
function nextDrawing(): Promise<Drawing> {
  const drawing = drawings.shift();
  return drawing === undefined ? new Promise((resolve) => drawn.push(resolve)) : Promise.resolve(drawing);
}

function open(options: Partial<ImagesServiceOptions> = {}): ImagesService {
  const service = new ImagesService({
    modelsDir,
    dir,
    readEndpoint: async () => endpoint,
    now: () => clock,
    host: MAC,
    moveToTrash: async (path) => {
      trashed.push(path);
      await rm(path);
    },
    ...options,
  });
  services.push(service);
  return service;
}

/** Every event of `service`, and a wait for one. */
function follow(service: ImagesService): {
  events: ImagesEvent[];
  until: (is: (event: ImagesEvent) => boolean) => Promise<ImagesEvent>;
} {
  const events: ImagesEvent[] = [];
  let waiting: { is: (event: ImagesEvent) => boolean; resolve: (event: ImagesEvent) => void }[] = [];
  service.watch((event) => {
    events.push(event);
    for (const item of waiting.filter(({ is }) => is(event))) {
      waiting = waiting.filter((other) => other !== item);
      item.resolve(event);
    }
  });
  return {
    events,
    until: (is) => {
      const last = events.at(-1);
      if (last !== undefined && is(last)) return Promise.resolve(last);
      return new Promise((resolve) => waiting.push({ is, resolve }));
    },
  };
}

const words = (fields: Partial<ImageRunInput> = {}): ImageRunInput => ({
  prompt: 'A red fox in the snow',
  sources: [],
  speed: 'fast',
  ...fields,
});

const given = (bytes: Buffer, name?: string): ImageRunInput['sources'][number] => ({
  dataBase64: bytes.toString('base64'),
  mimeType: 'image/png',
  ...(name === undefined ? {} : { name }),
});

const idle = (event: ImagesEvent): boolean => event.jobs.length === 0;
const refusal = (status: number, text: string): object => ({
  status,
  message: expect.stringContaining(text) as string,
});

/** Draws one picture to the end and answers its record. */
async function draw(service: ImagesService, input: ImageRunInput): Promise<ImagesState['images'][number]> {
  const { until } = follow(service);
  const { jobId } = await service.run(input);
  const job = (await service.state()).jobs.find((item) => item.id === jobId)!;
  (await nextDrawing()).done(png(job.width, job.height));
  await until(idle);
  return (await service.state()).images[0]!;
}

describe('the end of the line', () => {
  type Line = Parameters<NonNullable<ImagesServiceOptions['onEnded']>>[0];

  function told(): { service: ImagesService; ended: Line[]; began: () => number } {
    const ended: Line[] = [];
    let began = 0;
    const service = open({ onBegan: () => (began += 1), onEnded: (line) => ended.push(line) });
    return { service, ended, began: () => began };
  }

  it('is told once for all its runs, with what became of them', async () => {
    const { service, ended, began } = told();
    const { until } = follow(service);
    const startedAt = clock;
    await service.run(words());
    clock += 1_000;
    await service.run(words());
    await service.run(words(), true);
    expect(began()).toBe(3);
    (await nextDrawing()).done(png(1024, 1024));
    (await nextDrawing()).refuse(500, 'image_generation_failed', 'no');
    const last = await nextDrawing();
    expect(ended).toEqual([]);
    last.done(png(1024, 1024));
    await until(idle);
    expect(ended).toEqual([{ saved: 2, failed: 1, startedAt, fromPeer: true }]);

    clock += 1_000;
    await service.run(words());
    (await nextDrawing()).done(png(1024, 1024));
    await until(idle);
    expect(ended.slice(1)).toEqual([{ saved: 1, failed: 0, startedAt: clock, fromPeer: false }]);
  });

  it('tells nothing when a Stop empties it, also after a saved picture, and forgets what it had', async () => {
    const { service, ended } = told();
    const { until } = follow(service);
    await service.run(words());
    const { jobId } = await service.run(words());
    (await nextDrawing()).done(png(1024, 1024));
    await nextDrawing();
    await service.cancel(jobId);
    await until(idle);
    expect(ended).toEqual([]);
    await service.run(words());
    (await nextDrawing()).done(png(1024, 1024));
    await until(idle);
    expect(ended).toMatchObject([{ saved: 1, failed: 0 }]);
  });

  it('tells nothing when the app closes', async () => {
    const { service, ended } = told();
    const { until } = follow(service);
    await service.run(words());
    await service.run(words());
    (await nextDrawing()).done(png(1024, 1024));
    const drawing = await nextDrawing();
    await until((event) => event.images?.length === 1);
    // Still checked when the app closes, so it is the last one to leave the line.
    const late = service.run(words()).catch(() => null);
    await service.close();
    await drawing.closed;
    expect(await late).toBeNull();
    expect(ended).toEqual([]);
  });
});

describe('a run', () => {
  it('goes from the line to a saved picture, and each change is sent once', async () => {
    const service = open({ randomSeed: () => 77 });
    const { events, until } = follow(service);
    await until((event) => event.images !== undefined);
    expect(events).toEqual([
      {
        jobs: [],
        failures: [],
        images: [],
        timings: { create: { fast: null, fine: null }, edit: { fast: null, fine: null } },
      },
    ]);

    const { jobId } = await service.run(words({ size: { width: 1344, height: 768 } }));
    expect(events.at(-1)!.jobs).toMatchObject([
      { id: jobId, task: 'create', status: 'waiting', seed: 77, totalSteps: 20, startedAt: null, estimateMs: null },
    ]);
    const engine = await nextDrawing();
    expect(engine.path).toBe('/v1/images/generations');
    expect(engine.apiKey).toBe('secret');
    expect(engine.body).toEqual({
      model: 'Qwen-Image-2.1',
      prompt: 'A red fox in the snow',
      size: '1344x768',
      speed: 'fast',
      seed: 77,
      stream: true,
    });

    engine.status('loading');
    await until((event) => event.jobs[0]?.status === 'loading');
    clock += 30_000;
    engine.status('encoding');
    const started = await until((event) => event.jobs[0]?.status === 'drawing');
    expect(started.jobs[0]).toMatchObject({ step: 0, startedAt: clock, stepStartedAt: null });
    clock += 500;
    engine.step(0, 20);
    await until((event) => event.jobs[0]?.stepStartedAt === clock);
    clock += 2000;
    engine.step(1, 20, 'cHJl');
    const first = await until((event) => event.jobs[0]?.step === 1);
    expect(first.jobs[0]).toMatchObject({
      status: 'drawing',
      stepStartedAt: clock,
      preview: { dataUrl: 'data:image/jpeg;base64,cHJl', width: 384, height: 288 },
    });
    clock += 6000;
    engine.step(20, 20);
    const last = await until((event) => event.jobs[0]?.status === 'finishing');
    // A step without a preview keeps the last one.
    expect(last.jobs[0]).toMatchObject({ step: 20, stepStartedAt: null, preview: { width: 384 } });
    clock += 500;
    const picture = png(1344, 768, 'the picture');
    engine.done(picture);

    const done = await until(idle);
    expect(done.images).toHaveLength(1);
    const image = done.images![0]!;
    expect(image).toMatchObject({
      // The page finds the picture of a run by this id, also after a new connection.
      id: jobId,
      familyId: jobId,
      parentId: null,
      kind: 'create',
      prompt: 'A red fox in the snow',
      width: 1344,
      height: 768,
      seed: 77,
      steps: 20,
      speed: 'fast',
      model: 'Qwen-Image-2.1',
      // Without the load.
      elapsedMs: 9000,
      mimeType: 'image/png',
    });
    expect(done.timings!.create.fast!.fixedMs).toBe(1000);
    expect(await service.file(image.id, 'full')).toEqual({
      mimeType: 'image/png',
      dataBase64: picture.toString('base64'),
    });
    expect(await service.file(image.id, 'thumb')).toEqual({
      mimeType: 'image/jpeg',
      dataBase64: Buffer.from('thumb').toString('base64'),
    });
    // Nothing in the app changed with no event: the line as it was, seven changes of the run, and the picture.
    expect(events).toHaveLength(8);
  });

  it('measures this device, and the next run and the next start go by it', async () => {
    const service = open();
    await draw(service, words());
    const second = await service.run(words());
    const job = (await service.state()).jobs[0]!;
    expect(job).toMatchObject({ id: second.jobId, estimateMs: 9000 });
    (await nextDrawing()).hangUp();
    await service.close();

    const { timings } = await open().state();
    expect(timings.create.fast).toEqual({ fixedMs: 1000, msPerMegapixelStep: 8000 / (20 * 1.048576) });
    expect(timings.create.fine).toBeNull();
  });

  it('sends negative_prompt only when leaveOut is non-empty, for both Fast and Fine', async () => {
    const service = open();
    await service.run(words({ speed: 'fine', seed: 1 }));
    await service.run(words({ speed: 'fine', leaveOut: 'text', seed: 1 }));
    await service.run(words({ speed: 'fast', leaveOut: 'blur', seed: 1 }));
    const bodies: Record<string, unknown>[] = [];
    for (let i = 0; i < 3; i += 1) {
      const engine = await nextDrawing();
      bodies.push(engine.body);
      engine.done(png(1024, 1024));
    }
    expect(bodies.map((body) => body.negative_prompt)).toEqual([undefined, 'text', 'blur']);
    expect(bodies.map((body) => body.seed)).toEqual([1, 1, 1]);
  });

  it('forwards rewritePrompt, autoSize and targetResolution, tracks rewriting status, saves rewrittenPrompt, and preserves on retry and variation', async () => {
    const seeds = [51, 52];
    const service = open({ randomSeed: () => seeds.shift()! });
    const { until } = follow(service);

    // 1. Auto shape + prompt rewrite (autoSize: true, no size, targetResolution 2048) -> sends size: 'auto'
    await service.run(
      words({ prompt: 'a fox', speed: 'fine', autoSize: true, rewritePrompt: true, targetResolution: 2048 }),
    );
    const first = await nextDrawing();
    expect(first.body).toMatchObject({
      prompt: 'a fox',
      speed: 'fine',
      seed: 51,
      size: 'auto',
      rewrite_prompt: true,
      target_resolution: 2048,
    });

    first.status('rewriting');
    const rewriting = await until((event) => event.jobs[0]?.status === 'rewriting');
    expect(rewriting.jobs[0]).toMatchObject({
      status: 'rewriting',
      startedAt: null,
      autoSize: true,
      rewritePrompt: true,
      targetResolution: 2048,
    });

    // Fail once mid-stream to verify retry preserves size: 'auto', rewrite_prompt, and target_resolution.
    first.raw('data: {"type":"error","error":{"code":"image_generation_failed","message":"transient"}}\n\n');
    const failed = await until((event) => event.failures.length === 1);
    await service.retry(failed.failures[0]!.id);
    const retried = await nextDrawing();
    expect(retried.body).toEqual(first.body);
    retried.status('rewriting');
    await until((event) => event.jobs[0]?.status === 'rewriting');
    retried.status('encoding', {
      width: 2752,
      height: 1536,
      revised_prompt: 'A detailed red fox standing in freshly fallen snow',
    });
    const encoded = await until((event) => event.jobs[0]?.status === 'drawing');
    expect(encoded.jobs[0]).toMatchObject({
      width: 2752,
      height: 1536,
      autoSize: true,
      rewritePrompt: true,
      targetResolution: 2048,
      rewrittenPrompt: 'A detailed red fox standing in freshly fallen snow',
    });
    retried.done(png(2752, 1536), {
      revised_prompt: 'A detailed red fox standing in freshly fallen snow',
      timings: { load_ms: 30_000, rewrite_ms: 4200, encode_ms: 500, denoise_ms: 8000, decode_ms: 500 },
    });

    const done = await until((event) => idle(event) && event.images?.length === 1);
    expect(done.timings?.create.fine?.rewriteMs).toBe(4200);
    const saved = done.images![0]!;
    expect(saved).toMatchObject({
      prompt: 'a fox',
      rewrittenPrompt: 'A detailed red fox standing in freshly fallen snow',
      width: 2752,
      height: 1536,
      speed: 'fine',
    });

    // 2. Variation of a rewritten picture keeps rewriting best-effort (omits strict rewrite_prompt: true so removing PE weights never breaks variations) and keeps parent size.
    await service.run(words({ variationOf: saved.id }));
    const varied = await nextDrawing();
    expect(varied.body).toMatchObject({
      prompt: 'a fox',
      speed: 'fine',
      seed: 52,
      size: '2752x1536',
    });
    expect(varied.body).not.toHaveProperty('rewrite_prompt');
    varied.done(png(2752, 1536), { revised_prompt: 'A red fox variation in snow' });
    const doneVar = await until((event) => idle(event) && event.images?.length === 2);
    expect(doneVar.images![0]).toMatchObject({
      kind: 'variation',
      rewrittenPrompt: 'A red fox variation in snow',
    });
  });

  it('forwards rewritePrompt: false explicitly, omits rewrite_prompt for best-effort autoSize, and only sends size: auto when autoSize is true', async () => {
    const service = open({ randomSeed: () => 61 });
    const { until } = follow(service);

    // 1. Turning rewrite OFF sends rewrite_prompt: false and explicit default size for create.
    await service.run(words({ prompt: 'a fox', speed: 'fine', rewritePrompt: false }));
    const off = await nextDrawing();
    expect(off.body).toMatchObject({
      prompt: 'a fox',
      speed: 'fine',
      size: '1024x1024',
      rewrite_prompt: false,
    });
    off.done(png(1024, 1024));
    const saved = (await until((event) => idle(event) && event.images?.length === 1)).images![0]!;

    // 2. Best-effort Auto shape (autoSize: true, rewritePrompt omitted) sends size: 'auto' + target_resolution and omits rewrite_prompt.
    await service.run(words({ prompt: 'a fox in winter', speed: 'fine', autoSize: true, targetResolution: 2048 }));
    const bestEffortAuto = await nextDrawing();
    expect(bestEffortAuto.path).toBe('/v1/images/generations');
    expect(bestEffortAuto.body).toMatchObject({
      prompt: 'a fox in winter',
      speed: 'fine',
      size: 'auto',
      target_resolution: 2048,
    });
    expect(bestEffortAuto.body).not.toHaveProperty('rewrite_prompt');
    bestEffortAuto.done(png(2752, 1536));
    await until((event) => idle(event) && event.images?.length === 2);

    // 3. Edit "Same shape" with rewritePrompt: true omits size (must NOT send size: 'auto').
    await service.run(
      words({ prompt: 'add snow', sources: [{ imageId: saved.id }], speed: 'fine', rewritePrompt: true }),
    );
    const editSame = await nextDrawing();
    expect(editSame.path).toBe('/v1/images/edits');
    expect(editSame.body).toMatchObject({ prompt: 'add snow', rewrite_prompt: true });
    expect(editSame.body).not.toHaveProperty('size');
    editSame.done(png(1024, 1024));
    await until((event) => idle(event) && event.images?.length === 3);

    // 4. Edit "Auto shape" with autoSize: true sends size: 'auto' and target_resolution and uses a 2K placeholder.
    await service.run(
      words({
        prompt: 'make it panoramic',
        sources: [{ imageId: saved.id }],
        speed: 'fine',
        autoSize: true,
        rewritePrompt: true,
        targetResolution: 2048,
      }),
    );
    expect((await service.state()).jobs[0]).toMatchObject({
      width: 2048,
      height: 2048,
      autoSize: true,
    });
    const editAuto = await nextDrawing();
    expect(editAuto.path).toBe('/v1/images/edits');
    expect(editAuto.body).toMatchObject({
      prompt: 'make it panoramic',
      size: 'auto',
      rewrite_prompt: true,
      target_resolution: 2048,
    });
    editAuto.status('encoding', { width: 2752, height: 1536 });
    const editEncoded = await until((event) => event.jobs[0]?.status === 'drawing');
    expect(editEncoded.jobs[0]).toMatchObject({ width: 2752, height: 1536 });
    editAuto.done(png(2752, 1536));
    await until(idle);
  });

  it('recomputes job.estimateMs when encoding SSE reports live Auto dimensions', async () => {
    const service = open();
    // Establish baseline timing with a 1024x1024 fast run (8000ms denoise + 1000ms fixed = 9000ms).
    await draw(service, words({ speed: 'fast' }));
    const { until } = follow(service);
    await service.run(words({ prompt: 'a wide landscape', speed: 'fast', autoSize: true, targetResolution: 1024 }));
    const initial = (await service.state()).jobs[0]!;
    expect(initial).toMatchObject({ width: 1024, height: 1024, estimateMs: 9000, autoSize: true });
    const engine = await nextDrawing();
    engine.status('rewriting');
    await until((event) => event.jobs[0]?.status === 'rewriting');
    engine.status('encoding', { width: 2048, height: 1024 });
    const encoded = await until((event) => event.jobs[0]?.status === 'drawing');
    // Double the pixels -> double the denoise time (1000 fixed + 16000 denoise = 17000ms).
    expect(encoded.jobs[0]).toMatchObject({ width: 2048, height: 1024, estimateMs: 17000 });
    engine.done(png(2048, 1024));
    await until(idle);
  });

  it('tracks rolling rewriteMs in ImageTimings, persists it to timings.json, and loads legacy files without rewrite', async () => {
    const timingsPath = join(root, 'timings.json');
    const legacy = new ImageTimings();
    legacy.add(
      { task: 'create', speed: 'fine', steps: 40, width: 1024, height: 1024, sources: 0 },
      {
        encodeMs: 500,
        denoiseMs: 8000,
        decodeMs: 500,
      },
    );
    // Legacy file with no `rewrite` key loads cleanly with null rewrite estimate.
    await writeFile(
      timingsPath,
      JSON.stringify({ create: { fast: [], fine: [{ fixedMs: 1000, unitMs: 200 }] }, edit: { fast: [], fine: [] } }),
    );
    const loadedLegacy = new ImageTimings();
    await loadedLegacy.load(timingsPath);
    expect(loadedLegacy.estimateRewrite('create')).toBeNull();
    expect(loadedLegacy.all().create.fine).toEqual({ fixedMs: 1000, msPerMegapixelStep: 200 });
    expect(loadedLegacy.all().create.fine).not.toHaveProperty('rewriteMs');

    // Rolling median of last 8 rewriteMs samples persists across reload.
    for (const ms of [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]) {
      loadedLegacy.addRewrite('create', ms);
    }
    // Last 8 are [2000..9000], median = (5000 + 6000) / 2 = 5500.
    expect(loadedLegacy.estimateRewrite('create')).toBe(5500);
    expect(loadedLegacy.estimateRewrite('edit')).toBeNull();
    expect(loadedLegacy.all().create.fine?.rewriteMs).toBe(5500);

    await writeFile(timingsPath, loadedLegacy.toJson());
    const reloaded = new ImageTimings();
    await reloaded.load(timingsPath);
    expect(reloaded.estimateRewrite('create')).toBe(5500);
    expect(reloaded.estimateRewrite('edit')).toBeNull();
    expect(reloaded.all().create.fine?.rewriteMs).toBe(5500);

    // End-to-end through ImagesService: rewrite_ms from completed event persists across restart.
    const service = open();
    const { until } = follow(service);
    await service.run(words({ speed: 'fine' }));
    (await nextDrawing()).done(png(1024, 1024), {
      timings: { load_ms: 1000, rewrite_ms: 3200, encode_ms: 500, denoise_ms: 8000, decode_ms: 500 },
    });
    await until(idle);
    await service.close();

    const reopened = await open().state();
    expect(reopened.timings.create.fine?.rewriteMs).toBe(3200);
    expect(reopened.timings.edit.fine).toBeNull();
  });

  it('defaults variation speed to fine when the parent record has null speed', async () => {
    const store = new ImageStore({ dir, moveToTrash: async () => {}, now: () => clock });
    const parent = await store.add(
      {
        parentId: null,
        kind: 'create',
        prompt: 'A mountain lake',
        leaveOut: '',
        width: 1024,
        height: 1024,
        seed: 9,
        steps: null,
        speed: null,
        model: 'Qwen-Image-2.1',
        sourceIds: [],
        elapsedMs: 1000,
        mimeType: 'image/png',
        title: 'A mountain lake',
      },
      png(1024, 1024),
    );
    const service = open({ randomSeed: () => 99 });
    const { until } = follow(service);
    await service.run(words({ variationOf: parent.id }));
    const engine = await nextDrawing();
    expect(engine.body).toMatchObject({ speed: 'fine', seed: 99, rewrite_prompt: false });
    engine.done(png(1024, 1024), { steps: 40 });
    const done = await until(idle);
    expect(done.images![0]).toMatchObject({ kind: 'variation', speed: 'fine', rewrittenPrompt: null });
  });
});

describe('the pictures of an edit', () => {
  it('saves the given pictures, sends all in order, and joins the family of the first', async () => {
    const service = open();
    const fox = await draw(service, words());
    const { until } = follow(service);
    const hat = jpeg(800, 600);
    await service.run(
      words({ prompt: 'Put the hat on the fox', sources: [{ imageId: fox.id }, given(hat, 'my hat.final.jpeg')] }),
    );
    const { images, jobs } = await service.state();
    const imported = images.find((image) => image.kind === 'import')!;
    expect(imported).toMatchObject({ mimeType: 'image/jpeg', width: 800, height: 600, familyId: fox.id, prompt: '' });
    expect(jobs[0]).toMatchObject({
      task: 'edit',
      sourceIds: [fox.id, imported.id],
      parentId: fox.id,
      familyId: fox.id,
      // The shape of the last source at one megapixel.
      width: 1184,
      height: 896,
    });

    const engine = await nextDrawing();
    expect(engine.path).toBe('/v1/images/edits');
    expect(engine.body.model).toBe('Qwen-Image-2.1');
    expect(engine.body).not.toHaveProperty('size');
    const foxFile = (await service.file(fox.id, 'full')).dataBase64;
    expect(engine.body.images).toEqual([{ b64_json: foxFile }, { b64_json: hat.toString('base64') }]);
    engine.done(png(1184, 896));
    const done = await until((event) => idle(event) && event.images?.[0]?.kind === 'edit');
    expect(done.images![0]).toMatchObject({ familyId: fox.id, parentId: fox.id, sourceIds: [fox.id, imported.id] });
  });

  it('starts a family with the first given picture', async () => {
    const service = open();
    const edit = await draw(service, words({ sources: [given(png(512, 512)), given(png(640, 640))] }));
    const { images } = await service.state();
    expect(images).toHaveLength(3);
    expect(new Set(images.map((image) => image.familyId))).toEqual(new Set([edit.sourceIds[0]]));
    expect(edit.parentId).toBe(edit.sourceIds[0]);
  });

  it('fails with source_missing when a newly uploaded source file is deleted while the edit is queued', async () => {
    const service = open();
    const { until } = follow(service);
    await service.run(words({ prompt: 'First' }));
    const firstEngine = await nextDrawing();

    const uploaded = png(64, 64, 'original');
    await service.run(words({ prompt: 'Queued edit', sources: [given(uploaded, 'upload.png')] }));
    const { images } = await service.state();
    const imported = images.find((image) => image.kind === 'import')!;
    const savedPath = await service.pathOf(imported.id);

    // Delete the saved file on disk while the edit job is still waiting in the queue.
    await rm(savedPath);

    // Finish the first job so the queued edit starts.
    firstEngine.done(png(1024, 1024));
    const failed = await until((event) => idle(event) && event.failures.length === 1);
    expect(failed.failures[0]).toMatchObject({
      code: 'source_missing',
      job: { prompt: 'Queued edit' },
    });
    expect(drawings).toEqual([]);
  });

  it('reads updated bytes from disk when a newly uploaded source file is replaced while the edit is queued', async () => {
    const service = open();
    const { until } = follow(service);
    await service.run(words({ prompt: 'First' }));
    const firstEngine = await nextDrawing();

    const original = png(64, 64, 'original');
    const replacement = png(64, 64, 'replaced-on-disk');
    await service.run(words({ prompt: 'Queued edit', sources: [given(original, 'upload.png')] }));
    const { images } = await service.state();
    const imported = images.find((image) => image.kind === 'import')!;
    const savedPath = await service.pathOf(imported.id);

    // Overwrite the saved file on disk while the edit job is still waiting in the queue.
    await writeFile(savedPath, replacement);

    firstEngine.done(png(1024, 1024));
    const editEngine = await nextDrawing();
    expect(editEngine.path).toBe('/v1/images/edits');
    expect(editEngine.body.images).toEqual([{ b64_json: replacement.toString('base64') }]);
    editEngine.done(png(1024, 1024));
    await until(idle);
  });

  it('draws a variation from the request of its parent with a new seed', async () => {
    const seeds = [11, 22, 33];
    const service = open({ randomSeed: () => seeds.shift()! });
    const fox = await draw(service, words({ speed: 'fine', leaveOut: 'text', size: { width: 1344, height: 768 } }));
    const edit = await draw(service, words({ prompt: 'At night', sources: [{ imageId: fox.id }], speed: 'fine' }));
    const { until } = follow(service);
    await service.run(words({ prompt: 'ignored', variationOf: fox.id }));
    const { body } = await nextDrawing().then((engine) => {
      engine.done(png(1344, 768));
      return engine;
    });
    expect(body).toMatchObject({ prompt: fox.prompt, negative_prompt: 'text', size: '1344x768', seed: 33 });
    const done = await until((event) => idle(event) && event.images?.[0]?.kind === 'variation');
    expect(done.images![0]).toMatchObject({ familyId: fox.id, parentId: fox.id, sourceIds: [], prompt: fox.prompt });

    seeds.push(44);
    await service.run(words({ variationOf: edit.id }));
    const again = await nextDrawing();
    expect(again.path).toBe('/v1/images/edits');
    expect(again.body).toMatchObject({ prompt: 'At night', seed: 44, size: `${edit.width}x${edit.height}` });
    expect(again.body.images).toHaveLength(1);
    expect((await service.state()).jobs[0]).toMatchObject({ kind: 'variation', familyId: fox.id, parentId: edit.id });
  });

  it('snaps legacy non-multiple-of-32 variation sizes to valid multiples of 32 and preserves modern sizes', async () => {
    const store = new ImageStore({ dir, moveToTrash: async () => {}, now: () => clock });
    const saveLegacy = (prompt: string, width: number, height: number, model: string) =>
      store.add(
        {
          parentId: null,
          kind: 'create',
          prompt,
          leaveOut: '',
          width,
          height,
          seed: 7,
          steps: 4,
          speed: 'fast',
          model,
          sourceIds: [],
          elapsedMs: 1000,
          mimeType: 'image/png',
          title: prompt,
        },
        png(width, height),
      );
    const legacyWide = await saveLegacy('Legacy wide fox', 1280, 720, 'Qwen-Image-2512');
    const legacySquare = await saveLegacy('Legacy square fox', 1328, 1328, 'Qwen-Image-2512');
    const modernSquare = await saveLegacy('Modern square fox', 1024, 1024, 'Qwen-Image-2.1');

    const seeds = [101, 102, 103];
    const service = open({ randomSeed: () => seeds.shift()! });
    const { until } = follow(service);

    const cases: [string, number, number][] = [
      [legacyWide.id, 1280, 736],
      [legacySquare.id, 1344, 1344],
      [modernSquare.id, 1024, 1024],
    ];
    for (const [id, expectedWidth, expectedHeight] of cases) {
      await service.run(words({ variationOf: id }));
      const engine = await nextDrawing();
      expect(engine.path).toBe('/v1/images/generations');
      expect(engine.body.size).toBe(`${expectedWidth}x${expectedHeight}`);
      engine.done(png(expectedWidth, expectedHeight));
      const done = await until(idle);
      expect(done.failures).toEqual([]);
      expect(done.images![0]).toMatchObject({
        parentId: id,
        kind: 'variation',
        width: expectedWidth,
        height: expectedHeight,
      });
    }
  });
});

describe('a request the host refuses', () => {
  it('names what is wrong, and saves nothing', async () => {
    const service = open();
    const edit = await draw(service, words({ sources: [given(png(64, 64))] }));
    const before = (await service.state()).images;
    const bad: [Partial<ImageRunInput>, string][] = [
      [{ prompt: '  ' }, 'Write what the picture shows'],
      [{ prompt: 'x'.repeat(70_000) }, 'too long'],
      [{ seed: 1.5 }, 'seed'],
      [{ seed: -1 }, 'seed'],
      [{ size: { width: 1000, height: 1024 } }, 'multiple of 32'],
      [{ size: { width: 1024, height: 8192 } }, 'multiple of 32'],
      [{ sources: [{ imageId: 'gone' }] }, 'no longer in the pictures folder'],
      [{ sources: [given(Buffer.from('GIF89a'))] }, 'PNG, JPEG and WebP'],
      [{ sources: [given(Buffer.alloc(MAX_INPUT_IMAGE_BYTES + 10))] }, 'at most 32 MB'],
      [{ sources: Array.from({ length: MAX_EDIT_IMAGES + 1 }, () => given(png(8, 8))) }, 'at most 16'],
      [{ variationOf: 'gone' }, 'no longer in the pictures folder'],
      [{ variationOf: edit.sourceIds[0]! }, 'no words'],
      // The first is good, so it must go again.
      [{ sources: [given(png(8, 8)), given(Buffer.from('no picture'))] }, 'PNG, JPEG and WebP'],
    ];
    for (const [fields, text] of bad) {
      await expect(service.run(words(fields))).rejects.toMatchObject(refusal(400, text));
    }
    expect((await service.state()).images).toEqual(before);
    expect(drawings).toEqual([]);
  });

  it('normalizes legacy multiple-of-16 presets sent by older paired iOS clients', async () => {
    const service = open();
    const { until } = follow(service);
    for (const [width, height, expectedWidth, expectedHeight] of [
      [1280, 720, 1280, 736],
      [1328, 1328, 1344, 1344],
    ] as const) {
      await service.run(words({ size: { width, height } }));
      const engine = await nextDrawing();
      expect(engine.body.size).toBe(`${expectedWidth}x${expectedHeight}`);
      engine.done(png(expectedWidth, expectedHeight));
      const done = await until(idle);
      expect(done.failures).toEqual([]);
      expect(done.images![0]).toMatchObject({ width: expectedWidth, height: expectedHeight });
    }
  });

  it('disables edit only for the failed projector stamp and re-enables once a projector is installed or replaced', async () => {
    const projectorPath = join(modelsDir, 'qwen3-vl-8b-instruct-gguf/mmproj-BF16.gguf');
    const failedStamp = await fileIdentityStamp(projectorPath);
    resident = 'Qwen-Image-2.1';
    residentTasks = ['create'];

    // 1. Create-only was loaded before projector existed (no failed_projector stamp): installing the
    //    projector makes editing immediately ready so the next edit reloads the pipeline.
    residentFailedProjector = undefined;
    const service = open();
    const afterInstall = await service.state();
    expect(afterInstall.models.create).toMatchObject({
      name: 'Qwen-Image-2.1',
      ready: true,
      loaded: true,
      missing: [],
    });
    expect(afterInstall.models.edit).toMatchObject({ name: 'Qwen-Image-2.1', ready: true, loaded: false, missing: [] });

    // 2. When the exact on-disk projector matches failed_projector, edit is disabled and repair is exposed.
    residentFailedProjector = failedStamp;
    const degraded = await service.state();
    expect(degraded.models.create).toMatchObject({ name: 'Qwen-Image-2.1', ready: true, loaded: true, missing: [] });
    expect(degraded.models.edit).toMatchObject({
      name: 'Qwen-Image-2.1',
      ready: false,
      loaded: false,
      missing: ['qwen3-vl-8b-instruct-gguf'],
    });
    expect(degraded.parts.find((part) => part.slug === 'qwen3-vl-8b-instruct-gguf')?.present).toBe(false);

    // 3. Replacing the projector changes its on-disk stamp, immediately re-enabling editing without unload.
    residentFailedProjector = `${projectorPath}:0:1:0`;
    const afterReplace = await service.state();
    expect(afterReplace.models.edit).toMatchObject({ name: 'Qwen-Image-2.1', ready: true, loaded: false, missing: [] });
    expect(afterReplace.parts.find((part) => part.slug === 'qwen3-vl-8b-instruct-gguf')?.present).toBe(true);
  });

  it('says so when the engine is off, is another device, or a model is not complete', async () => {
    const off = open();
    const url = endpoint;
    endpoint = null;
    await expect(off.run(words())).rejects.toMatchObject(refusal(503, 'engine is not running'));
    endpoint = url;
    await expect(open({ remoteEngine: () => true }).run(words())).rejects.toMatchObject(refusal(503, 'another device'));

    rmSync(join(modelsDir, 'qwen3-vl-8b-instruct-gguf', 'mmproj-BF16.gguf'));
    await expect(off.run(words({ sources: [given(png(8, 8))] }))).rejects.toMatchObject(
      refusal(409, 'Qwen-Image-2.1 is not complete'),
    );
    expect((await off.state()).images).toEqual([]);
    const small = open({ host: { ...MAC, memoryBytes: 8 * GIB } });
    await expect(small.run(words())).rejects.toMatchObject(refusal(409, 'at least 16 GB'));

    const winCpuRun = open({
      host: { platform: 'win32', arch: 'x64', memoryBytes: 64 * GIB },
      hostGpu: async () => ({ backend: 'cpu', totalMemoryBytes: 64 * GIB, isUnifiedMemory: true }),
    });
    await expect(winCpuRun.run(words())).rejects.toMatchObject(refusal(409, 'at least 16 GB'));

    const winCudaRun = open({
      host: { platform: 'win32', arch: 'x64', memoryBytes: 64 * GIB },
      hostGpu: async () => ({ backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false }),
    });
    const accepted = await winCudaRun.run(words());
    expect(accepted).toHaveProperty('jobId');
    (await nextDrawing()).hangUp();
  });
});

describe('the line', () => {
  it('gives the engine one run at a time and holds four more', async () => {
    const service = open();
    const { until } = follow(service);
    const ids: string[] = [];
    // All at once: the places are taken before any file work.
    const runs = Array.from({ length: MAX_IMAGE_RUNS + 2 }, (_, i) => service.run(words({ prompt: `Picture ${i}` })));
    for (const result of await Promise.allSettled(runs)) {
      if (result.status === 'fulfilled') ids.push(result.value.jobId);
      else expect(result.reason).toMatchObject(refusal(409, '4 pictures already wait'));
    }
    expect(ids).toHaveLength(MAX_IMAGE_RUNS);
    const engine = await nextDrawing();
    engine.status('encoding');
    const event = await until((item) => item.jobs[0]?.status === 'drawing');
    expect(event.jobs.map((job) => job.id)).toEqual(ids);
    expect(event.jobs.map((job) => job.prompt)).toEqual(ids.map((_, i) => `Picture ${i}`));
    expect(event.jobs.slice(1).every((job) => job.status === 'waiting')).toBe(true);
    expect(drawings).toEqual([]);

    engine.done(png(1024, 1024));
    const next = await nextDrawing();
    expect(next.body.prompt).toBe(event.jobs[1]!.prompt);
    await expect(service.run(words())).resolves.toHaveProperty('jobId');
  });

  it('cancels the run that draws: the connection closes, nothing is saved, and the next one starts', async () => {
    const service = open();
    const first = await service.run(words({ sources: [given(png(64, 64))] }));
    await service.run(words({ prompt: 'Next' }));
    const engine = await nextDrawing();
    engine.step(1, 4);
    await service.cancel(first.jobId);
    await engine.closed;
    expect((await nextDrawing()).body.prompt).toBe('Next');
    const state = await service.state();
    expect(state.jobs.map((job) => job.prompt)).toEqual(['Next']);
    expect(state.failures).toEqual([]);
    // Its given picture went too.
    expect(state.images).toEqual([]);
    expect(readdirSync(dir)).toEqual(['.portato']);
    await expect(service.cancel(first.jobId)).rejects.toMatchObject({ status: 404 });
  });

  it('cancels a run that waits, and the engine never sees it', async () => {
    const service = open();
    const { until } = follow(service);
    await service.run(words({ prompt: 'First' }));
    const second = await service.run(words({ prompt: 'Second' }));
    await service.run(words({ prompt: 'Third' }));
    await service.cancel(second.jobId);
    (await nextDrawing()).done(png(1024, 1024));
    const third = await nextDrawing();
    expect(third.body.prompt).toBe('Third');
    third.done(png(1024, 1024));
    await until(idle);
    expect((await service.state()).images.map((image) => image.prompt).sort()).toEqual(['First', 'Third']);
  });

  it('keeps a given picture that another run still uses', async () => {
    const service = open();
    const first = await service.run(words({ sources: [given(png(64, 64))] }));
    const [imported] = (await service.state()).images;
    const second = await service.run(words({ sources: [{ imageId: imported!.id }] }));
    await service.cancel(first.jobId);
    expect((await service.state()).images).toEqual([imported]);
    await service.cancel(second.jobId);
    expect((await service.state()).images).toEqual([]);
  });
});

describe('a run that fails', () => {
  it('stays with its given picture until it is drawn again, with the same seed', async () => {
    const service = open();
    const { until } = follow(service);
    await service.run(words({ sources: [given(png(64, 64))] }));
    const engine = await nextDrawing();
    engine.step(1, 4, 'cHJl');
    engine.raw('data: {"type":"error","error":{"code":"out_of_memory","message":"Not enough memory."}}\n\n');
    const { failures } = await until((event) => event.failures.length === 1);
    expect(failures[0]).toMatchObject({
      code: 'out_of_memory',
      message: 'Not enough memory.',
      at: clock,
      job: { step: 1, preview: null },
    });
    expect((await service.state()).images).toHaveLength(1);

    const [again, twice] = await Promise.allSettled([service.retry(failures[0]!.id), service.retry(failures[0]!.id)]);
    expect(again.status).toBe('fulfilled');
    expect(twice).toMatchObject({ status: 'rejected', reason: { status: 404 } });
    const retry = await nextDrawing();
    expect(retry.body).toEqual(engine.body);
    retry.done(png(1024, 1024));
    const done = await until((event) => idle(event) && event.images?.length === 2);
    expect(done.failures).toEqual([]);
    expect(done.images![0]!.sourceIds).toEqual([done.images![1]!.id]);
  });

  it('lets its given picture go when it is dismissed', async () => {
    const service = open();
    const { until } = follow(service);
    await service.run(words({ sources: [given(png(64, 64))] }));
    (await nextDrawing()).refuse(404, 'model_not_found', 'The model is not there.');
    const { failures } = await until((event) => event.failures.length === 1);
    expect(failures[0]).toMatchObject({ code: 'model_not_found', message: 'The model is not there.' });
    await service.dismiss(failures[0]!.id);
    const state = await service.state();
    expect(state.failures).toEqual([]);
    expect(state.images).toEqual([]);
    await expect(service.dismiss(failures[0]!.id)).rejects.toMatchObject({ status: 404 });
    await expect(service.retry(failures[0]!.id)).rejects.toMatchObject({ status: 404 });
  });

  it('names an engine that stopped, one that is off, and an answer it cannot read', async () => {
    const service = open();
    const { until } = follow(service);
    await service.run(words());
    const first = await nextDrawing();
    first.step(1, 4);
    first.hangUp();
    await until((event) => event.failures[0]?.code === 'engine_stopped');

    await service.run(words());
    (await nextDrawing()).raw('data: {"type":"image_generation.completed","b64_json":""}\n\n');
    await until((event) => event.failures[0]?.code === 'bad_answer');

    await service.run(words());
    await service.run(words({ prompt: 'Next' }));
    const last = await nextDrawing();
    endpoint = null;
    last.hangUp();
    const off = await until((event) => event.failures.length === 4);
    expect(off.failures[0]).toMatchObject({ code: 'engine_off', job: { prompt: 'Next' } });
  });
});

describe('the saved pictures', () => {
  it('go to the Trash one by one or as a family, but not while a run uses them', async () => {
    const service = open();
    const fox = await draw(service, words());
    const edit = await draw(service, words({ sources: [{ imageId: fox.id }] }));
    const other = await draw(service, words({ prompt: 'A cat' }));

    const { jobId } = await service.run(words({ sources: [{ imageId: edit.id }] }));
    await expect(service.deleteImage(edit.id)).rejects.toMatchObject(refusal(409, 'Stop it first'));
    await expect(service.deleteFamily(fox.id)).rejects.toMatchObject({ status: 409 });
    expect(trashed).toEqual([]);
    await service.cancel(jobId);

    await service.deleteImage(other.id);
    expect(trashed).toHaveLength(1);
    await service.deleteFamily(fox.id);
    expect(trashed).toHaveLength(3);
    expect((await service.state()).images).toEqual([]);
    await expect(service.deleteImage(fox.id)).rejects.toMatchObject({ status: 404 });
    await expect(service.deleteFamily(fox.id)).rejects.toMatchObject({ status: 404 });
  });

  it('a picture deleted in Finder leaves the list as soon as the page asks for it', async () => {
    const service = open();
    const fox = await draw(service, words());
    const { events, until } = follow(service);
    await until((event) => event.images?.length === 1);
    rmSync(await service.pathOf(fox.id));
    await expect(service.file(fox.id, 'full')).rejects.toMatchObject({ status: 404 });
    expect(events.at(-1)!.images).toEqual([]);
    await expect(service.pathOf(fox.id)).rejects.toMatchObject({ status: 404 });
  });
});

describe('the state', () => {
  it('tells which parts are there from the files, whatever their folders are named', async () => {
    const service = open();
    resident = 'Qwen-Image-2.1';
    const state = await service.state();
    expect(state).toMatchObject({ engineRunning: true, supported: true, minMemoryGb: 16, memoryGb: 64, folder: dir });
    expect(state.models.create).toEqual({
      task: 'create',
      name: 'Qwen-Image-2.1',
      ready: true,
      loaded: true,
      missing: [],
      promptRewriterReady: false,
    });
    expect(state.models.edit).toMatchObject({
      name: 'Qwen-Image-2.1',
      ready: true,
      loaded: true,
      missing: [],
      promptRewriterReady: false,
    });
    expect(state.parts.map((part) => [part.slug, part.present, part.folder, part.optional])).toEqual([
      ['qwen-image-2.1-gguf', true, 'qwen-image-2.1-gguf', false],
      ['qwen3-vl-8b-instruct-gguf', true, 'qwen3-vl-8b-instruct-gguf', false],
      ['qwen-image-2.1', true, 'qwen-image-2.1', false],
      ['qwen-image-2.1-pe-t2i-gguf-q8_0', false, null, true],
      ['qwen-image-2.1-pe-i2i-gguf-q8_0', false, null, true],
    ]);

    // Installing optional prompt rewriters turns promptRewriterReady on without affecting base readiness.
    writeFiles(modelsDir, [
      'qwen-image-2.1-pe-t2i-gguf-q8_0/Qwen-Image-2.1-PE-T2I-Q8_0.gguf',
      'qwen-image-2.1-pe-t2i-gguf-q8_0/system_prompt.txt',
      'qwen-image-2.1-pe-i2i-gguf-q8_0/Qwen-Image-2.1-PE-I2I-Q8_0.gguf',
      'qwen-image-2.1-pe-i2i-gguf-q8_0/mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf',
      'qwen-image-2.1-pe-i2i-gguf-q8_0/system_prompt.txt',
    ]);
    const withPe = await service.state();
    expect(withPe.models.create.promptRewriterReady).toBe(true);
    expect(withPe.models.edit.promptRewriterReady).toBe(true);
    expect(withPe.parts.filter((part) => part.optional).map((part) => [part.slug, part.present, part.folder])).toEqual([
      ['qwen-image-2.1-pe-t2i-gguf-q8_0', true, 'qwen-image-2.1-pe-t2i-gguf-q8_0'],
      ['qwen-image-2.1-pe-i2i-gguf-q8_0', true, 'qwen-image-2.1-pe-i2i-gguf-q8_0'],
    ]);

    // Verify partRoles never confuses PE-I2I's mmproj with textEncoder's visionProjector.
    expect(partRoles({ files: ['Qwen-Image-2.1-PE-T2I-Q8_0.gguf', 'system_prompt.txt'] })).toEqual([
      'promptRewriterCreate',
    ]);
    expect(
      partRoles({
        files: ['Qwen-Image-2.1-PE-I2I-Q8_0.gguf', 'mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf', 'system_prompt.txt'],
      }),
    ).toEqual(['promptRewriterEdit', 'promptRewriterEditProjector']);
    expect(partRoles({ files: ['Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf', 'mmproj-BF16.gguf'] })).toEqual([
      'textEncoder',
      'visionProjector',
    ]);

    // As a person puts them there by hand.
    rmSync(modelsDir, { recursive: true });
    writeFiles(modelsDir, [
      'mine/qwen-image-2.1-Q8_0.gguf',
      'shared/text_encoder/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf',
      'shared/vae/config.json',
      'shared/vae/diffusion_pytorch_model.safetensors',
      'shared/processor/vocab.json',
      'shared/processor/merges.txt',
    ]);
    const byHand = await service.state();
    expect(byHand.models.create).toMatchObject({ ready: true, loaded: true, missing: [] });
    // The projector is only for edits, so its part is missing for them alone.
    expect(byHand.models.edit).toMatchObject({
      ready: false,
      loaded: false,
      missing: ['qwen3-vl-8b-instruct-gguf'],
    });
    expect(byHand.parts.filter((part) => part.present).map((part) => [part.slug, part.folder])).toEqual([
      ['qwen-image-2.1-gguf', 'mine'],
      ['qwen-image-2.1', 'shared'],
    ]);
  });

  it('marks optional part deletable: false (while preserving folder) whenever its folder holds any foreign image asset, even from an incomplete part', async () => {
    rmSync(modelsDir, { recursive: true });
    writeFiles(modelsDir, [
      // Manually assembled folder holding BOTH PE-T2I and an incomplete Text encoder (no mmproj-BF16.gguf).
      'shared-pe/Qwen-Image-2.1-PE-T2I-Q8_0.gguf',
      'shared-pe/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf',
      // Dedicated clean folder for PE-I2I remains deletable.
      'clean-pe-i2i/Qwen-Image-2.1-PE-I2I-Q8_0.gguf',
      'clean-pe-i2i/mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf',
      'clean-pe-i2i/system_prompt.txt',
    ]);
    const service = open();
    const state = await service.state();
    const textEncoder = state.parts.find((part) => part.slug === 'qwen3-vl-8b-instruct-gguf');
    const peCreate = state.parts.find((part) => part.slug === 'qwen-image-2.1-pe-t2i-gguf-q8_0');
    const peEdit = state.parts.find((part) => part.slug === 'qwen-image-2.1-pe-i2i-gguf-q8_0');

    expect(textEncoder).toMatchObject({ present: false, folder: null, deletable: false });
    expect(peCreate).toMatchObject({ present: true, folder: 'shared-pe', deletable: false });
    expect(peEdit).toMatchObject({ present: true, folder: 'clean-pe-i2i', deletable: true });

    // Also verify non-discovered foreign assets (e.g. a lone vae weight without tokenizer) set deletable: false while preserving folder membership.
    rmSync(modelsDir, { recursive: true });
    writeFiles(modelsDir, [
      'pe-with-vae/Qwen-Image-2.1-PE-T2I-Q8_0.gguf',
      'pe-with-vae/vae/diffusion_pytorch_model.safetensors',
      'pe-with-stray-mmproj/Qwen-Image-2.1-PE-I2I-Q8_0.gguf',
      'pe-with-stray-mmproj/mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf',
      'pe-with-stray-mmproj/mmproj-BF16.gguf',
    ]);
    const foreignState = await service.state();
    expect(foreignState.parts.find((part) => part.slug === 'qwen-image-2.1-pe-t2i-gguf-q8_0')).toMatchObject({
      present: true,
      folder: 'pe-with-vae',
      deletable: false,
    });
    expect(foreignState.parts.find((part) => part.slug === 'qwen-image-2.1-pe-i2i-gguf-q8_0')).toMatchObject({
      present: true,
      folder: 'pe-with-stray-mmproj',
      deletable: false,
    });

    // Directory-backed official safetensors PE-T2I and PE-I2I checkpoints (no external mmproj GGUF)
    // must report present, folder, and deletable cleanly in model state.
    rmSync(modelsDir, { recursive: true });
    writeFiles(modelsDir, [
      'Qwen-Image-2.1-PE-T2I/model-00001.safetensors',
      'Qwen-Image-2.1-PE-I2I/model-00001.safetensors',
    ]);
    writeFileSync(join(modelsDir, 'Qwen-Image-2.1-PE-T2I/config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
    writeFileSync(
      join(modelsDir, 'Qwen-Image-2.1-PE-T2I/model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'model.embed_tokens.weight': 'model-00001.safetensors' } }),
    );
    writeFileSync(
      join(modelsDir, 'Qwen-Image-2.1-PE-I2I/config.json'),
      JSON.stringify({ model_type: 'qwen3_5', vision_config: {} }),
    );
    writeFileSync(
      join(modelsDir, 'Qwen-Image-2.1-PE-I2I/model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'model.embed_tokens.weight': 'model-00001.safetensors' } }),
    );
    const safetensorsState = await service.state();
    expect(safetensorsState.models.create.promptRewriterReady).toBe(true);
    expect(safetensorsState.models.edit.promptRewriterReady).toBe(true);
    expect(safetensorsState.parts.find((part) => part.slug === 'qwen-image-2.1-pe-t2i-gguf-q8_0')).toMatchObject({
      present: true,
      folder: 'Qwen-Image-2.1-PE-T2I',
      deletable: true,
    });
    expect(safetensorsState.parts.find((part) => part.slug === 'qwen-image-2.1-pe-i2i-gguf-q8_0')).toMatchObject({
      present: true,
      folder: 'Qwen-Image-2.1-PE-I2I',
      deletable: true,
    });
  });

  it('is there with no engine, and on a computer that cannot run the models', async () => {
    endpoint = null;
    const off = await open().state();
    expect(off).toMatchObject({ engineRunning: false, models: { create: { ready: true, loaded: false } } });
    const linux = await open({ host: { platform: 'linux', arch: 'arm64', memoryBytes: 128 * GIB } }).state();
    expect(linux).toMatchObject({ supported: false, parts: [] });
    const linuxCpu = await open({
      host: {
        platform: 'linux',
        arch: 'x64',
        memoryBytes: 128 * GIB,
        gpu: { backend: 'cpu', totalMemoryBytes: 128 * GIB },
      },
    }).state();
    expect(linuxCpu).toMatchObject({ supported: false, parts: [] });
    const winCpu = await open({
      host: { platform: 'win32', arch: 'x64', memoryBytes: 64 * GIB },
    }).state();
    expect(winCpu).toMatchObject({ supported: false, parts: [] });
    expect((await open({ host: { ...MAC, arch: 'x64' } }).state()).supported).toBe(false);

    // CUDA hosts with >= 16 GiB usable memory are supported and advertise all 5 Qwen-Image-2.1 parts (3 required + 2 optional PE).
    const winDiscrete = await open({
      host: {
        platform: 'win32',
        arch: 'x64',
        memoryBytes: 64 * GIB,
        gpu: { backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false },
      },
    }).state();
    expect(winDiscrete).toMatchObject({ supported: true, memoryGb: 24 });
    expect(winDiscrete.parts.map((part) => part.slug)).toEqual([
      'qwen-image-2.1-gguf',
      'qwen3-vl-8b-instruct-gguf',
      'qwen-image-2.1',
      'qwen-image-2.1-pe-t2i-gguf-q8_0',
      'qwen-image-2.1-pe-i2i-gguf-q8_0',
    ]);

    const linuxSpark = await open({
      host: {
        platform: 'linux',
        arch: 'arm64',
        memoryBytes: 128 * GIB,
        gpu: { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true },
      },
    }).state();
    expect(linuxSpark).toMatchObject({ supported: true, memoryGb: 128 });
    expect(linuxSpark.parts).toHaveLength(5);

    // Discrete CUDA below 16 GiB VRAM or unified CUDA below 16 GiB RAM stays unsupported.
    const smallDiscrete = await open({
      host: {
        platform: 'win32',
        arch: 'x64',
        memoryBytes: 64 * GIB,
        gpu: { backend: 'cuda', totalMemoryBytes: 12 * GIB, isUnifiedMemory: false },
      },
    }).state();
    expect(smallDiscrete).toMatchObject({ supported: false, parts: [] });

    const smallUnified = await open({
      host: {
        platform: 'linux',
        arch: 'arm64',
        memoryBytes: 8 * GIB,
        gpu: { backend: 'cuda', totalMemoryBytes: 8 * GIB, isUnifiedMemory: true },
      },
    }).state();
    expect(smallUnified).toMatchObject({ supported: false, parts: [] });

    // Async hostGpu probe is awaited by state() and run() on non-darwin hosts when host.gpu is omitted.
    const asyncWin = open({
      host: { platform: 'win32', arch: 'x64', memoryBytes: 64 * GIB },
      hostGpu: async () => ({ backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false }),
    });
    const asyncWinState = await asyncWin.state();
    expect(asyncWinState).toMatchObject({ supported: true, memoryGb: 24 });
    expect(asyncWinState.parts).toHaveLength(5);

    const asyncFailed = open({
      host: { platform: 'linux', arch: 'x64', memoryBytes: 64 * GIB },
      hostGpu: async () => {
        throw new Error('probe failed');
      },
    });
    expect(await asyncFailed.state()).toMatchObject({ supported: false, parts: [] });
  });

  it('reuses keep-alive connections across state probes and recovers if the server drops an idle socket', async () => {
    const service = open();
    resident = 'Qwen-Image-2.1';
    expect((await service.state()).models.create.loaded).toBe(true);
    expect((await service.state()).models.create.loaded).toBe(true);
    // Simulate the engine's keep-alive idle timeout closing pooled sockets between probes.
    server.closeIdleConnections();
    expect((await service.state()).models.create.loaded).toBe(true);
  });

  it('frees the memory through the engine, but not under a run', async () => {
    const service = open();
    resident = 'Qwen-Image-2.1';
    expect(await service.unload()).toEqual({ unloaded: ['Qwen-Image-2.1'] });
    await service.run(words());
    await expect(service.unload()).rejects.toMatchObject({ status: 409 });
    endpoint = null;
    await expect(service.unload()).rejects.toMatchObject({ status: 503 });
  });

  it('reports models as loaded when only a prompt rewriter is resident in the engine', async () => {
    const service = open();
    resident = null;
    residentPromptRewriter = { model: 'Qwen-Image-2.1', task: 'create' };
    const state = await service.state();
    expect(state.models.create.loaded).toBe(true);
    expect(state.models.edit.loaded).toBe(true);

    expect(await service.unload()).toEqual({ unloaded: ['Qwen-Image-2.1'] });
    const afterUnload = await service.state();
    expect(afterUnload.models.create.loaded).toBe(false);
    expect(afterUnload.models.edit.loaded).toBe(false);
  });
});

describe('close', () => {
  it('stops the run and leaves no file of a run that made no picture', async () => {
    const service = open();
    const { events } = follow(service);
    await service.run(words({ sources: [given(png(64, 64))] }));
    await service.run(words({ sources: [given(png(32, 32))] }));
    const engine = await nextDrawing();
    engine.step(1, 4);
    const count = events.length;
    await service.close();
    await engine.closed;
    expect(readdirSync(dir)).toEqual(['.portato']);
    expect(readdirSync(join(dir, '.portato'))).toEqual([]);
    expect(events.length).toBe(count);
    expect(drawings).toEqual([]);
    await expect(service.run(words())).rejects.toMatchObject({ status: 503 });
  });

  it('of a service nobody used reads and writes nothing', async () => {
    const service = open();
    await service.close();
    expect(readdirSync(root)).toEqual(['models']);
  });
});

describe('the routes and the stream', () => {
  const context = (images: ImagesService | undefined, revealControl?: (path: string) => void): MainApiContext =>
    ({ images, ...(revealControl === undefined ? {} : { revealControl }) }) as unknown as MainApiContext;

  function runtimeOf(ctx: MainApiContext, service: ImagesService): RpcRuntime {
    return {
      call: async ({ method, path, body }) => {
        const url = new URL(path, 'http://localhost');
        return dispatchMain(ctx, { method, pathname: url.pathname, query: url.searchParams, body });
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
      watchImages: (listener) => service.watch(listener),
    };
  }

  it('draws, shows and deletes a picture over the message port', async () => {
    const service = open();
    const shown: string[] = [];
    const runtime = runtimeOf(
      context(service, (path) => shown.push(path)),
      service,
    );
    const { port1, port2 } = new MessageChannel();
    const dispose = serveRuntimeOverPort(runtime, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1));
    try {
      const events: ImagesEvent[] = [];
      const finished = new Promise<void>((resolve) => {
        client.subscribeImages((event) => {
          events.push(event);
          if (event.images?.length === 1) resolve();
        });
      });
      const run = await client.call({ method: 'POST', path: '/api/images/run', body: words() });
      expect(run).toMatchObject({ ok: true, status: 202, body: { jobId: expect.any(String) as string } });
      (await nextDrawing()).done(png(1024, 1024));
      await finished;
      expect(events[0]).toMatchObject({ images: [], failures: [] });
      const { id } = events.at(-1)!.images![0]!;

      const thumb = await client.call({ method: 'GET', path: `/api/images/${id}/file?variant=thumb` });
      expect(thumb).toMatchObject({ ok: true, body: { mimeType: 'image/jpeg' } });
      const wrong = await client.call({ method: 'GET', path: `/api/images/${id}/file?variant=huge` });
      expect(wrong).toMatchObject({ ok: false, status: 400 });

      const path = await service.pathOf(id);
      expect(await client.call({ method: 'POST', path: `/api/images/${id}/reveal` })).toMatchObject({ ok: true });
      expect(await client.call({ method: 'POST', path: '/api/images/reveal-folder' })).toMatchObject({ ok: true });
      expect(shown).toEqual([path, dir]);

      expect(await client.call({ method: 'DELETE', path: `/api/images/${id}` })).toMatchObject({ ok: true });
      expect(trashed).toEqual([path]);
      const gone = await client.call({ method: 'DELETE', path: `/api/images/families/${id}` });
      expect(gone).toMatchObject({ ok: false, status: 404 });
      const unload = await client.call({ method: 'POST', path: '/api/images/unload' });
      expect(unload).toMatchObject({ ok: true, body: { unloaded: [] } });
    } finally {
      client.close();
      dispose();
    }
  });

  it('say who asked for a run, and for another try', async () => {
    const peers: boolean[] = [];
    const service = open({ onEnded: ({ fromPeer }) => peers.push(fromPeer) });
    const { until } = follow(service);
    const call = (pathname: string, peer: boolean, body?: unknown): Promise<unknown> =>
      dispatchMain(context(service), {
        method: 'POST',
        pathname,
        query: new URLSearchParams(),
        body,
        ...(peer ? { peer } : {}),
      });
    await call('/api/images/run', true, words());
    (await nextDrawing()).hangUp();
    const failed = (await until((event) => event.failures.length === 1)).failures[0]!;
    await call(`/api/images/failures/${failed.id}/retry`, false);
    (await nextDrawing()).hangUp();
    const again = (await until((event) => event.failures[0] !== undefined && event.failures[0].id !== failed.id))
      .failures[0]!;
    await call(`/api/images/failures/${again.id}/retry`, true);
    (await nextDrawing()).hangUp();
    await until((event) => event.failures[0] !== undefined && ![failed.id, again.id].includes(event.failures[0].id));
    expect(peers).toEqual([true, false, true]);
  });

  it('are in the runtime, and stop with it', async () => {
    const runtime = createDashboardRuntime({
      chat: {
        tempRoots: [],
        root: join(root, 'chat'),
        homeDir: join(root, 'home'),
        readEndpoint: async () => endpoint,
      },
      agentHome: join(root, 'agent-home'),
      dbPath: ':memory:',
      tracesDir: join(root, 'traces'),
      modelsDir,
      imagesDir: dir,
      probeHostGpu: async () => ({ backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false }),
    });
    try {
      const first = await new Promise<ImagesEvent>((resolve) => runtime.watchImages(resolve));
      expect(first).toMatchObject({ jobs: [], failures: [], images: [] });
      const state = await runtime.call({ method: 'GET', path: '/api/images/state' });
      expect(state).toMatchObject({ ok: true, status: 200, body: { engineRunning: true, folder: dir } });
      if (process.platform === 'win32' || process.platform === 'linux') {
        expect(state.ok && state.body).toMatchObject({
          supported: true,
          memoryGb: 24,
        });
        expect((state as { ok: true; body: ImagesState }).body.parts).toHaveLength(5);
      }
      const reveal = await runtime.call({ method: 'POST', path: '/api/images/reveal-folder' });
      expect(reveal).toMatchObject({ ok: false, status: 503, reason: 'no-reveal' });
    } finally {
      await runtime.close();
    }
    const closed = await runtime.call({ method: 'POST', path: '/api/images/run', body: words() });
    expect(closed).toMatchObject({ ok: false, status: 503 });
  });

  it('refuses a body of another shape, and answers 503 where there is no Images page or no Finder', async () => {
    const service = open();
    const call = (ctx: MainApiContext, method: string, pathname: string, body?: unknown): Promise<unknown> =>
      dispatchMain(ctx, { method, pathname, query: new URLSearchParams(), body });
    for (const body of [
      null,
      [],
      {},
      { ...words(), prompt: 1 },
      { ...words(), sources: 'x' },
      { ...words(), sources: [{ dataBase64: 'AA' }] },
      { ...words(), speed: 'slow' },
      { ...words(), size: '1024x1024' },
      { ...words(), seed: '1' },
      { ...words(), leaveOut: 1 },
      { ...words(), autoSize: 'yes' },
      { ...words(), rewritePrompt: 'yes' },
      { ...words(), targetResolution: 512 },
      { ...words(), variationOf: 1 },
    ]) {
      expect(await call(context(service), 'POST', '/api/images/run', body)).toMatchObject({ ok: false, status: 400 });
    }
    expect(await call(context(undefined), 'GET', '/api/images/state')).toMatchObject({ ok: false, status: 503 });
    expect(await call(context(service), 'POST', '/api/images/reveal-folder')).toMatchObject({
      ok: false,
      status: 503,
      reason: 'no-reveal',
    });
  });

  it('atomically unloads and deletes image folders, blocking concurrent runs and refusing busy or invalid requests', async () => {
    writeFiles(modelsDir, [
      'qwen-image-2.1-pe-t2i-gguf-q8_0/Qwen-Image-2.1-PE-T2I-Q8_0.gguf',
      'qwen-image-2.1-pe-t2i-gguf-q8_0/system_prompt.txt',
      'chat-model/config.json',
      'chat-model/model.safetensors',
    ]);
    const service = open();
    const call = (method: string, pathname: string, body?: unknown): Promise<unknown> =>
      dispatchMain(context(service), { method, pathname, query: new URLSearchParams(), body });

    // 1. Invalid shapes rejected with 400.
    for (const body of [
      null,
      {},
      { folders: [] },
      { folders: 'qwen-image-2.1-pe-t2i-gguf-q8_0' },
      { folders: [''] },
      { folders: ['.'] },
      { folders: ['..'] },
      { folders: ['foo..bar'] },
      { folders: ['a/b'] },
      { folders: ['a\\b'] },
      { folders: [123] },
    ]) {
      expect(await call('POST', '/api/images/delete-folders', body)).toMatchObject({ ok: false, status: 400 });
    }

    // 2. Non-image (chat) model folder refused with 400; missing folder refused with 404 (no partial delete).
    expect(
      await call('POST', '/api/images/delete-folders', { folders: ['qwen-image-2.1-pe-t2i-gguf-q8_0', 'chat-model'] }),
    ).toMatchObject({ ok: false, status: 400 });
    expect(
      await call('POST', '/api/images/delete-folders', { folders: ['qwen-image-2.1-pe-t2i-gguf-q8_0', 'missing-dir'] }),
    ).toMatchObject({ ok: false, status: 404 });
    expect(existsSync(join(modelsDir, 'qwen-image-2.1-pe-t2i-gguf-q8_0'))).toBe(true);
    expect(existsSync(join(modelsDir, 'chat-model'))).toBe(true);

    // 3. Refused with 409 while a job is queued/drawing.
    const { jobId } = await service.run(words());
    await nextDrawing();
    expect(
      await call('POST', '/api/images/delete-folders', { folders: ['qwen-image-2.1-pe-t2i-gguf-q8_0'] }),
    ).toMatchObject({ ok: false, status: 409 });
    expect(existsSync(join(modelsDir, 'qwen-image-2.1-pe-t2i-gguf-q8_0'))).toBe(true);
    await service.cancel(jobId);

    // 4. While deletion is awaiting unload, new runs (POST /api/images/run) and concurrent deletes are rejected with 409.
    resident = 'Qwen-Image-2.1';
    let unloadStarted!: () => void;
    let releaseUnload!: () => void;
    const started = new Promise<void>((resolve) => {
      unloadStarted = resolve;
    });
    const gate = new Promise<void>((resolve) => {
      releaseUnload = resolve;
    });
    onUnload = async () => {
      unloadStarted();
      await gate;
    };

    const deleting = call('POST', '/api/images/delete-folders', { folders: ['qwen-image-2.1-pe-t2i-gguf-q8_0'] });
    await started;
    expect(await call('POST', '/api/images/run', words())).toMatchObject({ ok: false, status: 409 });
    expect(
      await call('POST', '/api/images/delete-folders', { folders: ['qwen-image-2.1-pe-t2i-gguf-q8_0'] }),
    ).toMatchObject({ ok: false, status: 409 });
    releaseUnload();

    expect(await deleting).toMatchObject({
      ok: true,
      status: 200,
      body: { deleted: ['qwen-image-2.1-pe-t2i-gguf-q8_0'] },
    });
    expect(resident).toBeNull();
    expect(existsSync(join(modelsDir, 'qwen-image-2.1-pe-t2i-gguf-q8_0'))).toBe(false);

    // 5. Works when engine is off (skips unload, deletes folder cleanly).
    onUnload = null;
    endpoint = null;
    writeFiles(modelsDir, ['qwen-image-2.1-pe-i2i-gguf-q8_0/Qwen-Image-2.1-PE-I2I-Q8_0.gguf']);
    expect(
      await call('POST', '/api/images/delete-folders', { folders: ['qwen-image-2.1-pe-i2i-gguf-q8_0'] }),
    ).toMatchObject({
      ok: true,
      status: 200,
      body: { deleted: ['qwen-image-2.1-pe-i2i-gguf-q8_0'] },
    });
    expect(existsSync(join(modelsDir, 'qwen-image-2.1-pe-i2i-gguf-q8_0'))).toBe(false);
  });

  it('gives a Remote Control peer the page, allows delete-folders, but opens no Finder for it', async () => {
    writeFiles(modelsDir, ['qwen-image-2.1-pe-t2i-gguf-q8_0/Qwen-Image-2.1-PE-T2I-Q8_0.gguf']);
    const service = open();
    const calls: string[] = [];
    const host = runtimeOf(context(service), service);
    const callPeer: PeerRuntime['callPeer'] = async (call) => {
      calls.push(call.path);
      return host.call(call);
    };
    const scoped = createRemoteScopedRuntime({ ...host, callPeer });
    expect(await scoped.call({ method: 'GET', path: '/api/images/state' })).toMatchObject({ ok: true });
    expect(
      await scoped.call({
        method: 'POST',
        path: '/api/images/delete-folders',
        body: { folders: ['qwen-image-2.1-pe-t2i-gguf-q8_0'] },
      }),
    ).toMatchObject({ ok: true, body: { deleted: ['qwen-image-2.1-pe-t2i-gguf-q8_0'] } });
    for (const path of ['/api/images/x/reveal', '/api/images/reveal-folder']) {
      expect(await scoped.call({ method: 'POST', path })).toMatchObject({ ok: false, reason: 'no-reveal' });
    }
    expect(calls).toEqual(['/api/images/state', '/api/images/delete-folders']);
    const event = await new Promise<ImagesEvent>((resolve) => scoped.watchImages!(resolve));
    expect(event).toMatchObject({ jobs: [], images: [] });
  });
});
