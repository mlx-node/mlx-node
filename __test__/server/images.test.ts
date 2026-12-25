import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import type { ImageSpeed, ImageTask } from '../../packages/image/src/catalog.js';
import type { RewritePromptResult } from '../../packages/image/src/prompt-rewriter.js';
import { readImageDimensions } from '../../packages/server/src/image-dimensions.js';
import {
  imageModelEntry,
  imageTasksOf,
  type ImagePipeline,
  type ImagePromptRewriter,
} from '../../packages/server/src/image-registry.js';
import { parseImageBody, parseImageSize, type ImageRewriteRequest } from '../../packages/server/src/image-service.js';
import { createServer } from '../../packages/server/src/server.js';

const MODEL = 'Qwen-Image-2.1';
const PICTURE = Buffer.from('picture').toString('base64');

const result = (over: Partial<Awaited<ReturnType<ImagePipeline['generate']>>> = {}) => ({
  png: Buffer.from('png'),
  thumbnail: Buffer.from('thumb'),
  width: 1024,
  height: 1024,
  seed: 7,
  steps: 20,
  encodeMs: 10,
  denoiseMs: 20,
  decodeMs: 30,
  ...over,
});

const pipeline = (generate: ImagePipeline['generate'] = async () => result()) => ({
  generate: vi.fn<ImagePipeline['generate']>(generate),
  edit: vi.fn<ImagePipeline['edit']>(async () => result()),
  dispose: vi.fn<ImagePipeline['dispose']>(async () => {}),
});

type Server = Awaited<ReturnType<typeof createServer>>;
const running: Server[] = [];
afterEach(async () => {
  await Promise.all(running.splice(0).map((s) => s.close()));
});

interface ServerExtras {
  hasPromptRewriter?: (name: string, task: ImageTask) => boolean;
  resolvePromptRewriter?: (name: string, task: ImageTask, s: Server) => Promise<void>;
  hasDiffusionHeadroom?: () => boolean;
  reclaimDiffusionHeadroom?: (signal?: AbortSignal) => Promise<void>;
  rewritePrompt?: (request: ImageRewriteRequest) => Promise<RewritePromptResult>;
}

/** A server whose image model is `made`, in load order. */
async function server(
  made: ReturnType<typeof pipeline>[],
  onLoad: () => Promise<void> = async () => {},
  tasks: readonly ImageTask[] = imageTasksOf(MODEL),
  extras: ServerExtras = {},
) {
  const loads: [string, ImageSpeed][] = [];
  const s: Server = await createServer({
    port: 0,
    disableStore: true,
    listModels: () => [imageModelEntry(MODEL, 0, tasks), { id: 'chat', object: 'model', created: 0, owned_by: 'test' }],
    resolveModel: async () => {},
    resolveImageModel: async (name, speed) => {
      await s.registry.images.disposePipeline();
      await onLoad();
      loads.push([name, speed]);
      s.registry.images.set({ name, tasks, speed, pipeline: made.shift() ?? pipeline() });
    },
    ...(extras.hasPromptRewriter !== undefined ? { hasPromptRewriter: extras.hasPromptRewriter } : {}),
    ...(extras.resolvePromptRewriter !== undefined
      ? { resolvePromptRewriter: (name, task) => extras.resolvePromptRewriter!(name, task, s) }
      : {}),
    ...(extras.hasDiffusionHeadroom !== undefined ? { hasDiffusionHeadroom: extras.hasDiffusionHeadroom } : {}),
    ...(extras.reclaimDiffusionHeadroom !== undefined
      ? { reclaimDiffusionHeadroom: extras.reclaimDiffusionHeadroom }
      : {}),
    ...(extras.rewritePrompt !== undefined ? { rewritePrompt: extras.rewritePrompt } : {}),
  });
  running.push(s);
  return { s, loads };
}

const url = (s: Server): string => {
  const address = s.server.address();
  if (address === null || typeof address === 'string') throw new Error('not listening');
  return `http://127.0.0.1:${address.port}`;
};
const post = (s: Server, path: string, body: unknown, signal?: AbortSignal) =>
  fetch(url(s) + path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    ...(signal === undefined ? {} : { signal }),
  });
const draw = (s: Server, body: object = {}, signal?: AbortSignal) =>
  post(s, '/v1/images/generations', { model: MODEL, prompt: 'a boat', ...body }, signal);

const eventsOf = (text: string): Record<string, unknown>[] =>
  text
    .split('\n\n')
    .filter((block) => block !== '')
    .map((block) => JSON.parse(block.slice(block.indexOf('data: ') + 6)) as Record<string, unknown>);

const gate = () => {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { open, opened };
};

describe('image requests', () => {
  it('reads sizes strictly (multiples of 32)', () => {
    expect(parseImageSize('1344x768')).toEqual({ width: 1344, height: 768 });
    expect(parseImageSize('2048x2048')).toEqual({ width: 2048, height: 2048 });
    for (const size of [
      '1024',
      '1024x',
      '1280x720',
      '1328x1328',
      '16x16',
      '1030x1024',
      '0x32',
      '8192x1024',
      '1e3x1024',
      ' 1024x1024',
      '1024x1024x32',
    ])
      expect(parseImageSize(size)).toBeUndefined();
  });

  it('refuses bad input before any load', async () => {
    const { s, loads } = await server([]);
    expect((await draw(s, { prompt: '  ' })).status).toBe(400);
    expect((await draw(s, { size: '10x10' })).status).toBe(400);
    expect((await draw(s, { size: '1280x720' })).status).toBe(400);
    expect((await draw(s, { seed: -1 })).status).toBe(400);
    expect((await draw(s, { speed: 'best' })).status).toBe(400);
    expect((await draw(s, { rewrite_prompt: 'yes' })).status).toBe(400);
    expect((await draw(s, { target_resolution: 512 })).status).toBe(400);
    expect((await draw(s, { target_resolution: '1024' })).status).toBe(400);
    expect((await draw(s, { images: [{ b64_json: PICTURE }] })).status).toBe(400);
    expect((await draw(s, { model: 'nobody' })).status).toBe(404);
    expect((await draw(s, { model: 'chat' })).status).toBe(400);
    expect((await post(s, '/v1/images/edits', { model: MODEL, prompt: 'x', images: [] })).status).toBe(400);
    expect((await post(s, '/v1/images/edits', { model: MODEL, prompt: 'x', images: [{ b64_json: '%' }] })).status).toBe(
      400,
    );
    expect((await fetch(`${url(s)}/v1/images/generations`)).status).toBe(405);
    expect((await fetch(`${url(s)}/v1/images/other`)).status).toBe(404);
    expect(loads).toEqual([]);
    expect(s.registry.images.pending).toBe(0);
  });

  it('refuses edits when the vision projector is missing', async () => {
    const { s, loads } = await server([], async () => {}, ['create']);
    const answer = await post(s, '/v1/images/edits', {
      model: MODEL,
      prompt: 'make it blue',
      images: [{ b64_json: PICTURE }],
    });
    expect(answer.status).toBe(400);
    expect((await answer.json()).error.code).toBe('model_capability_mismatch');
    expect(loads).toEqual([]);
  });

  it('keeps the order of the pictures', () => {
    const images = ['one', 'two'].map((word) => ({ b64_json: Buffer.from(word).toString('base64') }));
    const request = parseImageBody({ model: MODEL, prompt: 'x', images }, 'edit');
    expect(request.images.map(String)).toEqual(['one', 'two']);
  });

  it('keeps image models away from the chat endpoints', async () => {
    const { s } = await server([]);
    const answer = await post(s, '/v1/messages', { model: MODEL, max_tokens: 8, messages: [] });
    expect(answer.status).toBe(400);
    expect(JSON.stringify(await answer.json())).toContain('task-specific endpoint');
  });
});

describe('image runs', () => {
  it('loads, draws and reports each step (defaulting to fine / 40 steps)', async () => {
    const drawn = pipeline(async (_, run) => {
      run.onStep({ step: 0, total: 40 });
      run.onStep({ step: 1, total: 40, preview: Buffer.from('small'), previewWidth: 384, previewHeight: 384 });
      return result({ seed: 42, steps: 40 });
    });
    const { s, loads } = await server([drawn]);
    const answer = await draw(s, { stream: true, size: '1344x768', seed: 42 });
    expect(answer.headers.get('content-type')).toBe('text/event-stream');
    expect(eventsOf(await answer.text())).toEqual([
      { type: 'image_generation.status', status: 'loading' },
      { type: 'image_generation.status', status: 'encoding', width: 1344, height: 768 },
      { type: 'image_generation.step', step: 0, total_steps: 40 },
      {
        type: 'image_generation.step',
        step: 1,
        total_steps: 40,
        preview_b64: Buffer.from('small').toString('base64'),
        preview_width: 384,
        preview_height: 384,
      },
      expect.objectContaining({
        type: 'image_generation.completed',
        b64_json: Buffer.from('png').toString('base64'),
        thumbnail_b64: Buffer.from('thumb').toString('base64'),
        seed: 42,
        steps: 40,
        speed: 'fine',
        model: MODEL,
        timings: expect.objectContaining({ encode_ms: 10, denoise_ms: 20, decode_ms: 30 }),
      }),
    ]);
    expect(drawn.generate.mock.calls[0]![0]).toEqual({
      prompt: 'a boat',
      steps: 40,
      width: 1344,
      height: 768,
      seed: 42,
    });
    expect(loads).toEqual([[MODEL, 'fine']]);
    expect(await (await fetch(`${url(s)}/v1/images/state`)).json()).toEqual({
      resident: { model: MODEL, tasks: ['create', 'edit'], speed: 'fine' },
      prompt_rewriter: null,
      running: false,
      waiting: 0,
    });
  });

  it('omits onStep on non-streaming generate and edit requests so native pipelines skip step previews', async () => {
    const unified = pipeline();
    const { s } = await server([unified]);
    expect((await draw(s)).status).toBe(200);
    expect((await draw(s, { stream: false })).status).toBe(200);
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'brighter',
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect((await draw(s, { stream: true })).status).toBe(200);
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'brighter',
          stream: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);

    expect(unified.generate.mock.calls[0]![1].onStep).toBeUndefined();
    expect(unified.generate.mock.calls[1]![1].onStep).toBeUndefined();
    expect(typeof unified.generate.mock.calls[2]![1].onStep).toBe('function');
    expect(unified.edit.mock.calls[0]![1].onStep).toBeUndefined();
    expect(typeof unified.edit.mock.calls[1]![1].onStep).toBe('function');
  });

  it('reuses one pipeline across fast, fine, create, and edit, enabling CFG only for non-empty negative prompts', async () => {
    const unified = pipeline();
    const { s, loads } = await server([unified]);
    await (await draw(s)).json();
    await (await draw(s, { speed: 'fast', negative_prompt: '   ' })).json();
    await (await draw(s, { speed: 'fast', negative_prompt: 'blur' })).json();
    const fineAnswer = await (await draw(s, { speed: 'fine' })).json();
    expect(fineAnswer.data[0].b64_json).toBe(Buffer.from('png').toString('base64'));
    await (await draw(s, { speed: 'fine', negative_prompt: 'blur' })).json();
    const editAnswer = await post(s, '/v1/images/edits', {
      model: MODEL,
      prompt: 'make it night',
      speed: 'fine',
      images: [{ b64_json: PICTURE }],
    });
    expect(editAnswer.status).toBe(200);
    expect(loads).toEqual([[MODEL, 'fine']]);
    expect(unified.dispose).not.toHaveBeenCalled();
    expect(
      unified.generate.mock.calls.map(([options]) => [options.steps, options.negativePrompt, options.trueCfgScale]),
    ).toEqual([
      [40, undefined, undefined],
      [20, undefined, undefined],
      [20, 'blur', 4.0],
      [40, undefined, undefined],
      [40, 'blur', 4.0],
    ]);
    expect(unified.edit.mock.calls[0]![0]).toEqual({
      prompt: 'make it night',
      steps: 40,
      images: [Buffer.from('picture')],
    });
  });

  it('draws one picture at a time and refuses the sixth', async () => {
    const hold = gate();
    let atOnce = 0;
    let most = 0;
    const order: string[] = [];
    const drawn = pipeline(async (options) => {
      most = Math.max(most, (atOnce += 1));
      order.push(options.prompt);
      await hold.opened;
      atOnce -= 1;
      return result();
    });
    const { s } = await server([drawn]);
    const runs: Promise<Response>[] = [];
    for (let i = 0; i < 5; i += 1) {
      runs.push(draw(s, { prompt: `${i}` }));
      await vi.waitFor(() => expect(s.registry.images.pending).toBe(i + 1));
    }
    const sixth = await draw(s, { prompt: '5' });
    expect(sixth.status).toBe(429);
    expect((await sixth.json()).error.code).toBe('queue_full');
    hold.open();
    expect((await Promise.all(runs)).map((r) => r.status)).toEqual([200, 200, 200, 200, 200]);
    expect(most).toBe(1);
    expect(order).toEqual(['0', '1', '2', '3', '4']);
    expect(s.registry.images.pending).toBe(0);
  });

  it('stops a run when its caller leaves, and the next one waits for the engine to let go', async () => {
    const started = gate();
    const settle = gate();
    const drawn = pipeline(async (options, run) => {
      if (options.prompt === 'second') return result();
      started.open();
      await new Promise<void>((resolve) => run.signal.addEventListener('abort', () => resolve(), { once: true }));
      await settle.opened;
      throw run.signal.reason;
    });
    const { s } = await server([drawn]);
    const leave = new AbortController();
    const first = draw(s, { prompt: 'first', stream: true }, leave.signal).then((r) => r.text());
    await started.opened;
    const second = draw(s, { prompt: 'second' });
    await vi.waitFor(() => expect(s.registry.images.pending).toBe(2));
    leave.abort();
    await expect(first).rejects.toThrow();
    expect(drawn.generate).toHaveBeenCalledTimes(1);
    settle.open();
    expect((await second).status).toBe(200);
    expect(drawn.generate).toHaveBeenCalledTimes(2);
  });

  it('lets a waiting caller leave without passing the one that draws', async () => {
    const hold = gate();
    const drawn = pipeline(async () => {
      await hold.opened;
      return result();
    });
    const { s } = await server([drawn]);
    const first = draw(s);
    await vi.waitFor(() => expect(drawn.generate).toHaveBeenCalledTimes(1));
    const leave = new AbortController();
    const second = draw(s, {}, leave.signal);
    await vi.waitFor(() => expect(s.registry.images.pending).toBe(2));
    const third = draw(s, { prompt: 'third' });
    await vi.waitFor(() => expect(s.registry.images.pending).toBe(3));
    leave.abort();
    await expect(second).rejects.toThrow();
    await vi.waitFor(() => expect(s.registry.images.pending).toBe(2));
    expect(drawn.generate).toHaveBeenCalledTimes(1);
    hold.open();
    expect((await first).status).toBe(200);
    expect((await third).status).toBe(200);
    expect(drawn.generate).toHaveBeenCalledTimes(2);
  });

  it('loads again when a chat load took the pipeline before the run', async () => {
    const { s, loads } = await server([]);
    const runs = s.modelWork.withInference.bind(s.modelWork);
    let taken = false;
    vi.spyOn(s.modelWork, 'withInference').mockImplementation(async (fn, signal) => {
      if (!taken) {
        taken = true;
        await s.registry.images.disposeAll();
      }
      return runs(fn, signal);
    });
    expect((await draw(s)).status).toBe(200);
    expect(loads).toHaveLength(2);
  });

  it('names a load that fails and frees a pipeline that ran out of memory', async () => {
    const broken = await server([], async () => {
      throw new Error('bad file');
    });
    const failed = await draw(broken.s, { stream: true });
    expect(eventsOf(await failed.text()).at(-1)).toEqual({
      type: 'error',
      error: { code: 'model_load_failed', message: 'bad file' },
    });

    const full = pipeline(async () => {
      throw new Error('[METAL] Command buffer execution failed: Insufficient Memory');
    });
    const { s } = await server([full]);
    const answer = await draw(s);
    expect(answer.status).toBe(503);
    expect((await answer.json()).error.code).toBe('out_of_memory');
    expect(full.dispose).toHaveBeenCalledTimes(1);
    expect(s.registry.images.resident).toBeNull();
    expect((await draw(s)).status).toBe(200);
  });

  it('frees the pipeline on request and at the end', async () => {
    const first = pipeline();
    const second = pipeline();
    const { s } = await server([first, second]);
    const unload = async () => (await post(s, '/v1/images/unload', {})).json();
    expect(await unload()).toEqual({ unloaded: [] });
    await (await draw(s)).json();
    expect(await unload()).toEqual({ unloaded: [MODEL] });
    expect(first.dispose).toHaveBeenCalledTimes(1);
    await (await draw(s)).json();
    await s.close();
    expect(second.dispose).toHaveBeenCalledTimes(1);
  });

  it('frees a pipeline that still loads for a stopped run', async () => {
    const late = pipeline();
    const began = gate();
    const load = gate();
    const { s } = await server([late], () => {
      began.open();
      return load.opened;
    });
    const leave = new AbortController();
    const drawing = draw(s, { stream: true }, leave.signal).then((answer) => answer.text());
    await began.opened;
    leave.abort();
    await expect(drawing).rejects.toThrow();
    const unloading = post(s, '/v1/images/unload', {}).then((answer) => answer.json());
    // Long enough for an answer that does not wait for the load.
    await Promise.race([unloading, new Promise((resolve) => setTimeout(resolve, 100))]);
    load.open();
    expect(await unloading).toEqual({ unloaded: [MODEL] });
    expect(late.dispose).toHaveBeenCalledTimes(1);
  });
});

function makePngHeader(width: number, height: number): Buffer {
  const buf = Buffer.alloc(24);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  buf.writeUInt32BE(13, 8);
  buf.write('IHDR', 12, 'ascii');
  buf.writeUInt32BE(width, 16);
  buf.writeUInt32BE(height, 20);
  return buf;
}

function makeJpegHeader(width: number, height: number): Buffer {
  // SOI + APP0 (4 bytes payload) + SOF0 (precision + height + width + components)
  return Buffer.from([
    0xff,
    0xd8,
    0xff,
    0xe0,
    0x00,
    0x04,
    0x00,
    0x00,
    0xff,
    0xc0,
    0x00,
    0x0b,
    0x08,
    (height >> 8) & 0xff,
    height & 0xff,
    (width >> 8) & 0xff,
    width & 0xff,
    0x03,
    0x01,
    0x11,
    0x00,
  ]);
}

function makeWebpVp8xHeader(width: number, height: number): Buffer {
  const buf = Buffer.alloc(30);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(22, 4);
  buf.write('WEBP', 8, 'ascii');
  buf.write('VP8X', 12, 'ascii');
  buf.writeUInt32LE(10, 16);
  const w = width - 1;
  const h = height - 1;
  buf[24] = w & 0xff;
  buf[25] = (w >> 8) & 0xff;
  buf[26] = (w >> 16) & 0xff;
  buf[27] = h & 0xff;
  buf[28] = (h >> 8) & 0xff;
  buf[29] = (h >> 16) & 0xff;
  return buf;
}

function makeWebpVp8Header(width: number, height: number): Buffer {
  const buf = Buffer.alloc(30);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(22, 4);
  buf.write('WEBP', 8, 'ascii');
  buf.write('VP8 ', 12, 'ascii');
  buf[23] = 0x9d;
  buf[24] = 0x01;
  buf[25] = 0x2a;
  buf.writeUInt16LE(width, 26);
  buf.writeUInt16LE(height, 28);
  return buf;
}

function makeWebpVp8lHeader(width: number, height: number): Buffer {
  const buf = Buffer.alloc(25);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(17, 4);
  buf.write('WEBP', 8, 'ascii');
  buf.write('VP8L', 12, 'ascii');
  buf[20] = 0x2f;
  const packed = (((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14)) >>> 0;
  buf.writeUInt32LE(packed, 21);
  return buf;
}

describe('image header dimensions', () => {
  it('reads PNG, JPEG, and WebP (VP8X/VP8/VP8L) dimensions safely and returns undefined for invalid bytes', () => {
    expect(readImageDimensions(makePngHeader(1600, 900))).toEqual({ width: 1600, height: 900 });
    expect(readImageDimensions(makeJpegHeader(1200, 1800))).toEqual({ width: 1200, height: 1800 });
    expect(readImageDimensions(makeWebpVp8xHeader(2048, 1024))).toEqual({ width: 2048, height: 1024 });
    expect(readImageDimensions(makeWebpVp8Header(800, 600))).toEqual({ width: 800, height: 600 });
    expect(readImageDimensions(makeWebpVp8lHeader(640, 480))).toEqual({ width: 640, height: 480 });
    expect(readImageDimensions(Buffer.from('not an image'))).toBeUndefined();
    expect(readImageDimensions(Buffer.alloc(0))).toBeUndefined();
    expect(readImageDimensions(makePngHeader(1600, 900).subarray(0, 12))).toBeUndefined();
  });
});

describe('prompt rewriting', () => {
  const rewriteOutcome = (over: Partial<RewritePromptResult> = {}): RewritePromptResult => ({
    rawPrompt: 'a boat',
    rewrittenPrompt: 'A weathered wooden sailboat drifting across calm turquoise water at golden hour',
    thinking: 'expanding boat scene',
    whRatio: '16:9',
    ratioFollow: '',
    parseOk: true,
    durationMs: 123,
    ...over,
  });

  it('parses size: "auto", omitted size, rewrite_prompt, and target_resolution', () => {
    const autoParsed = parseImageBody(
      { model: MODEL, prompt: 'a boat', size: 'auto', rewrite_prompt: true, target_resolution: 2048 },
      'create',
    );
    expect(autoParsed.width).toBeUndefined();
    expect(autoParsed.height).toBeUndefined();
    expect(autoParsed.autoSize).toBe(true);
    expect(autoParsed.speed).toBe('fine');
    expect(autoParsed.rewritePrompt).toBe(true);
    expect(autoParsed.targetResolution).toBe(2048);

    const omittedParsed = parseImageBody({ model: MODEL, prompt: 'a boat' }, 'create');
    expect(omittedParsed.width).toBeUndefined();
    expect(omittedParsed.height).toBeUndefined();
    expect(omittedParsed.autoSize).toBe(false);

    const explicitParsed = parseImageBody({ model: MODEL, prompt: 'a boat', size: '1024x1024' }, 'create');
    expect(explicitParsed.width).toBe(1024);
    expect(explicitParsed.height).toBe(1024);
    expect(explicitParsed.autoSize).toBe(false);
  });

  it('handles rewrite_prompt: true / false / omitted based on PE weight availability', async () => {
    // 1. No rewriter configured: omitted & false run raw prompt; true fails with 400 before any load.
    const rawPipe = pipeline();
    const { s: plain, loads: plainLoads } = await server([rawPipe]);

    const missingErr = await draw(plain, { rewrite_prompt: true });
    expect(missingErr.status).toBe(400);
    expect(await missingErr.json()).toMatchObject({
      error: {
        code: 'prompt_rewriter_unavailable',
        message: 'Prompt rewriter weights are not installed for this task.',
      },
    });
    expect(plainLoads).toEqual([]);

    const autoNoWeights = await draw(plain);
    expect(autoNoWeights.status).toBe(200);
    const autoNoWeightsJson = await autoNoWeights.json();
    expect(autoNoWeightsJson).not.toHaveProperty('revised_prompt');
    expect(autoNoWeightsJson.data[0]).not.toHaveProperty('revised_prompt');
    expect(autoNoWeightsJson.timings).not.toHaveProperty('rewrite_ms');
    expect(Object.keys(autoNoWeightsJson.timings).sort()).toEqual(['decode_ms', 'denoise_ms', 'encode_ms', 'load_ms']);

    // 2. Rewriter installed only for create (not edit): omitted auto-enables on create, skips on edit, true fails 400 on edit.
    const pipe = pipeline();
    const rewritePrompt = vi.fn<NonNullable<ServerExtras['rewritePrompt']>>(async () => rewriteOutcome());
    const { s } = await server([pipe], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: (_name, task) => task === 'create',
      rewritePrompt,
    });

    // Omitted -> auto-enables rewriting on create
    const autoRes = await draw(s);
    expect(autoRes.status).toBe(200);
    const autoJson = await autoRes.json();
    expect(rewritePrompt).toHaveBeenCalledTimes(1);
    expect(autoJson.revised_prompt).toBe(rewriteOutcome().rewrittenPrompt);
    expect(autoJson.data[0].revised_prompt).toBe(rewriteOutcome().rewrittenPrompt);
    expect(autoJson.timings.rewrite_ms).toBe(123);
    expect(pipe.generate.mock.calls[0]![0].prompt).toBe(rewriteOutcome().rewrittenPrompt);

    // Explicit false -> skips rewriting even though PE weights are installed
    const disabledRes = await draw(s, { rewrite_prompt: false });
    expect(disabledRes.status).toBe(200);
    const disabledJson = await disabledRes.json();
    expect(rewritePrompt).toHaveBeenCalledTimes(1);
    expect(disabledJson).not.toHaveProperty('revised_prompt');
    expect(disabledJson.data[0]).not.toHaveProperty('revised_prompt');
    expect(disabledJson.timings).not.toHaveProperty('rewrite_ms');
    expect(pipe.generate.mock.calls[1]![0].prompt).toBe('a boat');

    // Edit with omitted -> PE-I2I not installed -> raw prompt, zero error
    const editAuto = await post(s, '/v1/images/edits', {
      model: MODEL,
      prompt: 'make it snowy',
      images: [{ b64_json: PICTURE }],
    });
    expect(editAuto.status).toBe(200);
    expect(rewritePrompt).toHaveBeenCalledTimes(1);
    expect(pipe.edit.mock.calls[0]![0].prompt).toBe('make it snowy');

    // Edit with explicit true -> PE-I2I not installed -> 400 error
    const editForced = await post(s, '/v1/images/edits', {
      model: MODEL,
      prompt: 'make it snowy',
      rewrite_prompt: true,
      images: [{ b64_json: PICTURE }],
    });
    expect(editForced.status).toBe(400);
    expect((await editForced.json()).error.code).toBe('prompt_rewriter_unavailable');
  });

  it('emits SSE rewriting status before loading/encoding, steps, and completed with revised_prompt & rewrite_ms', async () => {
    const drawn = pipeline(async (_, run) => {
      run.onStep({ step: 0, total: 40 });
      return result({ steps: 40 });
    });
    const rewritePrompt = vi.fn<NonNullable<ServerExtras['rewritePrompt']>>(async () =>
      rewriteOutcome({ durationMs: 250 }),
    );
    const { s } = await server([drawn], async () => {}, ['create', 'edit'], { rewritePrompt });

    // Cold diffusion: rewriting -> loading -> encoding (with revised_prompt) -> step -> completed (no spurious waiting flicker)
    const cold = await draw(s, { stream: true, rewrite_prompt: true });
    expect(eventsOf(await cold.text())).toEqual([
      { type: 'image_generation.status', status: 'rewriting' },
      { type: 'image_generation.status', status: 'loading' },
      { type: 'image_generation.status', status: 'encoding', revised_prompt: rewriteOutcome().rewrittenPrompt },
      { type: 'image_generation.step', step: 0, total_steps: 40 },
      expect.objectContaining({
        type: 'image_generation.completed',
        revised_prompt: rewriteOutcome().rewrittenPrompt,
        timings: expect.objectContaining({ rewrite_ms: 250, encode_ms: 10, denoise_ms: 20, decode_ms: 30 }),
      }),
    ]);

    // Warm diffusion with size: "auto" -> encoding event carries resolved 16:9 dimensions (1376x768) and revised_prompt
    const warm = await draw(s, { stream: true, size: 'auto', rewrite_prompt: true });
    expect(eventsOf(await warm.text())).toEqual([
      { type: 'image_generation.status', status: 'rewriting' },
      {
        type: 'image_generation.status',
        status: 'encoding',
        width: 1376,
        height: 768,
        revised_prompt: rewriteOutcome().rewrittenPrompt,
      },
      { type: 'image_generation.step', step: 0, total_steps: 40 },
      expect.objectContaining({
        type: 'image_generation.completed',
        revised_prompt: rewriteOutcome().rewrittenPrompt,
        timings: expect.objectContaining({ rewrite_ms: 250 }),
      }),
    ]);
  });

  it('reports prompt_rewriter in GET /v1/images/state, skips withModelLoad on warm fresh rewrites, and reloads when stale or evicted', async () => {
    const drawn = pipeline();
    const fakeRewriter: ImagePromptRewriter = {
      task: 'create',
      rewrite: vi.fn(async () => rewriteOutcome()),
      dispose: vi.fn(async () => {}),
    };
    const resolveCalls: [string, ImageTask][] = [];
    let fresh = true;
    const { s } = await server([drawn], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: () => true,
      resolvePromptRewriter: async (name, task, srv) => {
        resolveCalls.push([name, task]);
        await srv.registry.images.disposePromptRewriter(task);
        fresh = true;
        srv.registry.images.setPromptRewriter({
          model: name as typeof MODEL,
          task,
          rewriter: fakeRewriter,
          coResident: true,
          isFresh: () => fresh,
        });
      },
    });

    // Prompt rewriter loaded without diffusion -> state reports prompt_rewriter while resident is null
    s.registry.images.setPromptRewriter({
      model: MODEL,
      task: 'create',
      rewriter: fakeRewriter,
      coResident: true,
      isFresh: () => fresh,
    });
    expect(await (await fetch(`${url(s)}/v1/images/state`)).json()).toEqual({
      resident: null,
      prompt_rewriter: { model: MODEL, task: 'create' },
      running: false,
      waiting: 0,
    });

    // Request 1 loads diffusion (once) and skips withModelLoad / resolvePromptRewriter for the warm fresh rewriter.
    const loadSpy = vi.spyOn(s.modelWork, 'withModelLoad');
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(resolveCalls).toEqual([]);
    expect(loadSpy).toHaveBeenCalledTimes(1);
    expect(s.modelWork.lastLoad?.label).toBe(MODEL);

    // Request 2 has both rewriter and diffusion warm -> ZERO withModelLoad calls!
    loadSpy.mockClear();
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(resolveCalls).toEqual([]);
    expect(loadSpy).not.toHaveBeenCalled();

    // When on-disk files change (isFresh() flips false), runPromptRewrite re-enters withModelLoad and reloads!
    fresh = false;
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(resolveCalls).toEqual([[MODEL, 'create']]);
    expect(loadSpy).toHaveBeenCalledTimes(1);

    // Race safety: if another load evicts the warm rewriter after the fast-path check but before withInference,
    // runPromptRewrite cleanly falls back into withModelLoad and reloads.
    const origWithInference = s.modelWork.withInference.bind(s.modelWork);
    let evictedOnce = false;
    vi.spyOn(s.modelWork, 'withInference').mockImplementation(async (fn, signal) => {
      if (!evictedOnce) {
        evictedOnce = true;
        await s.registry.images.disposePromptRewriter('create');
      }
      return origWithInference(fn, signal);
    });
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(resolveCalls).toEqual([
      [MODEL, 'create'],
      [MODEL, 'create'],
    ]);

    expect(await (await fetch(`${url(s)}/v1/images/state`)).json()).toEqual({
      resident: { model: MODEL, tasks: ['create', 'edit'], speed: 'fine' },
      prompt_rewriter: { model: MODEL, task: 'create' },
      running: false,
      waiting: 0,
    });
  });

  it('keeps both create and edit rewriters resident in dual slots without eviction, and unloads non-co-resident rewriters via withWeightRelease', async () => {
    const drawn = pipeline();
    const createDispose = vi.fn(async () => {});
    const editDispose = vi.fn(async () => {});
    const createRewriter: ImagePromptRewriter = {
      task: 'create',
      rewrite: vi.fn(async () => rewriteOutcome({ rewrittenPrompt: 't2i prompt' })),
      dispose: createDispose,
    };
    const editRewriter: ImagePromptRewriter = {
      task: 'edit',
      rewrite: vi.fn(async () => rewriteOutcome({ rewrittenPrompt: 'i2i prompt', ratioFollow: '<image1>' })),
      dispose: editDispose,
    };
    const resolveCalls: [string, ImageTask][] = [];
    const { s } = await server([drawn], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: () => true,
      resolvePromptRewriter: async (name, task, srv) => {
        resolveCalls.push([name, task]);
        srv.registry.images.setPromptRewriter({
          model: name as typeof MODEL,
          task,
          rewriter: task === 'create' ? createRewriter : editRewriter,
          coResident: true,
        });
      },
    });

    // Load create then edit -> both stay resident simultaneously!
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'brighter',
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect(s.registry.images.promptRewriters).toHaveLength(2);
    expect(s.registry.images.holdsPromptRewriter(MODEL, 'create')).toBe(true);
    expect(s.registry.images.holdsPromptRewriter(MODEL, 'edit')).toBe(true);
    expect(createDispose).not.toHaveBeenCalled();
    expect(editDispose).not.toHaveBeenCalled();

    // Switching back to create then edit hits warm dual slots with ZERO reloads!
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'darker',
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect(resolveCalls).toEqual([
      [MODEL, 'create'],
      [MODEL, 'edit'],
    ]);

    // /v1/images/unload disposes BOTH rewriters and pipeline cleanly.
    const unloaded = await (await post(s, '/v1/images/unload', {})).json();
    expect(unloaded).toEqual({ unloaded: [MODEL] });
    expect(createDispose).toHaveBeenCalledTimes(1);
    expect(editDispose).toHaveBeenCalledTimes(1);
    expect(s.registry.images.promptRewriters).toHaveLength(0);

    // Non-co-resident unload uses withWeightRelease (does not pollute lastLoadRecord with an unload label).
    const drawnOffload = pipeline();
    const offloadDispose = vi.fn(async () => {});
    const { s: offloadSrv } = await server([drawnOffload], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: () => true,
      resolvePromptRewriter: async (name, task, srv) => {
        srv.registry.images.setPromptRewriter({
          model: name as typeof MODEL,
          task,
          rewriter: {
            task,
            rewrite: async () => rewriteOutcome(),
            dispose: offloadDispose,
          },
          coResident: false,
        });
      },
    });
    const weightReleaseSpy = vi.spyOn(offloadSrv.modelWork, 'withWeightRelease');
    expect((await draw(offloadSrv, { rewrite_prompt: true })).status).toBe(200);
    expect(offloadDispose).toHaveBeenCalledTimes(1);
    expect(weightReleaseSpy).toHaveBeenCalledTimes(1);
    // Final load record is the diffusion pipeline load, never a prompt rewriter unload.
    expect(offloadSrv.modelWork.lastLoad?.label).toBe(MODEL);
  });

  it('rechecks warm diffusion headroom after a rewrite: zero lock when healthy, LRU rewriter eviction via withWeightRelease when tight', async () => {
    const drawn = pipeline();
    let headroomOk = true;
    let recoverAfterFirstEviction = true;
    const evictions: ImageTask[] = [];
    const createDispose = vi.fn(async () => {
      evictions.push('create');
      if (recoverAfterFirstEviction) headroomOk = true;
    });
    const editDispose = vi.fn(async () => {
      evictions.push('edit');
    });
    const createRewriter: ImagePromptRewriter = {
      task: 'create',
      rewrite: vi.fn(async () => rewriteOutcome({ rewrittenPrompt: 't2i rewritten' })),
      dispose: createDispose,
    };
    const editRewriter: ImagePromptRewriter = {
      task: 'edit',
      rewrite: vi.fn(async () => rewriteOutcome({ rewrittenPrompt: 'i2i rewritten' })),
      dispose: editDispose,
    };
    const hasDiffusionHeadroom = vi.fn(() => headroomOk);
    const { s, loads } = await server([drawn], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: () => true,
      hasDiffusionHeadroom,
      resolvePromptRewriter: async (name, task, srv) => {
        srv.registry.images.setPromptRewriter({
          model: name as typeof MODEL,
          task,
          rewriter: task === 'create' ? createRewriter : editRewriter,
          coResident: true,
        });
      },
    });
    const weightReleaseSpy = vi.spyOn(s.modelWork, 'withWeightRelease');

    // Warm up pipeline + both co-resident prompt rewriters ('create' then 'edit').
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'warmer lighting',
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect(loads).toHaveLength(1);

    // 1. Healthy headroom on warm rewrite: zero lock acquisition and zero eviction!
    weightReleaseSpy.mockClear();
    hasDiffusionHeadroom.mockClear();
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'cooler lighting',
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect(hasDiffusionHeadroom).toHaveBeenCalledTimes(1);
    expect(weightReleaseSpy).not.toHaveBeenCalled();
    expect(createDispose).not.toHaveBeenCalled();
    expect(editDispose).not.toHaveBeenCalled();
    expect(drawn.dispose).not.toHaveBeenCalled();
    expect(s.registry.images.promptRewriters.map((r) => r.task)).toEqual(['create', 'edit']);

    // 2. Post-rewrite headroom drops below safe diffusion working requirement:
    //    acquires withWeightRelease, evicts LRU ('create') first, stops once headroom recovers,
    //    keeping both active 'edit' rewriter and warm diffusion pipeline intact!
    headroomOk = false;
    recoverAfterFirstEviction = true;
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'golden hour',
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect(weightReleaseSpy).toHaveBeenCalledTimes(1);
    expect(evictions).toEqual(['create']);
    expect(createDispose).toHaveBeenCalledTimes(1);
    expect(editDispose).not.toHaveBeenCalled();
    expect(drawn.dispose).not.toHaveBeenCalled();
    expect(loads).toHaveLength(1);
    expect(s.registry.images.promptRewriters.map((r) => r.task)).toEqual(['edit']);

    // 3. Even if headroom stays false after evicting all remaining rewriters, the loop terminates cleanly
    //    and NEVER evicts the warm diffusion pipeline itself.
    headroomOk = false;
    recoverAfterFirstEviction = false;
    weightReleaseSpy.mockClear();
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'night sky',
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }],
        })
      ).status,
    ).toBe(200);
    expect(weightReleaseSpy).toHaveBeenCalledTimes(1);
    expect(evictions).toEqual(['create', 'edit']);
    expect(editDispose).toHaveBeenCalledTimes(1);
    expect(drawn.dispose).not.toHaveBeenCalled();
    expect(loads).toHaveLength(1);
    expect(s.registry.images.resident).not.toBeNull();
    expect(s.registry.images.promptRewriters).toHaveLength(0);
  });

  it('applies whRatio and ratioFollow only for size: "auto", preserving omitted ("Same shape") and explicit sizes', async () => {
    const drawn = pipeline();
    let nextRewrite = rewriteOutcome({ whRatio: '16:9', ratioFollow: '' });
    const rewritePrompt = vi.fn<NonNullable<ServerExtras['rewritePrompt']>>(async () => nextRewrite);
    const { s } = await server([drawn], async () => {}, ['create', 'edit'], { rewritePrompt });

    // 1. Create with omitted size -> does NOT apply whRatio (passes width/height undefined for normal default)
    expect((await draw(s, { rewrite_prompt: true })).status).toBe(200);
    expect(drawn.generate.mock.calls[0]![0].width).toBeUndefined();
    expect(drawn.generate.mock.calls[0]![0].height).toBeUndefined();

    // 2. Create with size: "auto" + whRatio 16:9 at default target_resolution (1024) -> 1376x768
    expect((await draw(s, { size: 'auto', rewrite_prompt: true })).status).toBe(200);
    expect(drawn.generate.mock.calls[1]![0]).toMatchObject({ width: 1376, height: 768 });

    // 3. Create with size: "auto" + whRatio 16:9 at target_resolution: 2048 -> official 2K preset 2752x1536
    expect((await draw(s, { size: 'auto', target_resolution: 2048, rewrite_prompt: true })).status).toBe(200);
    expect(drawn.generate.mock.calls[2]![0]).toMatchObject({ width: 2752, height: 1536 });

    // 4. Create with explicit size overrides whRatio
    expect((await draw(s, { size: '1024x1024', target_resolution: 2048, rewrite_prompt: true })).status).toBe(200);
    expect(drawn.generate.mock.calls[3]![0]).toMatchObject({ width: 1024, height: 1024 });

    const png16x9 = makePngHeader(1600, 900).toString('base64');
    const jpeg2x3 = makeJpegHeader(1000, 1500).toString('base64');

    // 5. Edit with omitted size ("Same shape") + rewriting -> passes width: undefined, height: undefined
    nextRewrite = rewriteOutcome({ whRatio: '16:9', ratioFollow: '<image1>' });
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'keep original shape',
          target_resolution: 2048,
          rewrite_prompt: true,
          images: [{ b64_json: png16x9 }, { b64_json: jpeg2x3 }],
        })
      ).status,
    ).toBe(200);
    expect(drawn.edit.mock.calls[0]![0].width).toBeUndefined();
    expect(drawn.edit.mock.calls[0]![0].height).toBeUndefined();

    // 6. Edit with size: "auto" and ratioFollow: "<image1>" reads PNG source dimensions (1600x900 -> 16:9)
    nextRewrite = rewriteOutcome({ whRatio: '1:1', ratioFollow: '<image1>' });
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'cinematic lighting',
          size: 'auto',
          target_resolution: 1024,
          rewrite_prompt: true,
          images: [{ b64_json: png16x9 }, { b64_json: jpeg2x3 }],
        })
      ).status,
    ).toBe(200);
    expect(drawn.edit.mock.calls[1]![0]).toMatchObject({ width: 1376, height: 768 });

    // 7. Edit with size: "auto" and ratioFollow: "<image2>" preserves positional index even if image1 is unrecognized bytes
    nextRewrite = rewriteOutcome({ whRatio: '1:1', ratioFollow: '<image2>' });
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'match second image framing',
          size: 'auto',
          target_resolution: 2048,
          rewrite_prompt: true,
          images: [{ b64_json: PICTURE }, { b64_json: jpeg2x3 }],
        })
      ).status,
    ).toBe(200);
    // sqrt(2048*2048 * (2/3)) = 1672.18 -> 1664; 1672.18 / (2/3) = 2508.28 -> 2496
    expect(drawn.edit.mock.calls[2]![0]).toMatchObject({ width: 1664, height: 2496 });

    // 8. Edit with explicit size overrides ratioFollow
    expect(
      (
        await post(s, '/v1/images/edits', {
          model: MODEL,
          prompt: 'square crop',
          size: '768x768',
          rewrite_prompt: true,
          images: [{ b64_json: png16x9 }],
        })
      ).status,
    ).toBe(200);
    expect(drawn.edit.mock.calls[3]![0]).toMatchObject({ width: 768, height: 768 });
  });

  it('makes automatic prompt rewriting (rewrite_prompt omitted) best-effort on load or inference failure, while keeping explicit rewrite_prompt: true strict', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      // 1. Inference error on a non-co-resident rewriter:
      //    - omitted rewrite_prompt -> disposes rewriter, warns, falls back to raw prompt, succeeds without revised_prompt / rewrite_ms
      //    - explicit rewrite_prompt: true -> fails with 500 and never runs diffusion
      const drawn = pipeline();
      const disposeRewriter = vi.fn(async () => {});
      const fakeRewriter: ImagePromptRewriter = {
        task: 'create',
        rewrite: vi.fn(async () => {
          throw new Error('rewriter inference exploded');
        }),
        dispose: disposeRewriter,
      };
      const { s } = await server([drawn], async () => {}, ['create', 'edit'], {
        hasPromptRewriter: () => true,
        resolvePromptRewriter: async (name, task, srv) => {
          srv.registry.images.setPromptRewriter({
            model: name as typeof MODEL,
            task,
            rewriter: fakeRewriter,
            coResident: false,
          });
        },
      });

      const autoFallback = await draw(s, { prompt: 'raw prompt', size: 'auto' });
      expect(autoFallback.status).toBe(200);
      const autoJson = await autoFallback.json();
      expect(autoJson).not.toHaveProperty('revised_prompt');
      expect(autoJson.data[0]).not.toHaveProperty('revised_prompt');
      expect(autoJson.timings).not.toHaveProperty('rewrite_ms');
      expect(drawn.generate).toHaveBeenCalledTimes(1);
      expect(drawn.generate.mock.calls[0]![0]).toMatchObject({ prompt: 'raw prompt', width: 1024, height: 1024 });
      expect(disposeRewriter).toHaveBeenCalledTimes(1);
      expect(s.registry.images.promptRewriter).toBeNull();
      expect(warnSpy).toHaveBeenCalledTimes(1);

      const strictFailure = await draw(s, { prompt: 'strict prompt', rewrite_prompt: true });
      expect(strictFailure.status).toBe(500);
      expect((await strictFailure.json()).error).toMatchObject({
        code: 'image_generation_failed',
        message: 'rewriter inference exploded',
      });
      expect(drawn.generate).toHaveBeenCalledTimes(1);
      expect(disposeRewriter).toHaveBeenCalledTimes(2);
      expect(s.registry.images.promptRewriter).toBeNull();

      // 2. Load error on resolvePromptRewriter:
      //    - omitted rewrite_prompt -> warns, falls back to raw prompt, runs diffusion
      //    - explicit rewrite_prompt: true -> fails with 500 model_load_failed and never runs diffusion
      const drawnLoad = pipeline();
      const { s: loadSrv } = await server([drawnLoad], async () => {}, ['create', 'edit'], {
        hasPromptRewriter: () => true,
        resolvePromptRewriter: async () => {
          throw new Error('corrupt PE weights');
        },
      });

      const autoLoadFallback = await draw(loadSrv, { prompt: 'still draws' });
      expect(autoLoadFallback.status).toBe(200);
      const autoLoadJson = await autoLoadFallback.json();
      expect(autoLoadJson).not.toHaveProperty('revised_prompt');
      expect(autoLoadJson.timings).not.toHaveProperty('rewrite_ms');
      expect(drawnLoad.generate).toHaveBeenCalledTimes(1);
      expect(drawnLoad.generate.mock.calls[0]![0].prompt).toBe('still draws');
      expect(warnSpy).toHaveBeenCalledTimes(2);

      const strictLoadFailure = await draw(loadSrv, { prompt: 'strict load', rewrite_prompt: true });
      expect(strictLoadFailure.status).toBe(500);
      expect((await strictLoadFailure.json()).error).toMatchObject({
        code: 'model_load_failed',
        message: 'corrupt PE weights',
      });
      expect(drawnLoad.generate).toHaveBeenCalledTimes(1);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('rejects or falls back when rewriter returns parseOk: false or an empty rewritten prompt', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const drawn = pipeline();
      let nextRewrite = rewriteOutcome({
        rewrittenPrompt: '{"rewritten_prompt": "truncated fragment',
        whRatio: '16:9',
        parseOk: false,
      });
      const rewritePrompt = vi.fn<NonNullable<ServerExtras['rewritePrompt']>>(async () => nextRewrite);
      const { s } = await server([drawn], async () => {}, ['create', 'edit'], { rewritePrompt });

      // 1. Automatic mode (rewrite_prompt omitted) with parseOk: false -> warns, falls back to raw prompt, omits revised_prompt & rewrite_ms, still draws
      const autoRes = await draw(s, { prompt: 'raw boat prompt', size: 'auto', target_resolution: 2048 });
      expect(autoRes.status).toBe(200);
      const autoJson = await autoRes.json();
      expect(autoJson).not.toHaveProperty('revised_prompt');
      expect(autoJson.data[0]).not.toHaveProperty('revised_prompt');
      expect(autoJson.timings).not.toHaveProperty('rewrite_ms');
      expect(drawn.generate).toHaveBeenCalledTimes(1);
      expect(drawn.generate.mock.calls[0]![0]).toMatchObject({
        prompt: 'raw boat prompt',
        width: 2048,
        height: 2048,
      });
      expect(warnSpy).toHaveBeenCalledTimes(1);

      // 2. Strict mode (rewrite_prompt: true) with parseOk: false -> 500 prompt_rewrite_failed without running diffusion
      const strictRes = await draw(s, { prompt: 'strict boat prompt', rewrite_prompt: true });
      expect(strictRes.status).toBe(500);
      expect((await strictRes.json()).error).toMatchObject({
        code: 'prompt_rewrite_failed',
        message: 'Prompt rewriter did not return a valid structured prompt.',
      });
      expect(drawn.generate).toHaveBeenCalledTimes(1);

      // 3. Strict mode with whitespace-only rewrittenPrompt even if parseOk: true -> 500 prompt_rewrite_failed without running diffusion
      nextRewrite = rewriteOutcome({ rewrittenPrompt: '   ', parseOk: true });
      const emptyStrictRes = await draw(s, { prompt: 'strict empty', rewrite_prompt: true });
      expect(emptyStrictRes.status).toBe(500);
      expect((await emptyStrictRes.json()).error.code).toBe('prompt_rewrite_failed');
      expect(drawn.generate).toHaveBeenCalledTimes(1);
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('preserves target_resolution for create size: "auto" on fallback/no-ratio/disabled rewrite, while leaving edit size: "auto" undefined when no ratio is returned', async () => {
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      const drawn = pipeline();
      let nextRewrite: () => Promise<RewritePromptResult> = async () =>
        rewriteOutcome({ whRatio: '', ratioFollow: '' });
      const rewritePrompt = vi.fn<NonNullable<ServerExtras['rewritePrompt']>>(async () => nextRewrite());
      const { s } = await server([drawn], async () => {}, ['create', 'edit'], { rewritePrompt });

      // 1. Create with size: "auto" + target_resolution: 2048 + valid rewrite returning empty whRatio -> 2048x2048
      const noRatioCreate = await draw(s, { size: 'auto', target_resolution: 2048, rewrite_prompt: true });
      expect(noRatioCreate.status).toBe(200);
      expect(drawn.generate.mock.calls[0]![0]).toMatchObject({ width: 2048, height: 2048 });

      // 2. Create with size: "auto" + target_resolution: 2048 + rewrite disabled -> 2048x2048
      const disabledCreate = await draw(s, { size: 'auto', target_resolution: 2048, rewrite_prompt: false });
      expect(disabledCreate.status).toBe(200);
      expect(drawn.generate.mock.calls[1]![0]).toMatchObject({ width: 2048, height: 2048 });

      // 3. Create with size: "auto" + target_resolution: 2048 + automatic rewrite throws -> 2048x2048
      nextRewrite = async () => {
        throw new Error('rewriter boom');
      };
      const fallbackCreate = await draw(s, { size: 'auto', target_resolution: 2048 });
      expect(fallbackCreate.status).toBe(200);
      expect(drawn.generate.mock.calls[2]![0]).toMatchObject({ width: 2048, height: 2048 });

      // 4. Edit with size: "auto" + target_resolution: 2048 + rewrite returning no ratio -> resolves 2K fallback from last source aspect ratio
      nextRewrite = async () => rewriteOutcome({ whRatio: '', ratioFollow: '' });
      const png16x9 = makePngHeader(1600, 900).toString('base64');
      const noRatioEdit = await post(s, '/v1/images/edits', {
        model: MODEL,
        prompt: 'brighten it',
        size: 'auto',
        target_resolution: 2048,
        rewrite_prompt: true,
        images: [{ b64_json: png16x9 }],
      });
      expect(noRatioEdit.status).toBe(200);
      expect(drawn.edit.mock.calls[0]![0]).toMatchObject({ width: 2720, height: 1536 });

      // 5. EXIF Orientation=6 JPEG (raw 4032x3024 -> upright 3024x4032 portrait) preserves portrait canvas on ratio_follow
      const exifPortraitJpeg = Buffer.from([
        0xff,
        0xd8, // SOI
        0xff,
        0xe1,
        0x00,
        0x22, // APP1 len=34
        0x45,
        0x78,
        0x69,
        0x66,
        0x00,
        0x00, // "Exif\0\0"
        0x49,
        0x49,
        0x2a,
        0x00,
        0x08,
        0x00,
        0x00,
        0x00, // Little-endian TIFF header, IFD0 at 8
        0x01,
        0x00, // 1 IFD entry
        0x12,
        0x01,
        0x03,
        0x00,
        0x01,
        0x00,
        0x00,
        0x00,
        0x06,
        0x00,
        0x00,
        0x00, // Orientation = 6 (90° CW)
        0x00,
        0x00,
        0x00,
        0x00, // next IFD = 0
        0xff,
        0xc0,
        0x00,
        0x0b,
        0x08, // SOF0 len=11, precision=8
        0x0b,
        0xd0, // height = 3024
        0x0f,
        0xc0, // width = 4032
        0x03,
        0x01,
        0x11,
        0x00,
        0xff,
        0xd9, // EOI
      ]);
      expect(readImageDimensions(exifPortraitJpeg)).toEqual({ width: 3024, height: 4032 });
      nextRewrite = async () => rewriteOutcome({ whRatio: '', ratioFollow: '<image1>' });
      const exifEdit = await post(s, '/v1/images/edits', {
        model: MODEL,
        prompt: 'add warm sunlight',
        size: 'auto',
        target_resolution: 1024,
        rewrite_prompt: true,
        images: [{ b64_json: exifPortraitJpeg.toString('base64') }],
      });
      expect(exifEdit.status).toBe(200);
      const exifCall = drawn.edit.mock.calls[1]![0];
      expect(exifCall.height!).toBeGreaterThan(exifCall.width!);

      // 6. GIF89a (1600x900) as last reference with rewriting disabled preserves 2K target_resolution on Auto Edit
      const gif16x9 = Buffer.from([
        0x47,
        0x49,
        0x46,
        0x38,
        0x39,
        0x61, // "GIF89a"
        0x40,
        0x06, // width = 1600 LE
        0x84,
        0x03, // height = 900 LE
      ]);
      expect(readImageDimensions(gif16x9)).toEqual({ width: 1600, height: 900 });
      const gifEdit = await post(s, '/v1/images/edits', {
        model: MODEL,
        prompt: 'sharpen it',
        size: 'auto',
        target_resolution: 2048,
        rewrite_prompt: false,
        images: [{ b64_json: gif16x9.toString('base64') }],
      });
      expect(gifEdit.status).toBe(200);
      expect(drawn.edit.mock.calls[2]![0]).toMatchObject({ width: 2720, height: 1536 });
    } finally {
      warnSpy.mockRestore();
    }
  });

  it('aborts automatic rewriting (rewrite_prompt omitted) on client disconnect without falling back to diffusion', async () => {
    const started = gate();
    const drawn = pipeline();
    const disposeRewriter = vi.fn(async () => {});
    const fakeRewriter: ImagePromptRewriter = {
      task: 'create',
      rewrite: vi.fn(async ({ signal }) => {
        started.open();
        await new Promise<void>((_, reject) => {
          signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
        });
        return rewriteOutcome();
      }),
      dispose: disposeRewriter,
    };

    const { s, loads } = await server([drawn], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: () => true,
      resolvePromptRewriter: async (name, task, srv) => {
        srv.registry.images.setPromptRewriter({
          model: name as typeof MODEL,
          task,
          rewriter: fakeRewriter,
          coResident: false,
        });
      },
    });

    const controller = new AbortController();
    const req = draw(s, { stream: true }, controller.signal).then((r) => r.text());
    await started.opened;
    controller.abort();
    await expect(req).rejects.toThrow();

    await vi.waitFor(() => expect(disposeRewriter).toHaveBeenCalledTimes(1));
    expect(s.registry.images.promptRewriter).toBeNull();
    expect(loads).toEqual([]);
    expect(drawn.generate).not.toHaveBeenCalled();
  });

  it('aborts rewriting on client disconnect, disposes non-co-resident rewriter, and never runs diffusion', async () => {
    const started = gate();
    const drawn = pipeline();
    const disposeRewriter = vi.fn(async () => {});
    const fakeRewriter: ImagePromptRewriter = {
      task: 'create',
      rewrite: vi.fn(async ({ signal }) => {
        started.open();
        await new Promise<void>((_, reject) => {
          signal?.addEventListener('abort', () => reject(signal.reason), { once: true });
        });
        return rewriteOutcome();
      }),
      dispose: disposeRewriter,
    };

    const { s, loads } = await server([drawn], async () => {}, ['create', 'edit'], {
      hasPromptRewriter: () => true,
      resolvePromptRewriter: async (name, task, srv) => {
        srv.registry.images.setPromptRewriter({
          model: name as typeof MODEL,
          task,
          rewriter: fakeRewriter,
          coResident: false,
        });
      },
    });

    const controller = new AbortController();
    const req = draw(s, { stream: true, rewrite_prompt: true }, controller.signal).then((r) => r.text());
    await started.opened;
    controller.abort();
    await expect(req).rejects.toThrow();

    await vi.waitFor(() => expect(disposeRewriter).toHaveBeenCalledTimes(1));
    expect(s.registry.images.promptRewriter).toBeNull();
    expect(loads).toEqual([]);
    expect(drawn.generate).not.toHaveBeenCalled();
  });
});
