import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import type { ImageSpeed } from '../../packages/image/src/catalog.js';
import { imageModelEntry, imageTaskOf, type ImagePipeline } from '../../packages/server/src/image-registry.js';
import { parseImageBody, parseImageSize } from '../../packages/server/src/image-service.js';
import { createServer } from '../../packages/server/src/server.js';

const CREATE = 'Qwen-Image-2512';
const EDIT = 'Qwen-Image-Edit-2511';
const PICTURE = Buffer.from('picture').toString('base64');

const result = (over: Partial<Awaited<ReturnType<ImagePipeline['generate']>>> = {}) => ({
  png: Buffer.from('png'),
  thumbnail: Buffer.from('thumb'),
  width: 1024,
  height: 1024,
  seed: 7,
  steps: 4,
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

/** A server whose image models are all `made`, in load order. */
async function server(made: ReturnType<typeof pipeline>[], onLoad: () => Promise<void> = async () => {}) {
  const loads: [string, ImageSpeed][] = [];
  const s: Server = await createServer({
    port: 0,
    disableStore: true,
    listModels: () => [
      imageModelEntry(CREATE),
      imageModelEntry(EDIT),
      { id: 'chat', object: 'model', created: 0, owned_by: 'test' },
    ],
    resolveModel: async () => {},
    resolveImageModel: async (name, speed) => {
      await s.registry.images.disposeAll();
      await onLoad();
      loads.push([name, speed]);
      s.registry.images.set({ name, task: imageTaskOf(name)!, speed, pipeline: made.shift() ?? pipeline() });
    },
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
  post(s, '/v1/images/generations', { model: CREATE, prompt: 'a boat', ...body }, signal);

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
  it('reads sizes strictly', () => {
    expect(parseImageSize('1328x1328')).toEqual({ width: 1328, height: 1328 });
    for (const size of ['1024', '1024x', '1030x1024', '0x16', '8192x1024', '1e3x1024', ' 1024x1024', '1024x1024x16'])
      expect(parseImageSize(size)).toBeUndefined();
  });

  it('refuses bad input before any load', async () => {
    const { s, loads } = await server([]);
    expect((await draw(s, { prompt: '  ' })).status).toBe(400);
    expect((await draw(s, { size: '10x10' })).status).toBe(400);
    expect((await draw(s, { seed: -1 })).status).toBe(400);
    expect((await draw(s, { speed: 'best' })).status).toBe(400);
    expect((await draw(s, { images: [{ b64_json: PICTURE }] })).status).toBe(400);
    expect((await draw(s, { model: 'nobody' })).status).toBe(404);
    expect((await draw(s, { model: 'chat' })).status).toBe(400);
    expect((await draw(s, { model: EDIT })).status).toBe(400);
    expect((await post(s, '/v1/images/edits', { model: EDIT, prompt: 'x', images: [] })).status).toBe(400);
    expect((await post(s, '/v1/images/edits', { model: EDIT, prompt: 'x', images: [{ b64_json: '%' }] })).status).toBe(
      400,
    );
    expect((await fetch(`${url(s)}/v1/images/generations`)).status).toBe(405);
    expect((await fetch(`${url(s)}/v1/images/other`)).status).toBe(404);
    expect(loads).toEqual([]);
    expect(s.registry.images.pending).toBe(0);
  });

  it('keeps the order of the pictures', () => {
    const images = ['one', 'two'].map((word) => ({ b64_json: Buffer.from(word).toString('base64') }));
    const request = parseImageBody({ model: EDIT, prompt: 'x', images }, 'edit');
    expect(request.images.map(String)).toEqual(['one', 'two']);
  });

  it('keeps image models away from the chat endpoints', async () => {
    const { s } = await server([]);
    const answer = await post(s, '/v1/messages', { model: CREATE, max_tokens: 8, messages: [] });
    expect(answer.status).toBe(400);
    expect(JSON.stringify(await answer.json())).toContain('task-specific endpoint');
  });
});

describe('image runs', () => {
  it('loads, draws and reports each step', async () => {
    const drawn = pipeline(async (_, run) => {
      run.onStep({ step: 0, total: 4 });
      run.onStep({ step: 1, total: 4, preview: Buffer.from('small'), previewWidth: 384, previewHeight: 384 });
      return result({ seed: 42 });
    });
    const { s, loads } = await server([drawn]);
    const answer = await draw(s, { stream: true, size: '1280x720', seed: 42 });
    expect(answer.headers.get('content-type')).toBe('text/event-stream');
    expect(eventsOf(await answer.text())).toEqual([
      { type: 'image_generation.status', status: 'waiting' },
      { type: 'image_generation.status', status: 'loading' },
      { type: 'image_generation.status', status: 'encoding' },
      { type: 'image_generation.step', step: 0, total_steps: 4 },
      {
        type: 'image_generation.step',
        step: 1,
        total_steps: 4,
        preview_b64: Buffer.from('small').toString('base64'),
        preview_width: 384,
        preview_height: 384,
      },
      expect.objectContaining({
        type: 'image_generation.completed',
        b64_json: Buffer.from('png').toString('base64'),
        thumbnail_b64: Buffer.from('thumb').toString('base64'),
        seed: 42,
        speed: 'fast',
        model: CREATE,
        timings: expect.objectContaining({ encode_ms: 10, denoise_ms: 20, decode_ms: 30 }),
      }),
    ]);
    expect(drawn.generate.mock.calls[0]![0]).toEqual({ prompt: 'a boat', width: 1280, height: 720, seed: 42 });
    expect(loads).toEqual([[CREATE, 'fast']]);
    expect(await (await fetch(`${url(s)}/v1/images/state`)).json()).toEqual({
      resident: { model: CREATE, task: 'create', speed: 'fast' },
      running: false,
      waiting: 0,
    });
  });

  it('keeps the pipeline for the same speed and loads again for the other', async () => {
    const fast = pipeline();
    const fine = pipeline();
    const { s, loads } = await server([fast, fine]);
    await (await draw(s)).json();
    await (await draw(s, { negative_prompt: 'blur' })).json();
    const answer = await (await draw(s, { speed: 'fine' })).json();
    expect(answer.data[0].b64_json).toBe(Buffer.from('png').toString('base64'));
    await (await draw(s, { speed: 'fine', negative_prompt: 'blur' })).json();
    expect(loads).toEqual([
      [CREATE, 'fast'],
      [CREATE, 'fine'],
    ]);
    expect(fast.dispose).toHaveBeenCalledTimes(1);
    expect(fast.generate.mock.calls.map(([options]) => options.negativePrompt)).toEqual([undefined, undefined]);
    expect(fine.generate.mock.calls.map(([options]) => options.negativePrompt)).toEqual([' ', 'blur']);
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
    expect(await unload()).toEqual({ unloaded: [CREATE] });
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
    expect(await unloading).toEqual({ unloaded: [CREATE] });
    expect(late.dispose).toHaveBeenCalledTimes(1);
  });
});
