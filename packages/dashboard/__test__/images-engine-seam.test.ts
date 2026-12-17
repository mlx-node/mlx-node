/** The Images host against the engine's own `/v1/images/*` code, with a pipeline that draws nothing. */

import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import { imageModelEntry, type ImagePipeline, imageTaskOf } from '../../server/src/image-registry.js';
import { createServer } from '../../server/src/server.js';
import { ImagesService } from '../src/images/service.js';
import type { ImagesEvent } from '../src/images/types.js';
import { PART_FILES, png, writeFiles } from './helpers/image-fixtures.js';

const TOKEN = 'secret';

let root: string;
let server: Awaited<ReturnType<typeof createServer>>;
let service: ImagesService;
let pipeline: ImagePipeline;

type Picture = Awaited<ReturnType<ImagePipeline['generate']>>;
const drawn = (width: number, height: number, seed: number): Picture => ({
  png: png(width, height, 'drawn'),
  thumbnail: Buffer.from('thumb'),
  width,
  height,
  seed,
  steps: 4,
  encodeMs: 100,
  denoiseMs: 4000,
  decodeMs: 100,
});

beforeEach(async () => {
  root = mkdtempSync(join(tmpdir(), 'dash-images-seam-'));
  mkdirSync(join(root, 'models'));
  writeFiles(join(root, 'models'), PART_FILES);
  server = await createServer({
    port: 0,
    disableStore: true,
    authToken: TOKEN,
    listModels: () => [imageModelEntry('Qwen-Image-2512'), imageModelEntry('Qwen-Image-Edit-2511')],
    resolveModel: async () => {},
    resolveImageModel: async (name, speed) => {
      await server.registry.images.disposeAll();
      server.registry.images.set({ name, task: imageTaskOf(name)!, speed, pipeline });
    },
  });
  const url = `http://127.0.0.1:${(server.server.address() as AddressInfo).port}`;
  service = new ImagesService({
    modelsDir: join(root, 'models'),
    dir: join(root, 'images'),
    readEndpoint: async () => ({ version: 1, pid: process.pid, url, token: TOKEN, models: [] }),
    host: { platform: 'darwin', arch: 'arm64', memoryBytes: 64 * 1024 ** 3 },
  });
});

afterEach(async () => {
  await service.close();
  await server.close();
  rmSync(root, { recursive: true, force: true });
});

const until = (is: (event: ImagesEvent) => boolean): Promise<ImagesEvent> =>
  new Promise((resolve) => {
    const stop = service.watch((event) => {
      if (!is(event)) return;
      stop();
      resolve(event);
    });
  });

it('draws, edits and frees the memory', async () => {
  const statuses: string[] = [];
  const edit = vi.fn<ImagePipeline['edit']>(async () => drawn(1024, 1024, 5));
  pipeline = {
    generate: async (request, run) => {
      run.onStep({ step: 0, total: 4 });
      run.onStep({ step: 1, total: 4, preview: Buffer.from('small'), previewWidth: 384, previewHeight: 216 });
      run.onStep({ step: 4, total: 4 });
      return drawn(request.width!, request.height!, request.seed!);
    },
    edit,
    dispose: async () => {},
  };
  const stop = service.watch(({ jobs }) => {
    const job = jobs[0];
    if (job !== undefined) statuses.push(`${job.status} ${job.step}${job.preview === null ? '' : ' preview'}`);
  });
  await service.run({ prompt: 'a boat', sources: [], speed: 'fast', seed: 5, size: { width: 1280, height: 720 } });
  const { images, failures } = await until((event) => event.images?.length === 1 || event.failures.length > 0);
  stop();
  expect(failures).toEqual([]);
  expect(images![0]).toMatchObject({ width: 1280, height: 720, seed: 5, steps: 4, bytes: png(1, 1, 'drawn').length });
  expect([...new Set(statuses)]).toEqual([
    'waiting 0',
    'loading 0',
    'drawing 0',
    'drawing 1 preview',
    'finishing 4 preview',
  ]);
  expect((await service.state()).models).toMatchObject({ create: { loaded: true }, edit: { loaded: false } });

  await service.run({ prompt: 'at night', sources: [{ imageId: images![0]!.id }], speed: 'fine', seed: 5 });
  const edited = await until((event) => event.images?.length === 2 || event.failures.length > 0);
  expect(edited.failures).toEqual([]);
  const [request] = edit.mock.calls[0]!;
  expect(request).toMatchObject({ prompt: 'at night', negativePrompt: ' ', seed: 5 });
  expect((await service.state()).models).toMatchObject({ create: { loaded: false }, edit: { loaded: true } });

  expect(await service.unload()).toEqual({ unloaded: ['Qwen-Image-Edit-2511'] });
  expect((await service.state()).models.edit.loaded).toBe(false);
});

it('stops the drawing when the run is cancelled, and names a failure as the engine does', async () => {
  let started!: () => void;
  const running = new Promise<void>((resolve) => (started = resolve));
  let stopped!: () => void;
  const ended = new Promise<void>((resolve) => (stopped = resolve));
  pipeline = {
    generate: async (_, run) => {
      started();
      await new Promise<void>((resolve) => run.signal.addEventListener('abort', () => resolve(), { once: true }));
      stopped();
      throw new Error('Cancelled');
    },
    edit: async () => {
      throw new Error('The picture is broken');
    },
    dispose: async () => {},
  };
  const { jobId } = await service.run({ prompt: 'a boat', sources: [], speed: 'fast' });
  await running;
  await service.cancel(jobId);
  await ended;
  expect(await service.state()).toMatchObject({ jobs: [], failures: [], images: [] });

  const source = { dataBase64: png(64, 64).toString('base64'), mimeType: 'image/png' };
  await service.run({ prompt: 'at night', sources: [source], speed: 'fast' });
  const { failures } = await until((event) => event.failures.length === 1);
  expect(failures[0]).toMatchObject({ code: 'image_generation_failed' });
  expect(failures[0]!.message).not.toBe('');
});
