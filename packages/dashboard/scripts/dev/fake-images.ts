/**
 * The Images page without an engine: its routes, its stream and the downloads of its parts, played in memory. Dev only.
 *
 * `MLX_DEV_IMAGES` picks the start:
 * - unset or `gallery`: both models here, eight families over two days.
 * - `empty`: both models here, nothing drawn.
 * - `setup`: no model here. `edit-missing`: the edit model is not here.
 * - `engine-off`: the engine is stopped; Start takes 3 s.
 * - `busy`: a picture that stays at step 2 and two that wait.
 * - `fail`: one failure in the gallery, and every run ends with "not enough memory".
 * - `unsupported`: a Mac that cannot run the models.
 * - `off`: the runtime's own Images service.
 *
 * A run loads for 2 s the first time, draws `MLX_DEV_IMAGES_STEP_MS` per step (default 1200) and finishes. A prompt
 * with the word "fail" ends with an error. `MLX_DEV_IMAGES_DIR` names a folder of JPEGs (the names in SEEDS below);
 * without it every picture is a drawn gradient.
 */

import { randomInt, randomUUID } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync } from 'node:zlib';

import { catalogPartTargets } from '@mlx-node/agent/catalog';

import type { ApiResponse } from '../../src/api/errors.js';
import { failure } from '../../src/api/errors.js';
import type { DownloadEvent } from '../../src/download.js';
import type {
  ImageFailure,
  ImageJob,
  ImageRecord,
  ImageRunInput,
  ImagesEvent,
  ImagesState,
  ImageTask,
} from '../../src/images/types.js';
import type { LiveEvent } from '../../src/live.js';
import type { RpcRuntime } from '../../src/rpc/host.js';

type Scenario = 'gallery' | 'empty' | 'setup' | 'edit-missing' | 'engine-off' | 'busy' | 'fail' | 'unsupported';

const SCENARIOS: readonly string[] = [
  'gallery',
  'empty',
  'setup',
  'edit-missing',
  'engine-off',
  'busy',
  'fail',
  'unsupported',
];

const MODELS: Record<ImageTask, string> = { create: 'Qwen-Image-2.1', edit: 'Qwen-Image-2.1' };
const HOUR = 3_600_000;
const LOAD_MS = 2_000;
const FINISH_MS = 900;
const START_MS = 3_000;
const MAX_RUNS = 5;

interface Version {
  file: string;
  prompt: string;
  kind: ImageRecord['kind'];
  tookMs: number;
  seed: number;
}

interface Seed {
  hoursAgo: number;
  size: [number, number];
  versions: Version[];
}

const made = (file: string, prompt: string, tookMs: number, seed: number): Version => ({
  file,
  prompt,
  kind: 'create',
  tookMs,
  seed,
});
const changed = (file: string, prompt: string, tookMs: number, seed: number): Version => ({
  file,
  prompt,
  kind: 'edit',
  tookMs,
  seed,
});

const SEEDS: readonly Seed[] = [
  {
    hoursAgo: 0.4,
    size: [1024, 1024],
    versions: [
      made('mug-red', 'A red enamel mug on a wooden table by a window, morning light', 5_700, 41_873),
      changed('mug-blue', 'Make the mug cobalt blue and leave the rest as it is', 13_100, 90_214),
    ],
  },
  {
    hoursAgo: 1.1,
    size: [1248, 832],
    versions: [
      made('light-day', 'A lighthouse on a black cliff, long exposure sea, film photo, mist', 5_800, 73_310),
      changed('light-night', 'Turn the scene to blue hour with the lamp on', 13_400, 11_982),
    ],
  },
  {
    hoursAgo: 1.6,
    size: [1344, 768],
    versions: [made('greenhouse', 'Inside a glass greenhouse full of ferns, soft fog, wide shot', 5_200, 5_530)],
  },
  {
    hoursAgo: 26,
    size: [864, 1152],
    versions: [made('boat', 'Flat screen print of a red paper boat on big dark blue waves', 5_600, 8_041)],
  },
  {
    hoursAgo: 27,
    size: [1024, 1024],
    versions: [
      made(
        'chair-green',
        'Product photo of a moss green velvet armchair, plain pale pink studio background',
        5_700,
        22_118,
      ),
      changed('chair-mustard', 'Change the armchair fabric to mustard yellow corduroy', 13_000, 60_447),
    ],
  },
  {
    hoursAgo: 27.4,
    size: [1152, 864],
    versions: [made('island', 'A tiny island with one house and a palm tree, isometric 3D render', 5_500, 3_107)],
  },
  {
    hoursAgo: 28,
    size: [1024, 1024],
    versions: [
      made('ramen-photo', 'Top view of a bowl of ramen with egg and scallions, dark slate table', 5_700, 69_314),
    ],
  },
  {
    hoursAgo: 29,
    size: [1152, 864],
    versions: [made('beetle', 'Macro photo of a green metallic beetle on a wet leaf', 5_600, 14_250)],
  },
];

/** What a run over one of the seeded pictures draws, and what any other run draws. */
const VARIED: Readonly<Record<string, string>> = {
  'mug-red': 'mug-vary',
  'mug-blue': 'mug-red',
  'light-day': 'light-vary',
  'light-night': 'light-day',
  'chair-green': 'chair-vary',
  'chair-mustard': 'chair-green',
  'ramen-photo': 'ramen-flat',
  'city-night': 'city-day',
  'fox-autumn': 'fox-winter',
};
const NEW_PICTURES: readonly string[] = ['city-night', 'fox-autumn', 'ramen-photo', 'chair-green'];

function crc32(bytes: Buffer): number {
  let crc = ~0;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
  }
  return ~crc >>> 0;
}

function chunk(type: string, data: Buffer): Buffer {
  const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
  const head = Buffer.alloc(4);
  head.writeUInt32BE(data.length);
  const tail = Buffer.alloc(4);
  tail.writeUInt32BE(crc32(body));
  return Buffer.concat([head, body, tail]);
}

/** A small PNG: a sky, a sun and two hills in colors picked from `name`. */
function drawnPicture(name: string, ratio: number): Buffer {
  const width = Math.round(240 * Math.sqrt(ratio));
  const height = Math.round(width / ratio);
  let seed = 7;
  for (const ch of name) seed = (seed * 31 + ch.charCodeAt(0)) >>> 0;
  const tone = (shift: number): [number, number, number] => {
    const turn = ((seed % 360) / 360 + shift) * Math.PI * 2;
    return [0, 2.1, 4.2].map((phase) => 128 + 90 * Math.sin(turn + phase)) as [number, number, number];
  };
  const [sky, low, sun, near, far] = [tone(0), tone(0.12), tone(0.5), tone(0.3), tone(0.2)];
  const sunX = width * (0.25 + (seed % 50) / 100);
  const rows: Buffer[] = [];
  for (let y = 0; y < height; y += 1) {
    const row = Buffer.alloc(1 + width * 3);
    for (let x = 0; x < width; x += 1) {
      const down = y / height;
      let color = sky.map((value, i) => value + (low[i]! - value) * down);
      if (Math.hypot(x - sunX, y - height * 0.34) < width * 0.1) color = sun;
      if (down > 0.62 + 0.08 * Math.sin((x / width) * 5 + seed)) color = far;
      if (down > 0.78 + 0.07 * Math.sin((x / width) * 7 + seed / 3)) color = near;
      for (let i = 0; i < 3; i += 1) row[1 + x * 3 + i] = Math.max(0, Math.min(255, color[i]!));
    }
    rows.push(row);
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header.set([8, 2, 0, 0, 0], 8);
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(Buffer.concat(rows))),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

interface PictureFile {
  mimeType: string;
  dataBase64: string;
}

interface PartJob {
  id: string;
  slug: string;
  repo: string;
  state: 'running' | 'done' | 'cancelled';
  receivedBytes: number;
  totalBytes: number;
}

const ok = (body: unknown, status = 200): ApiResponse => ({ ok: true, status, body });

/** `runtime` with the Images page played by this module; itself when `MLX_DEV_IMAGES=off`. */
export function withFakeImages(runtime: RpcRuntime, env: NodeJS.ProcessEnv = process.env): RpcRuntime {
  const wanted = env.MLX_DEV_IMAGES ?? 'gallery';
  if (wanted === 'off') return runtime;
  const scenario = (SCENARIOS.includes(wanted) ? wanted : 'gallery') as Scenario;
  const stepMs = Number(env.MLX_DEV_IMAGES_STEP_MS ?? 1_200);
  const dir = env.MLX_DEV_IMAGES_DIR;

  const files = new Map<string, PictureFile>();
  const fileOf = new Map<string, string>();
  const pictureFile = (name: string, ratio: number): PictureFile => {
    const known = files.get(name);
    if (known !== undefined) return known;
    const path = dir === undefined ? null : join(dir, `${name}.jpg`);
    const file =
      path !== null && existsSync(path)
        ? { mimeType: 'image/jpeg', dataBase64: readFileSync(path).toString('base64') }
        : { mimeType: 'image/png', dataBase64: drawnPicture(name, ratio).toString('base64') };
    files.set(name, file);
    return file;
  };

  const parts = catalogPartTargets('darwin').map(({ slug, part }) => ({
    slug,
    repo: part.hfRepo,
    label: part.label,
    sizeBytes: part.sizeBytes,
    tasks: [...part.tasks] as ImageTask[],
    optional: Boolean(part.optional),
  }));
  const here = new Set(
    parts
      .filter(
        (part) =>
          !part.optional && scenario !== 'setup' && !(scenario === 'edit-missing' && part.tasks.join() === 'edit'),
      )
      .map((part) => part.slug),
  );
  let engineRunning = scenario !== 'engine-off';
  let engineStarting = false;
  let loaded: ImageTask | null = null;
  let images: ImageRecord[] = [];
  let jobs: ImageJob[] = [];
  let failures: ImageFailure[] = [];
  const inputs = new Map<string, { input: ImageRunInput; file: string }>();
  const listeners = new Set<(event: ImagesEvent) => void>();
  const liveListeners = new Set<(event: LiveEvent) => void>();
  let lastLive: Extract<LiveEvent, { type: 'runtime' }> | null = null;

  const timings = (): ImagesState['timings'] => ({
    create: { fast: { fixedMs: 900, msPerMegapixelStep: 1_100 }, fine: { fixedMs: 900, msPerMegapixelStep: 1_150 } },
    edit: { fast: { fixedMs: 1_600, msPerMegapixelStep: 2_700 }, fine: null },
  });

  const event = (withImages: boolean): ImagesEvent => ({
    jobs: jobs.map((job) => ({ ...job })),
    failures,
    ...(withImages ? { images, timings: timings() } : {}),
  });
  const emit = (withImages = false): void => {
    for (const listener of listeners) listener(event(withImages));
  };

  const add = (file: string, record: Omit<ImageRecord, 'id' | 'mimeType' | 'bytes'> & { id?: string }): ImageRecord => {
    const { mimeType, dataBase64 } = pictureFile(file, record.width / record.height);
    const saved: ImageRecord = {
      ...record,
      id: record.id ?? randomUUID(),
      mimeType: mimeType as ImageRecord['mimeType'],
      bytes: Math.round((dataBase64.length * 3) / 4),
    };
    fileOf.set(saved.id, file);
    images = [saved, ...images];
    return saved;
  };

  const state = (): ImagesState => {
    const model = (task: ImageTask): ImagesState['models'][ImageTask] => {
      const missing = parts.filter(
        (part) =>
          !part.optional &&
          part.tasks.includes(task) &&
          (!here.has(part.slug) ||
            (scenario === 'edit-missing' && task === 'edit' && part.slug === 'qwen3-vl-8b-instruct-gguf')),
      );
      const rewriterReady = parts.some((part) => part.optional && part.tasks.includes(task) && here.has(part.slug));
      return {
        task,
        name: MODELS[task],
        ready: missing.length === 0,
        loaded: missing.length === 0 && loaded !== null,
        missing: missing.map((part) => part.slug),
        promptRewriterReady: rewriterReady,
      };
    };
    return {
      engineRunning,
      supported: scenario !== 'unsupported',
      minMemoryGb: 16,
      memoryGb: scenario === 'unsupported' ? 8 : 128,
      models: { create: model('create'), edit: model('edit') },
      parts: parts.map((part) => ({
        ...part,
        present: here.has(part.slug),
        folder: here.has(part.slug) ? part.slug : null,
      })),
      timings: timings(),
      images,
      jobs,
      failures,
      folder: '/Users/dev/.mlx-node/images',
    };
  };

  for (const seed of scenario === 'empty' || scenario === 'setup' || scenario === 'unsupported'
    ? []
    : [...SEEDS].reverse()) {
    const familyId = randomUUID();
    let parent: ImageRecord | null = null;
    seed.versions.forEach((version, index) => {
      parent = add(version.file, {
        familyId,
        parentId: parent?.id ?? null,
        kind: version.kind,
        prompt: version.prompt,
        leaveOut: '',
        width: seed.size[0],
        height: seed.size[1],
        seed: version.seed,
        steps: 20,
        speed: 'fast',
        model: MODELS[version.kind === 'edit' ? 'edit' : 'create'],
        sourceIds: parent === null ? [] : [parent.id],
        createdAt: Date.now() - (seed.hoursAgo - index * 0.1) * HOUR,
        elapsedMs: version.tookMs,
      });
    });
  }

  let timer: ReturnType<typeof setTimeout> | null = null;
  const later = (ms: number, run: () => void): void => {
    timer = setTimeout(() => {
      timer = null;
      run();
    }, ms);
    timer.unref?.();
  };

  const finish = (job: ImageJob): void => {
    const sent = inputs.get(job.id);
    inputs.delete(job.id);
    jobs = jobs.filter((item) => item !== job);
    const fails = scenario === 'fail' || job.prompt.toLowerCase().includes('fail');
    if (fails) {
      failures = [
        {
          id: randomUUID(),
          job: { ...job, preview: null },
          code: scenario === 'fail' ? 'out_of_memory' : 'image_generation_failed',
          message: scenario === 'fail' ? 'Not enough memory' : 'The engine stopped while it drew the picture.',
          at: Date.now(),
        },
        ...failures,
      ];
    } else {
      add(sent?.file ?? NEW_PICTURES[0]!, {
        id: job.id,
        familyId: job.familyId ?? randomUUID(),
        parentId: job.parentId,
        kind: job.kind,
        prompt: job.prompt,
        leaveOut: job.leaveOut,
        width: job.width,
        height: job.height,
        seed: job.seed,
        steps: job.totalSteps,
        speed: job.speed,
        model: MODELS[job.task],
        sourceIds: job.sourceIds,
        createdAt: Date.now(),
        elapsedMs: Date.now() - (job.startedAt ?? Date.now()),
      });
    }
    emit(true);
    next();
  };

  const step = (job: ImageJob): void => {
    if (!jobs.includes(job)) return;
    job.step += 1;
    const file = pictureFile(inputs.get(job.id)?.file ?? NEW_PICTURES[0]!, job.width / job.height);
    const dataUrl = `data:${file.mimeType};base64,${file.dataBase64}`;
    job.preview = { dataUrl, width: job.width, height: job.height };
    if (job.step >= job.totalSteps) {
      job.status = 'finishing';
      job.stepStartedAt = null;
      emit();
      later(FINISH_MS, () => finish(job));
      return;
    }
    job.stepStartedAt = Date.now();
    emit();
    if (scenario === 'busy' && job.step === 1) return;
    later(stepMs, () => step(job));
  };

  const draw = (job: ImageJob): void => {
    loaded = job.task;
    job.status = 'drawing';
    job.startedAt = Date.now();
    job.stepStartedAt = Date.now();
    emit();
    later(stepMs, () => step(job));
  };

  function next(): void {
    const job = jobs[0];
    if (job === undefined || timer !== null || job.status !== 'waiting') return;
    if (loaded !== null) {
      draw(job);
      return;
    }
    job.status = 'loading';
    emit();
    later(LOAD_MS, () => draw(job));
  }

  const line = (input: ImageRunInput): string => {
    const varied = input.variationOf === undefined ? undefined : images.find((item) => item.id === input.variationOf);
    const sourceIds = varied !== undefined ? varied.sourceIds : [];
    let familyId = varied?.familyId ?? null;
    for (const source of varied === undefined ? input.sources : []) {
      if ('imageId' in source) {
        familyId ??= images.find((item) => item.id === source.imageId)?.familyId ?? null;
        sourceIds.push(source.imageId);
        continue;
      }
      const name = `given-${randomUUID()}`;
      files.set(name, { mimeType: source.mimeType, dataBase64: source.dataBase64 });
      familyId ??= randomUUID();
      const given = add(name, {
        familyId,
        parentId: null,
        kind: 'import',
        prompt: '',
        leaveOut: '',
        width: 1024,
        height: 1024,
        seed: null,
        steps: null,
        speed: null,
        model: null,
        sourceIds: [],
        createdAt: Date.now(),
        elapsedMs: null,
      });
      sourceIds.push(given.id);
    }
    const first = varied ?? images.find((item) => item.id === sourceIds[0]);
    const last = images.find((item) => item.id === sourceIds.at(-1));
    const task: ImageTask = sourceIds.length > 0 ? 'edit' : 'create';
    const speed = varied?.speed ?? input.speed;
    const size = input.size ?? varied ?? last ?? { width: 1024, height: 1024 };
    const fileNow = varied === undefined ? last : varied;
    const job: ImageJob = {
      id: randomUUID(),
      task,
      kind: varied !== undefined ? 'variation' : task,
      status: 'waiting',
      prompt: varied?.prompt ?? input.prompt,
      leaveOut: input.leaveOut ?? '',
      speed,
      seed: input.seed ?? randomInt(2 ** 32),
      width: size.width,
      height: size.height,
      sourceIds,
      parentId: first?.id ?? null,
      familyId,
      step: 0,
      totalSteps: speed === 'fast' ? 20 : 40,
      preview: null,
      queuedAt: Date.now(),
      startedAt: null,
      stepStartedAt: null,
      estimateMs: 5_700,
    };
    const file =
      (fileNow === undefined ? undefined : VARIED[fileOf.get(fileNow.id) ?? '']) ??
      NEW_PICTURES[images.length % NEW_PICTURES.length]!;
    inputs.set(job.id, { input, file });
    jobs = [...jobs, job];
    emit(sourceIds.length > 0);
    next();
    return job.id;
  };

  if (scenario === 'busy' || scenario === 'fail') {
    loaded = 'create';
    line({ prompt: 'Isometric tiny city block at night in the rain, neon shop signs', sources: [], speed: 'fast' });
  }
  if (scenario === 'busy') {
    line({ prompt: 'A paper-cut poster of a fox in a birch forest', sources: [], speed: 'fast' });
    line({ prompt: 'A pale blue armchair in a snowy forest', sources: [], speed: 'fast' });
  }

  const downloads = new Map<string, PartJob>();
  const downloadListeners = new Map<string, Set<(event: DownloadEvent) => void>>();
  const tell = (id: string, sent: unknown): void => {
    for (const listener of downloadListeners.get(id) ?? []) listener(sent as DownloadEvent);
  };
  let pump: ReturnType<typeof setInterval> | null = null;
  const startPump = (): void => {
    pump ??= setInterval(() => {
      const job = [...downloads.values()].find((item) => item.state === 'running');
      if (job === undefined) {
        if (pump !== null) clearInterval(pump);
        pump = null;
        return;
      }
      job.receivedBytes = Math.min(job.totalBytes, job.receivedBytes + 900_000_000);
      tell(job.id, {
        type: 'progress',
        id: job.id,
        file: job.slug,
        receivedBytes: job.receivedBytes,
        jobReceivedBytes: job.receivedBytes,
        totalBytes: job.totalBytes,
        fileIndex: 0,
        fileCount: 1,
      });
      if (job.receivedBytes < job.totalBytes) return;
      job.state = 'done';
      here.add(job.slug);
      tell(job.id, { type: 'done', id: job.id, dir: job.slug });
    }, 400);
    pump.unref?.();
  };

  const liveNow = (live: Extract<LiveEvent, { type: 'runtime' }>): LiveEvent => {
    if (scenario !== 'engine-off') return live;
    const supervisor = live.snapshot.supervisor;
    const status = engineRunning ? 'running' : engineStarting ? 'starting' : 'stopped';
    return {
      ...live,
      snapshot: {
        ...live.snapshot,
        status,
        supervisor: supervisor === null ? null : { ...supervisor, state: status },
        processes: engineRunning ? live.snapshot.processes : [],
      },
    };
  };
  const emitLive = (): void => {
    if (lastLive !== null) for (const listener of liveListeners) listener(liveNow(lastLive));
  };

  const answer = (method: string, path: string, body: unknown): ApiResponse | null => {
    if (method === 'POST' && path === '/api/engine/start' && scenario === 'engine-off') {
      engineStarting = true;
      emitLive();
      setTimeout(() => {
        engineStarting = false;
        engineRunning = true;
        emitLive();
      }, START_MS).unref?.();
      return ok({ ok: true });
    }
    if (path === '/api/downloads' && method === 'POST') {
      const part = parts.find((item) => item.slug === (body as { slug?: string } | undefined)?.slug);
      if (part === undefined) return null;
      const id = `part-${randomUUID()}`;
      const before = [...downloads.values()].findLast((item) => item.slug === part.slug && item.state === 'cancelled');
      downloads.set(id, {
        id,
        slug: part.slug,
        repo: part.repo,
        state: 'running',
        receivedBytes: before?.receivedBytes ?? 0,
        totalBytes: part.sizeBytes,
      });
      startPump();
      return ok({ id }, 202);
    }
    const [, , area, id, verb] = path.split('/');
    if (area === 'downloads' && method === 'DELETE' && id !== undefined && downloads.has(id)) {
      const job = downloads.get(id)!;
      if (job.state === 'running') {
        job.state = 'cancelled';
        tell(id, { type: 'cancelled', id });
      } else if (job.state === 'done') downloads.delete(id);
      return ok({ ok: true });
    }
    if (area === 'models' && method === 'DELETE' && id !== undefined && here.has(id)) {
      here.delete(id);
      return ok({ deleted: true, name: id });
    }
    if (area !== 'images') return null;
    if (method === 'GET' && id === 'state') return ok(state());
    if (method === 'GET' && verb === 'file') {
      const record = images.find((item) => item.id === id);
      if (record === undefined) return failure('E_NOT_FOUND', 'This picture is no longer in the pictures folder.');
      return ok(pictureFile(fileOf.get(record.id)!, record.width / record.height));
    }
    if (method === 'POST' && id === 'run') {
      if (jobs.length >= MAX_RUNS) return failure('E_CONFLICT', '4 pictures already wait.');
      return ok({ jobId: line(body as ImageRunInput) }, 202);
    }
    if (method === 'POST' && id === 'unload') {
      loaded = null;
      return ok({ unloaded: [] });
    }
    if (method === 'POST' && (id === 'reveal-folder' || verb === 'reveal')) return ok({ ok: true });
    if (id === 'jobs' && verb !== undefined) {
      const job = jobs.find((item) => item.id === verb);
      if (job === undefined) return failure('E_NOT_FOUND', 'This picture is not in the line any more.');
      const first = jobs[0] === job;
      jobs = jobs.filter((item) => item !== job);
      if (first && timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      emit();
      next();
      return ok({ ok: true });
    }
    if (id === 'failures' && verb !== undefined) {
      const failed = failures.find((item) => item.id === verb);
      if (failed === undefined) return failure('E_NOT_FOUND', 'This failed picture is not in the list any more.');
      failures = failures.filter((item) => item !== failed);
      if (method === 'DELETE') {
        emit();
        return ok({ ok: true });
      }
      const { job } = failed;
      return ok(
        {
          jobId: line({
            prompt: job.prompt,
            sources: job.sourceIds.map((imageId) => ({ imageId })),
            speed: job.speed,
            size: { width: job.width, height: job.height },
          }),
        },
        202,
      );
    }
    if (method === 'DELETE') {
      images = images.filter((item) => (id === 'families' ? item.familyId !== verb : item.id !== id));
      emit(true);
      return ok({ ok: true });
    }
    return failure('E_NOT_FOUND', 'No such route in the fake Images service');
  };

  return {
    ...runtime,
    async call(call, signal) {
      const at = call.path.indexOf('?');
      const path = at === -1 ? call.path : call.path.slice(0, at);
      const own = answer(call.method.toUpperCase(), path, call.body);
      if (own !== null) return own;
      const real = await runtime.call(call, signal);
      if (path !== '/api/downloads' || !real.ok) return real;
      const body = real.body as { jobs: unknown[] };
      return { ...real, body: { ...body, jobs: [...body.jobs, ...downloads.values()] } };
    },
    subscribe(jobId, listener) {
      const job = downloads.get(jobId);
      if (job === undefined) return runtime.subscribe(jobId, listener);
      const own = downloadListeners.get(jobId) ?? new Set();
      downloadListeners.set(jobId, own);
      own.add(listener);
      listener({ type: 'start', id: jobId, repo: job.repo, totalBytes: job.totalBytes, fileCount: 1 });
      return () => void own.delete(listener);
    },
    watchLive(listener) {
      liveListeners.add(listener);
      const stop = runtime.watchLive((sent) => {
        if (sent.type !== 'runtime') {
          listener(sent);
          return;
        }
        lastLive = sent;
        listener(liveNow(sent));
      });
      return () => {
        liveListeners.delete(listener);
        stop();
      };
    },
    watchImages(listener) {
      listeners.add(listener);
      listener(event(true));
      return () => void listeners.delete(listener);
    },
  };
}
