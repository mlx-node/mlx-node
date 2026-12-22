/**
 * The Images page's host: the saved pictures, and the line of runs.
 *
 * The line is here and not in the engine: the engine gets only the first run. Each change of the line, every step of
 * the run that draws included, goes to every listener at once; nothing polls.
 *
 * Addon-free: the engine does the drawing, over loopback HTTP.
 */

import { randomInt, randomUUID } from 'node:crypto';
import { lstatSync } from 'node:fs';
import { readdir, stat } from 'node:fs/promises';
import type { Agent } from 'node:http';
import { arch, totalmem } from 'node:os';
import { join, relative, sep } from 'node:path';

import {
  type CatalogGpuInfo,
  type CatalogPart,
  catalogPartSupportedOnHost,
  catalogPartTargets,
} from '@mlx-node/agent/catalog';
import {
  fileIdentityStamp,
  findImageFiles,
  hasPromptRewriter,
  IMAGE_MIN_MEMORY_GB,
  IMAGE_MODEL_NAMES,
  IMAGE_STEPS,
  type ImageFileRole,
  type ImageFiles,
  imageFileRole,
  MAX_EDIT_IMAGES,
  MAX_INPUT_IMAGE_BYTES,
  MAX_TOTAL_INPUT_IMAGE_BYTES,
  missingImageRoles,
} from '@mlx-node/image/catalog';

import { ApiError } from '../api/errors.js';
import { safeReader, type EndpointReader, type InferenceEndpoint } from '../chat/agent/endpoint.js';
import { UNLOAD_MAX_MS } from '../chat/agent/select-model.js';
import { deleteLocalModel, FilesNoLongerStayError, modelsChildPath, readImageModelFolder } from '../models.js';
import { imagesDir } from '../paths.js';
import { moveToSystemTrash } from '../trash.js';
import {
  createEngineAgent,
  type DrawProgress,
  drawPicture,
  ImageRunError,
  residentImageModel,
  unloadImageModel,
} from './engine.js';
import { editSize, type PictureInfo, readPictureInfo } from './picture-file.js';
import { ImageStore } from './store.js';
import { ImageTimings } from './timings.js';
import type {
  ImageFailure,
  ImageJob,
  ImageModelState,
  ImagePart,
  ImageRunInput,
  ImagesEvent,
  ImagesState,
  ImageTask,
} from './types.js';

/** One run that draws and four that wait. */
export const MAX_IMAGE_RUNS = 5;
/** Failures past this many drop the oldest. */
const MAX_FAILURES = 20;
const MAX_PROMPT_BYTES = 64 * 1024;
const MAX_SIDE = 4096;
const DEFAULT_SIDE = 1024;
const ENGINE_STATE_MAX_MS = 2_000;
const MAX_FOLDER_SCAN_DEPTH = 3;
const MIB = 1024 ** 2;
const GIB = 1024 ** 3;
const TIMINGS_FILE = 'timings.json';

const isProjectorFilename = (name: string): boolean => {
  const lower = name.toLowerCase();
  return (lower.startsWith('mmproj') || lower.includes('.mmproj-')) && lower.endsWith('.gguf');
};

const ENGINE_OFF = 'The engine is not running. Start it, then try again.';
const REMOTE_ENGINE =
  'This device uses the engine of another device. Switch back to its own engine to draw pictures here.';
const CLOSING = 'Control Panel is shutting down';
const SOURCE_GONE = 'A picture that this run uses is no longer in the pictures folder.';
const DELETING_MODELS = 'Picture models are being removed. Try again in a moment.';
const FILE_MANAGER =
  process.platform === 'darwin' ? 'Finder' : process.platform === 'win32' ? 'File Explorer' : 'the file manager';

export interface ImagesServiceOptions {
  modelsDir: string;
  readEndpoint: EndpointReader;
  /** This device's own engine is off, and the endpoint is another device's. */
  remoteEngine?: () => boolean;
  /** The pictures folder. Default `~/.mlx-node/images`. */
  dir?: string;
  moveToTrash?: (path: string) => Promise<void>;
  now?: () => number;
  randomSeed?: () => number;
  /** This computer. */
  host?: { platform: NodeJS.Platform; arch: string; memoryBytes: number; gpu?: CatalogGpuInfo };
  /** Async host GPU capability probe (used on non-darwin hosts when `host.gpu` is omitted). */
  hostGpu?: () => Promise<CatalogGpuInfo | undefined>;
  /** A new run is in the line. */
  onBegan?: () => void;
  /** The line is empty, and at least one of its runs was saved or failed. A Stop that empties it tells nothing. */
  onEnded?: (line: { saved: number; failed: number; startedAt: number; fromPeer: boolean }) => void;
}

/** What one run draws. It stays the same when the run is tried again. */
interface RunRequest {
  task: ImageTask;
  kind: ImageJob['kind'];
  prompt: string;
  leaveOut: string;
  speed: ImageJob['speed'];
  seed: number;
  width: number;
  height: number;
  /** False: the engine picks the shape (last source for edits, or Auto shape with prompt rewrite). */
  sendSize: boolean;
  /** True: ask the engine for `size: 'auto'` (prompt rewriter picks the aspect ratio). */
  autoSize: boolean;
  rewritePrompt?: boolean;
  targetResolution?: 1024 | 2048;
  sourceIds: string[];
  parentId: string | null;
  familyId: string | null;
}

interface Run {
  request: RunRequest;
  job: ImageJob;
  controller: AbortController;
}

interface Failed {
  request: RunRequest;
  failure: ImageFailure;
}

interface GivenPicture {
  bytes: Buffer;
  info: PictureInfo;
  name: string;
}

/** A run before its given pictures are saved. */
interface Draft {
  request: Omit<RunRequest, 'sourceIds' | 'parentId' | 'familyId'>;
  sources: (string | GivenPicture)[];
  /** The picture a variation repeats. */
  variationOf: { id: string; familyId: string } | null;
}

const utf8Bytes = (text: string): number => Buffer.byteLength(text, 'utf8');

/** The roles a part fills, from the names of its files. */
export function partRoles(part: Pick<CatalogPart, 'files'>): ImageFileRole[] {
  const roles = new Set<ImageFileRole>();
  for (const file of part.files) {
    const slash = file.lastIndexOf('/');
    const name = file.slice(slash + 1);
    const folder = slash === -1 ? '' : file.slice(0, slash);
    const lower = name.toLowerCase();
    if (folder === 'vae') roles.add('vae');
    else if (folder === 'tokenizer' || folder === 'processor') roles.add('tokenizer');
    else if (lower.startsWith('mmproj') || lower.includes('.mmproj-')) {
      roles.add(lower.includes('pe-i2i') ? 'promptRewriterEditProjector' : 'visionProjector');
    } else {
      const role = imageFileRole(name);
      if (role !== undefined) roles.add(role);
    }
  }
  return [...roles];
}

function checkSide(side: number): boolean {
  return Number.isInteger(side) && side >= 32 && side <= MAX_SIDE && side % 32 === 0;
}

/** Older paired clients (e.g. an un-upgraded iOS app) sent Qwen-Image-2512 multiples of 16 such as 1280x720 and 1328x1328. */
function checkAcceptedSide(side: number): boolean {
  return Number.isInteger(side) && side >= 32 && side <= MAX_SIDE && side % 16 === 0;
}

/** Keeps valid sizes as-is and snaps legacy (e.g. multiple-of-16) dimensions to valid multiples of 32. */
function normalizeImageSize(width: number, height: number): { width: number; height: number } {
  if (checkSide(width) && checkSide(height)) return { width, height };
  const snap = (side: number): number => Math.min(MAX_SIDE, Math.max(32, Math.round(side / 32) * 32));
  return { width: snap(width), height: snap(height) };
}

const errorText = (error: unknown): string => (error instanceof Error ? error.message : String(error));

export class ImagesService {
  private readonly modelsDir: string;
  private readonly readEndpoint: EndpointReader;
  private readonly remoteEngine: () => boolean;
  private readonly now: () => number;
  private readonly randomSeed: () => number;
  private readonly host: { platform: NodeJS.Platform; arch: string; memoryBytes: number; gpu?: CatalogGpuInfo };
  private readonly hostGpu: (() => Promise<CatalogGpuInfo | undefined>) | undefined;
  private readonly store: ImageStore;
  private readonly onBegan: ImagesServiceOptions['onBegan'];
  private readonly onEnded: ImagesServiceOptions['onEnded'];
  private readonly timings = new ImageTimings();

  private runs: Run[] = [];
  private failed: Failed[] = [];
  /** Places held by runs whose pictures are being checked and saved. */
  private entering = 0;
  private entry: Promise<unknown> = Promise.resolve();
  private drawing: Promise<void> | null = null;
  /** What came of the line since it was empty; `fromPeer`: a paired device asked for its newest run. */
  private tally: { saved: number; failed: number; startedAt: number; fromPeer: boolean } | null = null;
  private readonly listeners = new Set<(event: ImagesEvent) => void>();
  private loading: Promise<void> | null = null;
  private engineAgent: Agent | null = null;
  private deleting = false;
  private closed = false;

  constructor(options: ImagesServiceOptions) {
    this.modelsDir = options.modelsDir;
    this.readEndpoint = safeReader(options.readEndpoint);
    this.remoteEngine = options.remoteEngine ?? (() => false);
    this.now = options.now ?? Date.now;
    this.randomSeed = options.randomSeed ?? (() => randomInt(2 ** 32));
    this.host = options.host ?? { platform: process.platform, arch: arch(), memoryBytes: totalmem() };
    this.hostGpu = options.hostGpu;
    this.onBegan = options.onBegan;
    this.onEnded = options.onEnded;
    this.store = new ImageStore({
      dir: options.dir ?? imagesDir(),
      moveToTrash: options.moveToTrash ?? ((path) => moveToSystemTrash(path)),
      now: this.now,
    });
  }

  async state(): Promise<ImagesState> {
    await this.load();
    const [changed, endpoint, files, gpu] = await Promise.all([
      this.store.refresh(),
      this.endpoint(),
      findImageFiles(this.modelsDir),
      this.resolveGpu(),
    ]);
    if (changed) this.emit({ images: true });
    const [resident, diskProjectorStamp] = await Promise.all([
      endpoint === null
        ? Promise.resolve(null)
        : residentImageModel(endpoint, ENGINE_STATE_MAX_MS, this.getEngineAgent()),
      fileIdentityStamp(files.visionProjector),
    ]);
    // Only mask edit capability when the exact projector currently on disk is the one whose native
    // load failed. If create-only was loaded before installing a projector—or after replacing a broken
    // projector—the new on-disk projector immediately re-enables editing so the next edit reloads.
    const editDegraded =
      resident !== null &&
      resident.model === IMAGE_MODEL_NAMES.edit &&
      resident.failedProjector !== null &&
      diskProjectorStamp === resident.failedProjector;
    const effectiveFiles: ImageFiles = editDegraded ? { ...files, visionProjector: undefined } : files;
    const parts = catalogPartTargets(this.host.platform)
      .filter(({ part }) => catalogPartSupportedOnHost(part, this.host.platform, gpu, this.host.memoryBytes))
      .map(({ slug, part }) => ({ slug, part }));
    const model = (task: ImageTask): ImageModelState => {
      const missing = missingImageRoles(task, effectiveFiles);
      const modelName = IMAGE_MODEL_NAMES[task];
      const pipelineLoaded =
        missing.length === 0 &&
        resident !== null &&
        resident.model === modelName &&
        (resident.tasks === null || resident.tasks.includes(task));
      const rewriterLoaded = resident?.promptRewriter?.model === modelName;
      const loaded = pipelineLoaded || rewriterLoaded;
      return {
        task,
        name: modelName,
        ready: missing.length === 0,
        loaded,
        missing: parts
          .filter(
            ({ part }) =>
              !part.optional && part.tasks.includes(task) && partRoles(part).some((role) => missing.includes(role)),
          )
          .map(({ slug }) => slug),
        promptRewriterReady:
          parts.some(({ part }) => part.optional === true && part.tasks.includes(task)) &&
          hasPromptRewriter(task, effectiveFiles),
      };
    };
    const usableMemoryBytes =
      this.host.platform !== 'darwin' && gpu?.backend === 'cuda' && !gpu.isUnifiedMemory
        ? gpu.totalMemoryBytes
        : this.host.memoryBytes;
    const partStates = await Promise.all(
      parts.map(({ slug, part }) => this.partState(slug, part, effectiveFiles, files)),
    );
    return {
      engineRunning: endpoint !== null,
      supported: this.supported(gpu),
      minMemoryGb: IMAGE_MIN_MEMORY_GB,
      memoryGb: Math.round(usableMemoryBytes / GIB),
      models: { create: model('create'), edit: model('edit') },
      parts: partStates,
      timings: this.timings.all(),
      images: this.store.list(),
      ...this.line(),
      folder: this.store.dir,
    };
  }

  /**
   * Takes a run into the line once its request is checked and its given pictures are saved. `fromPeer`: a paired device
   * asks.
   */
  async run(input: ImageRunInput, fromPeer = false): Promise<{ jobId: string }> {
    return this.enter(async () => {
      await this.load();
      const draft = this.draft(input);
      await this.requireModel(draft.request.task);
      const { request, saved } = await this.saveSources(draft);
      if (this.closed) {
        await this.store.discard(saved);
        throw ApiError.unavailable(CLOSING);
      }
      return this.accept(request, fromPeer);
    });
  }

  async retry(failureId: string, fromPeer = false): Promise<{ jobId: string }> {
    return this.enter(async () => {
      const { request } = this.failure(failureId);
      if (!request.sourceIds.every((id) => this.store.get(id) !== undefined)) throw ApiError.conflict(SOURCE_GONE);
      await this.requireModel(request.task);
      // Looked up again: it may have been dismissed meanwhile.
      const failed = this.failure(failureId);
      if (this.closed) throw ApiError.unavailable(CLOSING);
      this.failed = this.failed.filter((item) => item !== failed);
      return this.accept(request, fromPeer);
    });
  }

  async cancel(jobId: string): Promise<{ ok: true }> {
    const run = this.runs.find((item) => item.job.id === jobId);
    if (run === undefined) throw ApiError.notFound('This picture is not in the line any more.');
    this.runs = this.runs.filter((item) => item !== run);
    if (this.runs.length === 0) this.tally = null;
    run.controller.abort(new Error('Cancelled'));
    this.emit();
    await this.dropUnused(run.request.sourceIds);
    return { ok: true };
  }

  async dismiss(failureId: string): Promise<{ ok: true }> {
    const failed = this.failure(failureId);
    this.failed = this.failed.filter((item) => item !== failed);
    this.emit();
    await this.dropUnused(failed.request.sourceIds);
    return { ok: true };
  }

  async file(id: string, variant: 'full' | 'thumb'): Promise<{ mimeType: string; dataBase64: string }> {
    await this.load();
    const picture = this.store.get(id) === undefined ? null : await this.store.read(id, variant);
    if (picture !== null) return { mimeType: picture.mimeType, dataBase64: picture.bytes.toString('base64') };
    if (await this.store.refresh()) this.emit({ images: true });
    throw ApiError.notFound('This picture is no longer in the pictures folder.');
  }

  async deleteImage(id: string): Promise<{ ok: true }> {
    await this.load();
    if (this.store.get(id) === undefined) throw ApiError.notFound('This picture is no longer in the pictures folder.');
    return this.trash([id]);
  }

  async deleteFamily(familyId: string): Promise<{ ok: true }> {
    await this.load();
    const ids = this.store
      .list()
      .filter((image) => image.familyId === familyId)
      .map((image) => image.id);
    if (ids.length === 0) throw ApiError.notFound('These pictures are no longer in the pictures folder.');
    return this.trash(ids);
  }

  /** The path of a picture that is in the folder now. */
  async pathOf(id: string): Promise<string> {
    await this.load();
    if (await this.store.refresh()) this.emit({ images: true });
    const record = this.store.get(id);
    if (record === undefined) throw ApiError.notFound('This picture is no longer in the pictures folder.');
    return this.store.path(record);
  }

  /** The pictures folder, made when it is not there yet. */
  async folder(): Promise<string> {
    await this.store.makeFolders();
    return this.store.dir;
  }

  async unload(): Promise<{ unloaded: string[] }> {
    if (this.closed) throw ApiError.unavailable(CLOSING);
    if (this.deleting) throw ApiError.conflict(DELETING_MODELS);
    const endpoint = await this.endpointOrThrow();
    if (this.runs.length > 0) {
      throw ApiError.conflict('A picture is being drawn. Wait for it, or stop it, then free the memory.');
    }
    const unloaded = await unloadImageModel(endpoint, UNLOAD_MAX_MS);
    if (unloaded === null) throw ApiError.unavailable('The engine could not free the memory. Try again in a moment.');
    return { unloaded };
  }

  /**
   * Atomically unloads resident picture models (when the engine is running) and deletes the requested image model
   * folders under `modelsDir`, serialized by an in-service deletion lock so no concurrent run can slip between unload
   * and deletion.
   */
  async deleteFolders(folders: readonly string[]): Promise<{ deleted: string[] }> {
    if (this.closed) throw ApiError.unavailable(CLOSING);
    if (this.runs.length > 0 || this.entering > 0 || this.deleting) {
      throw ApiError.conflict('Cannot remove picture models while a picture is drawing or waiting.');
    }
    const uniqueFolders = [...new Set(folders)];
    if (uniqueFolders.length === 0) {
      throw ApiError.badRequest('folders must be a non-empty list of folder names.');
    }
    for (const folder of uniqueFolders) {
      this.assertDeletableImageFolder(folder);
    }
    this.deleting = true;
    try {
      const endpoint = await this.endpoint();
      if (endpoint !== null) {
        const unloaded = await unloadImageModel(endpoint, UNLOAD_MAX_MS);
        if (unloaded === null) {
          throw ApiError.unavailable('The engine could not free the memory. Try again in a moment.');
        }
      }
      if (this.closed) throw ApiError.unavailable(CLOSING);
      for (const folder of uniqueFolders) {
        this.assertDeletableImageFolder(folder);
      }
      for (const folder of uniqueFolders) {
        try {
          deleteLocalModel(this.modelsDir, folder);
        } catch (err) {
          if (err instanceof ApiError) throw err;
          if (err instanceof FilesNoLongerStayError) throw ApiError.conflict(err.message);
          const message = err instanceof Error ? err.message : String(err);
          throw /not found/i.test(message) ? ApiError.notFound(message) : ApiError.badRequest(message);
        }
      }
      return { deleted: uniqueFolders };
    } finally {
      this.deleting = false;
      this.emit({ images: true });
    }
  }

  private assertDeletableImageFolder(folder: string): void {
    let target: string;
    try {
      target = modelsChildPath(this.modelsDir, folder, 'delete');
    } catch (err) {
      throw ApiError.badRequest(err instanceof Error ? err.message : String(err));
    }
    let info;
    try {
      info = lstatSync(target);
    } catch {
      throw ApiError.notFound(`Model "${folder}" not found`);
    }
    const isLink = info.isSymbolicLink();
    if (!isLink && !info.isDirectory()) {
      throw ApiError.badRequest(`Refusing to delete "${folder}": not a picture model directory`);
    }
    const images = readImageModelFolder(target);
    if (!images.holds) {
      throw ApiError.badRequest(`Refusing to delete "${folder}": not a picture model directory`);
    }
    if (images.others && !isLink) {
      throw ApiError.badRequest(
        `"${folder}" holds other files too. Delete the files of the picture models in ${FILE_MANAGER}.`,
      );
    }
  }

  /** A picture is drawn now, or waits for its turn. */
  isBusy(): boolean {
    return this.runs.length > 0;
  }

  /** Sends every change to `listener`, and everything there is now as soon as the folder is read. */
  watch(listener: (event: ImagesEvent) => void): () => void {
    if (this.closed) return () => {};
    // Its own function, so one listener given twice is two.
    const own = (event: ImagesEvent): void => listener(event);
    this.listeners.add(own);
    void this.load().then(() => {
      if (this.listeners.has(own)) this.send(own, this.event({ images: true, timings: true }));
    });
    return () => void this.listeners.delete(own);
  }

  /** Stops the run and forgets the line; given pictures that nothing uses go with it. */
  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    this.listeners.clear();
    this.engineAgent?.destroy();
    this.engineAgent = null;
    const left = [...this.runs, ...this.failed].flatMap((item) => item.request.sourceIds);
    for (const run of this.runs) run.controller.abort(new Error(CLOSING));
    this.runs = [];
    this.failed = [];
    await this.drawing;
    if (this.loading !== null) {
      await this.loading;
      await this.dropUnused(left);
    }
  }

  private getEngineAgent(): Agent {
    return (this.engineAgent ??= createEngineAgent());
  }

  private load(): Promise<void> {
    return (this.loading ??= Promise.all([
      this.store.load(),
      this.timings.load(join(this.store.hidden, TIMINGS_FILE)),
    ]).then(() => {}));
  }

  private async resolveGpu(): Promise<CatalogGpuInfo | undefined> {
    if (this.host.gpu !== undefined) return this.host.gpu;
    if (this.host.platform === 'darwin' || this.hostGpu === undefined) return undefined;
    try {
      return await this.hostGpu();
    } catch {
      return undefined;
    }
  }

  private supported(gpu: CatalogGpuInfo | undefined = this.host.gpu): boolean {
    const { platform, arch: cpu, memoryBytes } = this.host;
    if (platform === 'darwin') {
      return cpu === 'arm64' && memoryBytes >= IMAGE_MIN_MEMORY_GB * GIB;
    }
    if ((platform === 'win32' || platform === 'linux') && gpu?.backend === 'cuda') {
      const usableBytes = gpu.isUnifiedMemory ? memoryBytes : gpu.totalMemoryBytes;
      return usableBytes >= IMAGE_MIN_MEMORY_GB * GIB;
    }
    return false;
  }

  private async endpoint(): Promise<InferenceEndpoint | null> {
    return this.remoteEngine() ? null : await this.readEndpoint();
  }

  private async endpointOrThrow(): Promise<InferenceEndpoint> {
    if (this.remoteEngine()) throw ApiError.unavailable(REMOTE_ENGINE);
    const endpoint = await this.readEndpoint();
    if (endpoint === null) throw ApiError.unavailable(ENGINE_OFF);
    return endpoint;
  }

  private failure(id: string): Failed {
    const failed = this.failed.find((item) => item.failure.id === id);
    if (failed === undefined) throw ApiError.notFound('This failed picture is not in the list any more.');
    return failed;
  }

  /**
   * Holds a place in the line while `work` checks a run and {@link accept}s it, after those asked for before it: a run
   * with pictures to save must not fall behind a later one without.
   */
  private async enter(work: () => Promise<{ jobId: string }>): Promise<{ jobId: string }> {
    if (this.closed) throw ApiError.unavailable(CLOSING);
    if (this.deleting) throw ApiError.conflict(DELETING_MODELS);
    if (this.runs.length + this.entering >= MAX_IMAGE_RUNS) {
      throw ApiError.conflict(`${MAX_IMAGE_RUNS - 1} pictures already wait. Try again when one is done.`);
    }
    this.entering += 1;
    try {
      const turn = this.entry.then(async () => {
        if (this.deleting) throw ApiError.conflict(DELETING_MODELS);
        await this.endpointOrThrow();
        return await work();
      });
      this.entry = turn.catch(() => {});
      return await turn;
    } finally {
      this.entering -= 1;
      this.lineMoved();
    }
  }

  private accept(request: RunRequest, fromPeer: boolean): { jobId: string } {
    if (this.deleting) throw ApiError.conflict(DELETING_MODELS);
    const run: Run = { request, job: this.newJob(request), controller: new AbortController() };
    this.runs.push(run);
    this.tally = { saved: 0, failed: 0, startedAt: this.now(), ...this.tally, fromPeer };
    this.onBegan?.();
    this.emit({ images: request.sourceIds.length > 0 });
    this.draw();
    return { jobId: run.job.id };
  }

  private async requireModel(task: ImageTask): Promise<void> {
    const gpu = await this.resolveGpu();
    if (!this.supported(gpu)) {
      throw ApiError.conflict(
        `Picture models need Apple silicon or an NVIDIA CUDA GPU with at least ${IMAGE_MIN_MEMORY_GB} GB of memory.`,
      );
    }
    const missing = missingImageRoles(task, await findImageFiles(this.modelsDir));
    if (missing.length === 0) return;
    throw ApiError.conflict(`${IMAGE_MODEL_NAMES[task]} is not complete on this device. Download it first.`);
  }

  private draft(input: ImageRunInput): Draft {
    if (input.variationOf !== undefined) return this.variation(input.variationOf);
    if (input.prompt.trim() === '') throw ApiError.badRequest('Write what the picture shows.');
    const leaveOut = (input.leaveOut ?? '').trim();
    if (utf8Bytes(input.prompt) > MAX_PROMPT_BYTES || utf8Bytes(leaveOut) > MAX_PROMPT_BYTES) {
      throw ApiError.badRequest('The text is too long.');
    }
    if (input.seed !== undefined && (!Number.isSafeInteger(input.seed) || input.seed < 0)) {
      throw ApiError.badRequest('The seed is a whole number from 0.');
    }
    if (input.size !== undefined && !(checkAcceptedSide(input.size.width) && checkAcceptedSide(input.size.height))) {
      throw ApiError.badRequest(`Each side is a multiple of 32, from 32 to ${MAX_SIDE}.`);
    }
    if (input.targetResolution !== undefined && input.targetResolution !== 1024 && input.targetResolution !== 2048) {
      throw ApiError.badRequest('targetResolution is 1024 or 2048.');
    }
    if (input.sources.length > MAX_EDIT_IMAGES) {
      throw ApiError.badRequest(`An edit can use at most ${MAX_EDIT_IMAGES} pictures.`);
    }
    const sources = this.checkSources(input.sources);
    const last = sources.at(-1);
    const shape = last === undefined ? null : typeof last === 'string' ? this.store.get(last)! : last.info;
    const requestedSize =
      input.size === undefined ? undefined : normalizeImageSize(input.size.width, input.size.height);
    const autoSize = input.size === undefined && input.autoSize === true;
    const defaultSide = input.targetResolution ?? DEFAULT_SIDE;
    const task = sources.length === 0 ? 'create' : 'edit';
    const size =
      requestedSize ??
      (shape === null
        ? { width: defaultSide, height: defaultSide }
        : editSize(shape, autoSize && input.targetResolution === 2048 ? 2048 : DEFAULT_SIDE));
    return {
      request: {
        task,
        kind: task,
        prompt: input.prompt,
        leaveOut,
        speed: input.speed,
        seed: input.seed ?? this.randomSeed(),
        width: size.width,
        height: size.height,
        sendSize: input.size !== undefined || (shape === null && !autoSize),
        autoSize,
        ...(input.rewritePrompt !== undefined ? { rewritePrompt: input.rewritePrompt } : {}),
        ...(input.targetResolution !== undefined ? { targetResolution: input.targetResolution } : {}),
      },
      sources,
      variationOf: null,
    };
  }

  private variation(id: string): Draft {
    const image = this.store.get(id);
    if (image === undefined) throw ApiError.badRequest('The picture to vary is no longer in the pictures folder.');
    if (image.kind === 'import') throw ApiError.badRequest('A picture you gave has no words to draw again.');
    if (!image.sourceIds.every((source) => this.store.get(source) !== undefined)) {
      throw ApiError.badRequest(SOURCE_GONE);
    }
    const size = normalizeImageSize(image.width, image.height);
    const hadRewrite = typeof image.rewrittenPrompt === 'string' && image.rewrittenPrompt !== '';
    // Keep variations best-effort when the parent used rewriting (so removing or degrading
    // optional PE weights never blocks a variation) and preserve opt-out when it did not.
    return {
      request: {
        task: image.sourceIds.length === 0 ? 'create' : 'edit',
        kind: 'variation',
        prompt: image.prompt,
        leaveOut: image.leaveOut,
        speed: image.speed ?? 'fine',
        seed: this.randomSeed(),
        width: size.width,
        height: size.height,
        sendSize: true,
        autoSize: false,
        ...(hadRewrite ? {} : { rewritePrompt: false }),
      },
      sources: image.sourceIds,
      variationOf: { id: image.id, familyId: image.familyId },
    };
  }

  private checkSources(sources: ImageRunInput['sources']): (string | GivenPicture)[] {
    let total = 0;
    const count = (bytes: number): void => {
      total += bytes;
      if (bytes > MAX_INPUT_IMAGE_BYTES) {
        throw ApiError.badRequest(`A picture can have at most ${MAX_INPUT_IMAGE_BYTES / MIB} MB.`);
      }
      if (total > MAX_TOTAL_INPUT_IMAGE_BYTES) {
        throw ApiError.badRequest(`The pictures can have at most ${MAX_TOTAL_INPUT_IMAGE_BYTES / MIB} MB together.`);
      }
    };
    return sources.map((source) => {
      if ('imageId' in source) {
        const image = this.store.get(source.imageId);
        if (image === undefined) throw ApiError.badRequest(SOURCE_GONE);
        count(image.bytes);
        return image.id;
      }
      // Base64 has 4 characters for 3 bytes: the size is known before any of it is decoded.
      count(Math.floor((source.dataBase64.length * 3) / 4) - 2);
      const bytes = Buffer.from(source.dataBase64, 'base64');
      const info = readPictureInfo(bytes);
      if (info === null) throw ApiError.badRequest('Only PNG, JPEG and WebP pictures can be used.');
      return { bytes, info, name: source.name ?? '' };
    });
  }

  /**
   * Saves the given pictures of `draft`. They and the result are one family, so the first source decides it: a saved
   * picture brings its own, a given one starts one.
   */
  private async saveSources(draft: Draft): Promise<{ request: RunRequest; saved: string[] }> {
    const sourceIds: string[] = [];
    const saved: string[] = [];
    let familyId = draft.variationOf?.familyId ?? null;
    try {
      for (const source of draft.sources) {
        if (typeof source === 'string') {
          familyId ??= this.store.get(source)?.familyId ?? null;
          sourceIds.push(source);
          continue;
        }
        const dot = source.name.lastIndexOf('.');
        const image = await this.store.add(
          {
            ...(familyId === null ? {} : { familyId }),
            parentId: null,
            kind: 'import',
            prompt: '',
            leaveOut: '',
            width: source.info.width,
            height: source.info.height,
            seed: null,
            steps: null,
            speed: null,
            model: null,
            sourceIds: [],
            elapsedMs: null,
            mimeType: source.info.mimeType,
            title: dot > 0 ? source.name.slice(0, dot) : source.name,
            pending: true,
          },
          source.bytes,
        );
        saved.push(image.id);
        familyId ??= image.familyId;
        sourceIds.push(image.id);
      }
    } catch (error) {
      await this.store.discard(saved);
      throw ApiError.internal(`The picture could not be saved: ${errorText(error)}`);
    }
    const parentId = draft.variationOf?.id ?? sourceIds[0] ?? null;
    return { request: { ...draft.request, sourceIds, parentId, familyId }, saved };
  }

  private newJob(request: RunRequest): ImageJob {
    const totalSteps = IMAGE_STEPS[request.task][request.speed];
    return {
      id: randomUUID(),
      task: request.task,
      kind: request.kind,
      status: 'waiting',
      prompt: request.prompt,
      leaveOut: request.leaveOut,
      speed: request.speed,
      seed: request.seed,
      width: request.width,
      height: request.height,
      ...(request.autoSize ? { autoSize: true } : {}),
      ...(request.rewritePrompt !== undefined ? { rewritePrompt: request.rewritePrompt } : {}),
      ...(request.targetResolution !== undefined ? { targetResolution: request.targetResolution } : {}),
      sourceIds: request.sourceIds,
      parentId: request.parentId,
      familyId: request.familyId,
      step: 0,
      totalSteps,
      preview: null,
      queuedAt: this.now(),
      startedAt: null,
      stepStartedAt: null,
      estimateMs: this.estimate(request, totalSteps),
    };
  }

  private estimate(request: RunRequest, steps: number): number | null {
    return this.timings.estimate({ ...request, steps, sources: request.sourceIds.length });
  }

  /** Draws the runs of the line one by one, until it is empty. */
  private draw(): void {
    this.drawing ??= (async () => {
      for (let run = this.runs[0]; run !== undefined; run = this.runs[0]) await this.drawOne(run);
      this.drawing = null;
    })();
  }

  private async drawOne(run: Run): Promise<void> {
    const { request, job } = run;
    const { signal } = run.controller;
    try {
      const endpoint = await this.endpointOrThrow().catch((error: unknown) => {
        throw new ImageRunError('engine_off', errorText(error));
      });
      const images = await Promise.all(
        request.sourceIds.map(async (id) => {
          const source = await this.store.read(id, 'full');
          if (source === null) throw new ImageRunError('source_missing', SOURCE_GONE);
          return source.bytes;
        }),
      );
      const picture = await drawPicture(
        endpoint,
        {
          task: request.task,
          model: IMAGE_MODEL_NAMES[request.task],
          prompt: request.prompt,
          ...(request.leaveOut !== '' ? { negativePrompt: request.leaveOut } : {}),
          ...(request.sendSize ? { size: { width: request.width, height: request.height } } : {}),
          ...(request.autoSize ? { autoSize: true } : {}),
          ...(request.rewritePrompt !== undefined ? { rewritePrompt: request.rewritePrompt } : {}),
          ...(request.targetResolution !== undefined ? { targetResolution: request.targetResolution } : {}),
          speed: request.speed,
          seed: request.seed,
          images,
        },
        { signal, onProgress: (progress) => this.onProgress(run, progress) },
      );
      const image = await this.store
        .add(
          {
            id: job.id,
            ...(request.familyId === null ? {} : { familyId: request.familyId }),
            parentId: request.parentId,
            kind: request.kind,
            prompt: request.prompt,
            rewrittenPrompt: picture.rewrittenPrompt ?? null,
            leaveOut: request.leaveOut,
            width: picture.width,
            height: picture.height,
            seed: picture.seed,
            steps: picture.steps,
            speed: request.speed,
            model: IMAGE_MODEL_NAMES[request.task],
            sourceIds: request.sourceIds,
            elapsedMs: job.startedAt === null ? null : Math.max(0, this.now() - job.startedAt),
            mimeType: 'image/png',
            title: request.prompt,
          },
          picture.png,
          picture.thumbnail,
        )
        .catch((error: unknown) => {
          throw new ImageRunError('save_failed', `The picture could not be saved: ${errorText(error)}`);
        });
      if (signal.aborted) {
        await this.store.discard([image.id]);
        return;
      }
      // From here a Stop comes too late: the picture is saved.
      this.runs = this.runs.filter((item) => item !== run);
      if (this.tally !== null) this.tally.saved += 1;
      this.lineMoved();
      if (picture.timings !== null) {
        this.timings.add({ ...request, ...picture, sources: request.sourceIds.length }, picture.timings);
        if (picture.timings.rewriteMs !== undefined) {
          this.timings.addRewrite(request.task, picture.timings.rewriteMs);
        }
        for (const { request: next, job: waiting } of this.runs) {
          waiting.estimateMs = this.estimate(next, waiting.totalSteps);
        }
      }
      this.emit({ images: true, timings: picture.timings !== null });
      // Neither loss is one a person sees: the next start marks a used picture again, and the next run measures again.
      await this.store.keep(request.sourceIds).catch(() => {});
      if (picture.timings !== null) {
        const path = join(this.store.hidden, TIMINGS_FILE);
        await this.store.writeWhole([[path, this.timings.toJson()]]).catch(() => {});
      }
    } catch (error) {
      if (signal.aborted) return;
      const code = error instanceof ImageRunError ? error.code : 'image_generation_failed';
      this.fail(run, code, errorText(error));
    }
  }

  private onProgress(run: Run, progress: DrawProgress): void {
    const { job } = run;
    if (run.controller.signal.aborted) return;
    if (progress.type === 'status') {
      if (progress.rewrittenPrompt !== undefined) {
        job.rewrittenPrompt = progress.rewrittenPrompt;
      }
      if (progress.status === 'encoding') {
        job.status = 'drawing';
        job.startedAt = this.now();
        job.stepStartedAt = null;
        job.step = 0;
        job.preview = null;
        if (
          progress.width !== undefined &&
          progress.height !== undefined &&
          Number.isSafeInteger(progress.width) &&
          Number.isSafeInteger(progress.height) &&
          progress.width >= 32 &&
          progress.width <= MAX_SIDE &&
          progress.height >= 32 &&
          progress.height <= MAX_SIDE
        ) {
          job.width = progress.width;
          job.height = progress.height;
          job.estimateMs = this.estimate(
            { ...run.request, width: progress.width, height: progress.height },
            job.totalSteps,
          );
        }
      } else {
        job.status = progress.status;
      }
    } else {
      const now = this.now();
      const isLast = progress.step === progress.totalSteps;
      job.status = isLast ? 'finishing' : 'drawing';
      job.step = progress.step;
      job.totalSteps = progress.totalSteps;
      job.startedAt ??= now;
      job.stepStartedAt = isLast ? null : now;
      job.preview = progress.preview ?? job.preview;
    }
    this.emit();
  }

  /** Tells the end of the line. A run whose pictures are being checked still belongs to it. */
  private lineMoved(): void {
    const { tally } = this;
    if (tally === null || this.closed || this.runs.length > 0 || this.entering > 0) return;
    this.tally = null;
    if (tally.saved + tally.failed > 0) this.onEnded?.(tally);
  }

  private fail(run: Run, code: string, message: string): void {
    this.runs = this.runs.filter((item) => item !== run);
    if (this.tally !== null) this.tally.failed += 1;
    this.lineMoved();
    const failure: ImageFailure = {
      id: randomUUID(),
      job: { ...run.job, preview: null },
      code,
      message,
      at: this.now(),
    };
    this.failed.unshift({ request: run.request, failure });
    const dropped = this.failed.splice(MAX_FAILURES);
    this.emit();
    void this.dropUnused(dropped.flatMap((item) => item.request.sourceIds));
  }

  /** Removes the given pictures among `ids` that no picture, run or failure uses. */
  private async dropUnused(ids: readonly string[]): Promise<void> {
    const used = new Set([
      ...[...this.runs, ...this.failed].flatMap((item) => item.request.sourceIds),
      ...this.store.list().flatMap((image) => image.sourceIds),
    ]);
    const unused = ids.filter((id) => this.store.get(id)?.pending === true && !used.has(id));
    if (unused.length === 0) return;
    await this.store.discard(unused);
    this.emit({ images: true });
  }

  private async trash(ids: readonly string[]): Promise<{ ok: true }> {
    const used = new Set(this.runs.flatMap(({ request }) => [...request.sourceIds, request.parentId]));
    if (ids.some((id) => used.has(id))) {
      throw ApiError.conflict('A picture in the line uses this one. Stop it first, then delete.');
    }
    try {
      for (const id of ids) await this.store.trash(id);
    } catch (error) {
      throw ApiError.internal(`The picture could not be moved to the Trash: ${errorText(error)}`);
    } finally {
      this.emit({ images: true });
    }
    return { ok: true };
  }

  private async partState(
    slug: string,
    part: CatalogPart,
    effectiveFiles: ImageFiles,
    allFiles: ImageFiles,
  ): Promise<ImagePart> {
    const roles = partRoles(part);
    // Directory-backed safetensors PE-I2I checkpoints embed vision weights inside the directory
    // and have no separate GGUF `promptRewriterEditProjector`, matching `hasPromptRewriter`.
    const editRewriter = effectiveFiles.promptRewriterEdit;
    const isDirectoryEditRewriter = editRewriter !== undefined && !editRewriter.toLowerCase().endsWith('.gguf');
    const activeRoles = isDirectoryEditRewriter
      ? roles.filter((role) => role !== 'promptRewriterEditProjector')
      : roles;
    const paths = activeRoles.map((role) => ({ role, path: effectiveFiles[role] }));
    const folders = new Set(
      paths.map(({ role, path }) => {
        if (path === undefined) return null;
        const isDirectoryRole =
          (role === 'promptRewriterCreate' || role === 'promptRewriterEdit') && !path.toLowerCase().endsWith('.gguf');
        return isDirectoryRole ? this.modelsFolderOfDir(path) : this.modelsFolderOf(path);
      }),
    );
    const [rawFolder] = folders;
    const folder = folders.size === 1 && rawFolder !== undefined ? rawFolder : null;
    const present = paths.every(({ path }) => path !== undefined);
    const deletable =
      present && folder !== null
        ? part.optional === true
          ? !(await this.folderHasForeignImageAssets(folder, new Set(roles), allFiles))
          : true
        : false;
    return {
      slug,
      repo: part.hfRepo,
      label: part.label,
      sizeBytes: part.sizeBytes,
      present,
      folder,
      deletable,
      tasks: [...part.tasks],
      optional: Boolean(part.optional),
    };
  }

  /**
   * Whether `folder` under `modelsDir` holds any image asset belonging to a role outside `ownRoles`
   * (including incomplete parts whose files were not all present). Fails closed on unexpected I/O errors.
   */
  private async folderHasForeignImageAssets(
    folder: string,
    ownRoles: ReadonlySet<ImageFileRole>,
    allFiles: ImageFiles,
  ): Promise<boolean> {
    for (const [role, filePath] of Object.entries(allFiles) as [ImageFileRole, string | undefined][]) {
      if (filePath === undefined || ownRoles.has(role)) continue;
      if (this.modelsFolderOf(filePath) === folder || relative(this.modelsDir, filePath) === folder) {
        return true;
      }
    }

    const isForeignFile = (name: string, parentDirName: string): boolean => {
      const lower = name.toLowerCase();
      const role: ImageFileRole | undefined = isProjectorFilename(name)
        ? lower.includes('pe-i2i')
          ? 'promptRewriterEditProjector'
          : 'visionProjector'
        : imageFileRole(name);
      if (role !== undefined && !ownRoles.has(role)) return true;
      if (parentDirName === 'vae' && lower === 'diffusion_pytorch_model.safetensors' && !ownRoles.has('vae')) {
        return true;
      }
      if (
        (parentDirName === 'tokenizer' || parentDirName === 'processor') &&
        (lower === 'tokenizer.json' || lower === 'vocab.json' || lower === 'merges.txt') &&
        !ownRoles.has('tokenizer')
      ) {
        return true;
      }
      return false;
    };

    const walk = async (dir: string, parentDirName: string, depth: number): Promise<boolean> => {
      let entries;
      try {
        entries = await readdir(dir, { withFileTypes: true });
      } catch (error) {
        const code = (error as NodeJS.ErrnoException | null | undefined)?.code;
        if (code === 'ENOENT' || code === 'ENOTDIR') return false;
        return true;
      }
      for (const entry of entries) {
        if (entry.name.startsWith('.')) continue;
        const fullPath = join(dir, entry.name);
        if (entry.isDirectory()) {
          if (depth < MAX_FOLDER_SCAN_DEPTH && (await walk(fullPath, entry.name.toLowerCase(), depth + 1))) {
            return true;
          }
          continue;
        }
        if (entry.isSymbolicLink()) {
          try {
            const info = await stat(fullPath);
            if (info.isDirectory()) {
              if (depth < MAX_FOLDER_SCAN_DEPTH && (await walk(fullPath, entry.name.toLowerCase(), depth + 1))) {
                return true;
              }
            } else if (info.isFile() && isForeignFile(entry.name, parentDirName)) {
              return true;
            }
          } catch (error) {
            const code = (error as NodeJS.ErrnoException | null | undefined)?.code;
            if (code !== 'ENOENT' && code !== 'ENOTDIR') return true;
          }
          continue;
        }
        if (entry.isFile() && isForeignFile(entry.name, parentDirName)) {
          return true;
        }
      }
      return false;
    };

    return walk(join(this.modelsDir, folder), folder.toLowerCase(), 0);
  }

  /** The folder directly in the models folder that holds file `path`; null for a file beside the folders. */
  private modelsFolderOf(path: string): string | null {
    const parts = relative(this.modelsDir, path).split(sep);
    return parts.length > 1 ? parts[0]! : null;
  }

  /** The folder directly in the models folder that holds directory `dirPath` (including `dirPath` itself). */
  private modelsFolderOfDir(dirPath: string): string | null {
    const rel = relative(this.modelsDir, dirPath);
    if (rel === '' || rel === '.' || rel.startsWith('..')) return null;
    const first = rel.split(sep)[0];
    return first && first !== '.' && first !== '..' ? first : null;
  }

  private line(): { jobs: ImageJob[]; failures: ImageFailure[] } {
    return {
      jobs: this.runs.map(({ job }) => ({ ...job })),
      failures: this.failed.map(({ failure }) => failure),
    };
  }

  private event(extra: { images?: boolean; timings?: boolean }): ImagesEvent {
    return {
      ...this.line(),
      ...(extra.images === true ? { images: this.store.list() } : {}),
      ...(extra.timings === true ? { timings: this.timings.all() } : {}),
    };
  }

  private emit(extra: { images?: boolean; timings?: boolean } = {}): void {
    if (this.listeners.size === 0) return;
    const event = this.event(extra);
    for (const listener of this.listeners) this.send(listener, event);
  }

  private send(listener: (event: ImagesEvent) => void, event: ImagesEvent): void {
    try {
      listener(event);
    } catch {
      // A broken listener must not stop the run or the other listeners.
    }
  }
}
