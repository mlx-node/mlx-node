import type {
  QwenImageEditOptions,
  QwenImageGenerateOptions,
  QwenImageResult,
  QwenImageStep,
  RewritePromptOptions,
  RewritePromptResult,
} from '@mlx-node/image';
import { IMAGE_MODEL_NAMES, type ImageModelName, type ImageSpeed, type ImageTask } from '@mlx-node/image/catalog';

import type { PublicModelEntry } from './handler.js';
import { resolveClearCache } from './idle-sweeper.js';

/** A run's progress and stop signal, as `@mlx-node/image` takes them. */
export interface ImageRunControl {
  signal: AbortSignal;
  onStep: (step: QwenImageStep) => void;
}

/** One loaded pipeline: its weights and its schedule are fixed at load. */
export interface ImagePipeline {
  readonly tasks?: readonly ImageTask[];
  generate(options: QwenImageGenerateOptions, run: ImageRunControl): Promise<QwenImageResult>;
  edit(options: QwenImageEditOptions, run: ImageRunControl): Promise<QwenImageResult>;
  dispose(): Promise<void>;
  isModelThreadHealthy?(): boolean;
  modelThreadPanicReason?(): string | null;
}

/** One loaded prompt rewriter (`PE-T2I` for `create` or `PE-I2I` for `edit`). */
export interface ImagePromptRewriter {
  readonly task: ImageTask;
  rewrite(options: RewritePromptOptions): Promise<RewritePromptResult>;
  closeCache?(deadlineMs?: number): Promise<boolean>;
  dispose(): Promise<void>;
}

export interface ResidentPromptRewriter {
  model: ImageModelName;
  task: ImageTask;
  rewriter: ImagePromptRewriter;
  /** Whether the host has enough memory to keep this rewriter resident alongside the diffusion pipeline. */
  coResident: boolean;
  /** On-disk weights path when loaded from a discovered model entry. */
  path?: string;
  /** On-disk vision projector path when loaded for an edit GGUF entry. */
  mmprojPath?: string;
  /** Estimated on-disk weight footprint in bytes, used for dual-slot co-residency planning. */
  weightBytes?: number;
  /** Optional synchronous freshness check verifying discovered files have not changed since load. */
  isFresh?: () => boolean;
}

export interface ResidentImageModel {
  name: ImageModelName;
  tasks: readonly ImageTask[];
  speed: ImageSpeed;
  pipeline: ImagePipeline;
  /** On-disk identity stamp of the vision projector that failed native load, when in create-only fallback. */
  failedProjector?: string;
}

/** Runs that may wait for the one that draws. */
export const MAX_WAITING_IMAGE_RUNS = 4;

export class ImageQueueFullError extends Error {
  constructor() {
    super(`${MAX_WAITING_IMAGE_RUNS} pictures already wait. Try again when one is done.`);
  }
}

/** Whether `name` is a known image model name that can handle `task`. */
export const imageSupportsTask = (name: string, task: ImageTask): boolean => name === IMAGE_MODEL_NAMES[task];

/** All tasks a known image model name supports; empty when `name` is not an image model. */
export const imageTasksOf = (name: string): ImageTask[] =>
  (['create', 'edit'] as const).filter((task) => name === IMAGE_MODEL_NAMES[task]);

/** The primary task of a known image model name; undefined when `name` is not an image model. */
export const imageTaskOf = (name: string): ImageTask | undefined =>
  name === IMAGE_MODEL_NAMES.create ? 'create' : name === IMAGE_MODEL_NAMES.edit ? 'edit' : undefined;

export const imageModelEntry = (
  name: ImageModelName,
  created = 0,
  tasks: readonly ImageTask[] = imageTasksOf(name),
): PublicModelEntry => ({
  id: name,
  object: 'model',
  created,
  owned_by: 'mlx-node',
  modality: 'image',
  task: tasks.length === 1 && tasks[0] === 'edit' ? 'image-to-image' : 'text-to-image',
  capabilities: { tasks: [...tasks] },
});

/** At most one pipeline, up to two prompt rewriters (`create` & `edit`), and one line of runs for them. State changes only in the coordinator's writer slot. */
export class ImageRegistry {
  private current: ResidentImageModel | null = null;
  private readonly promptRewriterSlots = new Map<ImageTask, ResidentPromptRewriter>();
  private tail: Promise<void> = Promise.resolve();
  private entered = 0;

  get resident(): ResidentImageModel | null {
    return this.current;
  }
  /** Most recently registered/used resident prompt rewriter, or `null` when none is loaded. */
  get promptRewriter(): ResidentPromptRewriter | null {
    let latest: ResidentPromptRewriter | null = null;
    for (const entry of this.promptRewriterSlots.values()) latest = entry;
    return latest;
  }
  /** All resident prompt rewriters (at most one per task: `'create'` and `'edit'`), LRU first. */
  get promptRewriters(): readonly ResidentPromptRewriter[] {
    return [...this.promptRewriterSlots.values()];
  }
  get pending(): number {
    return this.entered;
  }
  get queueDepth(): number {
    return Math.max(0, this.entered - 1);
  }
  list(): PublicModelEntry[] {
    return this.current === null ? [] : [imageModelEntry(this.current.name, 0, this.current.tasks)];
  }
  listResidentModels(): { names: string[]; model: ImagePipeline }[] {
    return this.current === null ? [] : [{ names: [this.current.name], model: this.current.pipeline }];
  }
  /**
   * Whether the resident pipeline already serves `name` (and `task` when specified).
   * Unified `Qwen-Image-2.1` has no LoRA difference between `'fast'` and `'fine'`, so one loaded
   * pipeline serves both speeds and both create/edit without reloading.
   */
  holds(name: string, _speed?: ImageSpeed, task?: ImageTask): boolean {
    return this.current?.name === name && (task === undefined || this.current.tasks.includes(task));
  }
  set(next: ResidentImageModel): void {
    if (this.current !== null) throw new Error('An image model is already loaded');
    this.current = next;
  }
  getPromptRewriter(task?: ImageTask): ResidentPromptRewriter | null {
    if (task === undefined) return this.promptRewriter;
    return this.promptRewriterSlots.get(task) ?? null;
  }
  holdsPromptRewriter(name: string, task: ImageTask): boolean {
    return this.promptRewriterSlots.get(task)?.model === name;
  }
  /**
   * Whether a co-resident prompt rewriter for `(name, task)` is already warm and fresh
   * (its on-disk files have not changed since load), allowing callers to bypass the
   * exclusive `withModelLoad` writer lock.
   */
  holdsWarmPromptRewriter(name: string, task: ImageTask): boolean {
    const entry = this.promptRewriterSlots.get(task);
    return entry !== undefined && entry.model === name && entry.coResident && (entry.isFresh?.() ?? true);
  }
  /** Marks `task`'s resident prompt rewriter as most recently used for LRU eviction ordering. */
  touchPromptRewriter(task: ImageTask): void {
    const entry = this.promptRewriterSlots.get(task);
    if (entry === undefined) return;
    this.promptRewriterSlots.delete(task);
    this.promptRewriterSlots.set(task, entry);
  }
  setPromptRewriter(next: ResidentPromptRewriter): void {
    if (this.promptRewriterSlots.has(next.task)) {
      throw new Error(`A prompt rewriter for "${next.task}" is already loaded`);
    }
    this.promptRewriterSlots.set(next.task, next);
  }
  async disposePipeline(): Promise<void> {
    const gone = this.current;
    this.current = null;
    if (gone === null) return;
    await gone.pipeline.dispose();
  }
  async disposePromptRewriter(task?: ImageTask): Promise<void> {
    if (task !== undefined) {
      const gone = this.promptRewriterSlots.get(task);
      if (gone === undefined) return;
      this.promptRewriterSlots.delete(task);
      try {
        await gone.rewriter.dispose();
      } finally {
        resolveClearCache()();
      }
      return;
    }
    const gone = [...this.promptRewriterSlots.values()];
    this.promptRewriterSlots.clear();
    if (gone.length === 0) return;
    let firstError: unknown;
    try {
      for (const entry of gone) {
        try {
          await entry.rewriter.dispose();
        } catch (error) {
          firstError ??= error;
        }
      }
    } finally {
      resolveClearCache()();
    }
    if (firstError !== undefined) throw firstError;
  }
  async disposeAll(): Promise<void> {
    let firstError: unknown;
    try {
      await this.disposePipeline();
    } catch (error) {
      firstError = error;
    }
    try {
      await this.disposePromptRewriter();
    } catch (error) {
      firstError ??= error;
    }
    if (firstError !== undefined) throw firstError;
  }

  /** Take a place in the line; throws when the line is full. `turn` resolves when the runs before it have left. */
  enter(): { waits: boolean; turn(signal: AbortSignal): Promise<void>; leave(): void } {
    if (this.entered > MAX_WAITING_IMAGE_RUNS) throw new ImageQueueFullError();
    const previous = this.tail;
    const waits = this.entered > 0;
    this.entered += 1;
    let finish!: () => void;
    const done = new Promise<void>((resolve) => {
      finish = resolve;
    });
    // A run that leaves early does not let the next one pass the run before it.
    this.tail = previous.then(() => done);
    let left = false;
    return {
      waits,
      async turn(signal) {
        signal.throwIfAborted();
        let abort!: () => void;
        const aborted = new Promise<never>((_, reject) => {
          abort = () => reject(signal.reason as Error);
          signal.addEventListener('abort', abort, { once: true });
        });
        try {
          await Promise.race([previous, aborted]);
          signal.throwIfAborted();
        } finally {
          signal.removeEventListener('abort', abort);
        }
      },
      leave: () => {
        if (left) return;
        left = true;
        this.entered -= 1;
        finish();
      },
    };
  }
}
