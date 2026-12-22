/** The Images page of the Control Panel and its host: what `/api/images/*` and the `images` stream carry. */

export type ImageTask = 'create' | 'edit';
export type ImageSpeed = 'fast' | 'fine';

/** One saved picture. Pictures made from each other share `familyId`, the id of the first one. */
export interface ImageRecord {
  id: string;
  familyId: string;
  /** The picture this one was made from; null for the first of a family. */
  parentId: string | null;
  /** `import` = a picture the user gave; it has no prompt. `variation` = same words as its parent, new seed. */
  kind: 'create' | 'edit' | 'variation' | 'import';
  prompt: string;
  /** Expanded prompt produced by the prompt rewriter, when enabled; null or absent otherwise. */
  rewrittenPrompt?: string | null;
  leaveOut: string;
  width: number;
  height: number;
  seed: number | null;
  steps: number | null;
  speed: ImageSpeed | null;
  model: string | null;
  /** The pictures an edit used, in order (the model sees them as Picture 1, Picture 2, ...). */
  sourceIds: string[];
  createdAt: number;
  /** Wall time of the run without the model load; null for an import. */
  elapsedMs: number | null;
  bytes: number;
  mimeType: 'image/png' | 'image/jpeg' | 'image/webp';
}

export type ImageSourceInput = { imageId: string } | { dataBase64: string; mimeType: string; name?: string };

export interface ImageRunInput {
  prompt: string;
  /** Empty = create from words. One or more = edit, in this order. */
  sources: ImageSourceInput[];
  /** Absent for an edit = same shape as the last source, about 1 megapixel. */
  size?: { width: number; height: number };
  /** Let the prompt rewriter choose the aspect ratio (`size: 'auto'`). Only used when `size` is omitted. */
  autoSize?: boolean;
  speed: ImageSpeed;
  seed?: number;
  /** Optional words for things the picture should leave out. */
  leaveOut?: string;
  /** Expand short prompts with the prompt rewriter when installed. */
  rewritePrompt?: boolean;
  /** Target resolution tier when letting the prompt rewriter choose the aspect ratio. */
  targetResolution?: 1024 | 2048;
  /** Set by Vary: draw `variationOf`'s request again with a new seed. The other fields are ignored then. */
  variationOf?: string;
}

/** A run that waits or draws. The first one in `jobs` is the one that runs. */
export interface ImageJob {
  id: string;
  task: ImageTask;
  kind: 'create' | 'edit' | 'variation';
  status: 'waiting' | 'loading' | 'rewriting' | 'drawing' | 'finishing';
  prompt: string;
  /** Expanded prompt produced by the prompt rewriter, when enabled; null or absent otherwise. */
  rewrittenPrompt?: string | null;
  leaveOut: string;
  speed: ImageSpeed;
  seed: number | null;
  width: number;
  height: number;
  /** True when the prompt rewriter picks the output aspect ratio (`size: 'auto'`). */
  autoSize?: boolean;
  /** Explicit prompt rewriter preference requested for this run, when set. */
  rewritePrompt?: boolean;
  /** Target resolution tier requested for Auto shape, when set. */
  targetResolution?: 1024 | 2048;
  /** Ids of saved pictures; given pictures are saved as imports when the run is accepted. */
  sourceIds: string[];
  parentId: string | null;
  familyId: string | null;
  step: number;
  totalSteps: number;
  preview: { dataUrl: string; width: number; height: number } | null;
  queuedAt: number;
  startedAt: number | null;
  /** When the step that now runs started. */
  stepStartedAt: number | null;
  /** The estimate of the drawing time, without a model load; null with no earlier run to go by. */
  estimateMs: number | null;
}

/** A run that failed. It stays until it is drawn again or dismissed. */
export interface ImageFailure {
  id: string;
  job: ImageJob;
  code: string;
  message: string;
  at: number;
}

/** One download of an image model part: a repository that installs to its own folder. */
export interface ImagePart {
  slug: string; // folder and download id, as in POST /api/downloads { slug }
  repo: string;
  label: string; // 'Qwen-Image-2.1', 'Text encoder', ...
  sizeBytes: number;
  present: boolean;
  /**
   * The folder that holds its files, for `DELETE /api/models/:folder`. Not `slug` when a person put the files there by
   * hand, and other parts can be in it then too. Null: the files are not there, or not in one folder.
   */
  folder: string | null;
  /**
   * Whether this part can be deleted on its own without removing another part's files
   * (including incomplete parts sharing the same directory).
   */
  deletable?: boolean;
  tasks: ImageTask[];
  /** True for optional enhancements (such as prompt rewriters) not required to run the base model. */
  optional?: boolean;
}

export interface ImageModelState {
  task: ImageTask;
  name: string;
  ready: boolean; // every file is on disk (from any folder)
  loaded: boolean; // resident in the engine now
  missing: string[]; // slugs of the parts to download
  /** Whether a usable prompt rewriter for this task is present on disk. */
  promptRewriterReady?: boolean;
}

/** Time = fixedMs + steps * megapixels * msPerMegapixelStep. Measured on this Mac's last runs; null before the first. */
export interface ImageTiming {
  fixedMs: number;
  msPerMegapixelStep: number;
  /** Rolling median prompt rewrite time for this task, when measured. */
  rewriteMs?: number;
}

export interface ImagesState {
  engineRunning: boolean;
  /** This Mac can run the models: macOS on Apple silicon with at least `minMemoryGb`. */
  supported: boolean;
  minMemoryGb: number;
  memoryGb: number;
  models: { create: ImageModelState; edit: ImageModelState };
  parts: ImagePart[];
  timings: Record<ImageTask, Record<ImageSpeed, ImageTiming | null>>;
  /** Newest first, every kind. */
  images: ImageRecord[];
  jobs: ImageJob[];
  failures: ImageFailure[];
  folder: string; // ~/.mlx-node/images
}

/** Pushed on every change. `images` comes only when the saved list changed. */
export interface ImagesEvent {
  jobs: ImageJob[];
  failures: ImageFailure[];
  images?: ImageRecord[];
  timings?: ImagesState['timings'];
}
