/**
 * The image models a models folder holds. Addon-free: the Control Panel and the inference host both read it.
 *
 * A Qwen-Image model is several files from several repositories: its transformer, and the text encoder, the VAE and
 * the tokenizer that both models share. Each file is found by name in any folder of the models folder, at most
 * {@link MAX_DEPTH} folders down, so one download per repository and one hand-made folder both work.
 */
import { readdir, stat } from 'node:fs/promises';
import { dirname, join } from 'node:path';

/** `create` draws from words, `edit` changes or combines pictures. */
export type ImageTask = 'create' | 'edit';

/** `fast` draws with the 4-step Lightning LoRA, `fine` with the full model and guidance. */
export type ImageSpeed = 'fast' | 'fine';

export const IMAGE_MODEL_NAMES = {
  create: 'Qwen-Image-2512',
  edit: 'Qwen-Image-Edit-2511',
} as const satisfies Record<ImageTask, string>;

export type ImageModelName = (typeof IMAGE_MODEL_NAMES)[ImageTask];

/** Denoising steps of a run, by task and speed. */
export const IMAGE_STEPS = {
  create: { fast: 4, fine: 50 },
  edit: { fast: 4, fine: 40 },
} as const satisfies Record<ImageTask, Record<ImageSpeed, number>>;

/** Physical memory in GiB below which neither model can run, even one stage at a time. */
export const IMAGE_MIN_MEMORY_GB = 32;

export const MAX_EDIT_IMAGES = 16;
export const MAX_INPUT_IMAGE_BYTES = 32 * 1024 * 1024;
export const MAX_TOTAL_INPUT_IMAGE_BYTES = 256 * 1024 * 1024;

/** The files an image model loads, by what they are. */
export type ImageFileRole =
  | 'createTransformer'
  | 'createFastLora'
  | 'editTransformer'
  | 'editFastLora'
  | 'textEncoder'
  | 'visionProjector'
  | 'vae'
  | 'tokenizer';

const SHARED_ROLES = ['textEncoder', 'vae', 'tokenizer'] as const;

/** The files each task needs. `fine` runs without the LoRA, but a model is ready only with both speeds. */
export const IMAGE_TASK_ROLES = {
  create: ['createTransformer', 'createFastLora', ...SHARED_ROLES],
  edit: ['editTransformer', 'editFastLora', 'visionProjector', ...SHARED_ROLES],
} as const satisfies Record<ImageTask, readonly ImageFileRole[]>;

/** The path of each file found. `tokenizer` is a folder. */
export type ImageFiles = Partial<Record<ImageFileRole, string>>;

export interface DiscoveredImageModel {
  name: ImageModelName;
  kind: 'image';
  task: ImageTask;
  files: ImageFiles;
}

const MAX_DEPTH = 3;

/** Which file of an image model `name` is, when its name says so. */
export function imageFileRole(name: string): ImageFileRole | undefined {
  const file = name.toLowerCase();
  if (file.endsWith('.gguf')) {
    if (file.startsWith('qwen-image-edit-2511-')) return 'editTransformer';
    if (file.startsWith('qwen-image-2512-')) return 'createTransformer';
    if (file.startsWith('qwen2.5-vl-7b-instruct-')) return 'textEncoder';
    return undefined;
  }
  if (file.endsWith('.safetensors') && file.includes('-lightning-4steps')) {
    if (file.startsWith('qwen-image-edit-2511-')) return 'editFastLora';
    if (file.startsWith('qwen-image-2512-')) return 'createFastLora';
  }
  return undefined;
}

const isProjector = (name: string): boolean =>
  name.toLowerCase().startsWith('mmproj') && name.toLowerCase().endsWith('.gguf');

/** Every file of the two image models under `root`. Files are taken in name order, so the answer is stable. */
export async function findImageFiles(root: string, onFailure?: (error: unknown) => void): Promise<ImageFiles> {
  const found: ImageFiles = {};
  const add = (role: ImageFileRole, path: string): void => {
    found[role] ??= path;
  };
  const isFile = async (path: string): Promise<boolean> => {
    const info = await stat(path);
    return info.isFile() && info.size > 0;
  };

  const visit = async (dir: string, depth: number): Promise<void> => {
    let names: string[];
    try {
      names = (await readdir(dir)).filter((name) => !name.startsWith('.')).sort();
    } catch (error) {
      if (!isAbsent(error)) onFailure?.(error);
      return;
    }
    const here = new Set(names);
    for (const name of names) {
      const path = join(dir, name);
      try {
        const info = await stat(path);
        if (info.isDirectory()) {
          if (depth < MAX_DEPTH) await visit(path, depth + 1);
          continue;
        }
        if (!info.isFile() || info.size === 0) continue;
        const role = imageFileRole(name);
        if (role !== undefined) add(role, path);
        // A projector names no model, so it counts only beside its text encoder. An edit needs both, so an encoder
        // with one goes before an encoder without.
        if (role === 'textEncoder' && found.visionProjector === undefined) {
          const projector = names.find(isProjector);
          if (projector !== undefined && (await isFile(join(dir, projector)))) {
            found.textEncoder = path;
            found.visionProjector = join(dir, projector);
          }
        }
      } catch (error) {
        if (!isAbsent(error)) onFailure?.(error);
      }
    }
    // The VAE and the tokenizer are two subfolders of one Qwen-Image repository.
    if (here.has('vae')) {
      try {
        const weights = join(dir, 'vae', 'diffusion_pytorch_model.safetensors');
        const tokenizer = here.has('tokenizer') ? 'tokenizer' : here.has('processor') ? 'processor' : undefined;
        if (tokenizer !== undefined && (await isFile(weights)) && (await isFile(join(dir, 'vae', 'config.json')))) {
          const folder = join(dir, tokenizer);
          if (await isTokenizer(folder, isFile)) {
            add('vae', weights);
            add('tokenizer', folder);
          }
        }
      } catch (error) {
        if (!isAbsent(error)) onFailure?.(error);
      }
    }
  };
  await visit(root, 0);
  return found;
}

async function isTokenizer(folder: string, isFile: (path: string) => Promise<boolean>): Promise<boolean> {
  const has = (name: string): Promise<boolean> =>
    isFile(join(folder, name)).catch((error: unknown) => {
      if (isAbsent(error)) return false;
      throw error;
    });
  return (await has('tokenizer.json')) || ((await has('vocab.json')) && (await has('merges.txt')));
}

function isAbsent(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException).code;
  return code === 'ENOENT' || code === 'ENOTDIR';
}

/** The roles `task` still needs. */
export function missingImageRoles(task: ImageTask, files: ImageFiles): ImageFileRole[] {
  return IMAGE_TASK_ROLES[task].filter((role) => files[role] === undefined);
}

/** The image models under `root` with every file in place. */
export async function discoverImageModels(
  root: string,
  onFailure?: (error: unknown) => void,
): Promise<DiscoveredImageModel[]> {
  const files = await findImageFiles(root, onFailure);
  const models: DiscoveredImageModel[] = [];
  for (const task of ['create', 'edit'] as const) {
    if (missingImageRoles(task, files).length > 0) continue;
    const own: ImageFiles = {};
    for (const role of IMAGE_TASK_ROLES[task]) own[role] = files[role];
    models.push({ name: IMAGE_MODEL_NAMES[task], kind: 'image', task, files: own });
  }
  return models;
}

/** The VAE config beside its weights. */
export function vaeConfigPath(vae: string): string {
  return join(dirname(vae), 'config.json');
}
