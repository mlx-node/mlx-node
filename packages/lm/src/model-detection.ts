/** Shared filesystem-only model detection for inference and control-panel discovery. */
import { closeSync, constants, fstatSync, openSync, readFileSync, statSync } from 'node:fs';
import { open, realpath, stat } from 'node:fs/promises';
import { dirname, extname, isAbsolute, join, relative, sep } from 'node:path';

import { MODEL_FAMILY_DATA, matchFamily, type ModelType } from './family-data.js';
import {
  readGgufArchitecture,
  readGgufDiscoveryMetadata,
  readGgufDiscoveryMetadataSync,
  type GgufDiscoveryMetadata,
} from './gguf-metadata.js';

export {
  readGgufArchitecture,
  readGgufDiscoveryMetadata,
  readGgufDiscoveryMetadataSync,
  type GgufDiscoveryMetadata,
} from './gguf-metadata.js';

const MAX_TOKENIZER_CONFIG_BYTES = 16 * 1024 * 1024;
const MAX_CHAT_TEMPLATE_BYTES = 1024 * 1024;

async function readRegularTextFile(path: string, maxBytes: number): Promise<string | undefined> {
  try {
    const file = await open(path, constants.O_RDONLY | constants.O_NONBLOCK);
    try {
      const info = await file.stat();
      if (!info.isFile() || info.size > maxBytes) return undefined;
      return await file.readFile('utf8');
    } finally {
      await file.close();
    }
  } catch {
    return undefined;
  }
}

function readRegularTextFileSync(path: string, maxBytes: number): string | undefined {
  let fd: number | undefined;
  try {
    fd = openSync(path, constants.O_RDONLY | constants.O_NONBLOCK);
    const info = fstatSync(fd);
    if (!info.isFile() || info.size > maxBytes) return undefined;
    return readFileSync(fd, 'utf8');
  } catch {
    return undefined;
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd);
      } catch {
        /* best-effort close */
      }
    }
  }
}

function extractChatTemplateFromTokenizerConfig(content: string | undefined): string | undefined {
  if (content === undefined) return undefined;
  try {
    const parsed = JSON.parse(content) as { chat_template?: unknown };
    return typeof parsed?.chat_template === 'string' ? parsed.chat_template : undefined;
  } catch {
    return undefined;
  }
}

async function hasRegularFile(path: string): Promise<boolean> {
  try {
    return (await stat(path)).isFile();
  } catch {
    return false;
  }
}

async function readChatTemplateInDir(dir: string): Promise<string | undefined> {
  const fromConfig = extractChatTemplateFromTokenizerConfig(
    await readRegularTextFile(join(dir, 'tokenizer_config.json'), MAX_TOKENIZER_CONFIG_BYTES),
  );
  if (fromConfig !== undefined) return fromConfig;
  return await readRegularTextFile(join(dir, 'chat_template.jinja'), MAX_CHAT_TEMPLATE_BYTES);
}

function readChatTemplateInDirSync(dir: string): string | undefined {
  const fromConfig = extractChatTemplateFromTokenizerConfig(
    readRegularTextFileSync(join(dir, 'tokenizer_config.json'), MAX_TOKENIZER_CONFIG_BYTES),
  );
  if (fromConfig !== undefined) return fromConfig;
  return readRegularTextFileSync(join(dir, 'chat_template.jinja'), MAX_CHAT_TEMPLATE_BYTES);
}

/**
 * Read a checkpoint directory's Jinja chat template using the exact same
 * directory precedence as native `load_qwen4_tokenizer` and
 * `Qwen3Tokenizer::load_chat_template`:
 * - When root `tokenizer.json` is absent and `tokenizer-compat/tokenizer.json`
 *   exists (e.g. `RadixArk/Qwen4-35B-A3B-NVFP4`), resolve `tokenizer-compat/`
 *   first (`tokenizer_config.json` -> `chat_template.jinja`), then fall back
 *   to the model root.
 * - Otherwise, resolve the model root first, then `tokenizer-compat/`.
 */
export async function readDirectoryChatTemplate(modelDir: string): Promise<string | undefined> {
  const compatDir = join(modelDir, 'tokenizer-compat');
  const useCompatFirst =
    !(await hasRegularFile(join(modelDir, 'tokenizer.json'))) &&
    (await hasRegularFile(join(compatDir, 'tokenizer.json')));
  const dirs = useCompatFirst ? [compatDir, modelDir] : [modelDir, compatDir];
  for (const dir of dirs) {
    const template = await readChatTemplateInDir(dir);
    if (template !== undefined) return template;
  }
  return undefined;
}

/** Synchronous counterpart of {@link readDirectoryChatTemplate}. */
export function readDirectoryChatTemplateSync(modelDir: string): string | undefined {
  const compatDir = join(modelDir, 'tokenizer-compat');
  const useCompatFirst =
    !hasRegularFileSync(join(modelDir, 'tokenizer.json')) && hasRegularFileSync(join(compatDir, 'tokenizer.json'));
  const dirs = useCompatFirst ? [compatDir, modelDir] : [modelDir, compatDir];
  for (const dir of dirs) {
    const template = readChatTemplateInDirSync(dir);
    if (template !== undefined) return template;
  }
  return undefined;
}

function hasRegularFileSync(path: string): boolean {
  try {
    return statSync(path).isFile();
  } catch {
    return false;
  }
}

/**
 * Read a checkpoint's Jinja chat template synchronously from either a model
 * directory or a `.gguf` file. Mirrors native `gguf_plan.rs` +
 * `write_embedded_gpt2_tokenizer`: when a GGUF carries embedded GPT-2
 * tokenizer metadata + `tokenizer.chat_template` and no sidecar
 * `tokenizer.json` exists, the embedded template overwrites sidecars at load
 * time and takes precedence here too. Returns `undefined` when unavailable.
 */
export function readModelChatTemplateSync(modelPath: string): string | undefined {
  if (extname(modelPath).toLowerCase() === '.gguf') {
    const sidecarDir = dirname(modelPath);
    let ggufMetadata: GgufDiscoveryMetadata | undefined;
    try {
      ggufMetadata = readGgufDiscoveryMetadataSync(modelPath);
    } catch {
      ggufMetadata = undefined;
    }
    if (ggufMetadata?.architecture === 'qwen4exp') {
      // Native `Qwen4ExpModel::load` (`qwen4_exp/gguf.rs::assets_in`) always
      // builds its tokenizer and chat template strictly from embedded GGUF
      // metadata and ignores adjacent tokenizer sidecars.
      return ggufMetadata.hasEmbeddedGpt2Tokenizer === true ? ggufMetadata.chatTemplate : undefined;
    }
    if (
      ggufMetadata?.hasEmbeddedGpt2Tokenizer === true &&
      ggufMetadata.chatTemplate !== undefined &&
      !hasRegularFileSync(join(sidecarDir, 'tokenizer.json'))
    ) {
      return ggufMetadata.chatTemplate;
    }
    return readDirectoryChatTemplateSync(sidecarDir);
  }
  return readDirectoryChatTemplateSync(modelPath);
}

const GGUF_ARCHITECTURE_MODEL_TYPES = new Map<string, ModelType>(
  MODEL_FAMILY_DATA.flatMap((row) =>
    'ggufArchitectures' in row ? row.ggufArchitectures.map((architecture) => [architecture, row.id] as const) : [],
  ),
);

/** The family whose `ggufArchitectures` holds a GGUF header's `general.architecture`, or undefined. */
export function ggufArchitectureModelType(architecture: string): ModelType | undefined {
  return GGUF_ARCHITECTURE_MODEL_TYPES.get(architecture);
}

/**
 * The family whose native direct-GGUF loader accepts a GGUF header described
 * by `metadata`, or `undefined`.
 *
 * Mirrors native `is_qwen3_dense_main_gguf` (`crates/mlx-core/src/utils/gguf.rs`):
 * older Qwen3.5 hybrid (and MoE) checkpoints can carry `general.architecture = "qwen3"`
 * with hybrid/MoE metadata or tensors and are rejected by the dense Qwen3 loader.
 */
export function ggufHeaderModelType(
  metadata: Pick<GgufDiscoveryMetadata, 'architecture' | 'isQwen3NonDense'>,
): ModelType | undefined {
  const modelType = ggufArchitectureModelType(metadata.architecture);
  if (modelType === 'qwen3' && metadata.isQwen3NonDense === true) return undefined;
  return modelType;
}

async function readJsonConfigFile(filePath: string): Promise<unknown> {
  const file = await open(filePath, constants.O_RDONLY | constants.O_NONBLOCK);
  try {
    if (!(await file.stat()).isFile()) throw new Error('Model config must be a regular file');
    return JSON.parse(await file.readFile('utf8'));
  } finally {
    await file.close();
  }
}

async function readModelConfigWithSource(
  modelDir: string,
  allowParamsFallback: boolean,
): Promise<{ config: unknown; source: 'config.json' | 'params.json' }> {
  try {
    return { config: await readJsonConfigFile(join(modelDir, 'config.json')), source: 'config.json' };
  } catch (configError) {
    if (!allowParamsFallback || (configError as NodeJS.ErrnoException).code !== 'ENOENT') {
      throw configError;
    }
    try {
      return { config: await readJsonConfigFile(join(modelDir, 'params.json')), source: 'params.json' };
    } catch (paramsError) {
      if ((paramsError as NodeJS.ErrnoException).code === 'ENOENT') {
        throw configError;
      }
      throw paramsError;
    }
  }
}

export async function readModelConfig(modelDir: string): Promise<unknown> {
  return (await readModelConfigWithSource(modelDir, true)).config;
}

async function detectDecisionSidecar(sidecarDir: string, allowClef: boolean): Promise<'clef' | 'clairic' | undefined> {
  const checkSidecar = async (name: string, label: string): Promise<boolean> => {
    try {
      if (!(await stat(join(sidecarDir, name))).isFile()) {
        throw new Error(`Invalid ${label} checkpoint: ${name} must be a regular file`);
      }
      return true;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return false;
      throw error;
    }
  };
  const [clefAssets, clairicAssets] = await Promise.all([
    allowClef
      ? Promise.all(['joint_head_config.json', 'joint_head.safetensors'].map((name) => checkSidecar(name, 'CLEF')))
      : Promise.resolve([false, false]),
    Promise.all(['clair_head_config.json', 'clair_head.safetensors'].map((name) => checkSidecar(name, 'Clairic'))),
  ]);
  const hasAnyClef = clefAssets.some(Boolean);
  const hasAnyClairic = clairicAssets.some(Boolean);
  if (hasAnyClef && hasAnyClairic) {
    throw new Error('Ambiguous checkpoint: both CLEF and Clairic head assets found');
  }
  if (hasAnyClef) {
    if (!clefAssets.every(Boolean)) {
      throw new Error('Incomplete CLEF checkpoint: both joint head assets are required');
    }
    return 'clef';
  }
  if (hasAnyClairic) {
    if (!clairicAssets.every(Boolean)) {
      throw new Error(
        'Incomplete Clairic checkpoint: both clair_head_config.json and clair_head.safetensors are required',
      );
    }
    return 'clairic';
  }
  return undefined;
}

function isSameOrAncestorPath(dir: string, target: string): boolean {
  const rel = relative(dir, target);
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel));
}

export interface Clef2SidecarOptions {
  /** Whether logical parent `dirname(dirname(ggufPath))` may be searched. Default: `true`. */
  allowLogicalParent?: boolean;
  /**
   * Optional canonical discovery root (`realpath(modelsDir)`). Parent candidates
   * (logical or canonical) that equal or ascend above this root are skipped so
   * discovery never leaks outside a model folder into `modelsDir` or its ancestors.
   */
  boundaryRootReal?: string;
  /** Pre-resolved `realpath(ggufPath)` when already computed by the caller. */
  canonicalPath?: string;
  /** When true, inspect only logical sibling/parent candidates (used before canonical fallback). */
  logicalOnly?: boolean;
  /** When true, ignore Clairic heads until the GGUF header architecture is known to be `qwen4exp`. */
  ignoreClairic?: boolean;
}

/**
 * Resolve the Clef-2 sidecar directory (`config.json` + `joint_head*`) for a `.gguf`
 * file using the exact same order as Rust `qwen4_exp::clef::sidecar_dir`:
 *   1. Logical sibling (`dirname(ggufPath)`)
 *   2. Logical parent (`dirname(dirname(ggufPath))`, bounded during discovery)
 *   3. Canonical sibling (`dirname(canonical)`)
 *   4. Canonical parent (`dirname(dirname(canonical))`, bounded during discovery)
 *
 * Returns the sidecar directory when valid Clef-2 sidecars (`qwen4_exp` `config.json`
 * + both `joint_head*` files) are found, or `undefined` when none of the candidate
 * directories hold Clef-2 sidecars. Throws on incomplete/ambiguous CLEF head assets,
 * a CLEF head missing `config.json`, or (unless `ignoreClairic` is set) a Clairic
 * head placed beside a Qwen4 GGUF.
 */
export async function resolveClef2SidecarDir(
  ggufPath: string,
  options?: Clef2SidecarOptions,
): Promise<string | undefined> {
  const logicalSibling = dirname(ggufPath);
  const logicalParent = dirname(logicalSibling);

  const candidates: Array<{ dir: string; isSibling: boolean }> = [{ dir: logicalSibling, isSibling: true }];
  if (options?.allowLogicalParent !== false && logicalParent !== logicalSibling) {
    candidates.push({ dir: logicalParent, isSibling: false });
  }
  if (!options?.logicalOnly) {
    const canonical = options?.canonicalPath ?? (await realpath(ggufPath).catch(() => undefined));
    const canonicalSibling = canonical !== undefined ? dirname(canonical) : undefined;
    const canonicalParent = canonicalSibling !== undefined ? dirname(canonicalSibling) : undefined;
    if (canonicalSibling !== undefined) {
      candidates.push({ dir: canonicalSibling, isSibling: true });
    }
    if (canonicalParent !== undefined && canonicalParent !== canonicalSibling) {
      candidates.push({ dir: canonicalParent, isSibling: false });
    }
  }

  const boundary = options?.boundaryRootReal;
  const seen = new Set<string>();
  for (const { dir, isSibling } of candidates) {
    const dirReal = await realpath(dir).catch(() => dir);
    if (!isSibling && boundary !== undefined && isSameOrAncestorPath(dirReal, boundary)) {
      continue;
    }
    if (seen.has(dirReal)) continue;
    seen.add(dirReal);

    const promoted = await detectDecisionSidecar(dir, true);
    if (promoted === 'clairic') {
      if (isSibling && !options?.ignoreClairic) {
        throw new Error('Clairic requires a Qwen3.5 backbone');
      }
      continue;
    }
    if (promoted === 'clef') {
      let config: unknown;
      try {
        config = await readModelConfig(dir);
      } catch (err) {
        if ((err as NodeJS.ErrnoException).code === 'ENOENT') {
          throw new Error('Clef-2 GGUF requires a sibling config.json');
        }
        throw err;
      }
      if (matchFamily(dir, config) === 'qwen4_exp') {
        return dir;
      }
      continue;
    }
    // No decision head in `dir`. If `dir` carries a `qwen4_exp` config.json
    // without joint head assets, stop here instead of falling through to
    // canonical external sidecars, matching Rust `qwen4_exp::clef::sidecar_dir`.
    try {
      const config = await readModelConfig(dir);
      if (matchFamily(dir, config) === 'qwen4_exp') {
        return undefined;
      }
    } catch {
      // Missing or unrelated config.json — keep searching remaining candidates.
    }
  }
  return undefined;
}

/** The loader can supply its native header validator without changing family selection. */
export async function detectModelType(
  modelPath: string,
  readArchitecture?: (path: string) => string | Promise<string>,
  clef2SidecarOptions?: Clef2SidecarOptions,
): Promise<ModelType> {
  const isGguf = extname(modelPath).toLowerCase() === '.gguf';
  const sidecarDir = isGguf ? dirname(modelPath) : modelPath;
  // A sibling config.json stays authoritative: discovery cross-checks it
  // against the GGUF header and rejects files that disagree. Directory loads
  // also fall back to Mistral-native `params.json` when `config.json` is
  // absent. The header is only consulted when no config exists (bare GGUF
  // loads, staged clef decision checkpoints reconstruct their own sidecars
  // anyway).
  let loaded: { config: unknown; source: 'config.json' | 'params.json' };
  try {
    loaded = await readModelConfigWithSource(sidecarDir, !isGguf);
  } catch (error) {
    if (isGguf && (error as NodeJS.ErrnoException).code === 'ENOENT') {
      let metadata: Pick<GgufDiscoveryMetadata, 'architecture' | 'isQwen3NonDense'>;
      if (readArchitecture === undefined || readArchitecture === readGgufArchitecture) {
        metadata = await readGgufDiscoveryMetadata(modelPath);
      } else {
        const architecture = await readArchitecture(modelPath);
        if (architecture === 'qwen3') {
          let isQwen3NonDense: boolean | undefined;
          try {
            isQwen3NonDense = (await readGgufDiscoveryMetadata(modelPath)).isQwen3NonDense;
          } catch (metaError) {
            if ((metaError as NodeJS.ErrnoException).code !== 'ENOENT') throw metaError;
          }
          metadata = { architecture, ...(isQwen3NonDense ? { isQwen3NonDense: true } : {}) };
        } else {
          metadata = { architecture };
        }
      }
      const type = ggufHeaderModelType(metadata);
      if (type === undefined) {
        if (metadata.architecture === 'qwen3' && metadata.isQwen3NonDense) {
          throw new Error(
            `Unsupported non-dense GGUF with general.architecture "qwen3" in ${modelPath}: dense Qwen3 loader rejects Qwen3.5 hybrid and MoE headers`,
          );
        }
        throw new Error(`Unsupported GGUF architecture "${metadata.architecture}" in ${modelPath}`);
      }
      if (type === 'qwen4_exp') {
        const clef2Dir = await resolveClef2SidecarDir(modelPath, clef2SidecarOptions);
        if (clef2Dir !== undefined) return 'clef';
      }
      if (type === 'qwen3_5') {
        const promoted = await detectDecisionSidecar(sidecarDir, false);
        if (promoted) return promoted;
      }
      return type;
    }
    // `cause` preserves the real errno: an EACCES here is "couldn't look",
    // not "not found" — discovery's onEntryFailure distinguishes the two.
    throw new Error(`Cannot detect model type: config.json not found in ${modelPath}`, { cause: error });
  }
  const family =
    loaded.source === 'params.json'
      ? matchFamily(modelPath, loaded.config, { allowNullishDefault: false })
      : matchFamily(modelPath, loaded.config);
  if (family === 'qwen3_5' || family === 'qwen4_exp') {
    const promoted = await detectDecisionSidecar(sidecarDir, family === 'qwen4_exp' || !isGguf);
    if (family === 'qwen4_exp' && promoted === 'clairic') {
      throw new Error('Clairic requires a Qwen3.5 backbone');
    }
    if (promoted) return promoted;
  }
  return family;
}
