import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, expect, it } from 'vite-plus/test';

import { detectModelType } from '../../packages/lm/src/model-detection.js';
import { discoverLocalChatModels } from '../../packages/lm/src/model-discovery.js';

const dirs: string[] = [];
afterEach(async () => {
  await Promise.all(dirs.splice(0).map((d) => rm(d, { recursive: true, force: true })));
});

function ggufStr(text: string): Buffer {
  const bytes = Buffer.from(text);
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length));
  return Buffer.concat([len, bytes]);
}

function ggufU32(value: number): Buffer {
  const buf = Buffer.alloc(4);
  buf.writeUInt32LE(value);
  return buf;
}

function ggufU64(value: number | bigint): Buffer {
  const buf = Buffer.alloc(8);
  buf.writeBigUInt64LE(BigInt(value));
  return buf;
}

function buildGguf(
  entries: Buffer[],
  tensors: ReadonlyArray<{ name: string; dims?: number[]; dtype?: number }> = [],
): Buffer {
  const header = Buffer.concat([Buffer.from('GGUF'), ggufU32(3), ggufU64(tensors.length), ggufU64(entries.length)]);
  const tensorBufs = tensors.map(({ name, dims = [4], dtype = 0 }) =>
    Buffer.concat([ggufStr(name), ggufU32(dims.length), ...dims.map((d) => ggufU64(d)), ggufU32(dtype), ggufU64(0)]),
  );
  return Buffer.concat([header, ...entries, ...tensorBufs]);
}

function kvStr(key: string, value: string): Buffer {
  return Buffer.concat([ggufStr(key), ggufU32(8), ggufStr(value)]);
}

function kvU16(key: string, value: number): Buffer {
  const buf = Buffer.alloc(2);
  buf.writeUInt16LE(value);
  return Buffer.concat([ggufStr(key), ggufU32(2), buf]);
}

function kvU32(key: string, value: number): Buffer {
  return Buffer.concat([ggufStr(key), ggufU32(4), ggufU32(value)]);
}

function kvU32Array(key: string, values: readonly number[]): Buffer {
  return Buffer.concat([ggufStr(key), ggufU32(9), ggufU32(4), ggufU64(values.length), ...values.map(ggufU32)]);
}

function kvBool(key: string, value: boolean): Buffer {
  return Buffer.concat([ggufStr(key), ggufU32(7), Buffer.from([value ? 1 : 0])]);
}

function qwen4Gguf(opts?: {
  embeddingLength?: number;
  inlineVision?: boolean;
  splitCount?: number;
  splitNo?: number;
  ple?: { width: number; layers: number[]; headOffsets: number[]; headVocabSizes: number[] };
  includePerLayerEmbd?: boolean;
}): Buffer {
  const entries = [kvStr('general.architecture', 'qwen4exp')];
  if (opts?.embeddingLength !== undefined) entries.push(kvU32('qwen4exp.embedding_length', opts.embeddingLength));
  if (opts?.splitCount !== undefined) entries.push(kvU16('split.count', opts.splitCount));
  if (opts?.splitNo !== undefined) entries.push(kvU16('split.no', opts.splitNo));
  if (opts?.ple !== undefined) {
    entries.push(
      kvU32('qwen4exp.embedding_length_per_layer_input', opts.ple.width),
      kvU32Array('qwen4exp.ple.layers', opts.ple.layers),
      kvU32Array('qwen4exp.ple.head_offsets', opts.ple.headOffsets),
      kvU32Array('qwen4exp.ple.head_vocab_sizes', opts.ple.headVocabSizes),
    );
  }
  const tensors: Array<{ name: string; dims?: number[]; dtype?: number }> = [];
  if (opts?.inlineVision) tensors.push({ name: 'visual.patch_embed.proj.weight', dims: [1152, 3, 16, 16] });
  if (opts?.includePerLayerEmbd) tensors.push({ name: 'per_layer_token_embd.weight', dims: [32, 64], dtype: 8 });
  return buildGguf(entries, tensors);
}

function standaloneEngramGguf(opts: {
  width: number;
  rows: number;
  dtype?: number;
  tensorName?: string;
  truncateBytes?: number;
}): Buffer {
  const dtype = opts.dtype ?? 8; // Q8_0
  const tensorName = opts.tensorName ?? 'per_layer_token_embd.weight';
  const header = buildGguf([], [{ name: tensorName, dims: [opts.width, opts.rows], dtype }]);
  const alignedHeaderLen = Math.ceil(header.length / 32) * 32;
  const blockSize = dtype === 0 || dtype === 1 || dtype === 30 ? 1 : 32;
  const typeSize = dtype === 0 ? 4 : dtype === 1 || dtype === 30 ? 2 : dtype === 8 ? 34 : 18;
  const dataBytes = ((opts.width * opts.rows) / blockSize) * typeSize;
  const full = Buffer.concat([header, Buffer.alloc(alignedHeaderLen - header.length + dataBytes)]);
  return opts.truncateBytes ? full.subarray(0, full.length - opts.truncateBytes) : full;
}

function splitPartGguf(opts?: {
  splitNo?: number;
  splitCount?: number;
  tensorName?: string;
  dims?: number[];
  dtype?: number;
  omitTensor?: boolean;
  truncateBytes?: number;
}): Buffer {
  const entries: Buffer[] = [];
  if (opts?.splitNo !== undefined) entries.push(kvU16('split.no', opts.splitNo));
  if (opts?.splitCount !== undefined) entries.push(kvU16('split.count', opts.splitCount));
  const dims = opts?.dims ?? [32, 2];
  const dtype = opts?.dtype ?? 8; // Q8_0
  const tensors = opts?.omitTensor ? [] : [{ name: opts?.tensorName ?? 'per_layer_token_embd.weight', dims, dtype }];
  const header = buildGguf(entries, tensors);
  if (opts?.omitTensor) return header;
  const alignedHeaderLen = Math.ceil(header.length / 32) * 32;
  const blockSize = dtype === 0 || dtype === 1 || dtype === 30 ? 1 : 32;
  const typeSize = dtype === 0 ? 4 : dtype === 1 || dtype === 30 ? 2 : dtype === 8 ? 34 : 18;
  const elements = dims.reduce((a, b) => a * b, 1);
  const dataBytes = (elements / blockSize) * typeSize;
  const full = Buffer.concat([header, Buffer.alloc(alignedHeaderLen - header.length + dataBytes)]);
  return opts?.truncateBytes ? full.subarray(0, full.length - opts.truncateBytes) : full;
}

function mmprojGguf(projectionDim = 2048): Buffer {
  return buildGguf([
    kvStr('general.architecture', 'clip'),
    kvBool('clip.has_vision_encoder', true),
    kvStr('clip.projector_type', 'qwen3vl_merger'),
    kvU32('clip.vision.projection_dim', projectionDim),
  ]);
}

function safetensorsBytes(headerObj: Record<string, unknown>, dataBytes = 2): Buffer {
  const header = Buffer.from(JSON.stringify(headerObj));
  const n = Buffer.alloc(8);
  n.writeBigUInt64LE(BigInt(header.length));
  return Buffer.concat([n, header, Buffer.alloc(dataBytes)]);
}

const CLEF2_CONFIG = {
  model_type: 'qwen4_moe',
  text_config: { hidden_size: 2048, max_position_embeddings: 262144 },
  vision_config: { hidden_size: 1152 },
};

it('recognizes CLEF assets, fails closed on an incomplete head, and separates chat discovery', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-detection-'));
  dirs.push(root);
  const dir = join(root, 'flash');
  await mkdir(dir);
  await writeFile(
    join(dir, 'config.json'),
    JSON.stringify({ model_type: 'qwen3_5', text_config: { hidden_size: 4096, max_position_embeddings: 262144 } }),
  );
  await writeFile(join(dir, 'model.safetensors'), 'fixture');
  expect(await detectModelType(dir)).toBe('qwen3_5');
  await mkdir(join(dir, 'joint_head_config.json'));
  await expect(detectModelType(dir)).rejects.toThrow('must be a regular file');
  await rm(join(dir, 'joint_head_config.json'), { recursive: true });
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await expect(detectModelType(dir)).rejects.toThrow('Incomplete CLEF');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  expect(await detectModelType(dir)).toBe('clef');
  expect(await discoverLocalChatModels(root)).toEqual([]);
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { name: 'flash', modelType: 'clef', supportsImages: false, contextWindow: 16384 },
  ]);
});

it.each(['BF16', 'UD-Q4_K_XL', 'UD-Q6_K'])('routes Clef-2 %s exclusively to System One decisions', async (recipe) => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-'));
  dirs.push(root);
  const dir = join(root, 'clef-2');
  await mkdir(dir);
  await writeFile(join(dir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await expect(detectModelType(dir)).rejects.toThrow('Incomplete CLEF');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(dir, 'tokenizer_config.json'), '{}');
  await writeFile(join(dir, 'tiktoken.model'), 'fixture');
  let path = dir;
  if (recipe === 'BF16') {
    await writeFile(
      join(dir, 'model.safetensors'),
      safetensorsBytes({
        'model.language_model.embed_tokens.weight': { dtype: 'BF16', shape: [1], data_offsets: [0, 2] },
      }),
    );
  } else {
    // Legacy single-file Clef-2 GGUF with inline visual.* tensors.
    path = join(dir, `Clef-2-${recipe}.gguf`);
    await writeFile(path, qwen4Gguf({ embeddingLength: 2048, inlineVision: true }));
  }
  expect(await detectModelType(path)).toBe('clef');
  expect(await discoverLocalChatModels(root)).toEqual([]);
  const decisions = await discoverLocalChatModels(root, { includeDecisions: true });
  expect(decisions).toMatchObject([{ modelType: 'clef', supportsImages: true, contextWindow: 16384 }]);
  if (recipe !== 'BF16') {
    expect(decisions[0].variant).toBe(recipe);
    await rm(join(dir, 'config.json'));
    await expect(detectModelType(path)).rejects.toThrow('requires a sibling config.json');
  }
});

it('discovers flat split Clef-2 GGUFs with companion mmproj-BF16.gguf and reports text-only without mmproj or inline visual', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-flat-split-'));
  dirs.push(root);
  const dir = join(root, 'clef-2-ud-q6_k');
  await mkdir(dir);
  await writeFile(join(dir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(dir, 'tokenizer_config.json'), '{}');
  await writeFile(join(dir, 'tiktoken.model'), 'fixture');
  const shard1 = join(dir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  await writeFile(shard1, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(join(dir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf'), splitPartGguf({ splitNo: 1, splitCount: 2 }));

  // Without mmproj or inline visual.* tensors, GGUF Clef-2 must report supportsImages: false even with vision_config.
  expect(await discoverLocalChatModels(root)).toEqual([]);
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: shard1, modelType: 'clef', supportsImages: false, variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);

  // Adding a valid companion mmproj-BF16.gguf enables image support.
  await writeFile(join(dir, 'mmproj-BF16.gguf'), mmprojGguf(2048));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: shard1, modelType: 'clef', supportsImages: true, variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);
});

it('discovers quant-subfolder split Clef-2 GGUFs (Brooooooklyn/Clef-2-GGUF layout) with parent mmproj-BF16.gguf', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-subfolder-'));
  dirs.push(root);
  const repoDir = join(root, 'clef-2-gguf');
  const q6Dir = join(repoDir, 'UD-Q6_K');
  const q4Dir = join(repoDir, 'UD-Q4_K_XL');
  const engramDir = join(repoDir, 'engram');
  await Promise.all([
    mkdir(q6Dir, { recursive: true }),
    mkdir(q4Dir, { recursive: true }),
    mkdir(engramDir, { recursive: true }),
  ]);

  await writeFile(join(repoDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(repoDir, 'joint_head_config.json'), '{}');
  await writeFile(join(repoDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(repoDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(repoDir, 'tiktoken.model'), 'fixture');
  await writeFile(join(repoDir, 'mmproj-BF16.gguf'), mmprojGguf(2048));
  await writeFile(join(engramDir, 'Clef-2-engram-Q8_0.gguf_file'), 'engram');

  const q6Shard1 = join(q6Dir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  const q4Shard1 = join(q4Dir, 'Clef-2-UD-Q4_K_XL-00001-of-00002.gguf');
  await writeFile(q6Shard1, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(join(q6Dir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf'), splitPartGguf({ splitNo: 1, splitCount: 2 }));
  await writeFile(q4Shard1, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(join(q4Dir, 'Clef-2-UD-Q4_K_XL-00002-of-00002.gguf'), splitPartGguf({ splitNo: 1, splitCount: 2 }));

  expect(await detectModelType(q6Shard1)).toBe('clef');
  expect(await detectModelType(q4Shard1)).toBe('clef');
  expect(await discoverLocalChatModels(root)).toEqual([]);

  const decisions = await discoverLocalChatModels(root, { includeDecisions: true });
  expect(decisions).toMatchObject([
    { path: q4Shard1, modelType: 'clef', supportsImages: true, variant: 'UD-Q4_K_XL', contextWindow: 16384 },
    { path: q6Shard1, modelType: 'clef', supportsImages: true, variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);

  // Removing parent mmproj drops image support while keeping discovery intact.
  await rm(join(repoDir, 'mmproj-BF16.gguf'));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: q4Shard1, modelType: 'clef', supportsImages: false, variant: 'UD-Q4_K_XL' },
    { path: q6Shard1, modelType: 'clef', supportsImages: false, variant: 'UD-Q6_K' },
  ]);

  // Removing parent config.json fails closed in detectModelType.
  await rm(join(repoDir, 'config.json'));
  await expect(detectModelType(q6Shard1)).rejects.toThrow('requires a sibling config.json');
});

it('classifies cross-volume Locate Clef-2 symlinks as clef (never qwen4_exp) across external/managed mmproj and missing tokenizer', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-xvol-'));
  dirs.push(root);
  const extDir = join(root, 'external-volume');
  const extQ6Dir = join(extDir, 'UD-Q6_K');
  const modelsDir = join(root, 'models');
  const managedDir = join(modelsDir, 'clef-2-gguf-ud-q6_k');
  const managedQ6Dir = join(managedDir, 'UD-Q6_K');
  await Promise.all([mkdir(extQ6Dir, { recursive: true }), mkdir(managedQ6Dir, { recursive: true })]);

  // External volume holds ONLY split Clef-2 GGUFs + mmproj-BF16.gguf (no decision sidecars).
  const extShard1 = join(extQ6Dir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  const extShard2 = join(extQ6Dir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf');
  await writeFile(extShard1, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(extShard2, splitPartGguf({ splitNo: 1, splitCount: 2 }));
  await writeFile(join(extDir, 'mmproj-BF16.gguf'), mmprojGguf(2048));

  // Managed folder symlinks split GGUFs under UD-Q6_K/ and stores Clef-2 sidecars in managed root.
  const linkShard1 = join(managedQ6Dir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  const linkShard2 = join(managedQ6Dir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf');
  await symlink(extShard1, linkShard1);
  await symlink(extShard2, linkShard2);
  await writeFile(join(managedDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(managedDir, 'joint_head_config.json'), '{}');
  await writeFile(join(managedDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(managedDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(managedDir, 'tiktoken.model'), 'fixture');

  // 1. mmproj-BF16.gguf ONLY on external parent dir: classified as clef (never qwen4_exp), supportsImages: true.
  expect(await detectModelType(linkShard1)).toBe('clef');
  expect(await discoverLocalChatModels(modelsDir)).toEqual([]);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toMatchObject([
    { path: linkShard1, modelType: 'clef', supportsImages: true, variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);

  // 2. mmproj-BF16.gguf ONLY in external sibling UD-Q6_K/ dir: still supportsImages: true.
  await rm(join(extDir, 'mmproj-BF16.gguf'));
  await writeFile(join(extQ6Dir, 'mmproj-BF16.gguf'), mmprojGguf(2048));
  expect(await discoverLocalChatModels(modelsDir)).toEqual([]);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toMatchObject([
    { path: linkShard1, modelType: 'clef', supportsImages: true, variant: 'UD-Q6_K' },
  ]);

  // 3. mmproj-BF16.gguf ONLY in managed root dir: still supportsImages: true.
  await rm(join(extQ6Dir, 'mmproj-BF16.gguf'));
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toMatchObject([
    { path: linkShard1, modelType: 'clef', supportsImages: false, variant: 'UD-Q6_K' },
  ]);
  await writeFile(join(managedDir, 'mmproj-BF16.gguf'), mmprojGguf(2048));
  expect(await discoverLocalChatModels(modelsDir)).toEqual([]);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toMatchObject([
    { path: linkShard1, modelType: 'clef', supportsImages: true, variant: 'UD-Q6_K' },
  ]);

  // 4. Missing tiktoken.model in managed dir: skipped by decision discovery AND never published as qwen4_exp chat.
  await rm(join(managedDir, 'tiktoken.model'));
  expect(await detectModelType(linkShard1)).toBe('clef');
  expect(await discoverLocalChatModels(modelsDir)).toEqual([]);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toEqual([]);
});

it('resolves bare symlinks pointing to a complete external Clef-2 folder and rejects non-qwen4exp symlinks in Clef-2 bundles', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-bare-symlink-'));
  dirs.push(root);
  const extRepo = join(root, 'external-clef-2');
  const extQ6 = join(extRepo, 'UD-Q6_K');
  const modelsDir = join(root, 'models');
  await Promise.all([mkdir(extQ6, { recursive: true }), mkdir(modelsDir, { recursive: true })]);

  await writeFile(join(extRepo, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(extRepo, 'joint_head_config.json'), '{}');
  await writeFile(join(extRepo, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(extRepo, 'tokenizer_config.json'), '{}');
  await writeFile(join(extRepo, 'tiktoken.model'), 'fixture');
  await writeFile(join(extRepo, 'mmproj-BF16.gguf'), mmprojGguf(2048));
  const extShard1 = join(extQ6, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  await writeFile(extShard1, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(join(extQ6, 'Clef-2-UD-Q6_K-00002-of-00002.gguf'), splitPartGguf({ splitNo: 1, splitCount: 2 }));

  const bareLink = join(modelsDir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  await symlink(extShard1, bareLink);
  expect(await detectModelType(bareLink)).toBe('clef');
  expect(await discoverLocalChatModels(modelsDir)).toEqual([]);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toMatchObject([
    { path: bareLink, modelType: 'clef', supportsImages: true, contextWindow: 16384 },
  ]);

  // A CLEF-1 GGUF symlinked into a managed Clef-2 bundle must still be rejected by GGUF header validation.
  const badManaged = join(modelsDir, 'bad-clef2-bundle');
  await mkdir(badManaged);
  await writeFile(join(badManaged, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(badManaged, 'joint_head_config.json'), '{}');
  await writeFile(join(badManaged, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(badManaged, 'tokenizer_config.json'), '{}');
  await writeFile(join(badManaged, 'tiktoken.model'), 'fixture');
  const extClef1 = join(root, 'Clef-1-Q8_0.gguf');
  await writeFile(extClef1, buildGguf([kvStr('general.architecture', 'clef')]));
  await symlink(extClef1, join(badManaged, 'Clef-1-Q8_0.gguf'));

  const discovered = await discoverLocalChatModels(modelsDir, { includeDecisions: true });
  expect(discovered).toHaveLength(1);
  expect(discovered[0]!.path).toBe(bareLink);
});

it('rejects a CLEF-1 GGUF placed beside a Clef-2 config.json and reports Clairic mismatch on configless qwen4exp GGUF', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-audit-'));
  dirs.push(root);

  // Audit bug 1: CLEF-1 GGUF (`general.architecture: "clef"`) beside Clef-2 config.json must NOT be admitted.
  const mixedDir = join(root, 'mixed-clef');
  await mkdir(mixedDir);
  await writeFile(join(mixedDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(mixedDir, 'joint_head_config.json'), '{}');
  await writeFile(join(mixedDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(mixedDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(mixedDir, 'tiktoken.model'), 'fixture');
  await writeFile(join(mixedDir, 'Clef-1-Q8_0.gguf'), buildGguf([kvStr('general.architecture', 'clef')]));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // Audit bug 2: configless qwen4exp GGUF beside Clairic sidecars must throw Clairic error, not Clef-2 config error.
  const clairicMismatch = join(root, 'clairic-on-qwen4');
  await mkdir(clairicMismatch);
  const qwen4Path = join(clairicMismatch, 'Qwen4-UD-Q4_K_XL.gguf');
  await writeFile(qwen4Path, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(join(clairicMismatch, 'clair_head_config.json'), '{}');
  await writeFile(join(clairicMismatch, 'clair_head.safetensors'), 'fixture');
  await expect(detectModelType(qwen4Path)).rejects.toThrow('Clairic requires a Qwen3.5 backbone');
});

it('does not let unsupported FP8 safetensors suppress Clef-2 GGUFs in root or variant folders', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-fp8-fallback-'));
  dirs.push(root);
  const repoDir = join(root, 'clef-2-mixed');
  const variantDir = join(repoDir, 'UD-Q6_K');
  await mkdir(variantDir, { recursive: true });
  await writeFile(join(repoDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(repoDir, 'joint_head_config.json'), '{}');
  await writeFile(join(repoDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(repoDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(repoDir, 'tiktoken.model'), 'fixture');
  await writeFile(join(repoDir, 'mmproj-BF16.gguf'), mmprojGguf(2048));
  // Unsupported FP8 safetensors inside the variant folder alongside the working Clef-2 GGUF.
  await writeFile(join(variantDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(variantDir, 'joint_head_config.json'), '{}');
  await writeFile(join(variantDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(
    join(variantDir, 'model.safetensors'),
    safetensorsBytes(
      {
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'F8_E4M3', shape: [1], data_offsets: [0, 1] },
      },
      1,
    ),
  );
  const ggufPath = join(variantDir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  await writeFile(ggufPath, qwen4Gguf({ embeddingLength: 2048 }));
  await writeFile(join(variantDir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf'), splitPartGguf({ splitNo: 1, splitCount: 2 }));
  await writeFile(join(variantDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(variantDir, 'tiktoken.model'), 'fixture');

  const decisions = await discoverLocalChatModels(root, { includeDecisions: true });
  expect(decisions).toMatchObject([{ path: ggufPath, modelType: 'clef', supportsImages: true, variant: 'UD-Q6_K' }]);
});

it('matches Rust tiktoken.model-before-tokenizer.json precedence in Clef-2 discovery', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-tok-'));
  dirs.push(root);
  const dir = join(root, 'clef-2');
  await mkdir(dir);
  await writeFile(join(dir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(dir, 'Clef-2-UD-Q6_K.gguf'), qwen4Gguf({ embeddingLength: 2048, inlineVision: true }));
  // Both tiktoken.model and tokenizer.json present, WITHOUT tokenizer_config.json: Rust fails on missing tokenizer_config.json!
  await writeFile(join(dir, 'tiktoken.model'), 'fixture');
  await writeFile(join(dir, 'tokenizer.json'), '{}');
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // Removing tiktoken.model allows tokenizer.json alone to satisfy Rust.
  await rm(join(dir, 'tiktoken.model'));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { modelType: 'clef', supportsImages: true },
  ]);
});

it('skips incomplete split Clef-2 GGUFs unless shard 2 or a valid standalone Engram sidecar is present', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-split-check-'));
  dirs.push(root);
  const ple = { width: 32, layers: [0, 1], headOffsets: [0, 32], headVocabSizes: [32, 32] };

  // 1. Partial Clef-2 copy with ONLY shard 1 (split.count = 2) + sidecars (no shard 2, no engram/) -> skipped.
  const partialDir = join(root, 'clef-2-partial');
  await mkdir(partialDir);
  await writeFile(join(partialDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(partialDir, 'joint_head_config.json'), '{}');
  await writeFile(join(partialDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(partialDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(partialDir, 'tiktoken.model'), 'fixture');
  const shard1 = join(partialDir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  await writeFile(shard1, qwen4Gguf({ embeddingLength: 2048, splitCount: 2, splitNo: 0, ple }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // 2. Same partial shard 1 + a corrupt/empty dummy engram/*.gguf_file -> skipped.
  const engramDir = join(partialDir, 'engram');
  await mkdir(engramDir);
  const engramPath = join(engramDir, 'Clef-2-engram-Q8_0.gguf_file');
  await writeFile(engramPath, 'corrupt-engram');
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
  await writeFile(engramPath, '');
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // Truncated standalone engram (valid header, truncated tensor payload) -> skipped.
  await writeFile(engramPath, standaloneEngramGguf({ width: 32, rows: 64, dtype: 8, truncateBytes: 16 }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // Wrong tensor name or mismatched shape -> skipped.
  await writeFile(engramPath, standaloneEngramGguf({ width: 32, rows: 64, dtype: 8, tensorName: 'other.weight' }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
  await writeFile(engramPath, standaloneEngramGguf({ width: 64, rows: 64, dtype: 8 }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // 3. Valid standalone engram/Clef-2-engram-Q8_0.gguf_file -> discovered cleanly as modelType: 'clef'.
  await writeFile(engramPath, standaloneEngramGguf({ width: 32, rows: 64, dtype: 8 }));
  expect(await discoverLocalChatModels(root)).toEqual([]);
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: shard1, modelType: 'clef', variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);

  // Same-tier ambiguous engram tie fails closed.
  const tiedEngram = join(engramDir, 'Clef-2-engram-alt-Q8_0.gguf_file');
  await writeFile(tiedEngram, standaloneEngramGguf({ width: 32, rows: 64, dtype: 8 }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
  await rm(tiedEngram);

  // Non-zero split.no on shard 1 is rejected even when standalone engram exists.
  await writeFile(shard1, qwen4Gguf({ embeddingLength: 2048, splitCount: 2, splitNo: 1, ple }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);

  // Quant-subfolder layout with parent engram/Clef-2-engram-Q8_0.gguf_file (Brooooooklyn/Clef-2-GGUF) -> discovered.
  await rm(partialDir, { recursive: true });
  const repoDir = join(root, 'clef-2-gguf');
  const q6Dir = join(repoDir, 'UD-Q6_K');
  const parentEngramDir = join(repoDir, 'engram');
  await Promise.all([mkdir(q6Dir, { recursive: true }), mkdir(parentEngramDir, { recursive: true })]);
  await writeFile(join(repoDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(repoDir, 'joint_head_config.json'), '{}');
  await writeFile(join(repoDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(repoDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(repoDir, 'tiktoken.model'), 'fixture');
  const subShard1 = join(q6Dir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  await writeFile(subShard1, qwen4Gguf({ embeddingLength: 2048, splitCount: 2, splitNo: 0, ple }));
  await writeFile(
    join(parentEngramDir, 'Clef-2-engram-Q8_0.gguf_file'),
    standaloneEngramGguf({ width: 32, rows: 64, dtype: 8 }),
  );
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: subShard1, modelType: 'clef', variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);

  // If shard 1 already embeds per_layer_token_embd.weight, a standalone engram cannot replace missing shard 2.
  await writeFile(
    subShard1,
    qwen4Gguf({ embeddingLength: 2048, splitCount: 2, splitNo: 0, ple, includePerLayerEmbd: true }),
  );
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
});

it('validates canonical split siblings for renamed Clef-2 symlinks', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-renamed-symlink-'));
  dirs.push(root);
  const extDir = join(root, 'external-clef-2');
  const modelsDir = join(root, 'models');
  const managedDir = join(modelsDir, 'custom-clef2');
  await Promise.all([mkdir(extDir, { recursive: true }), mkdir(managedDir, { recursive: true })]);

  const extShard1 = join(extDir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  const extShard2 = join(extDir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf');
  await writeFile(extShard1, qwen4Gguf({ embeddingLength: 2048, splitCount: 2, splitNo: 0 }));
  await writeFile(extShard2, splitPartGguf({ splitNo: 1, splitCount: 2 }));

  await writeFile(join(managedDir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(managedDir, 'joint_head_config.json'), '{}');
  await writeFile(join(managedDir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(managedDir, 'tokenizer_config.json'), '{}');
  await writeFile(join(managedDir, 'tiktoken.model'), 'fixture');
  const renamedLink = join(managedDir, 'custom-clef2.gguf');
  await symlink(extShard1, renamedLink);

  // External dir has shard 2 -> discovered cleanly.
  expect(await discoverLocalChatModels(modelsDir)).toEqual([]);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toMatchObject([
    { path: renamedLink, modelType: 'clef', contextWindow: 16384 },
  ]);

  // External dir lacks shard 2 (and has no engram/) -> skipped.
  await rm(extShard2);
  expect(await discoverLocalChatModels(modelsDir, { includeDecisions: true })).toEqual([]);
});

it('rejects Clef-2 split bundles with corrupt, truncated, or mismatched shard-2 GGUFs', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-corrupt-shard2-'));
  dirs.push(root);
  const ple = { width: 32, layers: [0, 1], headOffsets: [0, 32], headVocabSizes: [32, 32] };
  const dir = join(root, 'clef-2');
  const engramDir = join(dir, 'engram');
  await mkdir(engramDir, { recursive: true });
  await writeFile(join(dir, 'config.json'), JSON.stringify(CLEF2_CONFIG));
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(dir, 'tokenizer_config.json'), '{}');
  await writeFile(join(dir, 'tiktoken.model'), 'fixture');
  // Even with a valid standalone engram present, a corrupt shard 2 on disk must fail closed (matching Rust resolve_gguf_shards).
  await writeFile(
    join(engramDir, 'Clef-2-engram-Q8_0.gguf_file'),
    standaloneEngramGguf({ width: 32, rows: 64, dtype: 8 }),
  );
  const shard1 = join(dir, 'Clef-2-UD-Q6_K-00001-of-00002.gguf');
  const shard2 = join(dir, 'Clef-2-UD-Q6_K-00002-of-00002.gguf');
  await writeFile(shard1, qwen4Gguf({ embeddingLength: 2048, splitCount: 2, splitNo: 0, ple }));

  const badShard2Cases: Array<[string, Buffer | string]> = [
    ['non-GGUF text', 'not-a-gguf'],
    ['empty file', ''],
    ['truncated payload', splitPartGguf({ splitNo: 1, splitCount: 2, truncateBytes: 8 })],
    ['zero tensors', splitPartGguf({ splitNo: 1, splitCount: 2, omitTensor: true })],
    ['wrong split.no (0)', splitPartGguf({ splitNo: 0, splitCount: 2 })],
    ['wrong split.no (2)', splitPartGguf({ splitNo: 2, splitCount: 2 })],
    ['missing split.no', splitPartGguf({ splitCount: 2 })],
    ['wrong split.count (3)', splitPartGguf({ splitNo: 1, splitCount: 3 })],
    ['missing split.count', splitPartGguf({ splitNo: 1 })],
    ['unsupported dtype (Q8_K)', splitPartGguf({ splitNo: 1, splitCount: 2, dtype: 15 })],
  ];
  for (const [, content] of badShard2Cases) {
    await writeFile(shard2, content);
    expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
  }

  // Replacing shard 2 with a valid GGUF split part restores discovery.
  await writeFile(shard2, splitPartGguf({ splitNo: 1, splitCount: 2 }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: shard1, modelType: 'clef', variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);

  // 3-part split with missing final shard 3 + valid engram must also validate intermediate shard 2.
  await rm(shard1);
  await rm(shard2);
  const threeShard1 = join(dir, 'Clef-2-UD-Q6_K-00001-of-00003.gguf');
  const threeShard2 = join(dir, 'Clef-2-UD-Q6_K-00002-of-00003.gguf');
  await writeFile(threeShard1, qwen4Gguf({ embeddingLength: 2048, splitCount: 3, splitNo: 0, ple }));
  await writeFile(threeShard2, splitPartGguf({ splitNo: 1, splitCount: 2 })); // wrong split.count
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
  await writeFile(threeShard2, splitPartGguf({ splitNo: 1, splitCount: 3, truncateBytes: 8 }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toEqual([]);
  await writeFile(threeShard2, splitPartGguf({ splitNo: 1, splitCount: 3 }));
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { path: threeShard1, modelType: 'clef', variant: 'UD-Q6_K', contextWindow: 16384 },
  ]);
});

it('accepts only bounded embedded images on decision requests', async () => {
  const { validateClefRequest } = await import('../../packages/lm/src/clef-types.js');
  const body = { state: '', questions: { visible: { type: 'noul' } } };
  const image = { content_type: 'image/png', base64: 'aGVsbG8=', rotation: 90 };
  expect(() =>
    validateClefRequest({
      ...body,
      images: [
        image,
        { ...image, content_type: 'IMAGE/PNG' },
        { ...image, content_type: 'Image/Jpeg' },
        'data:image/jpeg;base64,aGVs\nbG8=',
      ],
    }),
  ).not.toThrow();
  // Explicit `images: undefined` is treated the same as omitted `images`.
  expect(() => validateClefRequest({ ...body, images: undefined })).not.toThrow();
  for (const images of [
    null,
    [],
    [image, image, image, image, image],
    ['https://example.com/image.png'],
    [{ ...image, rotation: 60 }],
    [{ ...image, content_type: 'application/pdf' }],
  ]) {
    expect(() => validateClefRequest({ ...body, images })).toThrow();
  }
  expect(() => validateClefRequest({ ...body, videos: [] })).toThrow();
});
