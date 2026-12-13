import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, expect, it } from 'vite-plus/test';

import { detectModelType } from '../../packages/lm/src/model-detection.js';
import { discoverLocalChatModels } from '../../packages/lm/src/model-discovery.js';

const dirs: string[] = [];
afterEach(async () => {
  await Promise.all(dirs.splice(0).map((d) => rm(d, { recursive: true, force: true })));
});

const u = (n: 2 | 4 | 8, v: number): Buffer => {
  const b = Buffer.alloc(n);
  if (n === 2) b.writeUInt16LE(v);
  else if (n === 4) b.writeUInt32LE(v);
  else b.writeBigUInt64LE(BigInt(v));
  return b;
};
const gstr = (s: string): Buffer => Buffer.concat([u(8, Buffer.byteLength(s)), Buffer.from(s)]);
const kv = (k: string, t: number, ...v: Buffer[]): Buffer => Buffer.concat([gstr(k), u(4, t), ...v]);
const kvStr = (k: string, v: string): Buffer => kv(k, 8, gstr(v));
const kvU16 = (k: string, v: number): Buffer => kv(k, 2, u(2, v));
const kvU32 = (k: string, v: number): Buffer => kv(k, 4, u(4, v));
const kvU32Arr = (k: string, vs: readonly number[]): Buffer =>
  kv(k, 9, u(4, 4), u(8, vs.length), ...vs.map((v) => u(4, v)));

type GgufTensor = { name: string; dims?: number[]; dtype?: number };

function buildGguf(entries: Buffer[], tensors: readonly GgufTensor[] = [], payload = false, truncate = 0): Buffer {
  const header = Buffer.concat([
    Buffer.from('GGUF'),
    u(4, 3),
    u(8, tensors.length),
    u(8, entries.length),
    ...entries,
    ...tensors.map(({ name, dims = [4], dtype = 0 }) =>
      Buffer.concat([gstr(name), u(4, dims.length), ...dims.map((d) => u(8, d)), u(4, dtype), u(8, 0)]),
    ),
  ]);
  if (!payload || tensors.length === 0) return header;
  const pad = Math.ceil(header.length / 32) * 32 - header.length;
  const data = tensors.reduce(
    (sum, { dims = [32, 2], dtype = 8 }) => sum + (dims.reduce((a, b) => a * b, 1) / 32) * (dtype === 8 ? 34 : 18),
    0,
  );
  const full = Buffer.concat([header, Buffer.alloc(pad + data)]);
  return truncate ? full.subarray(0, full.length - truncate) : full;
}

const PLE_KV = [
  kvU32('qwen4exp.embedding_length_per_layer_input', 32),
  kvU32Arr('qwen4exp.ple.layers', [0, 1]),
  kvU32Arr('qwen4exp.ple.head_offsets', [0, 32]),
  kvU32Arr('qwen4exp.ple.head_vocab_sizes', [32, 32]),
];

const qwen4Gguf = (
  o: { inlineVision?: boolean; splitCount?: number; splitNo?: number; ple?: boolean; embd?: boolean } = {},
): Buffer =>
  buildGguf(
    [
      kvStr('general.architecture', 'qwen4exp'),
      kvU32('qwen4exp.embedding_length', 2048),
      ...(o.splitCount !== undefined ? [kvU16('split.count', o.splitCount)] : []),
      ...(o.splitNo !== undefined ? [kvU16('split.no', o.splitNo)] : []),
      ...(o.ple ? PLE_KV : []),
    ],
    [
      ...(o.inlineVision ? [{ name: 'visual.patch_embed.proj.weight', dims: [1152, 3, 16, 16] }] : []),
      ...(o.embd ? [{ name: 'per_layer_token_embd.weight', dims: [32, 64], dtype: 8 }] : []),
    ],
  );

const payloadGguf = (
  entries: Buffer[],
  dims: number[] | null,
  o: { name?: string; dtype?: number; truncate?: number } = {},
): Buffer =>
  buildGguf(
    entries,
    dims ? [{ name: o.name ?? 'per_layer_token_embd.weight', dims, dtype: o.dtype ?? 8 }] : [],
    true,
    o.truncate,
  );

const engramGguf = (o: { width?: number; name?: string; truncate?: number } = {}): Buffer =>
  payloadGguf([], [o.width ?? 32, 64], o);

const splitPart = (
  no?: number,
  count?: number,
  o: { dtype?: number; omitTensor?: boolean; truncate?: number } = {},
): Buffer =>
  payloadGguf(
    [
      ...(no !== undefined ? [kvU16('split.no', no)] : []),
      ...(count !== undefined ? [kvU16('split.count', count)] : []),
    ],
    o.omitTensor ? null : [32, 2],
    o,
  );

const MMPROJ_GGUF = buildGguf([
  kvStr('general.architecture', 'clip'),
  kv('clip.has_vision_encoder', 7, Buffer.from([1])),
  kvStr('clip.projector_type', 'qwen3vl_merger'),
  kvU32('clip.vision.projection_dim', 2048),
]);

const safetensorsBytes = (name: string, dtype: string, size: number): Buffer => {
  const header = Buffer.from(JSON.stringify({ [name]: { dtype, shape: [1], data_offsets: [0, size] } }));
  return Buffer.concat([u(8, header.length), header, Buffer.alloc(size)]);
};

const Q6_S1 = 'Clef-2-UD-Q6_K-00001-of-00002.gguf';
const Q6_S2 = 'Clef-2-UD-Q6_K-00002-of-00002.gguf';

async function makeTempRoot(prefix: string): Promise<string> {
  const root = await mkdtemp(join(tmpdir(), prefix));
  dirs.push(root);
  return root;
}

async function writeTree(dir: string, files: Record<string, Buffer | string>): Promise<void> {
  await Promise.all(
    Object.entries(files).map(async ([rel, data]) => {
      const full = join(dir, rel);
      await mkdir(dirname(full), { recursive: true });
      await writeFile(full, data);
    }),
  );
}

const writeClef2Sidecars = (
  dir: string,
  extra: Record<string, Buffer | string> = {},
  o: { headWeights?: boolean; tokenizer?: boolean; mmproj?: boolean } = {},
): Promise<void> =>
  writeTree(dir, {
    'config.json': JSON.stringify({
      model_type: 'qwen4_moe',
      text_config: { hidden_size: 2048, max_position_embeddings: 262144 },
      vision_config: { hidden_size: 1152 },
    }),
    'joint_head_config.json': '{}',
    ...(o.headWeights !== false ? { 'joint_head.safetensors': 'fixture' } : {}),
    ...(o.tokenizer !== false ? { 'tokenizer_config.json': '{}', 'tiktoken.model': 'fixture' } : {}),
    ...(o.mmproj ? { 'mmproj-BF16.gguf': MMPROJ_GGUF } : {}),
    ...extra,
  });

async function writeSplitPair(
  dir: string,
  recipe = 'UD-Q6_K',
  shard1Opts: Parameters<typeof qwen4Gguf>[0] = {},
): Promise<[string, string]> {
  const s1 = `Clef-2-${recipe}-00001-of-00002.gguf`;
  const s2 = `Clef-2-${recipe}-00002-of-00002.gguf`;
  await writeTree(dir, { [s1]: qwen4Gguf(shard1Opts), [s2]: splitPart(1, 2) });
  return [join(dir, s1), join(dir, s2)];
}

const hit = (path: string, supportsImages?: boolean, variant: string | null = 'UD-Q6_K') => ({
  path,
  modelType: 'clef',
  contextWindow: 16384,
  ...(supportsImages === undefined ? {} : { supportsImages }),
  ...(variant === null ? {} : { variant }),
});

async function expectDec(root: string, expected: Record<string, unknown>[], noChat = false): Promise<void> {
  if (noChat) expect(await discoverLocalChatModels(root)).toEqual([]);
  const found = await discoverLocalChatModels(root, { includeDecisions: true });
  if (expected.length === 0) expect(found).toEqual([]);
  else expect(found).toMatchObject(expected);
}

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
  const root = await makeTempRoot('clef-2-');
  const dir = join(root, 'clef-2');
  await writeClef2Sidecars(dir, {}, { headWeights: false });
  await expect(detectModelType(dir)).rejects.toThrow('Incomplete CLEF');

  const isBf16 = recipe === 'BF16';
  const path = isBf16 ? dir : join(dir, `Clef-2-${recipe}.gguf`);
  await writeTree(dir, {
    'joint_head.safetensors': 'fixture',
    [isBf16 ? 'model.safetensors' : `Clef-2-${recipe}.gguf`]: isBf16
      ? safetensorsBytes('model.language_model.embed_tokens.weight', 'BF16', 2)
      : qwen4Gguf({ inlineVision: true }),
  });
  expect(await detectModelType(path)).toBe('clef');
  await expectDec(root, [hit(path, true, isBf16 ? null : recipe)], true);
  if (!isBf16) {
    await rm(join(dir, 'config.json'));
    await expect(detectModelType(path)).rejects.toThrow('requires a sibling config.json');
  }
});

it('discovers flat and quant-subfolder split Clef-2 GGUFs with/without companion mmproj-BF16.gguf', async () => {
  // Flat split: text-only without mmproj/inline visual even with vision_config, vision once mmproj is added.
  const flatRoot = await makeTempRoot('clef-2-flat-split-');
  const flatDir = join(flatRoot, 'clef-2-ud-q6_k');
  const [, [flatS1]] = await Promise.all([writeClef2Sidecars(flatDir), writeSplitPair(flatDir)]);
  await expectDec(flatRoot, [hit(flatS1, false)], true);
  await writeFile(join(flatDir, 'mmproj-BF16.gguf'), MMPROJ_GGUF);
  await expectDec(flatRoot, [hit(flatS1, true)]);

  // Quant-subfolder layout (Brooooooklyn/Clef-2-GGUF) with parent mmproj-BF16.gguf and engram/.
  const subRoot = await makeTempRoot('clef-2-subfolder-');
  const repoDir = join(subRoot, 'clef-2-gguf');
  const [, [q6S1], [q4S1]] = await Promise.all([
    writeClef2Sidecars(repoDir, { 'engram/Clef-2-engram-Q8_0.gguf_file': 'engram' }, { mmproj: true }),
    writeSplitPair(join(repoDir, 'UD-Q6_K'), 'UD-Q6_K'),
    writeSplitPair(join(repoDir, 'UD-Q4_K_XL'), 'UD-Q4_K_XL'),
  ]);
  expect(await Promise.all([detectModelType(q6S1), detectModelType(q4S1)])).toEqual(['clef', 'clef']);
  await expectDec(subRoot, [hit(q4S1, true, 'UD-Q4_K_XL'), hit(q6S1, true)], true);
  await rm(join(repoDir, 'mmproj-BF16.gguf'));
  await expectDec(subRoot, [hit(q4S1, false, 'UD-Q4_K_XL'), hit(q6S1, false)]);
  await rm(join(repoDir, 'config.json'));
  await expect(detectModelType(q6S1)).rejects.toThrow('requires a sibling config.json');
});

it('resolves cross-volume Locate, bare, and renamed Clef-2 symlinks without leaking qwen4_exp', async () => {
  const root = await makeTempRoot('clef-2-symlinks-');
  const extDir = join(root, 'external-volume');
  const extQ6 = join(extDir, 'UD-Q6_K');
  const modelsDir = join(root, 'models');
  const managed = join(modelsDir, 'clef-2-gguf-ud-q6_k');
  const managedQ6 = join(managed, 'UD-Q6_K');
  const [[extS1, extS2]] = await Promise.all([
    writeSplitPair(extQ6, 'UD-Q6_K', { splitCount: 2, splitNo: 0 }),
    writeClef2Sidecars(managed),
    mkdir(managedQ6, { recursive: true }),
  ]);
  const linkS1 = join(managedQ6, Q6_S1);
  await Promise.all([symlink(extS1, linkS1), symlink(extS2, join(managedQ6, Q6_S2))]);

  // Cross-volume Locate symlinks: mmproj in external parent, external sibling, missing, and managed root.
  expect(await detectModelType(linkS1)).toBe('clef');
  let prev: string | null = null;
  for (const [loc, supportsImages] of [
    [join(extDir, 'mmproj-BF16.gguf'), true],
    [join(extQ6, 'mmproj-BF16.gguf'), true],
    [null, false],
    [join(managed, 'mmproj-BF16.gguf'), true],
  ] as const) {
    if (prev) await rm(prev);
    if (loc) await writeFile(loc, MMPROJ_GGUF);
    prev = loc;
    await expectDec(modelsDir, [hit(linkS1, supportsImages)], true);
  }

  // Missing tiktoken.model in managed dir: skipped by decisions AND never published as qwen4_exp chat.
  await rm(join(managed, 'tiktoken.model'));
  expect(await detectModelType(linkS1)).toBe('clef');
  await expectDec(modelsDir, [], true);

  // Renamed symlink validates canonical split siblings in external dir.
  const renamedModels = join(root, 'renamed-models');
  const renamedLink = join(renamedModels, 'custom-clef2', 'custom-clef2.gguf');
  await writeClef2Sidecars(dirname(renamedLink));
  await symlink(extS1, renamedLink);
  await expectDec(renamedModels, [hit(renamedLink, undefined, null)], true);
  await rm(extS2);
  await expectDec(renamedModels, []);

  // Bare symlink pointing to a complete external Clef-2 folder.
  const extComplete = join(root, 'external-complete');
  const bareModels = join(root, 'bare-models');
  const [, [completeS1]] = await Promise.all([
    writeClef2Sidecars(extComplete, {}, { mmproj: true }),
    writeSplitPair(join(extComplete, 'UD-Q6_K')),
    mkdir(bareModels),
  ]);
  const bareLink = join(bareModels, Q6_S1);
  await symlink(completeS1, bareLink);
  expect(await detectModelType(bareLink)).toBe('clef');
  await expectDec(bareModels, [hit(bareLink, true, null)], true);
});

it('rejects direct/symlinked CLEF-1 GGUFs, reports Clairic-on-qwen4 mismatch, handles FP8 safetensors and tiktoken precedence', async () => {
  const root = await makeTempRoot('clef-guards-');
  const modelsDir = join(root, 'models');
  const clef1Bytes = buildGguf([kvStr('general.architecture', 'clef')]);
  const extClef1 = join(root, 'ext-clef1.gguf');
  await Promise.all([
    writeClef2Sidecars(join(modelsDir, 'mixed-clef'), { 'Clef-1-Q8_0.gguf': clef1Bytes }),
    writeClef2Sidecars(join(modelsDir, 'symlink-clef')),
    writeFile(extClef1, clef1Bytes),
  ]);
  await symlink(extClef1, join(modelsDir, 'symlink-clef', 'Clef-1-Q8_0.gguf'));
  await expectDec(modelsDir, []);

  const clairicDir = join(root, 'clairic-on-qwen4');
  await writeTree(clairicDir, {
    'Qwen4-UD-Q4_K_XL.gguf': qwen4Gguf(),
    'clair_head_config.json': '{}',
    'clair_head.safetensors': 'fixture',
  });
  await expect(detectModelType(join(clairicDir, 'Qwen4-UD-Q4_K_XL.gguf'))).rejects.toThrow(
    'Clairic requires a Qwen3.5 backbone',
  );

  // Unsupported FP8 safetensors in variant folder must not suppress Clef-2 GGUFs.
  const fp8Root = join(root, 'fp8');
  const variantDir = join(fp8Root, 'clef-2-mixed', 'UD-Q6_K');
  const [, , [ggufPath]] = await Promise.all([
    writeClef2Sidecars(join(fp8Root, 'clef-2-mixed'), {}, { mmproj: true }),
    writeClef2Sidecars(variantDir, {
      'model.safetensors': safetensorsBytes('model.language_model.layers.0.self_attn.q_proj.weight', 'F8_E4M3', 1),
    }),
    writeSplitPair(variantDir),
  ]);
  await expectDec(fp8Root, [hit(ggufPath, true)]);

  // tiktoken.model takes precedence over tokenizer.json in Rust and requires tokenizer_config.json.
  const tokRoot = join(root, 'tok');
  const tokDir = join(tokRoot, 'clef-2');
  await writeClef2Sidecars(
    tokDir,
    { 'Clef-2-UD-Q6_K.gguf': qwen4Gguf({ inlineVision: true }), 'tiktoken.model': 'fixture', 'tokenizer.json': '{}' },
    { tokenizer: false },
  );
  await expectDec(tokRoot, []);
  await rm(join(tokDir, 'tiktoken.model'));
  await expectDec(tokRoot, [{ modelType: 'clef', supportsImages: true }]);
});

it('validates split Clef-2 shards, rejects corrupt/mismatched shards, and supports standalone Engram fallback', async () => {
  const root = await makeTempRoot('clef-2-split-');
  const dir = join(root, 'clef-2');
  const shard1 = join(dir, Q6_S1);
  const shard2 = join(dir, Q6_S2);
  const engramPath = join(dir, 'engram', 'Clef-2-engram-Q8_0.gguf_file');
  const pleS1 = { splitCount: 2, splitNo: 0, ple: true };
  const expectRejected = async (file: string, variants: ReadonlyArray<Buffer | string>): Promise<void> => {
    for (const content of variants) {
      await writeFile(file, content);
      await expectDec(root, []);
    }
  };

  await writeClef2Sidecars(dir, { [Q6_S1]: qwen4Gguf(pleS1) });
  await expectDec(root, []);

  await mkdir(join(dir, 'engram'));
  await expectRejected(engramPath, [
    'corrupt-engram',
    '',
    ...([{ truncate: 16 }, { name: 'other.weight' }, { width: 64 }] as const).map(engramGguf),
  ]);

  // Valid standalone engram enables discovery; ambiguous tie and non-zero split.no on shard 1 fail closed.
  await writeFile(engramPath, engramGguf());
  await expectDec(root, [hit(shard1)], true);

  const tiedEngram = join(dir, 'engram', 'Clef-2-engram-alt-Q8_0.gguf_file');
  await expectRejected(tiedEngram, [engramGguf()]);
  await rm(tiedEngram);
  await expectRejected(shard1, [qwen4Gguf({ ...pleS1, splitNo: 1 })]);
  await writeFile(shard1, qwen4Gguf(pleS1));

  // Even with a valid standalone engram present, corrupt/truncated/mismatched shard 2 on disk must fail closed.
  const badParts: Array<Parameters<typeof splitPart>> = [
    [1, 2, { truncate: 8 }],
    [1, 2, { omitTensor: true }],
    [0, 2],
    [2, 2],
    [undefined, 2],
    [1, 3],
    [1],
    [1, 2, { dtype: 15 }],
  ];
  await expectRejected(shard2, ['not-a-gguf', '', ...badParts.map((args) => splitPart(...args))]);
  await writeFile(shard2, splitPart(1, 2));
  await expectDec(root, [hit(shard1)]);

  // 3-part split with missing final shard 3 + valid engram must still validate intermediate shard 2.
  await Promise.all([rm(shard1), rm(shard2)]);
  const three1 = join(dir, 'Clef-2-UD-Q6_K-00001-of-00003.gguf');
  const three2 = join(dir, 'Clef-2-UD-Q6_K-00002-of-00003.gguf');
  await writeFile(three1, qwen4Gguf({ ...pleS1, splitCount: 3 }));
  await expectRejected(three2, [splitPart(1, 2), splitPart(1, 3, { truncate: 8 })]);
  await writeFile(three2, splitPart(1, 3));
  await expectDec(root, [hit(three1)]);

  // Quant-subfolder with parent engram succeeds unless shard 1 already embeds per_layer_token_embd.weight.
  await rm(dir, { recursive: true });
  const repoDir = join(root, 'clef-2-gguf');
  const subShard1 = join(repoDir, 'UD-Q6_K', Q6_S1);
  await writeClef2Sidecars(repoDir, {
    [`UD-Q6_K/${Q6_S1}`]: qwen4Gguf(pleS1),
    'engram/Clef-2-engram-Q8_0.gguf_file': engramGguf(),
  });
  await expectDec(root, [hit(subShard1)]);
  await expectRejected(subShard1, [qwen4Gguf({ ...pleS1, embd: true })]);
});

it('accepts only bounded embedded images on decision requests', async () => {
  const { validateClefRequest } = await import('../../packages/lm/src/clef-types.js');
  const body = { state: '', questions: { visible: { type: 'noul' } } };
  const img = { content_type: 'image/png', base64: 'aGVsbG8=', rotation: 90 };
  const ok = [
    img,
    { ...img, content_type: 'IMAGE/PNG' },
    { ...img, content_type: 'Image/Jpeg' },
    'data:image/jpeg;base64,aGVs\nbG8=',
  ];
  expect(() => validateClefRequest({ ...body, images: ok })).not.toThrow();
  expect(() => validateClefRequest({ ...body, images: undefined })).not.toThrow();
  const bad: Record<string, unknown>[] = [
    { images: null },
    { images: [] },
    { images: [img, img, img, img, img] },
    { images: ['https://example.com/image.png'] },
    { images: [{ ...img, rotation: 60 }] },
    { images: [{ ...img, content_type: 'application/pdf' }] },
    { videos: [] },
  ];
  for (const extra of bad) expect(() => validateClefRequest({ ...body, ...extra })).toThrow();
});
