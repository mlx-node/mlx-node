/// <reference types="node" />

import { chmodSync, existsSync, linkSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { dirname, join, relative } from 'node:path';

import { afterAll, describe, expect, it } from 'vite-plus/test';

import { MODEL_FAMILY_DATA } from '../src/family-data.js';
import {
  readDirectoryChatTemplate,
  readDirectoryChatTemplateSync,
  readModelChatTemplateSync,
} from '../src/model-detection.js';
import { bareGgufFamily, discoverLocalChatModels, ggufSplitPart } from '../src/model-discovery.js';

const tmp = mkdtempSync(join(tmpdir(), 'mlx-discovery-'));
afterAll(() => rmSync(tmp, { recursive: true, force: true }));

// chmod 000 yields EACCES only on POSIX for a non-root user.
const canChmod = process.platform !== 'win32' && process.getuid?.() !== 0;

function minimalGguf(architecture: string, extraStrings: Record<string, string> = {}): Buffer {
  const entries = [['general.architecture', architecture] as const, ...Object.entries(extraStrings)];
  const header = Buffer.alloc(24);
  header.write('GGUF');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(BigInt(entries.length), 16);
  const string = (value: string): Buffer => {
    const bytes = Buffer.from(value);
    const length = Buffer.alloc(8);
    length.writeBigUInt64LE(BigInt(bytes.length));
    return Buffer.concat([length, bytes]);
  };
  const stringType = Buffer.alloc(4);
  stringType.writeUInt32LE(8);
  return Buffer.concat([header, ...entries.flatMap(([key, value]) => [string(key), stringType, string(value)])]);
}

/** Write `files` (path → contents) under a fresh `<tmp>/<name>` models dir; returns the dir. */
function modelsDir(name: string, files: Record<string, string | Buffer>): string {
  const dir = join(tmp, name);
  for (const [path, contents] of Object.entries(files)) {
    mkdirSync(dirname(join(dir, path)), { recursive: true });
    writeFileSync(join(dir, path), contents);
  }
  return dir;
}

const FLASH_SHARDS = [1, 2, 3, 4].map((i) => `UD-Q4_K_XL/Flash-UD-Q4_K_XL-0000${i}-of-00004.gguf`);
/** `mlx download -g "*UD-Q4_K_XL*"` layout: README + marker at the repo root, shards one level down. */
const flashRepo = (extra: Record<string, string | Buffer> = {}): Record<string, string | Buffer> => ({
  'flash/README.md': '# Flash',
  'flash/.mlx-download-complete.json': '{}',
  ...Object.fromEntries(FLASH_SHARDS.map((path, i) => [`flash/${path}`, i === 0 ? minimalGguf('qwen4exp') : 'shard'])),
  ...Object.fromEntries(Object.entries(extra).map(([path, contents]) => [`flash/${path}`, contents])),
});

describe('discoverLocalChatModels — GGUF variant folders', () => {
  it('lists the first shard of a split set in a variant folder', async () => {
    const dir = modelsDir('variant-flash', flashRepo());
    const failures: string[] = [];
    expect(await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).toEqual([
      expect.objectContaining({
        name: 'Flash-UD-Q4_K_XL',
        path: join(dir, 'flash', FLASH_SHARDS[0]),
        modelType: 'qwen4_exp',
        base: 'Flash',
        variant: 'UD-Q4_K_XL',
        format: 'gguf',
      }),
    ]);
    expect(failures).toEqual([]);
  });

  // Mutation: drop `split: true` from the hy_v4_flash row → red (no entry).
  // Mutation: drop its `ggufArchitectures` → red.
  it('lists a Hy4-flash split set by its header, with the 256K window and its preset', async () => {
    const shards = [1, 2].map((i) => `Q4_K_M/Hy4-flash-Q4_K_M-0000${i}-of-00002.gguf`);
    const dir = modelsDir('variant-hy4', {
      'hy4/README.md': '# Hy4',
      ...Object.fromEntries(shards.map((path, i) => [`hy4/${path}`, i === 0 ? minimalGguf('hy_v4_flash') : 'shard'])),
    });
    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found).toHaveLength(1);
    expect(found[0]).toMatchObject({
      path: join(dir, 'hy4', shards[0]!),
      modelType: 'hy_v4_flash',
      format: 'gguf',
      contextWindow: 262_144,
    });
    expect(found[0]!.traits.thinkingLevelMap).toMatchObject({ medium: null, xhigh: null, max: 'max' });
    expect(found[0]!.preset.sampling).toMatchObject({ temperature: 0.9, topP: 1.0 });
  });

  it('skips hy4-flash-dfly2-b6 draft companions without onEntryFailure while discovering sibling hy4-flash-gguf', async () => {
    const dir = modelsDir('hy4-with-dfly2', {
      'hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf': minimalGguf('hy_v4_flash'),
      'hy4-flash-gguf/Hy4-flash-Q4_K_M-00002-of-00002.gguf': 'shard',
      'hy4-flash-dfly2-b6/config.json': JSON.stringify({
        model_type: 'hy4_angelspec_draft',
        architectures: ['HY4DFlyDraftModel'],
        block_size: 6,
      }),
      'hy4-flash-dfly2-b6/model.safetensors': 'dfly2-weights',
      // Also cover model_type-only and incomplete draft directories.
      'hy4-dfly2-incomplete/config.json': JSON.stringify({ model_type: 'hy4_angelspec_draft' }),
    });
    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map((m) => ({ name: m.name, modelType: m.modelType, path: m.path }))).toEqual([
      {
        name: 'Hy4-flash-Q4_K_M',
        modelType: 'hy_v4_flash',
        path: join(dir, 'hy4-flash-gguf', 'Hy4-flash-Q4_K_M-00001-of-00002.gguf'),
      },
    ]);
  });

  it('keeps the id of a single file, and a split set beside it with the same stem takes its folder', async () => {
    const dir = modelsDir('split-beside-single', {
      'direct/X.gguf': minimalGguf('qwen4exp'),
      'direct/X-00001-of-00002.gguf': minimalGguf('qwen4exp'),
      'direct/X-00002-of-00002.gguf': 'shard',
    });
    expect(
      (await discoverLocalChatModels(dir)).map(({ name, path, base, variant }) => ({ name, path, base, variant })),
    ).toEqual([
      { name: 'X', path: join(dir, 'direct', 'X.gguf'), base: 'X', variant: 'GGUF' },
      { name: 'direct-X', path: join(dir, 'direct', 'X-00001-of-00002.gguf'), base: 'direct-X', variant: 'GGUF' },
    ]);
  });

  describe('ids against the scan that named every GGUF by its file name', () => {
    const G = minimalGguf('qwen4exp');
    const MLX = JSON.stringify({ model_type: 'qwen3', max_position_embeddings: 4096 });
    const split = (stem: string): Record<string, string | Buffer> => ({
      [`${stem}-00001-of-00002.gguf`]: G,
      [`${stem}-00002-of-00002.gguf`]: 'shard',
    });
    /** `head`: id -> path as that scan gave them; `split`: path of a split set -> its id now. */
    const layouts: ReadonlyArray<{
      files: Record<string, string | Buffer>;
      head: Record<string, string>;
      split: Record<string, string>;
    }> = [
      {
        files: { 'direct/X.gguf': G, ...split('direct/X') },
        head: { X: 'direct/X.gguf', 'X-00001-of-00002': 'direct/X-00001-of-00002.gguf' },
        split: { 'direct/X-00001-of-00002.gguf': 'direct-X' },
      },
      {
        files: { ...split('a-repo/Model-Q4_K_M'), 'b-repo/Model-Q4_K_M.gguf': G },
        head: {
          'Model-Q4_K_M': 'b-repo/Model-Q4_K_M.gguf',
          'Model-Q4_K_M-00001-of-00002': 'a-repo/Model-Q4_K_M-00001-of-00002.gguf',
        },
        split: { 'a-repo/Model-Q4_K_M-00001-of-00002.gguf': 'a-repo-Model-Q4_K_M' },
      },
      {
        files: { ...split('A-repo/Model-Q4_K_M'), 'Model-Q4_K_M.gguf': G },
        head: {
          'Model-Q4_K_M': 'Model-Q4_K_M.gguf',
          'Model-Q4_K_M-00001-of-00002': 'A-repo/Model-Q4_K_M-00001-of-00002.gguf',
        },
        split: { 'A-repo/Model-Q4_K_M-00001-of-00002.gguf': 'A-repo-Model-Q4_K_M' },
      },
      { files: { 'Foo-GGUF/Q4_K_M.gguf': G }, head: { Q4_K_M: 'Foo-GGUF/Q4_K_M.gguf' }, split: {} },
      {
        files: { 'Foo-GGUF/Q4_K_M.gguf': G, 'Foo-Q4_K_M.gguf': G },
        head: { 'Foo-Q4_K_M': 'Foo-Q4_K_M.gguf', Q4_K_M: 'Foo-GGUF/Q4_K_M.gguf' },
        split: {},
      },
      {
        files: { 'A-GGUF/Q4_K_M.gguf': G, 'Q4_K_M.gguf': G },
        head: { Q4_K_M: 'A-GGUF/Q4_K_M.gguf', 'models5-Q4_K_M': 'Q4_K_M.gguf' },
        split: {},
      },
      {
        files: { 'a-GGUF/Q4_K_M.gguf': G, 'b-GGUF/Q4_K_M.gguf': G },
        head: { Q4_K_M: 'a-GGUF/Q4_K_M.gguf', 'b-GGUF-Q4_K_M': 'b-GGUF/Q4_K_M.gguf' },
        split: {},
      },
      { files: { 'repo/Q4_K_M/Q4_K_M.gguf': G }, head: { Q4_K_M: 'repo/Q4_K_M/Q4_K_M.gguf' }, split: {} },
      { files: { 'pack/Qwen4-8B/Q4_K_M.gguf': G }, head: { Q4_K_M: 'pack/Qwen4-8B/Q4_K_M.gguf' }, split: {} },
      {
        files: { ...split('Foo-GGUF/UD-Q4_K_XL/UD-Q4_K_XL'), 'Foo-UD-Q4_K_XL.gguf': G },
        head: {
          'Foo-UD-Q4_K_XL': 'Foo-UD-Q4_K_XL.gguf',
          'UD-Q4_K_XL-00001-of-00002': 'Foo-GGUF/UD-Q4_K_XL/UD-Q4_K_XL-00001-of-00002.gguf',
        },
        split: { 'Foo-GGUF/UD-Q4_K_XL/UD-Q4_K_XL-00001-of-00002.gguf': 'Foo-GGUF-Foo-UD-Q4_K_XL' },
      },
      {
        files: { ...split('A-repo/X'), 'X/config.json': MLX },
        head: { X: 'X', 'X-00001-of-00002': 'A-repo/X-00001-of-00002.gguf' },
        split: { 'A-repo/X-00001-of-00002.gguf': 'A-repo-X' },
      },
      {
        files: { 'Foo-GGUF/Q4_K_M.gguf': G, 'Foo-Q4_K_M/config.json': MLX },
        head: { 'Foo-Q4_K_M': 'Foo-Q4_K_M', Q4_K_M: 'Foo-GGUF/Q4_K_M.gguf' },
        split: {},
      },
      {
        files: { 'a-repo/Model-Q4_K_M.gguf': G, ...split('b-repo/Model-Q4_K_M') },
        head: {
          'Model-Q4_K_M': 'a-repo/Model-Q4_K_M.gguf',
          'Model-Q4_K_M-00001-of-00002': 'b-repo/Model-Q4_K_M-00001-of-00002.gguf',
        },
        split: { 'b-repo/Model-Q4_K_M-00001-of-00002.gguf': 'b-repo-Model-Q4_K_M' },
      },
      {
        files: { ...split('a/X'), 'b/X.gguf': G, 'b-X.gguf': G },
        head: { X: 'b/X.gguf', 'X-00001-of-00002': 'a/X-00001-of-00002.gguf', 'b-X': 'b-X.gguf' },
        split: { 'a/X-00001-of-00002.gguf': 'a-X' },
      },
      {
        files: { ...split('A/M'), 'M-00001-of-00002/config.json': MLX },
        head: {
          'M-00001-of-00002': 'A/M-00001-of-00002.gguf',
          'M-00001-of-00002-M-00001-of-00002': 'M-00001-of-00002',
        },
        split: { 'A/M-00001-of-00002.gguf': 'M' },
      },
      {
        files: split('qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL'),
        head: {
          'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002':
            'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf',
        },
        split: {
          'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf':
            'Qwen3.8-Flash-Next-UD-Q4_K_XL',
        },
      },
    ];

    it.each(layouts.map((layout, index) => [index, layout] as const))(
      'layout %i: same id and path for every model that is not a split set; a split set takes its stem when free',
      async (index, { files, head, split: splitIds }) => {
        const dir = modelsDir(join('ids', `models${index}`), files);
        const now = (await discoverLocalChatModels(dir)).map((m) => `${m.name} -> ${relative(dir, m.path)}`);
        const expected = Object.entries(head).map(([id, path]) => `${splitIds[path] ?? id} -> ${path}`);
        expect(now.sort()).toEqual(expected.sort());
        for (const [id, path] of Object.entries(head)) {
          if (splitIds[path] === undefined) expect(now).toContain(`${id} -> ${path}`);
        }
      },
    );

    it('keeps the picker row of a file named only by its tag: the base comes from its folder', async () => {
      const dir = modelsDir(join('ids', 'tag-row'), { 'Foo-GGUF/Q4_K_M.gguf': G });
      expect((await discoverLocalChatModels(dir)).map(({ name, base, variant }) => ({ name, base, variant }))).toEqual([
        { name: 'Q4_K_M', base: 'Foo', variant: 'Q4_K_M' },
      ]);
    });
  });

  describe('a file whose name is a short form of its folder', () => {
    const G = minimalGguf('qwen4exp');
    const MLX = JSON.stringify({ model_type: 'qwen4_exp' });
    type Row = { name: string; base: string; variant: string };
    const suffixPair = (suffix: string): [string, Record<string, string | Buffer>, Row[]] => [
      `${suffix} repo, plain and ${suffix} files`,
      {
        [`Qwen4-8B-${suffix}-GGUF/Qwen4-8B-Q4_K_M.gguf`]: G,
        [`Qwen4-8B-${suffix}-GGUF/Qwen4-8B-${suffix}-Q8_0.gguf`]: G,
      },
      [
        { name: 'Qwen4-8B-Q4_K_M', base: 'Qwen4-8B-Q4_K_M', variant: 'Q4_K_M' },
        { name: `Qwen4-8B-${suffix}-Q8_0`, base: `Qwen4-8B-${suffix}`, variant: 'Q8_0' },
      ],
    ];
    const rows: ReadonlyArray<[string, Record<string, string | Buffer>, Row[]]> = [
      ...['Instruct', 'Thinking', 'Coder', 'Vision', 'Base', 'Thinking-2507'].map(suffixPair),
      [
        '-it repo',
        { 'gemma-5-4b-it-GGUF/gemma-5-4b-Q4_K_M.gguf': G, 'gemma-5-4b-it-GGUF/gemma-5-4b-it-Q8_0.gguf': G },
        [
          { name: 'gemma-5-4b-Q4_K_M', base: 'gemma-5-4b-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'gemma-5-4b-it-Q8_0', base: 'gemma-5-4b-it', variant: 'Q8_0' },
        ],
      ],
      [
        'v2 repo beside a v1 MLX folder',
        {
          'Qwen4-8B-v2-GGUF/Qwen4-8B-Q4_K_M.gguf': G,
          'Qwen4-8B-4bit/config.json': MLX,
          'Qwen4-8B-4bit/model.safetensors': 'x',
        },
        [
          { name: 'Qwen4-8B-4bit', base: 'Qwen4-8B', variant: '4-bit' },
          { name: 'Qwen4-8B-Q4_K_M', base: 'Qwen4-8B-Q4_K_M', variant: 'Q4_K_M' },
        ],
      ],
      [
        'version word in the repo only',
        { 'Ornith-1.5-GGUF/Ornith-Q4_K_M.gguf': G, 'Ornith-GGUF/Ornith-Q8_0.gguf': G },
        [
          { name: 'Ornith-Q4_K_M', base: 'Ornith-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'Ornith-Q8_0', base: 'Ornith', variant: 'Q8_0' },
        ],
      ],
      [
        '8B and 14B repos with size-less files',
        { 'Qwen4-8B-GGUF/Qwen4-Q4_K_M.gguf': G, 'Qwen4-14B-GGUF/Qwen4-Q8_0.gguf': G },
        [
          { name: 'Qwen4-Q4_K_M', base: 'Qwen4-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'Qwen4-Q8_0', base: 'Qwen4-Q8_0', variant: 'Q8_0' },
        ],
      ],
      [
        'upper-case repo',
        { 'QWEN4-8B-INSTRUCT-GGUF/qwen4-8b-q4_k_m.gguf': G, 'QWEN4-8B-INSTRUCT-GGUF/qwen4-8b-instruct-q8_0.gguf': G },
        [
          { name: 'qwen4-8b-instruct-q8_0', base: 'qwen4-8b-instruct', variant: 'Q8_0' },
          { name: 'qwen4-8b-q4_k_m', base: 'qwen4-8b-q4_k_m', variant: 'Q4_K_M' },
        ],
      ],
      [
        'active-parameter word: joins the MLX folder',
        {
          'Foo-35B-A3B-GGUF/Foo-35B-Q4_K_M.gguf': G,
          'foo-35b-a3b/config.json': MLX,
          'foo-35b-a3b/model.safetensors': 'x',
        },
        [
          { name: 'Foo-35B-Q4_K_M', base: 'Foo-35B-A3B', variant: 'Q4_K_M' },
          { name: 'foo-35b-a3b', base: 'Foo-35B-A3B', variant: 'MLX' },
        ],
      ],
      [
        'decimal active-parameter word, any case',
        { 'Foo-35B-a3.5b-GGUF/Foo-35B-Q4_K_M.gguf': G },
        [{ name: 'Foo-35B-Q4_K_M', base: 'Foo-35B-a3.5b', variant: 'Q4_K_M' }],
      ],
      [
        'active-parameter word and another word',
        { 'Foo-35B-A3B-Instruct-GGUF/Foo-35B-Q4_K_M.gguf': G, 'Foo-35B-Q8_0.gguf': G },
        [
          { name: 'Foo-35B-Q4_K_M', base: 'Foo-35B-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'Foo-35B-Q8_0', base: 'Foo-35B', variant: 'Q8_0' },
        ],
      ],
      [
        'the same generic file name in repos of different models',
        {
          'Alpha-7B-GGUF/model-Q4_K_M.gguf': G,
          'Beta-9B-GGUF/model-Q8_0.gguf': G,
          'pack/Alpha/ggml-model-Q4_K_M.gguf': G,
          'pack/Beta/ggml-model-Q8_0.gguf': G,
        },
        [
          { name: 'ggml-model-Q4_K_M', base: 'ggml-model-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'ggml-model-Q8_0', base: 'ggml-model-Q8_0', variant: 'Q8_0' },
          { name: 'model-Q4_K_M', base: 'model-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'model-Q8_0', base: 'model-Q8_0', variant: 'Q8_0' },
        ],
      ],
      [
        'files of one model in a pack folder named after it',
        { 'pack/Alpha/Alpha-Q4_K_M.gguf': G, 'pack/Alpha/Alpha-Q8_0.gguf': G },
        [
          { name: 'Alpha-Q4_K_M', base: 'Alpha', variant: 'Q4_K_M' },
          { name: 'Alpha-Q8_0', base: 'Alpha', variant: 'Q8_0' },
        ],
      ],
      [
        'files named only by their tag, in folders that name no model',
        { 'Q4_K_M.gguf': G, 'GGUF/Q4_K_M.gguf': G, 'HF-GGUF/Q4_K_M.gguf': G },
        [
          { name: 'HF-GGUF-Q4_K_M', base: 'HF-GGUF-Q4_K_M', variant: 'Q4_K_M' },
          { name: 'Q4_K_M', base: 'Q4_K_M', variant: 'Q4_K_M' },
          { name: 'family-16-Q4_K_M', base: 'family-16-Q4_K_M', variant: 'Q4_K_M' },
        ],
      ],
    ];

    it.each(rows.map(([title, files, expected], index) => [title, index, files, expected] as const))(
      '%s',
      async (_title, index, files, expected) => {
        const dir = modelsDir(join('family', `family-${index}`), files);
        const byName = (a: Row, b: Row): number => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
        expect(
          (await discoverLocalChatModels(dir)).map(({ name, base, variant }) => ({ name, base, variant })),
        ).toEqual([...expected].sort(byName));
      },
    );
  });

  it('puts the repo folder base before a split stem that is only a quant tag, in any folder order', async () => {
    const dir = modelsDir('split-tag-only', {
      ...Object.fromEntries(
        [1, 2].flatMap((k) => [
          [`b-gguf/UD-Q4_K_XL/UD-Q4_K_XL-0000${k}-of-00002.gguf`, k === 1 ? minimalGguf('qwen4exp') : 'shard'],
          [`a-gguf/UD-Q4_K_XL-0000${k}-of-00002.gguf`, k === 1 ? minimalGguf('qwen4exp') : 'shard'],
        ]),
      ),
      'UD-Q8_0.gguf': minimalGguf('qwen4exp'),
    });
    expect(
      (await discoverLocalChatModels(dir)).map(({ name, path, base, variant }) => ({ name, path, base, variant })),
    ).toEqual([
      { name: 'UD-Q8_0', path: join(dir, 'UD-Q8_0.gguf'), base: 'UD-Q8_0', variant: 'UD-Q8_0' },
      {
        name: 'a-UD-Q4_K_XL',
        path: join(dir, 'a-gguf', 'UD-Q4_K_XL-00001-of-00002.gguf'),
        base: 'a',
        variant: 'UD-Q4_K_XL',
      },
      {
        name: 'b-UD-Q4_K_XL',
        path: join(dir, 'b-gguf', 'UD-Q4_K_XL', 'UD-Q4_K_XL-00001-of-00002.gguf'),
        base: 'b',
        variant: 'UD-Q4_K_XL',
      },
    ]);
  });

  it('never joins tag-only files of variant folders named after different models', async () => {
    const dir = modelsDir(
      'tag-only-model-folders',
      Object.fromEntries(
        ['Qwen4-8B', 'Qwen4-14B'].flatMap((model) =>
          [1, 2].map((k) => [
            `qwen-pack/${model}/Q4_K_M-0000${k}-of-00002.gguf`,
            k === 1 ? minimalGguf('qwen4exp') : 'shard',
          ]),
        ),
      ),
    );
    expect(
      (await discoverLocalChatModels(dir)).map(({ name, path, base, variant }) => ({ name, path, base, variant })),
    ).toEqual([
      {
        name: 'qwen-pack-Qwen4-14B-Q4_K_M',
        path: join(dir, 'qwen-pack', 'Qwen4-14B', 'Q4_K_M-00001-of-00002.gguf'),
        base: 'qwen-pack-Qwen4-14B',
        variant: 'Q4_K_M',
      },
      {
        name: 'qwen-pack-Qwen4-8B-Q4_K_M',
        path: join(dir, 'qwen-pack', 'Qwen4-8B', 'Q4_K_M-00001-of-00002.gguf'),
        base: 'qwen-pack-Qwen4-8B',
        variant: 'Q4_K_M',
      },
    ]);
  });

  it('names a split set behind a linked repo folder by its stem and keeps the link path', async () => {
    const external = modelsDir(
      'split-link-target',
      Object.fromEntries(
        [1, 2, 3, 4].map((k) => [
          `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000${k}-of-00004.gguf`,
          k === 1 ? minimalGguf('qwen4exp') : 'shard',
        ]),
      ),
    );
    const dir = modelsDir('split-link', {});
    mkdirSync(dir, { recursive: true });
    symlinkSync(external, join(dir, 'qwen3.8-flash-next-gguf'));
    expect(await discoverLocalChatModels(dir)).toEqual([
      expect.objectContaining({
        name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
        path: join(dir, 'qwen3.8-flash-next-gguf', 'UD-Q4_K_XL', 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf'),
        base: 'Qwen3.8-Flash-Next',
        variant: 'UD-Q4_K_XL',
        format: 'gguf',
      }),
    ]);
  });

  it('groups the builds of one repo and an MLX folder of the same model under one base', async () => {
    const dir = modelsDir('variant-group', {
      'qwen3.8-27b-gguf/Qwen3.8-27B-UD-Q4_K_M.gguf': minimalGguf('qwen4exp'),
      'qwen3.8-27b-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),
      'qwen3.8-27b-nvfp4/config.json': JSON.stringify({
        model_type: 'qwen4_exp',
        quantization: { group_size: 16, bits: 4, mode: 'nvfp4', 'model.embed_tokens': { bits: 8, group_size: 64 } },
      }),
      'qwen3.8-27b-nvfp4/model.safetensors': 'x',
      'qwen3.8-27b-mlx/config.json': JSON.stringify({ model_type: 'qwen4_exp', torch_dtype: 'bfloat16' }),
      'qwen3.8-27b-mlx/model.safetensors': 'x',
    });
    expect(
      (await discoverLocalChatModels(dir)).map(({ name, base, variant, format }) => ({ name, base, variant, format })),
    ).toEqual([
      { name: 'Qwen3.8-27B-UD-Q4_K_M', base: 'Qwen3.8-27B', variant: 'UD-Q4_K_M', format: 'gguf' },
      { name: 'Qwen3.8-27B-UD-Q4_K_XL', base: 'Qwen3.8-27B', variant: 'UD-Q4_K_XL', format: 'gguf' },
      { name: 'qwen3.8-27b-mlx', base: 'Qwen3.8-27B', variant: 'BF16', format: 'mlx' },
      { name: 'qwen3.8-27b-nvfp4', base: 'Qwen3.8-27B', variant: 'NVFP4', format: 'mlx' },
    ]);
  });

  it('does not register the repo folder itself when it has a root config.json', async () => {
    const dir = modelsDir(
      'variant-root-config',
      flashRepo({ 'config.json': JSON.stringify({ model_type: 'qwen4_exp' }) }),
    );
    expect((await discoverLocalChatModels(dir)).map((model) => model.path)).toEqual([
      join(dir, 'flash', FLASH_SHARDS[0]),
    ]);
  });

  it('looks into variant folders when the root holds only a projector', async () => {
    const dir = modelsDir('variant-mmproj-root', flashRepo({ 'mmproj-F16.gguf': minimalGguf('clip') }));
    expect((await discoverLocalChatModels(dir)).map((model) => model.path)).toEqual([
      join(dir, 'flash', FLASH_SHARDS[0]),
    ]);
  });

  it('lists each variant, sorted, and scopes a clashing name by the repo folder', async () => {
    const dir = modelsDir('variant-two', {
      'repo/Q8_0/Model.gguf': minimalGguf('qwen4exp'),
      'repo/UD-Q4_K_XL/Model.gguf': minimalGguf('qwen4exp'),
    });
    expect((await discoverLocalChatModels(dir)).map(({ name, path }) => ({ name, path }))).toEqual([
      { name: 'Model', path: join(dir, 'repo', 'Q8_0', 'Model.gguf') },
      { name: 'repo-Model', path: join(dir, 'repo', 'UD-Q4_K_XL', 'Model.gguf') },
    ]);
  });

  it('keeps a top-level target authoritative and never looks deeper than one variant level', async () => {
    const dir = modelsDir('variant-depth', {
      'top/Model.gguf': minimalGguf('qwen4exp'),
      'top/UD-Q4_K_XL/Other.gguf': minimalGguf('qwen4exp'),
      'deep/a/b/Model.gguf': minimalGguf('qwen4exp'),
    });
    expect((await discoverLocalChatModels(dir)).map((model) => model.path)).toEqual([join(dir, 'top', 'Model.gguf')]);
  });

  it('skips companion-only, dot, asset, and safetensors-owned folders without reporting failures', async () => {
    const dir = modelsDir('variant-skips', {
      'mtp/MTP/mtp-Q8_0.gguf': minimalGguf('qwen4exp'),
      'mtp/MTP-Q8_0/mtp-Q4_K_XL.gguf': minimalGguf('qwen4exp'),
      'dot/.hidden/Model.gguf': minimalGguf('qwen4exp'),
      'assets/.mlx-qwen4-assets-v2-abc/Model.gguf': minimalGguf('qwen4exp'),
      'safe/config.json': JSON.stringify({ model_type: 'qwen4_exp' }),
      'safe/model.safetensors': 'x',
      'safe/sub/Model.gguf': minimalGguf('qwen4exp'),
      'owned/sub/model.safetensors': 'x',
      'owned/sub/Model.gguf': minimalGguf('qwen4exp'),
    });
    const failures: string[] = [];
    const models = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(models.map((model) => model.path)).toEqual([join(dir, 'safe')]);
    expect(failures).toEqual([]);
  });

  it('never lists dashboard staging jobs or publish backups, and keeps the installed ID', async () => {
    const dir = modelsDir('variant-staging', {
      '.staging/flash@0123456789abcdef0123456789abcdef01234567.42.uuid/Model-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),
      '.staging/flash.backup-42.uuid/Model-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),
      'flash/Model-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),
    });
    expect((await discoverLocalChatModels(dir)).map(({ name, path }) => ({ name, path }))).toEqual([
      { name: 'Model-UD-Q4_K_XL', path: join(dir, 'flash', 'Model-UD-Q4_K_XL.gguf') },
    ]);
  });

  it('follows a symlinked variant folder and ignores a dangling one', async () => {
    const external = modelsDir('variant-link-target', { 'Model.gguf': minimalGguf('qwen4exp') });
    const dir = modelsDir('variant-link', { 'repo/README.md': '#' });
    symlinkSync(external, join(dir, 'repo', 'linked'));
    symlinkSync(join(tmp, 'variant-link-absent'), join(dir, 'repo', 'dangling'));
    expect((await discoverLocalChatModels(dir)).map((model) => model.path)).toEqual([
      join(dir, 'repo', 'linked', 'Model.gguf'),
    ]);
  });

  it('checks the sidecars of an asset-requiring family beside the variant GGUF', async () => {
    const config = JSON.stringify({ model_type: 'gemma4' });
    const dir = modelsDir('variant-gemma', {
      'gemma/config.json': config,
      'gemma/tokenizer.json': '{}',
      'gemma/UD-Q4_K_XL/gemma-UD-Q4_K_XL.gguf': minimalGguf('gemma4'),
    });
    // Root sidecars do not count: the loader reads them beside the GGUF.
    expect(await discoverLocalChatModels(dir)).toEqual([]);
    writeFileSync(join(dir, 'gemma', 'UD-Q4_K_XL', 'config.json'), config);
    writeFileSync(join(dir, 'gemma', 'UD-Q4_K_XL', 'tokenizer.json'), '{}');
    expect(await discoverLocalChatModels(dir)).toEqual([
      expect.objectContaining({ path: join(dir, 'gemma', 'UD-Q4_K_XL', 'gemma-UD-Q4_K_XL.gguf'), modelType: 'gemma4' }),
    ]);
  });

  it.skipIf(!canChmod)('reports an unreadable variant folder and keeps scanning its siblings', async () => {
    const dir = modelsDir('variant-unreadable', {
      'repo/A/Model-A.gguf': minimalGguf('qwen4exp'),
      'repo/B/Model-B.gguf': minimalGguf('qwen4exp'),
    });
    const locked = join(dir, 'repo', 'A');
    chmodSync(locked, 0o000);
    const failures: string[] = [];
    try {
      expect(
        (await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).map((m) => m.path),
      ).toEqual([join(dir, 'repo', 'B', 'Model-B.gguf')]);
      expect(failures).toEqual([locked]);
    } finally {
      chmodSync(locked, 0o700);
    }
  });
});

describe('discoverLocalChatModels', () => {
  it('admits only shard 00001 of a split set, and only for families that allow splits', async () => {
    const dir = join(tmp, 'split-sets');
    const qwen4 = join(dir, 'qwen4');
    const clef = join(dir, 'clef');
    mkdirSync(qwen4, { recursive: true });
    mkdirSync(clef, { recursive: true });
    const first = join(qwen4, 'Flash-UD-Q4_K_XL-00001-of-00002.gguf');
    writeFileSync(first, minimalGguf('qwen4exp'));
    writeFileSync(join(clef, 'Clef-Q8_0-00001-of-00002.gguf'), minimalGguf('clef'));
    writeFileSync(join(clef, 'Clef-Q8_0-00002-of-00001.gguf'), minimalGguf('clef'));
    expect(await discoverLocalChatModels(dir)).toEqual([
      expect.objectContaining({ path: first, modelType: 'qwen4_exp' }),
    ]);
  });

  it('returns [] for a dir that does not exist — nothing is installed', async () => {
    await expect(discoverLocalChatModels(join(tmp, 'absent'))).resolves.toEqual([]);
  });

  it('throws when the dir exists but cannot be scanned — "scan failed" is not "empty"', async () => {
    // ENOTDIR from a regular file stands in for EACCES/EIO: any non-ENOENT
    // readdir failure must propagate. The desktop supervisor treats a
    // confirmed-empty library as permanent (no retries), so misreporting an
    // I/O error as empty would suppress recovery after the error clears.
    const file = join(tmp, 'not-a-dir');
    writeFileSync(file, 'x');
    await expect(discoverLocalChatModels(file)).rejects.toThrow();
  });

  it('treats a non-model directory as a clean skip, not a scan failure', async () => {
    // No config.json → definitively not a model: the entry is skipped and the
    // empty result means "nothing installed", so onEntryFailure stays quiet.
    const dir = join(tmp, 'only-junk');
    mkdirSync(join(dir, 'not-a-model'), { recursive: true });
    const failures: string[] = [];
    await expect(discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).resolves.toEqual(
      [],
    );
    expect(failures).toEqual([]);
  });

  it('ignores generated GGUF asset directories while discovering the source checkpoint', async () => {
    const dir = join(tmp, 'gguf-assets');
    mkdirSync(dir);
    const gguf = join(dir, 'Qwen3.8-Flash-Next.gguf');
    writeFileSync(gguf, minimalGguf('qwen4exp'));
    for (const name of ['.mlx-qwen4-assets-v2-0123456789abcdef', '.mlx-qwen4-assets-tmp-publishing']) {
      const assets = join(dir, name);
      mkdirSync(assets);
      writeFileSync(join(assets, 'config.json'), JSON.stringify({ model_type: 'qwen4_exp' }));
      writeFileSync(join(assets, 'tokenizer.json'), '{}');
      if (!name.includes('-tmp-')) writeFileSync(join(assets, 'complete'), '1');
    }
    const failures: string[] = [];
    expect(await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).toEqual([
      expect.objectContaining({ path: gguf, modelType: 'qwen4_exp' }),
    ]);
    expect(failures).toEqual([]);
  });

  it.each(['direct', 'nested'] as const)(
    'discovers the exact dense Qwen3.5 Bonsai PQ2_0 GGUF in %s layout',
    async (layout) => {
      const dir = join(tmp, `bonsai-pq2-${layout}`);
      const repository = layout === 'direct' ? dir : join(dir, 'bonsai');
      mkdirSync(repository, { recursive: true });
      const gguf = join(repository, 'Ternary-Bonsai-2-27B-PQ2_0.gguf');
      writeFileSync(gguf, minimalGguf('qwen35'));
      const models = await discoverLocalChatModels(dir);
      expect(models).toEqual([expect.objectContaining({ path: gguf, modelType: 'qwen3_5' })]);
    },
  );

  it('matches the Bonsai PQ2_0 filename case-insensitively', async () => {
    const dir = join(tmp, 'bonsai-case');
    mkdirSync(dir);
    const gguf = join(dir, 'ternary-bonsai-2-27b-pq2_0.GGUF');
    writeFileSync(gguf, minimalGguf('qwen35'));
    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual([expect.objectContaining({ path: gguf, modelType: 'qwen3_5' })]);
  });

  it.each([
    ['Other-Model-27B-PQ2_0.gguf', 'qwen35'],
    ['Ternary-Bonsai-2-27B-PTQ1_0.gguf', 'qwen35'],
    ['Ternary-Bonsai-2-27B-PQ2_0-extra.gguf', 'qwen35'],
    ['Ternary-Bonsai-2-27B-PQ2_0.gguf', 'qwen35moe'],
    ['Ternary-Bonsai-2-27B-PQ2_0-mmproj.gguf', 'qwen35'],
    ['Qwen3.5-27B-Q4_K_S.gguf', 'qwen35'],
    ['Qwen3.5-27B-Q4_0.gguf', 'qwen35'],
    ['Qwen3.5-27B-UD-IQ5_M.gguf', 'qwen35'],
    ['Qwen3.5-27B-UD-IQ2_L.gguf', 'qwen35'],
  ] as const)('does not widen the Bonsai gate to %s [%s]', async (name, architecture) => {
    const dir = join(tmp, `bonsai-reject-${name}`);
    mkdirSync(dir);
    writeFileSync(join(dir, name), minimalGguf(architecture));
    await expect(discoverLocalChatModels(dir)).resolves.toEqual([]);
  });

  it.each([
    'Qwen3.5-27B-Q4_K_XL.gguf',
    'Qwen3.8-27B-UD-Q4_K_M.gguf',
    'Qwen3.5-27B-Q4_K_M.gguf',
    // The Unsloth 2-bit mix: Q2_K joined the importable types.
    'Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf',
    // The Unsloth UD-IQ* mixes: every grid format imports now.
    'Qwen3.6-35B-A3B-UD-IQ1_S.gguf',
    'Qwen3.6-35B-A3B-UD-IQ1_M.gguf',
    'Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf',
    'Qwen3.6-35B-A3B-UD-IQ2_M.gguf',
    'Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf',
    'Qwen3.6-35B-A3B-UD-IQ3_S.gguf',
    'Qwen3.6-35B-A3B-UD-IQ4_XS.gguf',
    'Qwen3.6-35B-A3B-UD-IQ4_NL.gguf',
  ])('admits dense Qwen3.5 %s alongside the Bonsai name', async (name) => {
    const dir = join(tmp, `qwen35-admitted-${name}`);
    mkdirSync(dir);
    const gguf = join(dir, name);
    writeFileSync(gguf, minimalGguf('qwen35'));
    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual([expect.objectContaining({ path: gguf, modelType: 'qwen3_5' })]);
  });

  it('finds part 1 of a split Qwen3.5 MoE XL GGUF and never its later parts', async () => {
    const dir = join(tmp, 'qwen35moe-split');
    mkdirSync(dir);
    const parts = [1, 2, 3].map((k) => join(dir, `Qwen3.5-122B-A10B-UD-Q4_K_XL-0000${k}-of-00003.gguf`));
    for (const part of parts) writeFileSync(part, minimalGguf('qwen35moe'));
    writeFileSync(join(dir, 'Model-Q4_0-00001-of-00002.gguf'), minimalGguf('qwen35moe'));
    writeFileSync(join(dir, 'Model-Q4_0-00002-of-00002.gguf'), minimalGguf('qwen35moe'));
    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual([expect.objectContaining({ path: parts[0], modelType: 'qwen3_5_moe' })]);

    const single = join(tmp, 'qwen35moe-single');
    mkdirSync(single);
    const whole = join(single, 'Qwen3.5-122B-A10B-UD-Q4_K_XL.gguf');
    writeFileSync(whole, minimalGguf('qwen35moe'));
    expect(await discoverLocalChatModels(single)).toEqual([
      expect.objectContaining({ path: whole, modelType: 'qwen3_5_moe' }),
    ]);
  });

  it('discovers standalone and split dense qwen3 and sparse qwen3_moe GGUFs across all quant variants', async () => {
    const dir = modelsDir('qwen3-and-qwen3moe-gguf', {
      'qwen3-dense/Qwen3-0.6B-Q4_K_M.gguf': minimalGguf('qwen3'),
      'qwen3-dense/Qwen3-0.6B-UD-Q5_K_XL.gguf': minimalGguf('qwen3'),
      'Qwen3-8B-UD-Q4_K_XL.gguf': minimalGguf('qwen3'),
      'qwen3-moe/Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf': minimalGguf('qwen3moe'),
      'qwen3-moe-split/UD-Q4_K_XL/Qwen3-235B-A22B-UD-Q4_K_XL-00001-of-00002.gguf': minimalGguf('qwen3moe'),
      'qwen3-moe-split/UD-Q4_K_XL/Qwen3-235B-A22B-UD-Q4_K_XL-00002-of-00002.gguf': 'shard',
    });
    const found = await discoverLocalChatModels(dir);
    expect(
      found.map(({ name, path, modelType, contextWindow, format, supportsImages }) => ({
        name,
        path,
        modelType,
        contextWindow,
        format,
        supportsImages,
      })),
    ).toEqual([
      {
        name: 'Qwen3-0.6B-Q4_K_M',
        path: join(dir, 'qwen3-dense', 'Qwen3-0.6B-Q4_K_M.gguf'),
        modelType: 'qwen3',
        contextWindow: 40960,
        format: 'gguf',
        supportsImages: false,
      },
      {
        name: 'Qwen3-0.6B-UD-Q5_K_XL',
        path: join(dir, 'qwen3-dense', 'Qwen3-0.6B-UD-Q5_K_XL.gguf'),
        modelType: 'qwen3',
        contextWindow: 40960,
        format: 'gguf',
        supportsImages: false,
      },
      {
        name: 'Qwen3-235B-A22B-UD-Q4_K_XL',
        path: join(dir, 'qwen3-moe-split', 'UD-Q4_K_XL', 'Qwen3-235B-A22B-UD-Q4_K_XL-00001-of-00002.gguf'),
        modelType: 'qwen3_moe',
        contextWindow: 262144,
        format: 'gguf',
        supportsImages: false,
      },
      {
        name: 'Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL',
        path: join(dir, 'qwen3-moe', 'Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf'),
        modelType: 'qwen3_moe',
        contextWindow: 262144,
        format: 'gguf',
        supportsImages: false,
      },
      {
        name: 'Qwen3-8B-UD-Q4_K_XL',
        path: join(dir, 'Qwen3-8B-UD-Q4_K_XL.gguf'),
        modelType: 'qwen3',
        contextWindow: 40960,
        format: 'gguf',
        supportsImages: false,
      },
    ]);
  });

  it('omits legacy Qwen3.5 hybrid and MoE GGUFs tagged general.architecture = "qwen3" from discovery', async () => {
    const u32 = (value: number): Buffer => {
      const buf = Buffer.alloc(4);
      buf.writeUInt32LE(value);
      return buf;
    };
    const u64 = (value: number): Buffer => {
      const buf = Buffer.alloc(8);
      buf.writeBigUInt64LE(BigInt(value));
      return buf;
    };
    const str = (value: string): Buffer => {
      const bytes = Buffer.from(value, 'utf8');
      return Buffer.concat([u64(bytes.length), bytes]);
    };
    const buildGguf = (
      metadata: ReadonlyArray<readonly [string, string | number]>,
      tensors: ReadonlyArray<string> = [],
    ): Buffer => {
      const kv = metadata.map(([key, value]) =>
        typeof value === 'string'
          ? Buffer.concat([str(key), u32(8), str(value)])
          : Buffer.concat([str(key), u32(4), u32(value)]),
      );
      const tensorInfos = tensors.map((name, index) =>
        Buffer.concat([str(name), u32(2), u64(8), u64(8), u32(0), u64(index * 256)]),
      );
      return Buffer.concat([
        Buffer.from('GGUF'),
        u32(3),
        u64(tensors.length),
        u64(metadata.length),
        ...kv,
        ...tensorInfos,
      ]);
    };

    const dir = modelsDir('qwen3-legacy-hybrid-filter', {
      'Qwen3-0.6B-Q4_K_M.gguf': buildGguf(
        [
          ['general.architecture', 'qwen3'],
          ['qwen3.block_count', 1],
        ],
        ['blk.0.attn_q.weight', 'blk.0.ffn_gate.weight'],
      ),
      'Legacy-Qwen35-Interval-Q4_K_M.gguf': buildGguf([
        ['general.architecture', 'qwen3'],
        ['qwen3.full_attention_interval', 4],
      ]),
      'Legacy-Qwen35-Ssm-Q4_K_M.gguf': buildGguf([
        ['general.architecture', 'qwen3'],
        ['qwen3.ssm.state_size', 128],
      ]),
      'Legacy-Qwen3-Moe-Tag-Q4_K_M.gguf': buildGguf([
        ['general.architecture', 'qwen3'],
        ['qwen3.expert_count', 128],
      ]),
      'Legacy-Qwen35-TensorOnly-Q4_K_M.gguf': buildGguf(
        [
          ['general.architecture', 'qwen3'],
          ['qwen3.block_count', 2],
        ],
        ['blk.0.attn_q.weight', 'blk.1.attn_qkv.weight', 'blk.1.attn_gate.weight', 'blk.1.ssm_out.weight'],
      ),
      'stale-config/config.json': JSON.stringify({ model_type: 'qwen3' }),
      'stale-config/Legacy-Hybrid-StaleConfig.gguf': buildGguf([
        ['general.architecture', 'qwen3'],
        ['qwen3.full_attention_interval', 4],
      ]),
      // 2-shard split legacy hybrid qwen3: shard 1 is clean dense, shard 2 omits
      // general.architecture and carries hybrid/MoE descriptors.
      'split-legacy-hybrid/Legacy-Split-Hybrid-Q4_K_M-00001-of-00002.gguf': buildGguf(
        [
          ['general.architecture', 'qwen3'],
          ['qwen3.block_count', 2],
          ['split.no', 0],
          ['split.count', 2],
        ],
        ['blk.0.attn_q.weight', 'blk.0.ffn_gate.weight'],
      ),
      'split-legacy-hybrid/Legacy-Split-Hybrid-Q4_K_M-00002-of-00002.gguf': buildGguf(
        [
          ['split.no', 1],
          ['split.count', 2],
        ],
        ['blk.1.ssm_a', 'blk.1.attn_qkv.weight'],
      ),
      // 2-shard split dense qwen3 (shard 2 omits general.architecture, dense tensors only) stays discovered.
      'split-dense-qwen3/Qwen3-Split-Dense-Q4_K_M-00001-of-00002.gguf': buildGguf(
        [
          ['general.architecture', 'qwen3'],
          ['qwen3.block_count', 2],
          ['split.no', 0],
          ['split.count', 2],
        ],
        ['blk.0.attn_q.weight', 'blk.0.ffn_gate.weight'],
      ),
      'split-dense-qwen3/Qwen3-Split-Dense-Q4_K_M-00002-of-00002.gguf': buildGguf(
        [
          ['split.no', 1],
          ['split.count', 2],
        ],
        ['blk.1.attn_q.weight', 'blk.1.ffn_gate.weight'],
      ),
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map(({ name, modelType }) => ({ name, modelType }))).toEqual([
      { name: 'Qwen3-0.6B-Q4_K_M', modelType: 'qwen3' },
      { name: 'Qwen3-Split-Dense-Q4_K_M', modelType: 'qwen3' },
    ]);
  });

  it('parses split GGUF part names without a pattern', () => {
    expect(ggufSplitPart('M-UD-Q4_K_XL-00002-of-00003.GGUF')).toEqual({ stem: 'M-UD-Q4_K_XL', part: 2, total: 3 });
    expect(ggufSplitPart('M-00004-of-00003.gguf')).toBeNull();
    expect(ggufSplitPart('M-00000-of-00003.gguf')).toBeNull();
    expect(ggufSplitPart('M-0001-of-00003.gguf')).toBeNull();
    expect(ggufSplitPart('M-00001-of-01025.gguf')).toBeNull();
    expect(ggufSplitPart('M.gguf')).toBeNull();
    expect(ggufSplitPart('M-00001-of-00002.safetensors')).toBeNull();
  });

  it.skipIf(!canChmod)('reports an entry it could not evaluate via onEntryFailure', async () => {
    // config.json exists but cannot be opened (EACCES): the entry may be a
    // model missing from the result, so the scan is incomplete — exactly the
    // signal that keeps an empty result from being read as permanent.
    const dir = join(tmp, 'unreadable-entry');
    mkdirSync(join(dir, 'model-a'), { recursive: true });
    const config = join(dir, 'model-a', 'config.json');
    writeFileSync(config, '{}');
    chmodSync(config, 0o000);
    const failures: string[] = [];
    await expect(discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).resolves.toEqual(
      [],
    );
    expect(failures).toEqual([join(dir, 'model-a')]);
    chmodSync(config, 0o600);
  });

  it.skipIf(!canChmod).each(['direct', 'nested'] as const)(
    'reports an unreadable %s Qwen4 GGUF and discovers it after access is restored',
    async (layout) => {
      const dir = join(tmp, `unreadable-gguf-${layout}`);
      const repository = layout === 'direct' ? dir : join(dir, 'qwen4');
      mkdirSync(repository, { recursive: true });
      const gguf = join(repository, 'Qwen3.8-Flash-Next-00001-of-00002.GGUF');
      writeFileSync(gguf, minimalGguf('qwen4exp'));
      chmodSync(gguf, 0o000);
      const failures: string[] = [];
      try {
        await expect(
          discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) }),
        ).resolves.toEqual([]);
        expect(failures).toEqual([gguf]);
      } finally {
        chmodSync(gguf, 0o600);
      }
      expect(await discoverLocalChatModels(dir)).toEqual([
        expect.objectContaining({ path: gguf, modelType: 'qwen4_exp' }),
      ]);
    },
  );

  it.skipIf(!canChmod)('reports unreadable inventories in config-less Qwen4 directories', async () => {
    const dir = join(tmp, 'unreadable-inventory');
    const repository = join(dir, 'qwen4');
    mkdirSync(repository, { recursive: true });
    writeFileSync(join(repository, 'model.gguf'), minimalGguf('qwen4exp'));
    // Search permission allows a config lookup to return ENOENT, but listing
    // the GGUF-only directory still fails and must mark the scan incomplete.
    chmodSync(repository, 0o111);
    const failures: string[] = [];
    try {
      await expect(
        discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) }),
      ).resolves.toEqual([]);
      expect(failures).toEqual([repository]);
    } finally {
      chmodSync(repository, 0o700);
    }
    expect(await discoverLocalChatModels(dir)).toHaveLength(1);
  });

  it('admits a symlinked Gemma4 GGUF whose required assets sit beside the TARGET', async () => {
    // The loader canonicalizes the GGUF path, so the config.json/tokenizer.json
    // it consumes live beside the link's TARGET, not the link. The assets gate
    // must check there too: `resolveDirentKind` admits the link as a file, and
    // requiring the assets beside the LINK would silently drop a checkpoint
    // that loads fine.
    const dir = join(tmp, 'gemma4-symlink-admitted');
    const external = join(tmp, 'gemma4-symlink-target');
    mkdirSync(dir, { recursive: true });
    mkdirSync(external);
    const target = join(external, 'Gemma-4-26B-real.gguf');
    writeFileSync(target, minimalGguf('gemma4'));
    writeFileSync(join(external, 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    writeFileSync(join(external, 'tokenizer.json'), '{}');
    const link = join(dir, 'Gemma-4-26B.gguf');
    symlinkSync(target, link);

    const models = await discoverLocalChatModels(dir);
    // Recorded path stays the lexical link — loading it canonicalizes anyway.
    expect(models).toEqual([expect.objectContaining({ path: link, modelType: 'gemma4' })]);
  });

  it('still skips a symlinked GGUF when the required assets are missing beside the TARGET', async () => {
    // The negative half: a symlink must not relax the requiresAssets gate.
    // Putting the assets beside the LINK (where the pre-fix check looked) is
    // the sharper case — the loader never sees them, so the entry must stay
    // skipped exactly like an asset-less real file.
    const dir = join(tmp, 'gemma4-symlink-skipped');
    const external = join(tmp, 'gemma4-symlink-no-assets');
    mkdirSync(dir, { recursive: true });
    mkdirSync(external);
    writeFileSync(join(external, 'Gemma-4-26B-real.gguf'), minimalGguf('gemma4'));
    writeFileSync(join(dir, 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
    writeFileSync(join(dir, 'tokenizer.json'), '{}');
    symlinkSync(join(external, 'Gemma-4-26B-real.gguf'), join(dir, 'Gemma-4-26B.gguf'));

    await expect(discoverLocalChatModels(dir)).resolves.toEqual([]);
  });

  it('discovers an Inkling2 GGUF repository while skipping mmproj and dspark companions', async () => {
    const dir = join(tmp, 'inkling2-repo-root');
    const repo = join(dir, 'inkling-2-mini-gguf');
    mkdirSync(repo, { recursive: true });
    writeFileSync(join(repo, 'Inkling-2-Mini-UD-Q4_K_XL.gguf'), minimalGguf('inkling2'));
    writeFileSync(join(repo, 'mmproj-BF16.gguf'), minimalGguf('clip'));
    writeFileSync(join(repo, 'dspark-Inkling-2-Mini-Q8_0.gguf'), minimalGguf('dflash'));

    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual([
      expect.objectContaining({
        name: 'Inkling-2-Mini-UD-Q4_K_XL',
        path: join(repo, 'Inkling-2-Mini-UD-Q4_K_XL.gguf'),
        modelType: 'inkling2',
        contextWindow: 1048576,
        format: 'gguf',
      }),
    ]);
  });

  const inkling2Projector = (): Buffer => minimalGguf('clip', { 'clip.vision.projector_type': 'inkling2v' });

  /** The `supportsImages` of the one Inkling-2-Mini-UD-Q4_K_M row in a folder holding `projectors`. */
  const inkling2Images = async (name: string, projectors: Record<string, Buffer>): Promise<boolean> => {
    const dir = join(tmp, name);
    const repo = join(dir, 'inkling-2-mini-gguf');
    mkdirSync(repo, { recursive: true });
    writeFileSync(join(repo, 'Inkling-2-Mini-UD-Q4_K_M.gguf'), minimalGguf('inkling2'));
    for (const [file, bytes] of Object.entries(projectors)) writeFileSync(join(repo, file), bytes);
    const rows = await discoverLocalChatModels(dir);
    expect(rows).toEqual([expect.objectContaining({ name: 'Inkling-2-Mini-UD-Q4_K_M', modelType: 'inkling2' })]);
    return rows[0].supportsImages;
  };

  it('lists an Inkling2 GGUF with a sibling inkling2v mmproj as taking images', async () => {
    expect(await inkling2Images('inkling2-gguf-images', { 'mmproj-BF16.gguf': inkling2Projector() })).toBe(true);
    expect(await inkling2Images('inkling2-gguf-unranked', { 'mmproj-model.gguf': inkling2Projector() })).toBe(true);
  });

  it('lists an Inkling2 GGUF beside only another family projector as text-only', async () => {
    const qwen = minimalGguf('clip', { 'clip.projector_type': 'qwen3vl_merger' });
    expect(await inkling2Images('inkling2-gguf-foreign-mmproj', { 'mmproj-BF16.gguf': qwen })).toBe(false);
    expect(
      await inkling2Images('inkling2-gguf-foreign-and-own', {
        'mmproj-BF16.gguf': qwen,
        'mmproj-Inkling-2-Mini-F16.gguf': inkling2Projector(),
      }),
    ).toBe(true);
  });

  it('lists an Inkling2 GGUF beside two inkling2v projectors of one precision as text-only, unless one is named for it', async () => {
    const tie = { 'mmproj-BF16.gguf': inkling2Projector(), 'mmproj-Inkling-2-Mini-BF16.gguf': inkling2Projector() };
    expect(await inkling2Images('inkling2-gguf-tie', tie)).toBe(false);
    expect(
      await inkling2Images('inkling2-gguf-tie-exact', {
        ...tie,
        'mmproj-Inkling-2-Mini-UD-Q4_K_M.gguf': inkling2Projector(),
      }),
    ).toBe(true);
  });

  it('lists an Inkling2 GGUF without a sibling mmproj as text-only even when config.json declares vision', async () => {
    const dir = join(tmp, 'inkling2-gguf-no-mmproj');
    const repo = join(dir, 'inkling-2-mini-gguf');
    mkdirSync(repo, { recursive: true });
    writeFileSync(join(repo, 'Inkling-2-Mini-UD-Q4_K_M.gguf'), minimalGguf('inkling2'));
    writeFileSync(
      join(repo, 'config.json'),
      JSON.stringify({
        model_type: 'inkling2_loop',
        text_config: { model_type: 'inkling2_loop_text', model_max_length: 1048576 },
        vision_config: { model_type: 'inkling2_vision', hidden_size: 1024 },
      }),
    );

    await expect(discoverLocalChatModels(dir)).resolves.toEqual([
      expect.objectContaining({ name: 'Inkling-2-Mini-UD-Q4_K_M', modelType: 'inkling2', supportsImages: false }),
    ]);
  });

  it('discovers the real ~/.mlx-node/models/inkling-2-mini-gguf checkpoint as inkling2 when present', async () => {
    const modelsRoot = join(homedir(), '.mlx-node', 'models');
    const repo = join(modelsRoot, 'inkling-2-mini-gguf');
    const ggufPath = join(repo, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
    if (!existsSync(ggufPath)) return;

    const dir = join(tmp, 'inkling2-real-symlink');
    mkdirSync(dir, { recursive: true });
    symlinkSync(repo, join(dir, 'inkling-2-mini-gguf'));

    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'Inkling-2-Mini-UD-Q4_K_XL',
          modelType: 'inkling2',
          contextWindow: 1048576,
          format: 'gguf',
          supportsImages: existsSync(join(repo, 'mmproj-BF16.gguf')),
        }),
      ]),
    );
  });

  it('discovers native SafeTensors inkling2_loop checkpoints with model_max_length and vision_config', async () => {
    const dir = modelsDir('inkling2-safetensors', {
      'inkling-2-mini/config.json': JSON.stringify({
        model_type: 'inkling2_loop',
        architectures: ['Inkling2LoopForConditionalGeneration'],
        text_config: { model_type: 'inkling2_loop_text', model_max_length: 1048576 },
        vision_config: { model_type: 'inkling2_vision', hidden_size: 1024 },
        mtp_config: { markov_rank: 256, target_layer_ids: [5, 23, 41, 48] },
      }),
      'inkling-2-mini/model-00001-of-00001.safetensors': 'weights',
      'inkling-2-mini/mtp.safetensors': 'draft',
    });

    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual([
      expect.objectContaining({
        name: 'inkling-2-mini',
        modelType: 'inkling2',
        contextWindow: 1048576,
        supportsImages: true,
        format: 'mlx',
      }),
    ]);
  });

  it('discovers the real ~/.mlx-node/models/inkling-2-mini SafeTensors checkpoint when present', async () => {
    const repo = join(homedir(), '.mlx-node', 'models', 'inkling-2-mini');
    if (!existsSync(join(repo, 'config.json'))) return;

    const dir = join(tmp, 'inkling2-st-real-symlink');
    mkdirSync(dir, { recursive: true });
    symlinkSync(repo, join(dir, 'inkling-2-mini'));

    const models = await discoverLocalChatModels(dir);
    expect(models).toEqual([
      expect.objectContaining({
        name: 'inkling-2-mini',
        modelType: 'inkling2',
        contextWindow: 1048576,
        supportsImages: true,
        format: 'mlx',
      }),
    ]);
  });

  describe('qwen4_exp GGUF vision projector discovery', () => {
    type GgufValue = string | { bool: boolean } | { u32: number };
    const ggufWith = (architecture: string, extra: Record<string, GgufValue> = {}): Buffer => {
      const entries: [string, GgufValue][] = [['general.architecture', architecture], ...Object.entries(extra)];
      const header = Buffer.alloc(24);
      header.write('GGUF');
      header.writeUInt32LE(3, 4);
      header.writeBigUInt64LE(BigInt(entries.length), 16);
      const encodeString = (value: string): Buffer => {
        const bytes = Buffer.from(value);
        const length = Buffer.alloc(8);
        length.writeBigUInt64LE(BigInt(bytes.length));
        return Buffer.concat([length, bytes]);
      };
      const encodeU32 = (value: number): Buffer => {
        const buf = Buffer.alloc(4);
        buf.writeUInt32LE(value);
        return buf;
      };
      return Buffer.concat([
        header,
        ...entries.flatMap(([key, value]) => {
          if (typeof value === 'string') return [encodeString(key), encodeU32(8), encodeString(value)];
          if ('bool' in value) return [encodeString(key), encodeU32(7), Buffer.from([value.bool ? 1 : 0])];
          return [encodeString(key), encodeU32(4), encodeU32(value.u32)];
        }),
      ]);
    };

    const flashBackbone = (embeddingLength = 2560): Buffer =>
      ggufWith('qwen4exp', { 'qwen4exp.embedding_length': { u32: embeddingLength } });

    const flashProjector = (opts?: {
      hasVisionEncoder?: boolean;
      projectorType?: string;
      projectionDim?: number;
    }): Buffer =>
      ggufWith('clip', {
        ...(opts?.hasVisionEncoder !== undefined
          ? { 'clip.has_vision_encoder': { bool: opts.hasVisionEncoder } }
          : { 'clip.has_vision_encoder': { bool: true } }),
        'clip.projector_type': opts?.projectorType ?? 'qwen3vl_merger',
        ...(opts?.projectionDim !== undefined
          ? { 'clip.vision.projection_dim': { u32: opts.projectionDim } }
          : { 'clip.vision.projection_dim': { u32: 2560 } }),
      });

    const flashVariantFiles = (extra: Record<string, string | Buffer> = {}): Record<string, string | Buffer> => ({
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf': flashBackbone(),
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf': 'shard',
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf': 'shard',
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf': 'shard',
      ...Object.fromEntries(
        Object.entries(extra).map(([path, contents]) => [`qwen3.8-flash-next-gguf/${path}`, contents]),
      ),
    });

    it('advertises supportsImages: true when a parent mmproj-BF16.gguf matches the variant-folder shards', async () => {
      const dir = modelsDir('qwen4-parent-mmproj', flashVariantFiles({ 'mmproj-BF16.gguf': flashProjector() }));
      const models = await discoverLocalChatModels(dir);
      expect(models).toEqual([
        expect.objectContaining({
          name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
          modelType: 'qwen4_exp',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);
    });

    it('advertises supportsImages: true when a matching mmproj-BF16.gguf sits beside the shards in UD-Q4_K_XL/', async () => {
      const dir = modelsDir(
        'qwen4-sibling-mmproj',
        flashVariantFiles({ 'UD-Q4_K_XL/mmproj-BF16.gguf': flashProjector() }),
      );
      const models = await discoverLocalChatModels(dir);
      expect(models).toEqual([
        expect.objectContaining({
          name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
          modelType: 'qwen4_exp',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);
    });

    it('advertises supportsImages: false when mmproj is absent, mismatched, or ambiguous', async () => {
      const cases: ReadonlyArray<readonly [string, Record<string, string | Buffer>]> = [
        ['missing', flashVariantFiles()],
        ['wrong-dim', flashVariantFiles({ 'mmproj-BF16.gguf': flashProjector({ projectionDim: 4096 }) })],
        [
          'wrong-projector-type',
          flashVariantFiles({ 'mmproj-BF16.gguf': flashProjector({ projectorType: 'inkling2v' }) }),
        ],
        ['no-vision-encoder', flashVariantFiles({ 'mmproj-BF16.gguf': flashProjector({ hasVisionEncoder: false }) })],
        [
          'tied-bf16',
          flashVariantFiles({
            'mmproj-a-BF16.gguf': flashProjector(),
            'mmproj-b-BF16.gguf': flashProjector(),
          }),
        ],
      ];
      for (const [label, files] of cases) {
        const dir = modelsDir(`qwen4-no-vision-${label}`, files);
        const models = await discoverLocalChatModels(dir);
        expect(models, label).toEqual([
          expect.objectContaining({
            name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
            modelType: 'qwen4_exp',
            supportsImages: false,
          }),
        ]);
      }
    });

    it('ignores a mismatched projector beside a valid one and ignores config.json vision_config without an mmproj', async () => {
      const dir = modelsDir(
        'qwen4-mismatched-and-valid',
        flashVariantFiles({
          'mmproj-BF16.gguf': flashProjector({ projectionDim: 4096 }),
          'mmproj-F16.gguf': flashProjector({ projectionDim: 2560 }),
        }),
      );
      expect((await discoverLocalChatModels(dir))[0]?.supportsImages).toBe(true);

      const flatDir = modelsDir('qwen4-flat-config-only', {
        'mmproj-BF16.gguf': flashProjector(),
        'qwen3.8-flash-next-gguf/config.json': JSON.stringify({
          model_type: 'qwen4_exp',
          vision_config: { hidden_size: 1152 },
        }),
        'qwen3.8-flash-next-gguf/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf': flashBackbone(),
      });
      expect(await discoverLocalChatModels(flatDir)).toEqual([
        expect.objectContaining({
          name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
          modelType: 'qwen4_exp',
          format: 'gguf',
          supportsImages: false,
        }),
      ]);
    });

    it('advertises supportsImages: true when symlinked variant-folder shards pair a projector in their logical parent dir', async () => {
      const external = modelsDir('qwen4-symlink-external-blobs', {
        'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf': flashBackbone(),
        'Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf': 'shard',
        'Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf': 'shard',
        'Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf': 'shard',
      });
      const dir = modelsDir('qwen4-symlink-logical-parent', {
        'qwen3.8-flash-next-gguf/mmproj-BF16.gguf': flashProjector(),
      });
      const variantDir = join(dir, 'qwen3.8-flash-next-gguf', 'UD-Q4_K_XL');
      mkdirSync(variantDir, { recursive: true });
      for (const k of [1, 2, 3, 4]) {
        const name = `Qwen3.8-Flash-Next-UD-Q4_K_XL-0000${k}-of-00004.gguf`;
        symlinkSync(join(external, name), join(variantDir, name));
      }

      // Valid projector exists ONLY in the logical repo root (`qwen3.8-flash-next-gguf/`).
      expect(await discoverLocalChatModels(dir)).toEqual([
        expect.objectContaining({
          name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
          modelType: 'qwen4_exp',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);

      // Canonical sibling takes precedence over logical parent (tied canonical siblings fail closed).
      writeFileSync(join(external, 'mmproj-a-BF16.gguf'), flashProjector());
      writeFileSync(join(external, 'mmproj-b-BF16.gguf'), flashProjector());
      expect((await discoverLocalChatModels(dir))[0]?.supportsImages).toBe(false);

      // Logical sibling takes precedence over canonical sibling.
      writeFileSync(join(variantDir, 'mmproj-F16.gguf'), flashProjector());
      expect((await discoverLocalChatModels(dir))[0]?.supportsImages).toBe(true);

      // Flat symlinked GGUF directly in modelsDir never scans modelsDir's parent.
      const flatWrapper = join(tmp, 'qwen4-flat-symlink-guard');
      const flatModels = join(flatWrapper, 'models');
      const flatExternal = join(flatWrapper, 'external-flat');
      mkdirSync(flatModels, { recursive: true });
      mkdirSync(flatExternal, { recursive: true });
      writeFileSync(join(flatWrapper, 'mmproj-BF16.gguf'), flashProjector());
      writeFileSync(join(flatExternal, 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf'), flashBackbone());
      symlinkSync(
        join(flatExternal, 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf'),
        join(flatModels, 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf'),
      );
      expect((await discoverLocalChatModels(flatModels))[0]?.supportsImages).toBe(false);
    });
  });

  describe('hy_v4_flash GGUF vision projector discovery', () => {
    type GgufValue = string | { bool: boolean } | { u32: number };
    const ggufWith = (architecture: string, extra: Record<string, GgufValue> = {}): Buffer => {
      const entries: [string, GgufValue][] = [['general.architecture', architecture], ...Object.entries(extra)];
      const header = Buffer.alloc(24);
      header.write('GGUF');
      header.writeUInt32LE(3, 4);
      header.writeBigUInt64LE(BigInt(entries.length), 16);
      const encodeString = (value: string): Buffer => {
        const bytes = Buffer.from(value);
        const length = Buffer.alloc(8);
        length.writeBigUInt64LE(BigInt(bytes.length));
        return Buffer.concat([length, bytes]);
      };
      const encodeU32 = (value: number): Buffer => {
        const buf = Buffer.alloc(4);
        buf.writeUInt32LE(value);
        return buf;
      };
      return Buffer.concat([
        header,
        ...entries.flatMap(([key, value]) => {
          if (typeof value === 'string') return [encodeString(key), encodeU32(8), encodeString(value)];
          if ('bool' in value) return [encodeString(key), encodeU32(7), Buffer.from([value.bool ? 1 : 0])];
          return [encodeString(key), encodeU32(4), encodeU32(value.u32)];
        }),
      ]);
    };

    const hy4Backbone = (embeddingLength = 4096): Buffer =>
      ggufWith('hy_v4_flash', { 'hy_v4_flash.embedding_length': { u32: embeddingLength } });

    const hy4Projector = (opts?: {
      hasVisionEncoder?: boolean;
      projectorType?: string;
      projectionDim?: number | null;
    }): Buffer =>
      ggufWith('clip', {
        'clip.has_vision_encoder': { bool: opts?.hasVisionEncoder ?? true },
        'clip.projector_type': opts?.projectorType ?? 'hy_v4_flash',
        ...(opts?.projectionDim === null ? {} : { 'clip.vision.projection_dim': { u32: opts?.projectionDim ?? 4096 } }),
      });

    const hy4RootFiles = (extra: Record<string, string | Buffer> = {}): Record<string, string | Buffer> => ({
      'hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf': hy4Backbone(),
      'hy4-flash-gguf/Hy4-flash-Q4_K_M-00002-of-00002.gguf': 'shard',
      ...Object.fromEntries(Object.entries(extra).map(([path, contents]) => [`hy4-flash-gguf/${path}`, contents])),
    });

    const hy4VariantFiles = (extra: Record<string, string | Buffer> = {}): Record<string, string | Buffer> => ({
      'hy4-flash-gguf/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf': hy4Backbone(),
      'hy4-flash-gguf/Q4_K_M/Hy4-flash-Q4_K_M-00002-of-00002.gguf': 'shard',
      ...Object.fromEntries(Object.entries(extra).map(([path, contents]) => [`hy4-flash-gguf/${path}`, contents])),
    });

    it('advertises supportsImages: true when a matching mmproj-Hy4-flash-bf16.gguf sits beside the shards', async () => {
      const dir = modelsDir('hy4-sibling-mmproj', hy4RootFiles({ 'mmproj-Hy4-flash-bf16.gguf': hy4Projector() }));
      expect(await discoverLocalChatModels(dir)).toEqual([
        expect.objectContaining({
          name: 'Hy4-flash-Q4_K_M',
          modelType: 'hy_v4_flash',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);
    });

    it('advertises supportsImages: true when a parent or sibling mmproj-Hy4-flash-bf16.gguf matches variant-folder shards', async () => {
      const parentDir = modelsDir(
        'hy4-parent-mmproj',
        hy4VariantFiles({ 'mmproj-Hy4-flash-bf16.gguf': hy4Projector() }),
      );
      expect(await discoverLocalChatModels(parentDir)).toEqual([
        expect.objectContaining({
          name: 'Hy4-flash-Q4_K_M',
          modelType: 'hy_v4_flash',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);

      const siblingDir = modelsDir(
        'hy4-variant-sibling-mmproj',
        hy4VariantFiles({ 'Q4_K_M/mmproj-Hy4-flash-bf16.gguf': hy4Projector() }),
      );
      expect(await discoverLocalChatModels(siblingDir)).toEqual([
        expect.objectContaining({
          name: 'Hy4-flash-Q4_K_M',
          modelType: 'hy_v4_flash',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);
    });

    it('advertises supportsImages: false when mmproj is absent, mismatched, unranked, or ambiguous', async () => {
      const cases: ReadonlyArray<readonly [string, Record<string, string | Buffer>]> = [
        ['missing', hy4RootFiles()],
        ['wrong-dim', hy4RootFiles({ 'mmproj-Hy4-flash-bf16.gguf': hy4Projector({ projectionDim: 2560 }) })],
        ['missing-dim', hy4RootFiles({ 'mmproj-Hy4-flash-bf16.gguf': hy4Projector({ projectionDim: null }) })],
        [
          'wrong-projector-type',
          hy4RootFiles({ 'mmproj-Hy4-flash-bf16.gguf': hy4Projector({ projectorType: 'qwen3vl_merger' }) }),
        ],
        [
          'no-vision-encoder',
          hy4RootFiles({ 'mmproj-Hy4-flash-bf16.gguf': hy4Projector({ hasVisionEncoder: false }) }),
        ],
        ['unranked-q8', hy4RootFiles({ 'mmproj-Hy4-flash-q8_0.gguf': hy4Projector() })],
        [
          'tied-bf16',
          hy4RootFiles({
            'mmproj-a-bf16.gguf': hy4Projector(),
            'mmproj-b-BF16.gguf': hy4Projector(),
          }),
        ],
      ];
      for (const [label, files] of cases) {
        const dir = modelsDir(`hy4-no-vision-${label}`, files);
        expect(await discoverLocalChatModels(dir), label).toEqual([
          expect.objectContaining({
            name: 'Hy4-flash-Q4_K_M',
            modelType: 'hy_v4_flash',
            supportsImages: false,
          }),
        ]);
      }
    });

    it('ignores a mismatched projector beside a valid one and never scans modelsDir for a flat repo GGUF', async () => {
      const dir = modelsDir(
        'hy4-mismatched-and-valid',
        hy4RootFiles({
          'mmproj-Hy4-flash-bf16.gguf': hy4Projector({ projectionDim: 2560 }),
          'mmproj-Hy4-flash-f16.gguf': hy4Projector({ projectionDim: 4096 }),
        }),
      );
      expect((await discoverLocalChatModels(dir))[0]?.supportsImages).toBe(true);

      const flatDir = modelsDir('hy4-flat-modelsdir-mmproj', {
        'mmproj-Hy4-flash-bf16.gguf': hy4Projector(),
        'hy4-flash-gguf/config.json': JSON.stringify({
          model_type: 'hy_v4_flash',
          vision_config: { hidden_size: 1152 },
        }),
        'hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf': hy4Backbone(),
        'hy4-flash-gguf/Hy4-flash-Q4_K_M-00002-of-00002.gguf': 'shard',
      });
      expect(await discoverLocalChatModels(flatDir)).toEqual([
        expect.objectContaining({
          name: 'Hy4-flash-Q4_K_M',
          modelType: 'hy_v4_flash',
          format: 'gguf',
          supportsImages: false,
        }),
      ]);
    });

    it('advertises supportsImages: true when symlinked variant-folder shards pair a projector in their logical parent dir', async () => {
      const external = modelsDir('hy4-symlink-external-blobs', {
        'Hy4-flash-Q4_K_M-00001-of-00002.gguf': hy4Backbone(),
        'Hy4-flash-Q4_K_M-00002-of-00002.gguf': 'shard',
      });
      const dir = modelsDir('hy4-symlink-logical-parent', {
        'hy4-flash-gguf/mmproj-Hy4-flash-bf16.gguf': hy4Projector(),
      });
      const variantDir = join(dir, 'hy4-flash-gguf', 'Q4_K_M');
      mkdirSync(variantDir, { recursive: true });
      for (const k of [1, 2]) {
        const name = `Hy4-flash-Q4_K_M-0000${k}-of-00002.gguf`;
        symlinkSync(join(external, name), join(variantDir, name));
      }

      expect(await discoverLocalChatModels(dir)).toEqual([
        expect.objectContaining({
          name: 'Hy4-flash-Q4_K_M',
          modelType: 'hy_v4_flash',
          format: 'gguf',
          supportsImages: true,
        }),
      ]);
    });
  });
});

describe('discoverLocalChatModels — a folder that Locate made', () => {
  const WEIGHT = 'Qwen3.8-27B-UD-Q4_K_XL.gguf';
  const CONFIG = JSON.stringify({ model_type: 'qwen3_5', text_config: { max_position_embeddings: 262144 } });

  /** A user's folder `<tmp>/<name>` with the weight and, when asked, its projector. */
  function userFolder(name: string, mmproj: boolean): string {
    const dir = join(tmp, name);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, WEIGHT), minimalGguf('qwen35'));
    if (mmproj) writeFileSync(join(dir, 'mmproj-BF16.gguf'), minimalGguf('clip'));
    return dir;
  }

  /** A models dir with the app's folder `qwen3.8-27b-gguf`: its own config.json, and `add` for the weights. */
  function appFolder(name: string, add: (app: string) => void): string {
    const models = join(tmp, name);
    const app = join(models, 'qwen3.8-27b-gguf');
    mkdirSync(app, { recursive: true });
    writeFileSync(join(app, 'config.json'), CONFIG);
    add(app);
    return models;
  }

  // Mutation: drop the dead-link skip → red (the folder lists as an MLX model through its config.json).
  it('lists nothing for a folder whose weight links are dead, at the root or in a variant folder', async () => {
    const root = appFolder('located-dead-root', (app) => {
      symlinkSync(join(tmp, 'disk-away', WEIGHT), join(app, WEIGHT));
    });
    const variant = appFolder('located-dead-variant', (app) => {
      mkdirSync(join(app, 'UD-Q4_K_XL'));
      symlinkSync(join(tmp, 'disk-away', WEIGHT), join(app, 'UD-Q4_K_XL', WEIGHT));
    });
    for (const dir of [root, variant]) {
      const failures: string[] = [];
      expect(await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).toEqual([]);
      expect(failures).toEqual([]);
    }
  });

  it('lists the live GGUF of a folder that also holds a dead link', async () => {
    const user = userFolder('located-live-user', false);
    const models = appFolder('located-live-and-dead', (app) => {
      linkSync(join(user, WEIGHT), join(app, WEIGHT));
      symlinkSync(join(tmp, 'disk-away', 'mmproj-BF16.gguf'), join(app, 'mmproj-BF16.gguf'));
    });
    expect(await discoverLocalChatModels(models)).toEqual([
      expect.objectContaining({ name: 'Qwen3.8-27B-UD-Q4_K_XL', modelType: 'qwen3_5', supportsImages: false }),
    ]);
  });

  it('lists nothing for a split set or a safetensors checkpoint with one part whose link is dead', async () => {
    const user = join(tmp, 'located-part-user');
    mkdirSync(user, { recursive: true });
    const parts = [1, 2].map((i) => `Flash-UD-Q4_K_XL-0000${i}-of-00002.gguf`);
    writeFileSync(join(user, parts[0]!), minimalGguf('qwen4exp'));
    writeFileSync(join(user, 'model-00001-of-00002.safetensors'), 'w');
    const splitRoot = appFolder('located-part-gguf', (app) => {
      symlinkSync(join(user, parts[0]!), join(app, parts[0]!));
      symlinkSync(join(tmp, 'disk-away', parts[1]!), join(app, parts[1]!));
    });
    const splitVariant = appFolder('located-part-variant', (app) => {
      mkdirSync(join(app, 'UD-Q4_K_XL'));
      symlinkSync(join(user, parts[0]!), join(app, 'UD-Q4_K_XL', parts[0]!));
      symlinkSync(join(tmp, 'disk-away', parts[1]!), join(app, 'UD-Q4_K_XL', parts[1]!));
    });
    const safetensors = appFolder('located-part-safetensors', (app) => {
      symlinkSync(join(user, 'model-00001-of-00002.safetensors'), join(app, 'model-00001-of-00002.safetensors'));
      symlinkSync(
        join(tmp, 'disk-away', 'model-00002-of-00002.safetensors'),
        join(app, 'model-00002-of-00002.safetensors'),
      );
    });
    const listed = await Promise.all(
      [splitRoot, splitVariant, safetensors].map(async (dir) => (await discoverLocalChatModels(dir)).length),
    );
    expect(listed).toEqual([0, 0, 0]);
  });

  it('lists a shared folder (second names) by its file id, with images from the app folder', async () => {
    const user = userFolder('located-shared-user', true);
    const models = appFolder('located-shared', (app) => {
      linkSync(join(user, WEIGHT), join(app, WEIGHT));
      linkSync(join(user, 'mmproj-BF16.gguf'), join(app, 'mmproj-BF16.gguf'));
    });
    expect(await discoverLocalChatModels(models)).toEqual([
      expect.objectContaining({
        name: 'Qwen3.8-27B-UD-Q4_K_XL',
        path: join(models, 'qwen3.8-27b-gguf', WEIGHT),
        modelType: 'qwen3_5',
        format: 'gguf',
        supportsImages: true,
      }),
    ]);
  });

  it('lists a linked folder by its file id, with images only when the projector is beside the real weight', async () => {
    for (const mmproj of [true, false]) {
      const user = userFolder(`located-linked-user-${mmproj}`, mmproj);
      const models = appFolder(`located-linked-${mmproj}`, (app) => {
        symlinkSync(join(user, WEIGHT), join(app, WEIGHT));
      });
      expect(await discoverLocalChatModels(models)).toEqual([
        expect.objectContaining({
          name: 'Qwen3.8-27B-UD-Q4_K_XL',
          path: join(models, 'qwen3.8-27b-gguf', WEIGHT),
          modelType: 'qwen3_5',
          supportsImages: mmproj,
        }),
      ]);
    }
  });
});

describe('bareGgufFamily — a GGUF with no config.json beside it', () => {
  const ARCHITECTURES = MODEL_FAMILY_DATA.flatMap((row) =>
    'ggufArchitectures' in row ? row.ggufArchitectures.map((architecture) => [row.id, architecture] as const) : [],
  );
  const NAMES = ['Model-Q4_K_M.gguf', 'Model-UD-Q4_K_XL.gguf', 'Model-UD-Q4_K_XL-00001-of-00002.gguf'];

  it.each(ARCHITECTURES.flatMap(([family, architecture]) => NAMES.map((name) => [family, architecture, name])))(
    'agrees with discovery for %s (%s) named %s',
    async (_family, architecture, name) => {
      const dir = modelsDir(`bare-${architecture}-${name}`, { [`repo/${name}`]: minimalGguf(architecture) });
      const listed = await discoverLocalChatModels(dir, { includeDecisions: true });
      const family = bareGgufFamily(name, architecture);
      expect(listed.map((model) => model.modelType)).toEqual(family === undefined ? [] : [family]);
    },
  );

  it('names the family of Hy4-flash, Qwen3.8-Flash-Next, Qwen3 and Qwen3-MoE, and none for an asset-requiring family', () => {
    expect(bareGgufFamily('Hy4-flash-Q4_K_M-00001-of-00002.gguf', 'hy_v4_flash')).toBe('hy_v4_flash');
    expect(bareGgufFamily('Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf', 'qwen4exp')).toBe('qwen4_exp');
    expect(bareGgufFamily('Qwen3-0.6B-Q4_K_M.gguf', 'qwen3')).toBe('qwen3');
    expect(bareGgufFamily('Qwen3-0.6B-Q4_K_M.gguf', { architecture: 'qwen3' })).toBe('qwen3');
    expect(
      bareGgufFamily('Legacy-Qwen35-Q4_K_M.gguf', { architecture: 'qwen3', isQwen3NonDense: true }),
    ).toBeUndefined();
    expect(bareGgufFamily('Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf', 'qwen3moe')).toBe('qwen3_moe');
    expect(bareGgufFamily('Qwen3-235B-A22B-UD-Q4_K_XL-00001-of-00002.gguf', 'qwen3moe')).toBe('qwen3_moe');
    expect(bareGgufFamily('gemma-4-UD-Q4_K_XL.gguf', 'gemma4')).toBeUndefined();
    expect(bareGgufFamily('Model-Q4_K_M.gguf', 'llama')).toBeUndefined();
    expect(bareGgufFamily('Hy4-flash-Q4_K_M-00002-of-00002.gguf', 'hy_v4_flash')).toBeUndefined();
  });
});

describe('discoverLocalChatModels — per-checkpoint Qwen3.5/3.6 vs Qwen3.8 reasoningEfforts', () => {
  const QWEN36_TEMPLATE = '{%- if enable_thinking is false -%}<think>\n\n</think>{%- endif -%}';
  const QWEN38_TEMPLATE = "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}";
  const BINARY = [
    { value: 'none', label: 'Off' },
    { value: 'high', label: 'High', default: true },
  ];
  const FIVE_LEVEL = [
    { value: 'none', label: 'Off' },
    { value: 'low', label: 'Low' },
    { value: 'medium', label: 'Medium' },
    { value: 'high', label: 'High', default: true },
    { value: 'xhigh', label: 'X-High' },
  ];

  function gpt2Gguf(architecture: string, opts: { chatTemplate: string; tokenTypes?: number[] }): Buffer {
    const str = (value: string): Buffer => {
      const bytes = Buffer.from(value, 'utf8');
      const length = Buffer.alloc(8);
      length.writeBigUInt64LE(BigInt(bytes.length));
      return Buffer.concat([length, bytes]);
    };
    const u32 = (value: number): Buffer => {
      const buf = Buffer.alloc(4);
      buf.writeUInt32LE(value);
      return buf;
    };
    const u64 = (value: number): Buffer => {
      const buf = Buffer.alloc(8);
      buf.writeBigUInt64LE(BigInt(value));
      return buf;
    };
    const strArray = (items: string[]): Buffer => Buffer.concat([u32(9), u32(8), u64(items.length), ...items.map(str)]);
    const i32Array = (items: number[]): Buffer => {
      const payload = Buffer.alloc(items.length * 4);
      items.forEach((value, idx) => payload.writeInt32LE(value, idx * 4));
      return Buffer.concat([u32(9), u32(5), u64(items.length), payload]);
    };
    const tokenTypes = opts.tokenTypes ?? [1, 1];
    const entries: Buffer[] = [
      Buffer.concat([str('general.architecture'), u32(8), str(architecture)]),
      Buffer.concat([str('tokenizer.ggml.model'), u32(8), str('gpt2')]),
      Buffer.concat([str('tokenizer.ggml.tokens'), strArray(['a', 'b'])]),
      Buffer.concat([str('tokenizer.ggml.token_type'), i32Array(tokenTypes)]),
      Buffer.concat([str('tokenizer.ggml.merges'), strArray(['a b'])]),
      Buffer.concat([str('tokenizer.chat_template'), u32(8), str(opts.chatTemplate)]),
    ];
    const header = Buffer.alloc(24);
    header.write('GGUF');
    header.writeUInt32LE(3, 4);
    header.writeBigUInt64LE(BigInt(entries.length), 16);
    return Buffer.concat([header, ...entries]);
  }

  it('resolves binary vs multi-level reasoningEfforts from chat_template.jinja, tokenizer_config.json, and GGUF metadata', async () => {
    const dir = modelsDir('qwen35-vs-qwen38-efforts', {
      'qwen36-mlx/config.json': JSON.stringify({ model_type: 'qwen3_5' }),
      'qwen36-mlx/chat_template.jinja': QWEN36_TEMPLATE,
      'qwen38-mlx/config.json': JSON.stringify({ model_type: 'qwen3_5' }),
      'qwen38-mlx/tokenizer_config.json': JSON.stringify({ chat_template: QWEN38_TEMPLATE }),
      'qwen36-gguf/Qwen3.6-27B-UD-Q4_K_XL.gguf': gpt2Gguf('qwen35', {
        chatTemplate: QWEN36_TEMPLATE,
      }),
      'qwen38-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf': gpt2Gguf('qwen35', {
        chatTemplate: QWEN38_TEMPLATE,
      }),
      'qwen35-bare-gguf/Qwen3.5-9B-UD-Q4_K_XL.gguf': minimalGguf('qwen35'),
    });

    const found = await discoverLocalChatModels(dir);
    const byName = new Map(found.map((model) => [model.name, model]));

    expect(byName.get('qwen36-mlx')?.traits.reasoningEfforts).toEqual(BINARY);
    expect(byName.get('qwen38-mlx')?.traits.reasoningEfforts).toEqual(FIVE_LEVEL);
    expect(byName.get('Qwen3.6-27B-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(BINARY);
    expect(byName.get('Qwen3.8-27B-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(FIVE_LEVEL);
    expect(byName.get('Qwen3.5-9B-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(BINARY);
  });

  it('mirrors native GGUF embedded GPT-2 tokenizer template overwrite precedence based on tokenizer.json presence', async () => {
    const dir = modelsDir('qwen38-gguf-embedded-precedence', {
      // No tokenizer.json: native write_embedded_gpt2_tokenizer overwrites sidecar template with GGUF template.
      'no-tok-json/Qwen3.8-NoTok-UD-Q4_K_XL.gguf': gpt2Gguf('qwen35', { chatTemplate: QWEN38_TEMPLATE }),
      'no-tok-json/chat_template.jinja': QWEN36_TEMPLATE,
      // With tokenizer.json: native skips write_embedded_gpt2_tokenizer, so sidecar template wins.
      'with-tok-json/Qwen3.8-WithTok-UD-Q4_K_XL.gguf': gpt2Gguf('qwen35', { chatTemplate: QWEN38_TEMPLATE }),
      'with-tok-json/chat_template.jinja': QWEN36_TEMPLATE,
      'with-tok-json/tokenizer.json': '{}',
      // With tokenizer.json and NO template sidecars: native never extracts the GGUF template.
      'with-tok-no-tpl/Qwen3.8-TokNoTpl-UD-Q4_K_XL.gguf': gpt2Gguf('qwen35', { chatTemplate: QWEN38_TEMPLATE }),
      'with-tok-no-tpl/tokenizer.json': '{}',
      // Mismatched tokens/token_type counts: embedded GPT-2 check fails, so sidecar template wins.
      'bad-tok-len/Qwen3.8-BadLen-UD-Q4_K_XL.gguf': gpt2Gguf('qwen35', {
        chatTemplate: QWEN38_TEMPLATE,
        tokenTypes: [1],
      }),
      'bad-tok-len/chat_template.jinja': QWEN36_TEMPLATE,
    });

    const found = await discoverLocalChatModels(dir);
    const byName = new Map(found.map((model) => [model.name, model]));

    expect(byName.get('Qwen3.8-NoTok-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(FIVE_LEVEL);
    expect(byName.get('Qwen3.8-WithTok-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(BINARY);
    expect(byName.get('Qwen3.8-TokNoTpl-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(BINARY);
    expect(byName.get('Qwen3.8-BadLen-UD-Q4_K_XL')?.traits.reasoningEfforts).toEqual(BINARY);
  });

  it('resolves Qwen4-35B-A3B 4-level efforts and 1M GGUF context_length vs Flash-Next 5-level efforts under qwen4_exp', async () => {
    const QWEN4_TEMPLATE = "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}";
    const FLASH_NEXT_TEMPLATE = "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}";
    const QWEN4_FOUR_LEVEL = [
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'high', label: 'High', default: true },
      { value: 'xhigh', label: 'X-High' },
    ];
    const FLASH_FIVE_LEVEL = [
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High' },
      { value: 'xhigh', label: 'X-High', default: true },
    ];

    const gpt2GgufWithContext = (architecture: string, chatTemplate: string, contextLength?: number): Buffer => {
      const base = gpt2Gguf(architecture, { chatTemplate });
      if (contextLength === undefined) return base;
      const key = Buffer.from(`${architecture}.context_length`, 'utf8');
      const keyLen = Buffer.alloc(8);
      keyLen.writeBigUInt64LE(BigInt(key.length));
      const kvType = Buffer.alloc(4);
      kvType.writeUInt32LE(4);
      const kvVal = Buffer.alloc(4);
      kvVal.writeUInt32LE(contextLength);
      const patched = Buffer.from(base);
      patched.writeBigUInt64LE(patched.readBigUInt64LE(16) + 1n, 16);
      return Buffer.concat([patched, keyLen, key, kvType, kvVal]);
    };

    const dir = modelsDir('qwen4-vs-flash-next', {
      'qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf': gpt2GgufWithContext(
        'qwen4exp',
        QWEN4_TEMPLATE,
        1_048_576,
      ),
      'qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf': 'engram',
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf': gpt2GgufWithContext(
        'qwen4exp',
        FLASH_NEXT_TEMPLATE,
        262_144,
      ),
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf': 'experts',
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00003-of-00004.gguf': 'experts',
      'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00004-of-00004.gguf': 'engram',
      'qwen4-35b-a3b-hf/config.json': JSON.stringify({
        architectures: ['Qwen4MoeForConditionalGeneration'],
        model_type: 'qwen4_moe',
        text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 1_048_576 },
        vision_config: { depth: 27 },
      }),
      'qwen4-35b-a3b-hf/model.safetensors': 'bf16-stub',
      'qwen4-35b-a3b-hf/chat_template.jinja': QWEN4_TEMPLATE,
    });

    const found = await discoverLocalChatModels(dir);
    const byName = new Map(found.map((model) => [model.name, model]));

    expect(byName.get('Qwen4-35B-A3B-UD-Q4_K_XL')).toMatchObject({
      modelType: 'qwen4_exp',
      contextWindow: 1_048_576,
      traits: expect.objectContaining({ reasoningEfforts: QWEN4_FOUR_LEVEL }),
    });
    expect(byName.get('Qwen3.8-Flash-Next-UD-Q4_K_XL')).toMatchObject({
      modelType: 'qwen4_exp',
      contextWindow: 262_144,
      traits: expect.objectContaining({ reasoningEfforts: FLASH_FIVE_LEVEL }),
    });
    expect(byName.get('qwen4-35b-a3b-hf')).toMatchObject({
      modelType: 'qwen4_exp',
      contextWindow: 1_048_576,
      supportsImages: true,
      traits: expect.objectContaining({ reasoningEfforts: QWEN4_FOUR_LEVEL }),
    });
  });

  it('ignores adjacent tokenizer.json / tokenizer_config.json / config.json overrides for qwen4_exp GGUFs', async () => {
    const QWEN4_TEMPLATE = "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}";
    const FLASH_NEXT_TEMPLATE = "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}";
    const QWEN4_FOUR_LEVEL = [
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'high', label: 'High', default: true },
      { value: 'xhigh', label: 'X-High' },
    ];
    const FLASH_FIVE_LEVEL = [
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High' },
      { value: 'xhigh', label: 'X-High', default: true },
    ];

    const gpt2GgufWithContext = (architecture: string, chatTemplate: string, contextLength: number): Buffer => {
      const base = gpt2Gguf(architecture, { chatTemplate });
      const key = Buffer.from(`${architecture}.context_length`, 'utf8');
      const keyLen = Buffer.alloc(8);
      keyLen.writeBigUInt64LE(BigInt(key.length));
      const kvType = Buffer.alloc(4);
      kvType.writeUInt32LE(4);
      const kvVal = Buffer.alloc(4);
      kvVal.writeUInt32LE(contextLength);
      const patched = Buffer.from(base);
      patched.writeBigUInt64LE(patched.readBigUInt64LE(16) + 1n, 16);
      return Buffer.concat([patched, keyLen, key, kvType, kvVal]);
    };

    const dir = modelsDir('qwen4-gguf-ignores-adjacent-tokenizer', {
      'qwen4-with-conflicting-sidecars/Qwen4-35B-A3B-UD-Q4_K_XL.gguf': gpt2GgufWithContext(
        'qwen4exp',
        QWEN4_TEMPLATE,
        1_048_576,
      ),
      'qwen4-with-conflicting-sidecars/config.json': JSON.stringify({
        model_type: 'qwen4_moe',
        text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 262_144 },
      }),
      'qwen4-with-conflicting-sidecars/tokenizer.json': '{}',
      'qwen4-with-conflicting-sidecars/tokenizer_config.json': JSON.stringify({ chat_template: FLASH_NEXT_TEMPLATE }),
      'qwen4-with-conflicting-sidecars/chat_template.jinja': FLASH_NEXT_TEMPLATE,
      'flash-with-conflicting-sidecars/Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf': gpt2GgufWithContext(
        'qwen4exp',
        FLASH_NEXT_TEMPLATE,
        262_144,
      ),
      'flash-with-conflicting-sidecars/tokenizer.json': '{}',
      'flash-with-conflicting-sidecars/tokenizer_config.json': JSON.stringify({ chat_template: QWEN4_TEMPLATE }),
    });

    const found = await discoverLocalChatModels(dir);
    const byName = new Map(found.map((model) => [model.name, model]));

    expect(byName.get('Qwen4-35B-A3B-UD-Q4_K_XL')).toMatchObject({
      modelType: 'qwen4_exp',
      contextWindow: 1_048_576,
      traits: expect.objectContaining({ reasoningEfforts: QWEN4_FOUR_LEVEL }),
    });
    expect(byName.get('Qwen3.8-Flash-Next-UD-Q4_K_XL')).toMatchObject({
      modelType: 'qwen4_exp',
      contextWindow: 262_144,
      traits: expect.objectContaining({ reasoningEfforts: FLASH_FIVE_LEVEL }),
    });
    expect(
      readModelChatTemplateSync(join(dir, 'qwen4-with-conflicting-sidecars', 'Qwen4-35B-A3B-UD-Q4_K_XL.gguf')),
    ).toBe(QWEN4_TEMPLATE);
    expect(
      readModelChatTemplateSync(join(dir, 'flash-with-conflicting-sidecars', 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf')),
    ).toBe(FLASH_NEXT_TEMPLATE);
  });

  it('excludes qwen4_moe FP8 safetensors and config-only directories while keeping BF16, MLX-quantized, and GGUF sidecars', async () => {
    const safetensorsWithDtype = (dtype: string, byteLen: number): Buffer => {
      const header = Buffer.from(
        JSON.stringify({
          'model.language_model.layers.0.self_attn.q_proj.weight': {
            dtype,
            shape: [1, byteLen],
            data_offsets: [0, byteLen],
          },
        }),
        'utf8',
      );
      const len = Buffer.alloc(8);
      len.writeBigUInt64LE(BigInt(header.length));
      return Buffer.concat([len, header, Buffer.alloc(byteLen)]);
    };

    const qwen4MoeBase = {
      architectures: ['Qwen4MoeForConditionalGeneration'],
      model_type: 'qwen4_moe',
      text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 1_048_576 },
    };

    const dir = modelsDir('qwen4-moe-safetensors-filter', {
      // 1. Official FP8 checkpoint (quant_method: "fp8" + F8_E4M3 shards) -> excluded.
      'qwen4-35b-a3b-fp8/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: { quant_method: 'fp8', activation_scheme: 'dynamic' },
      }),
      'qwen4-35b-a3b-fp8/model-00001-of-00002.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      'qwen4-35b-a3b-fp8/model-00002-of-00002.safetensors': safetensorsWithDtype('BF16', 8),
      // 2. FP8 safetensors WITHOUT quantization_config -> still excluded by safetensors header dtype check.
      'qwen4-35b-a3b-fp8-raw/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-fp8-raw/model.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      // 3. Config-only qwen4_moe directory (no primary safetensors, no GGUF) -> excluded.
      'qwen4-35b-a3b-config-only/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-config-only/tokenizer_config.json': JSON.stringify({ chat_template: 'x' }),
      // 4. Supported BF16 safetensors directory -> discovered.
      'qwen4-35b-a3b-bf16/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-bf16/model.safetensors': safetensorsWithDtype('BF16', 8),
      // 5. Supported MLX-quantized safetensors directory -> discovered.
      'qwen4-35b-a3b-mlx-4bit/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization: { bits: 4, group_size: 64, mode: 'affine' },
      }),
      'qwen4-35b-a3b-mlx-4bit/model.safetensors': safetensorsWithDtype('U32', 8),
      // 6. GGUF repo with qwen4_moe sidecar config.json -> discovered as GGUF.
      'qwen4-35b-a3b-gguf/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf': minimalGguf('qwen4exp'),
      'qwen4-35b-a3b-gguf/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf': 'engram',
      // 7. Loadable BF16 qwen4_moe checkpoint whose model.safetensors.index.json references custom.safetensors -> discovered.
      'qwen4-35b-a3b-custom-index/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-custom-index/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.0.self_attn.q_proj.weight': 'custom.safetensors',
        },
      }),
      'qwen4-35b-a3b-custom-index/custom.safetensors': safetensorsWithDtype('BF16', 8),
      // 8. FP8 qwen4_moe checkpoint with an unused BF16 model.safetensors beside model.safetensors.index.json pointing to F8_E4M3 -> excluded.
      'qwen4-35b-a3b-index-overrides-bf16/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-index-overrides-bf16/model.safetensors': safetensorsWithDtype('BF16', 8),
      'qwen4-35b-a3b-index-overrides-bf16/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.0.self_attn.q_proj.weight': 'custom-fp8.safetensors',
        },
      }),
      'qwen4-35b-a3b-index-overrides-bf16/custom-fp8.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      // 9. qwen4_moe checkpoint whose index references a missing shard (despite unused model.safetensors) -> excluded.
      'qwen4-35b-a3b-index-missing-shard/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-index-missing-shard/model.safetensors': safetensorsWithDtype('BF16', 8),
      'qwen4-35b-a3b-index-missing-shard/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.0.self_attn.q_proj.weight': 'missing.safetensors',
        },
      }),
      // 10. qwen4_moe checkpoint whose index escapes model directory via path traversal -> excluded.
      'outside.safetensors': safetensorsWithDtype('BF16', 8),
      'qwen4-35b-a3b-index-traversal/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-35b-a3b-index-traversal/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.0.self_attn.q_proj.weight': '../outside.safetensors',
        },
      }),
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map((m) => [m.name, m.modelType, m.format])).toEqual([
      ['Qwen4-35B-A3B-UD-Q4_K_XL', 'qwen4_exp', 'gguf'],
      ['qwen4-35b-a3b-bf16', 'qwen4_exp', 'mlx'],
      ['qwen4-35b-a3b-custom-index', 'qwen4_exp', 'mlx'],
      ['qwen4-35b-a3b-mlx-4bit', 'qwen4_exp', 'mlx'],
    ]);
  });

  it('does not let an unsupported FP8 safetensors index hide working direct or variant-subfolder GGUFs', async () => {
    const safetensorsWithDtype = (dtype: string, byteLen: number): Buffer => {
      const header = Buffer.from(
        JSON.stringify({
          'model.language_model.layers.0.self_attn.q_proj.weight': {
            dtype,
            shape: [1, byteLen],
            data_offsets: [0, byteLen],
          },
        }),
        'utf8',
      );
      const len = Buffer.alloc(8);
      len.writeBigUInt64LE(BigInt(header.length));
      return Buffer.concat([len, header, Buffer.alloc(byteLen)]);
    };

    const qwen4MoeBase = {
      architectures: ['Qwen4MoeForConditionalGeneration'],
      model_type: 'qwen4_moe',
      text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 1_048_576 },
    };
    const fp8Index = JSON.stringify({
      weight_map: { 'model.language_model.layers.0.self_attn.q_proj.weight': 'custom-fp8.safetensors' },
    });

    const dir = modelsDir('qwen4-fp8-index-keeps-gguf', {
      // (a) FP8 model.safetensors.index.json alongside a direct GGUF shard -> GGUF discovered, FP8 MLX excluded.
      'fp8-with-direct-gguf/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: { quant_method: 'fp8', activation_scheme: 'dynamic' },
      }),
      'fp8-with-direct-gguf/model.safetensors.index.json': fp8Index,
      'fp8-with-direct-gguf/custom-fp8.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      'fp8-with-direct-gguf/Qwen4-Direct-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),

      // (b) FP8 model.safetensors.index.json (raw F8_E4M3 header, no quantization_config) alongside a variant-subfolder GGUF -> variant GGUF discovered, FP8 MLX excluded.
      'fp8-with-variant-gguf/config.json': JSON.stringify(qwen4MoeBase),
      'fp8-with-variant-gguf/model.safetensors.index.json': fp8Index,
      'fp8-with-variant-gguf/custom-fp8.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      'fp8-with-variant-gguf/UD-Q4_K_XL/Qwen4-Variant-UD-Q4_K_XL-00001-of-00002.gguf': minimalGguf('qwen4exp'),
      'fp8-with-variant-gguf/UD-Q4_K_XL/Qwen4-Variant-UD-Q4_K_XL-00002-of-00002.gguf': 'engram',

      // (c) Configless FP8 model.safetensors.index.json beside a direct GGUF -> GGUF still discovered.
      'fp8-configless-direct/model.safetensors.index.json': fp8Index,
      'fp8-configless-direct/custom-fp8.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      'fp8-configless-direct/Qwen4-Configless-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),

      // (d) Variant subfolder itself holding an FP8 index beside its GGUF -> variant GGUF still discovered.
      'fp8-inside-variant/UD-Q4_K_XL/config.json': JSON.stringify(qwen4MoeBase),
      'fp8-inside-variant/UD-Q4_K_XL/model.safetensors.index.json': fp8Index,
      'fp8-inside-variant/UD-Q4_K_XL/custom-fp8.safetensors': safetensorsWithDtype('F8_E4M3', 4),
      'fp8-inside-variant/UD-Q4_K_XL/Qwen4-Nested-UD-Q4_K_XL-00001-of-00002.gguf': minimalGguf('qwen4exp'),
      'fp8-inside-variant/UD-Q4_K_XL/Qwen4-Nested-UD-Q4_K_XL-00002-of-00002.gguf': 'engram',
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map((m) => [m.name, m.modelType, m.format, relative(dir, m.path)])).toEqual([
      [
        'Qwen4-Configless-UD-Q4_K_XL',
        'qwen4_exp',
        'gguf',
        join('fp8-configless-direct', 'Qwen4-Configless-UD-Q4_K_XL.gguf'),
      ],
      ['Qwen4-Direct-UD-Q4_K_XL', 'qwen4_exp', 'gguf', join('fp8-with-direct-gguf', 'Qwen4-Direct-UD-Q4_K_XL.gguf')],
      [
        'Qwen4-Nested-UD-Q4_K_XL',
        'qwen4_exp',
        'gguf',
        join('fp8-inside-variant', 'UD-Q4_K_XL', 'Qwen4-Nested-UD-Q4_K_XL-00001-of-00002.gguf'),
      ],
      [
        'Qwen4-Variant-UD-Q4_K_XL',
        'qwen4_exp',
        'gguf',
        join('fp8-with-variant-gguf', 'UD-Q4_K_XL', 'Qwen4-Variant-UD-Q4_K_XL-00001-of-00002.gguf'),
      ],
    ]);
  });

  it.skipIf(!canChmod)(
    'propagates non-ENOENT I/O errors from unreadable model.safetensors.index.json and safetensors shards to onEntryFailure',
    async () => {
      const safetensorsWithDtype = (dtype: string, byteLen: number): Buffer => {
        const header = Buffer.from(
          JSON.stringify({
            'model.language_model.layers.0.self_attn.q_proj.weight': {
              dtype,
              shape: [1, byteLen],
              data_offsets: [0, byteLen],
            },
          }),
          'utf8',
        );
        const len = Buffer.alloc(8);
        len.writeBigUInt64LE(BigInt(header.length));
        return Buffer.concat([len, header, Buffer.alloc(byteLen)]);
      };

      const qwen4MoeBase = {
        architectures: ['Qwen4MoeForConditionalGeneration'],
        model_type: 'qwen4_moe',
        text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 1_048_576 },
      };

      const dir = modelsDir('qwen4-unreadable-index-and-shard', {
        'unreadable-index/config.json': JSON.stringify(qwen4MoeBase),
        'unreadable-index/model.safetensors.index.json': JSON.stringify({
          weight_map: { 'model.language_model.layers.0.self_attn.q_proj.weight': 'custom.safetensors' },
        }),
        'unreadable-index/custom.safetensors': safetensorsWithDtype('BF16', 8),
        'unreadable-shard/config.json': JSON.stringify(qwen4MoeBase),
        'unreadable-shard/model.safetensors.index.json': JSON.stringify({
          weight_map: { 'model.language_model.layers.0.self_attn.q_proj.weight': 'locked.safetensors' },
        }),
        'unreadable-shard/locked.safetensors': safetensorsWithDtype('BF16', 8),
      });

      const lockedIndex = join(dir, 'unreadable-index', 'model.safetensors.index.json');
      const lockedShard = join(dir, 'unreadable-shard', 'locked.safetensors');
      chmodSync(lockedIndex, 0o000);
      chmodSync(lockedShard, 0o000);
      const failures: string[] = [];
      try {
        expect(await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).toEqual([]);
        expect(failures).toEqual([join(dir, 'unreadable-index'), join(dir, 'unreadable-shard')]);
      } finally {
        chmodSync(lockedIndex, 0o600);
        chmodSync(lockedShard, 0o600);
      }

      const recovered = await discoverLocalChatModels(dir);
      expect(recovered.map((m) => [m.name, m.modelType, m.format])).toEqual([
        ['unreadable-index', 'qwen4_exp', 'mlx'],
        ['unreadable-shard', 'qwen4_exp', 'mlx'],
      ]);
    },
  );

  it('accepts ModelOpt NVFP4 (+ FP8 PLE) qwen4_exp safetensors and reads tokenizer-compat chat templates while rejecting dense FP8 ModelOpt', async () => {
    const safetensorsWithTensors = (
      tensors: Record<string, { dtype: string; byteLen: number; shape?: number[] }>,
    ): Buffer => {
      let offset = 0;
      const entries: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
      for (const [name, { dtype, byteLen, shape }] of Object.entries(tensors)) {
        entries[name] = { dtype, shape: shape ?? [1, byteLen], data_offsets: [offset, offset + byteLen] };
        offset += byteLen;
      }
      const header = Buffer.from(JSON.stringify(entries), 'utf8');
      const len = Buffer.alloc(8);
      len.writeBigUInt64LE(BigInt(header.length));
      return Buffer.concat([len, header, Buffer.alloc(offset)]);
    };

    const qwen4MoeBase = {
      architectures: ['Qwen4MoeForConditionalGeneration'],
      model_type: 'qwen4_moe',
      vision_config: { depth: 27 },
      text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 1_048_576 },
    };

    const radixArkQuantConfig = {
      quant_method: 'modelopt',
      quant_algo: 'MIXED_PRECISION',
      quantized_layers: {
        'model.language_model.layers.0.mlp.experts': { quant_algo: 'NVFP4' },
        'model.language_model.layers.1.ple.ple_embedding.ngram_embedding': { quant_algo: 'FP8' },
      },
      config_groups: {
        group_0: {
          weights: { dynamic: false, num_bits: 4, type: 'float', group_size: 16 },
          targets: ['model.language_model.layers.0.mlp.experts'],
        },
        group_1: {
          weights: { dynamic: false, num_bits: 8, type: 'float' },
          targets: ['model.language_model.layers.1.ple.ple_embedding.ngram_embedding'],
        },
      },
    };

    const qwen4FourLevelTemplate =
      "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}";

    const dir = modelsDir('qwen4-modelopt-nvfp4-and-compat-template', {
      // 1. RadixArk/Qwen4-35B-A3B-NVFP4 layout: MIXED_PRECISION (NVFP4 experts + FP8 PLE ngram_embedding)
      //    with U8 expert weights, F8_E4M3 weight_scale, F8_E4M3 PLE shards, and tokenizer-compat/chat_template.jinja.
      'qwen4-35b-a3b-nvfp4/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: radixArkQuantConfig,
      }),
      'qwen4-35b-a3b-nvfp4/tokenizer_config.json': JSON.stringify({ tokenizer_class: 'Qwen4Tokenizer' }),
      'qwen4-35b-a3b-nvfp4/tokenizer-compat/tokenizer_config.json': JSON.stringify({
        tokenizer_class: 'Qwen2Tokenizer',
      }),
      'qwen4-35b-a3b-nvfp4/tokenizer-compat/chat_template.jinja': qwen4FourLevelTemplate,
      'qwen4-35b-a3b-nvfp4/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight':
            'model-00001-of-00002.safetensors',
          'model.language_model.layers.0.mlp.experts.0.down_proj.weight': 'model-00002-of-00002.safetensors',
          'model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale': 'model-00002-of-00002.safetensors',
          'model.language_model.layers.0.self_attn.q_proj.weight': 'model-00002-of-00002.safetensors',
        },
      }),
      'qwen4-35b-a3b-nvfp4/model-00001-of-00002.safetensors': safetensorsWithTensors({
        'model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight': {
          dtype: 'F8_E4M3',
          byteLen: 4,
        },
      }),
      'qwen4-35b-a3b-nvfp4/model-00002-of-00002.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.mlp.experts.0.down_proj.weight': { dtype: 'U8', byteLen: 8 },
        'model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale': { dtype: 'F8_E4M3', byteLen: 4 },
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', byteLen: 8 },
      }),

      // 2. Pure ModelOpt NVFP4 (`quant_algo: "NVFP4"`) with U8 weights + F8_E4M3 weight_scale -> accepted.
      'qwen4-35b-a3b-pure-nvfp4/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: { quant_method: 'modelopt', quant_algo: 'NVFP4' },
      }),
      'qwen4-35b-a3b-pure-nvfp4/tokenizer-compat/tokenizer_config.json': JSON.stringify({
        chat_template: qwen4FourLevelTemplate,
      }),
      'qwen4-35b-a3b-pure-nvfp4/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.mlp.experts.0.down_proj.weight': { dtype: 'U8', byteLen: 8 },
        'model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale': { dtype: 'F8_E4M3', byteLen: 4 },
      }),

      // 3. ModelOpt MIXED_PRECISION with FP8 on a non-PLE dense linear layer -> rejected.
      'qwen4-35b-a3b-mixed-dense-fp8/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: {
          quant_method: 'modelopt',
          quant_algo: 'MIXED_PRECISION',
          quantized_layers: {
            'model.language_model.layers.0.mlp.experts': { quant_algo: 'NVFP4' },
            'model.language_model.layers.0.self_attn.q_proj': { quant_algo: 'FP8' },
          },
        },
      }),
      'qwen4-35b-a3b-mixed-dense-fp8/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'F8_E4M3', byteLen: 4 },
      }),

      // 4. Pure ModelOpt FP8 (`quant_algo: "FP8"`) -> rejected.
      'qwen4-35b-a3b-modelopt-fp8/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: { quant_method: 'modelopt', quant_algo: 'FP8' },
      }),
      'qwen4-35b-a3b-modelopt-fp8/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'F8_E4M3', byteLen: 4 },
      }),

      // 5. ModelOpt NVFP4 config whose shard secretly holds an F8_E4M3 dense linear weight -> rejected.
      'qwen4-35b-a3b-nvfp4-bad-dense-fp8/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: radixArkQuantConfig,
      }),
      'qwen4-35b-a3b-nvfp4-bad-dense-fp8/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'F8_E4M3', byteLen: 4 },
      }),

      // 6. ModelOpt NVFP4 config whose shard holds a dense NVFP4 U8 projection (`q_proj.weight` + `weight_scale`) -> rejected.
      'qwen4-35b-a3b-nvfp4-dense-u8/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: { quant_method: 'modelopt', quant_algo: 'NVFP4' },
      }),
      'qwen4-35b-a3b-nvfp4-dense-u8/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U8', byteLen: 8 },
        'model.language_model.layers.0.self_attn.q_proj.weight_scale': { dtype: 'F8_E4M3', byteLen: 4 },
      }),

      // 7. ModelOpt NVFP4 + MXFP8 dense projections (`U32` `.weight` + `U8` `.scales`) -> accepted.
      'qwen4-35b-a3b-nvfp4-mxfp8/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: radixArkQuantConfig,
        mxfp8_dense: { bits: 8, group_size: 32 },
      }),
      'qwen4-35b-a3b-nvfp4-mxfp8/tokenizer-compat/chat_template.jinja': qwen4FourLevelTemplate,
      'qwen4-35b-a3b-nvfp4-mxfp8/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.mlp.experts.0.down_proj.weight': { dtype: 'U8', byteLen: 8 },
        'model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale': { dtype: 'F8_E4M3', byteLen: 4 },
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
        'lm_head.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
        'lm_head.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),

      // 8. Bogus `U8` `.scales` paired with a `BF16` `.weight` -> rejected.
      'qwen4-35b-a3b-bad-mxfp8-scales/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization_config: radixArkQuantConfig,
      }),
      'qwen4-35b-a3b-bad-mxfp8-scales/model.safetensors': safetensorsWithTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'BF16', byteLen: 32 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', byteLen: 1 },
      }),
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map((m) => [m.name, m.modelType, m.format, m.variant, m.supportsImages])).toEqual([
      ['qwen4-35b-a3b-nvfp4', 'qwen4_exp', 'mlx', 'NVFP4', true],
      ['qwen4-35b-a3b-nvfp4-mxfp8', 'qwen4_exp', 'mlx', 'NVFP4-MXFP8', true],
      ['qwen4-35b-a3b-pure-nvfp4', 'qwen4_exp', 'mlx', 'NVFP4', true],
    ]);

    const nvfp4Model = found.find((m) => m.name === 'qwen4-35b-a3b-nvfp4')!;
    const pureNvfp4Model = found.find((m) => m.name === 'qwen4-35b-a3b-pure-nvfp4')!;
    expect(nvfp4Model.traits.reasoningEfforts?.map((e) => e.value)).toEqual(['none', 'low', 'high', 'xhigh']);
    expect(pureNvfp4Model.traits.reasoningEfforts?.map((e) => e.value)).toEqual(['none', 'low', 'high', 'xhigh']);

    // Direct helper checks for tokenizer-compat fallback (both async and sync).
    const nvfp4Dir = join(dir, 'qwen4-35b-a3b-nvfp4');
    const pureDir = join(dir, 'qwen4-35b-a3b-pure-nvfp4');
    expect(await readDirectoryChatTemplate(nvfp4Dir)).toBe(qwen4FourLevelTemplate);
    expect(readDirectoryChatTemplateSync(nvfp4Dir)).toBe(qwen4FourLevelTemplate);
    expect(readModelChatTemplateSync(nvfp4Dir)).toBe(qwen4FourLevelTemplate);
    expect(await readDirectoryChatTemplate(pureDir)).toBe(qwen4FourLevelTemplate);
    expect(readDirectoryChatTemplateSync(pureDir)).toBe(qwen4FourLevelTemplate);

    // When root tokenizer.json is absent and tokenizer-compat/tokenizer.json is
    // present, tokenizer-compat/'s template takes precedence over a conflicting
    // root template (matching native load_qwen4_tokenizer & Qwen3Tokenizer).
    writeFileSync(join(nvfp4Dir, 'tokenizer-compat', 'tokenizer.json'), '{}');
    writeFileSync(join(nvfp4Dir, 'chat_template.jinja'), 'top-level-jinja');
    expect(await readDirectoryChatTemplate(nvfp4Dir)).toBe(qwen4FourLevelTemplate);
    expect(readDirectoryChatTemplateSync(nvfp4Dir)).toBe(qwen4FourLevelTemplate);

    // Once a root tokenizer.json is present, root chat_template.jinja wins.
    writeFileSync(join(nvfp4Dir, 'tokenizer.json'), '{}');
    expect(await readDirectoryChatTemplate(nvfp4Dir)).toBe('top-level-jinja');
    expect(readDirectoryChatTemplateSync(nvfp4Dir)).toBe('top-level-jinja');
  });

  it('validates MXFP8 pairing across shards, keeps traditional MLX affine checkpoints, and does not suppress sibling GGUFs on broken MXFP8', async () => {
    const safetensorsWithShapedTensors = (
      tensors: Record<string, { dtype: string; shape: number[]; byteLen: number }>,
    ): Buffer => {
      let offset = 0;
      const entries: Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }> = {};
      for (const [name, { dtype, shape, byteLen }] of Object.entries(tensors)) {
        entries[name] = { dtype, shape, data_offsets: [offset, offset + byteLen] };
        offset += byteLen;
      }
      const header = Buffer.from(JSON.stringify(entries), 'utf8');
      const len = Buffer.alloc(8);
      len.writeBigUInt64LE(BigInt(header.length));
      return Buffer.concat([len, header, Buffer.alloc(offset)]);
    };

    const qwen4MoeBase = {
      architectures: ['Qwen4MoeForConditionalGeneration'],
      model_type: 'qwen4_moe',
      text_config: { model_type: 'qwen4_moe_text', max_position_embeddings: 1_048_576 },
    };

    const dir = modelsDir('qwen4-mxfp8-pairing-and-affine', {
      // 1. Valid same-shard MXFP8 (`U32 [1, 8]` byteLen=32 + `U8 [1, 1]` byteLen=1) -> accepted.
      'mxfp8-same-shard/config.json': JSON.stringify({
        ...qwen4MoeBase,
        mxfp8_dense: { bits: 8, group_size: 32 },
      }),
      'mxfp8-same-shard/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),

      // 2. Valid cross-shard MXFP8 (`U32` `.weight` in shard 1, `U8` `.scales` in shard 2) -> accepted.
      'mxfp8-cross-shard/config.json': JSON.stringify({
        ...qwen4MoeBase,
        mxfp8_dense: { bits: 8, group_size: 32 },
      }),
      'mxfp8-cross-shard/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.0.self_attn.q_proj.weight': 'model-00001-of-00002.safetensors',
          'model.language_model.layers.0.self_attn.q_proj.scales': 'model-00002-of-00002.safetensors',
        },
      }),
      'mxfp8-cross-shard/model-00001-of-00002.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [2, 16], byteLen: 128 },
      }),
      'mxfp8-cross-shard/model-00002-of-00002.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [2, 2], byteLen: 4 },
      }),

      // 3. Orphan `U8` `.scales` (no matching `U32` `.weight`) -> rejected AND does NOT suppress sibling GGUF!
      'mxfp8-orphan-scales-with-gguf/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-orphan-scales-with-gguf/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),
      'mxfp8-orphan-scales-with-gguf/Qwen4-Orphan-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),

      // 3b. Config-less orphan `U8` `.scales` in a variant folder -> does NOT suppress sibling GGUF!
      'mxfp8-configless-orphan/UD-Q4_K_XL/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),
      'mxfp8-configless-orphan/UD-Q4_K_XL/Qwen4-ConfiglessOrphan-UD-Q4_K_XL.gguf': minimalGguf('qwen4exp'),

      // 4. Shape-mismatched `U32` `.weight` + `U8` `.scales` -> rejected.
      'mxfp8-shape-mismatch/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-shape-mismatch/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 2], byteLen: 2 },
      }),

      // 4b. Logical K not divisible by 32 (`K_u32 = 4` -> `K = 16`) -> rejected.
      'mxfp8-bad-k-width/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-bad-k-width/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 4], byteLen: 16 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),

      // 5. Byte-length-mismatched `U8` `.scales` -> rejected.
      'mxfp8-scales-bytelen-mismatch/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-scales-bytelen-mismatch/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 2 },
      }),

      // 5b. Byte-length-mismatched `U32` `.weight` -> rejected.
      'mxfp8-weight-bytelen-mismatch/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-weight-bytelen-mismatch/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 16 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),

      // 5c. Unpaired `U32` `.weight` (no `.scales` in any shard, non-affine config) -> rejected.
      'mxfp8-unpaired-u32-weight/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-unpaired-u32-weight/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
      }),

      // 5d. Duplicate `U8` `.scales` across shards -> rejected.
      'mxfp8-duplicate-scales/config.json': JSON.stringify(qwen4MoeBase),
      'mxfp8-duplicate-scales/model.safetensors.index.json': JSON.stringify({
        weight_map: {
          'model.language_model.layers.0.self_attn.q_proj.weight': 'model-00001-of-00002.safetensors',
          'model.language_model.layers.0.self_attn.q_proj.scales': 'model-00001-of-00002.safetensors',
          'layers.0.self_attn.q_proj.scales': 'model-00002-of-00002.safetensors',
        },
      }),
      'mxfp8-duplicate-scales/model-00001-of-00002.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [1, 8], byteLen: 32 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),
      'mxfp8-duplicate-scales/model-00002-of-00002.safetensors': safetensorsWithShapedTensors({
        'layers.0.self_attn.q_proj.scales': { dtype: 'U8', shape: [1, 1], byteLen: 1 },
      }),

      // 6. Traditional MLX affine quantized Qwen4 (`U32` `.weight` + `BF16` `.scales` + `BF16` `.biases`) -> accepted.
      'qwen4-mlx-affine-full/config.json': JSON.stringify({
        ...qwen4MoeBase,
        quantization: { bits: 4, group_size: 64, mode: 'affine' },
      }),
      'qwen4-mlx-affine-full/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [4, 8], byteLen: 128 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'BF16', shape: [4, 1], byteLen: 8 },
        'model.language_model.layers.0.self_attn.q_proj.biases': { dtype: 'BF16', shape: [4, 1], byteLen: 8 },
      }),

      // 6b. Traditional MLX affine quantized Qwen4 even without explicit `quantization` config -> accepted via `BF16` `.scales`.
      'qwen4-mlx-affine-no-config-block/config.json': JSON.stringify(qwen4MoeBase),
      'qwen4-mlx-affine-no-config-block/model.safetensors': safetensorsWithShapedTensors({
        'model.language_model.layers.0.self_attn.q_proj.weight': { dtype: 'U32', shape: [4, 8], byteLen: 128 },
        'model.language_model.layers.0.self_attn.q_proj.scales': { dtype: 'BF16', shape: [4, 1], byteLen: 8 },
        'model.language_model.layers.0.self_attn.q_proj.biases': { dtype: 'BF16', shape: [4, 1], byteLen: 8 },
      }),
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map((m) => [m.name, m.modelType, m.format, relative(dir, m.path)])).toEqual([
      [
        'Qwen4-ConfiglessOrphan-UD-Q4_K_XL',
        'qwen4_exp',
        'gguf',
        join('mxfp8-configless-orphan', 'UD-Q4_K_XL', 'Qwen4-ConfiglessOrphan-UD-Q4_K_XL.gguf'),
      ],
      [
        'Qwen4-Orphan-UD-Q4_K_XL',
        'qwen4_exp',
        'gguf',
        join('mxfp8-orphan-scales-with-gguf', 'Qwen4-Orphan-UD-Q4_K_XL.gguf'),
      ],
      ['mxfp8-cross-shard', 'qwen4_exp', 'mlx', 'mxfp8-cross-shard'],
      ['mxfp8-same-shard', 'qwen4_exp', 'mlx', 'mxfp8-same-shard'],
      ['qwen4-mlx-affine-full', 'qwen4_exp', 'mlx', 'qwen4-mlx-affine-full'],
      ['qwen4-mlx-affine-no-config-block', 'qwen4_exp', 'mlx', 'qwen4-mlx-affine-no-config-block'],
    ]);
  });

  it('discovers Mistral-native params.json + tekken.json + consolidated*.safetensors NemoChonk checkpoints', async () => {
    const dir = modelsDir('nemochonk-native', {
      'mistralai-nemochonk-nano/params.json': JSON.stringify({
        dim: 3072,
        n_layers: 72,
        head_dim: 256,
        hidden_dim: 12288,
        n_heads: 16,
        n_kv_heads: 1,
        vocab_size: 262144,
        max_position_embeddings: 1_048_576,
        hybrid_layer_pattern: 'M-M*E',
        gdp: { n_qk_heads: 24, n_v_heads: 24, qk_head_dim: 128, v_head_dim: 64 },
        vision_encoder: {
          hidden_size: 2048,
          patch_size: 14,
          spatial_merge_size: 2,
          max_image_size: 1540,
        },
      }),
      'mistralai-nemochonk-nano/tekken.json': '{}',
      'mistralai-nemochonk-nano/consolidated.safetensors.index.json': JSON.stringify({
        weight_map: { 'tok_embeddings.weight': 'consolidated-00001-of-00002.safetensors' },
      }),
      'mistralai-nemochonk-nano/consolidated-00001-of-00002.safetensors': 'shard1',
      'mistralai-nemochonk-nano/consolidated-00002-of-00002.safetensors': 'shard2',
      // A non-NemoChonk params.json without config.json must not fall back to qwen3.
      'unrelated-params/params.json': JSON.stringify({ dim: 4096, n_layers: 32 }),
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found).toHaveLength(1);
    expect(found[0]).toMatchObject({
      name: 'mistralai-nemochonk-nano',
      path: join(dir, 'mistralai-nemochonk-nano'),
      modelType: 'nemochonk',
      contextWindow: 1_048_576,
      supportsImages: true,
      format: 'mlx',
    });
    expect(found[0]!.preset.sampling).toMatchObject({ temperature: 1.0, topP: 1.0, minP: 0.005 });
    expect(found[0]!.traits.reasoningEfforts).toEqual([
      { value: 'low', label: 'Low' },
      { value: 'high', label: 'High', default: true },
      { value: 'max', label: 'Max' },
    ]);
  });

  it('rejects incomplete NemoChonk checkpoints (missing/invalid tekken.json, missing/empty indexed shard, weightless) while discovering complete ones (3B-TS-3)', async () => {
    const nemoParams = JSON.stringify({
      dim: 3072,
      n_layers: 72,
      max_position_embeddings: 1_048_576,
      hybrid_layer_pattern: 'M-M*E',
      gdp: { n_qk_heads: 24, n_v_heads: 24, qk_head_dim: 128, v_head_dim: 64 },
      vision_encoder: { hidden_size: 2048, patch_size: 14, spatial_merge_size: 2, max_image_size: 1540 },
    });
    const twoShardIndex = JSON.stringify({
      weight_map: {
        'tok_embeddings.weight': 'consolidated-00001-of-00002.safetensors',
        'output.weight': 'consolidated-00002-of-00002.safetensors',
      },
    });

    const dir = modelsDir('nemochonk-completeness', {
      // 1. Complete indexed native NemoChonk -> discovered.
      'complete-indexed/params.json': nemoParams,
      'complete-indexed/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'complete-indexed/consolidated.safetensors.index.json': twoShardIndex,
      'complete-indexed/consolidated-00001-of-00002.safetensors': 'shard1',
      'complete-indexed/consolidated-00002-of-00002.safetensors': 'shard2',

      // 2. Complete unindexed single-file native NemoChonk -> discovered.
      'complete-single/params.json': nemoParams,
      'complete-single/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'complete-single/consolidated.safetensors': 'weights',

      // 3. Complete HF-style config.json NemoChonk with tekken.json -> discovered.
      'complete-hf-style/config.json': JSON.stringify({ model_type: 'nemochonk', max_position_embeddings: 262_144 }),
      'complete-hf-style/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'complete-hf-style/model.safetensors': 'weights',

      // 4. Standard HF Qwen3 without tekken.json -> still discovered normally.
      'standard-qwen3/config.json': JSON.stringify({ model_type: 'qwen3', max_position_embeddings: 40_960 }),
      'standard-qwen3/model.safetensors': 'weights',

      // 5. Missing tekken.json (native params.json) -> excluded.
      'missing-tekken-native/params.json': nemoParams,
      'missing-tekken-native/consolidated.safetensors': 'weights',

      // 6. Missing tekken.json (HF config.json) -> excluded.
      'missing-tekken-hf/config.json': JSON.stringify({ model_type: 'nemochonk' }),
      'missing-tekken-hf/tokenizer.json': '{}',
      'missing-tekken-hf/model.safetensors': 'weights',

      // 7. Empty 0-byte tekken.json -> excluded.
      'empty-tekken/params.json': nemoParams,
      'empty-tekken/tekken.json': '',
      'empty-tekken/consolidated.safetensors': 'weights',

      // 8. Truncated/malformed tekken.json -> excluded.
      'corrupt-tekken/params.json': nemoParams,
      'corrupt-tekken/tekken.json': '{"config":',
      'corrupt-tekken/consolidated.safetensors': 'weights',

      // 9. Missing shard 2 referenced by consolidated.safetensors.index.json (even with shard 1 visible!) -> excluded.
      'missing-shard-2/params.json': nemoParams,
      'missing-shard-2/tekken.json': '{}',
      'missing-shard-2/consolidated.safetensors.index.json': twoShardIndex,
      'missing-shard-2/consolidated-00001-of-00002.safetensors': 'shard1',

      // 10. Missing shard 2 referenced by index even alongside an unindexed consolidated.safetensors -> excluded.
      'index-overrides-single/params.json': nemoParams,
      'index-overrides-single/tekken.json': '{}',
      'index-overrides-single/consolidated.safetensors': 'single',
      'index-overrides-single/consolidated.safetensors.index.json': twoShardIndex,
      'index-overrides-single/consolidated-00001-of-00002.safetensors': 'shard1',

      // 11. Empty 0-byte shard referenced by index -> excluded.
      'empty-shard/params.json': nemoParams,
      'empty-shard/tekken.json': '{}',
      'empty-shard/consolidated.safetensors.index.json': twoShardIndex,
      'empty-shard/consolidated-00001-of-00002.safetensors': 'shard1',
      'empty-shard/consolidated-00002-of-00002.safetensors': '',

      // 12. Index path traversal escaping modelDir -> excluded.
      'outside.safetensors': 'outside',
      'traversal-index/params.json': nemoParams,
      'traversal-index/tekken.json': '{}',
      'traversal-index/consolidated.safetensors.index.json': JSON.stringify({
        weight_map: { 'tok_embeddings.weight': '../outside.safetensors' },
      }),

      // 13. Weightless NemoChonk (params.json + tekken.json, no weights) -> excluded.
      'weightless-native/params.json': nemoParams,
      'weightless-native/tekken.json': '{}',

      // 14. Weightless HF NemoChonk (config.json + tekken.json, no weights) -> excluded.
      'weightless-hf/config.json': JSON.stringify({ model_type: 'nemochonk' }),
      'weightless-hf/tekken.json': '{}',
    });

    const failures: string[] = [];
    const found = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(found.map((m) => [m.name, m.modelType, m.supportsImages])).toEqual([
      ['complete-hf-style', 'nemochonk', false],
      ['complete-indexed', 'nemochonk', true],
      ['complete-single', 'nemochonk', true],
      ['standard-qwen3', 'qwen3', false],
    ]);
  });

  it('requires every numbered shard 1..=total for unindexed split NemoChonk checkpoints (4B-TS-4)', async () => {
    const nemoParams = JSON.stringify({
      dim: 3072,
      n_layers: 72,
      max_position_embeddings: 1_048_576,
      hybrid_layer_pattern: 'M-M*E',
      gdp: { n_qk_heads: 24, n_v_heads: 24, qk_head_dim: 128, v_head_dim: 64 },
      vision_encoder: { hidden_size: 2048, patch_size: 14, spatial_merge_size: 2, max_image_size: 1540 },
    });

    const dir = modelsDir('nemochonk-unindexed-split', {
      // Missing shard 2 of 2 (no index JSON).
      'consolidated-split/params.json': nemoParams,
      'consolidated-split/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'consolidated-split/consolidated-00001-of-00002.safetensors': 'shard1',

      // HF-style model-00001-of-00002 missing shard 2.
      'model-split/params.json': nemoParams,
      'model-split/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'model-split/model-00001-of-00002.safetensors': 'shard1',

      // Unequal zero-padded digit width -> rejected.
      'bad-width/params.json': nemoParams,
      'bad-width/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'bad-width/consolidated-01-of-00002.safetensors': 'shard1',
      'bad-width/consolidated-02-of-00002.safetensors': 'shard2',

      // Out-of-range shard index / zero total -> rejected.
      'bad-range/params.json': nemoParams,
      'bad-range/tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'bad-range/consolidated-00000-of-00002.safetensors': 'shard0',
      'bad-range/consolidated-00003-of-00002.safetensors': 'shard3',
      'bad-range/consolidated-00001-of-00000.safetensors': 'zero-total',
    });

    const failures: string[] = [];
    expect(await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).toEqual([]);
    expect(failures).toEqual([]);

    // Empty 0-byte shard 2 still fails completeness.
    writeFileSync(join(dir, 'consolidated-split', 'consolidated-00002-of-00002.safetensors'), '');
    expect(await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) })).toEqual([]);
    expect(failures).toEqual([]);

    // Adding non-empty shard 2 makes both split checkpoints complete and discoverable.
    writeFileSync(join(dir, 'consolidated-split', 'consolidated-00002-of-00002.safetensors'), 'shard2');
    writeFileSync(join(dir, 'model-split', 'model-00002-of-00002.safetensors'), 'shard2');
    const discovered = await discoverLocalChatModels(dir, { onEntryFailure: (_e, path) => failures.push(path) });
    expect(failures).toEqual([]);
    expect(discovered.map((m) => [m.name, m.modelType, m.supportsImages])).toEqual([
      ['consolidated-split', 'nemochonk', true],
      ['model-split', 'nemochonk', true],
    ]);
  });

  it('discovers Muse-Glimmer 1.5 INT4/NVFP4/BF16/GGUF variants cleanly, hides -assistant drafts, and resolves 1.5 vs 1.0 reasoningEfforts', async () => {
    const MUSE_15_TEMPLATE =
      "{%- set reasoning_effort_map = {'low': 1, 'medium': 2, 'high': 3, 'xhigh': 4} -%}{%- set effort = reasoning_effort|default('xhigh') -%}";
    const MUSE_10_TEMPLATE = '{%- if add_generation_prompt -%}<|thought|>{%- endif -%}';
    const MUSE_15_EFFORTS = [
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High' },
      { value: 'xhigh', label: 'X-High', default: true },
    ];
    const MUSE_10_EFFORTS = [
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'high', label: 'High', default: true },
    ];

    const dir = modelsDir('muse-glimmer-15-variants', {
      'Muse-Glimmer-1.5-30B-INT4/config.json': JSON.stringify({
        model_type: 'muse_glimmer',
        architectures: ['MuseGlimmerForConditionalGeneration'],
        text_config: { model_type: 'muse_glimmer_text', max_position_embeddings: 262144 },
        quantization_config: { quant_method: 'fractional_q4' },
      }),
      'Muse-Glimmer-1.5-30B-INT4/generation_config.json': JSON.stringify({
        do_sample: true,
        temperature: 1.0,
        top_p: 0.95,
        top_k: 64,
      }),
      'Muse-Glimmer-1.5-30B-INT4/tokenizer_config.json': JSON.stringify({ chat_template: MUSE_15_TEMPLATE }),
      'Muse-Glimmer-1.5-30B-INT4/model.safetensors': 'weights',

      'Muse-Glimmer-1.5-30B-NVFP4/config.json': JSON.stringify({
        model_type: 'muse_glimmer',
        architectures: ['MuseGlimmerForConditionalGeneration'],
        text_config: { model_type: 'muse_glimmer_text', max_position_embeddings: 262144 },
        quantization_config: {
          quant_method: 'modelopt',
          quant_algo: 'MIXED_PRECISION',
          quantized_layers: { 'model.language_model.layers.0.mlp': { quant_algo: 'NVFP4' } },
        },
      }),
      'Muse-Glimmer-1.5-30B-NVFP4/chat_template.jinja': MUSE_15_TEMPLATE,
      'Muse-Glimmer-1.5-30B-NVFP4/model.safetensors': 'weights',

      'muse-glimmer-1.5-30b-gguf/config.json': JSON.stringify({
        model_type: 'muse_glimmer',
        text_config: { model_type: 'muse_glimmer_text', max_position_embeddings: 262144 },
      }),
      'muse-glimmer-1.5-30b-gguf/tokenizer.json': '{}',
      'muse-glimmer-1.5-30b-gguf/chat_template.jinja': MUSE_15_TEMPLATE,
      'muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf': minimalGguf('muse-glimmer'),

      // Companion draft checkpoints must be hidden from chat discovery.
      'Muse-Glimmer-1.5-30B-INT4-assistant/config.json': JSON.stringify({ architectures: ['DFlash2DraftModel'] }),
      'Muse-Glimmer-1.5-30B-INT4-assistant/model.safetensors': 'draft',

      // Muse-Glimmer 1.0 stays on 1.0 reasoningEfforts and sampling defaults.
      'Muse-Glimmer-30B/config.json': JSON.stringify({
        model_type: 'muse_glimmer',
        text_config: { model_type: 'muse_glimmer_text', max_position_embeddings: 131072 },
      }),
      'Muse-Glimmer-30B/chat_template.jinja': MUSE_10_TEMPLATE,
      'Muse-Glimmer-30B/model.safetensors': 'weights',
    });

    const found = await discoverLocalChatModels(dir);
    const byName = new Map(found.map((model) => [model.name, model]));

    expect(byName.has('Muse-Glimmer-1.5-30B-INT4-assistant')).toBe(false);
    expect(byName.get('Muse-Glimmer-1.5-30B-INT4')).toMatchObject({
      modelType: 'muse_glimmer',
      base: 'Muse-Glimmer-1.5-30B',
      variant: 'INT4',
      contextWindow: 262144,
      traits: expect.objectContaining({ reasoningEfforts: MUSE_15_EFFORTS }),
      preset: expect.objectContaining({
        sampling: expect.objectContaining({ temperature: 1.0, topP: 0.95, topK: 64 }),
      }),
    });
    expect(byName.get('Muse-Glimmer-1.5-30B-NVFP4')).toMatchObject({
      modelType: 'muse_glimmer',
      base: 'Muse-Glimmer-1.5-30B',
      variant: 'NVFP4',
      contextWindow: 262144,
      traits: expect.objectContaining({ reasoningEfforts: MUSE_15_EFFORTS }),
      preset: expect.objectContaining({
        sampling: expect.objectContaining({ temperature: 1.0, topP: 0.95, topK: 64 }),
      }),
    });
    expect(byName.get('Muse-Glimmer-1.5-30B-INT4-Q4_K')).toMatchObject({
      modelType: 'muse_glimmer',
      base: 'Muse-Glimmer-1.5-30B',
      variant: 'INT4-Q4_K',
      format: 'gguf',
      contextWindow: 262144,
      traits: expect.objectContaining({ reasoningEfforts: MUSE_15_EFFORTS }),
    });
    expect(byName.get('Muse-Glimmer-30B')).toMatchObject({
      modelType: 'muse_glimmer',
      contextWindow: 131072,
      traits: expect.objectContaining({ reasoningEfforts: MUSE_10_EFFORTS }),
      preset: expect.objectContaining({
        sampling: expect.objectContaining({ temperature: 0.6, topP: 0.95, topK: 20 }),
      }),
    });
  });
});
