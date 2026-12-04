import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterAll, beforeAll, describe, expect, it } from 'vite-plus/test';

import { discoverMlxModels, type MlxModelInfo } from '../src/models.js';

let modelsDir: string;
let infos: MlxModelInfo[];

async function writeModelDir(name: string, config: unknown): Promise<void> {
  const dir = join(modelsDir, name);
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'config.json'), JSON.stringify(config));
}

function u32(value: number): Buffer {
  const buffer = Buffer.alloc(4);
  buffer.writeUInt32LE(value);
  return buffer;
}

function u64(value: number): Buffer {
  const buffer = Buffer.alloc(8);
  buffer.writeBigUInt64LE(BigInt(value));
  return buffer;
}

function ggufString(value: string): Buffer {
  const bytes = Buffer.from(value, 'utf8');
  return Buffer.concat([u64(bytes.length), bytes]);
}

function minimalGguf(architecture: string): Buffer {
  return Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(0),
    u64(1),
    ggufString('general.architecture'),
    u32(8),
    ggufString(architecture),
  ]);
}

beforeAll(async () => {
  modelsDir = await mkdtemp(join(tmpdir(), 'mlx-agent-models-'));

  // qwen3_5 with the REAL nesting: max_position_embeddings under text_config.
  await writeModelDir('alpha-qwen35', {
    model_type: 'qwen3_5',
    text_config: { max_position_embeddings: 32768 },
    vision_config: { model_type: 'qwen3_5', hidden_size: 1152 },
  });
  // gemma4 with a root max_position_embeddings; the bogus text_config value
  // pins the read priority (root wins).
  await writeModelDir('beta-gemma', {
    model_type: 'gemma4_text',
    max_position_embeddings: 8192,
    text_config: { max_position_embeddings: 999999 },
    vision_config: { model_type: 'gemma4_vision', hidden_size: 768 },
  });
  // No max_position_embeddings anywhere → documented family fallback.
  await writeModelDir('gamma-fallback', { model_type: 'qwen3_5' });
  // lfm2_moe is loadable via the agent-local MoE launch preset
  // (LFM2.5-8B-A1B) — it MUST be discovered, not skipped.
  await writeModelDir('lfm-moe', { model_type: 'lfm2_moe' });
  // A malformed marker must stay fail-closed even for a multimodal family.
  await writeModelDir('zeta-malformed-vision', {
    model_type: 'qwen3_5_moe',
    vision_config: [],
  });
  await writeModelDir('zulu-qwen35-moe-vision', {
    model_type: 'qwen3_5_moe',
    vision_config: { model_type: 'qwen3_5', hidden_size: 1152 },
  });
  await writeModelDir('zz-gemma-unified-vision', {
    model_type: 'gemma4_text',
    unified_vision_config: { model_type: 'gemma4_unified_vision', hidden_size: 768 },
  });
  // `unified_vision_config` is a Gemma-only marker; Qwen must not infer image
  // support from it.
  await writeModelDir('zzz-qwen-unified-only', {
    model_type: 'qwen3_5',
    unified_vision_config: { model_type: 'qwen3_5', hidden_size: 1152 },
  });

  // All of the below must be skipped silently:
  await mkdir(join(modelsDir, 'no-config-dir'), { recursive: true }); // no config.json
  await writeModelDir('harrier-embed', { model_type: 'harrier' }); // non-generative
  await writeFile(join(modelsDir, 'notes.txt'), 'not a model dir'); // plain file

  infos = await discoverMlxModels(modelsDir);
});

afterAll(async () => {
  await rm(modelsDir, { recursive: true, force: true });
});

describe('discoverMlxModels', () => {
  it('returns only chat-capable model dirs, sorted by name', () => {
    expect(infos.map((m) => m.discovered.name)).toEqual([
      'alpha-qwen35',
      'beta-gemma',
      'gamma-fallback',
      'lfm-moe',
      'zeta-malformed-vision',
      'zulu-qwen35-moe-vision',
      'zz-gemma-unified-vision',
      'zzz-qwen-unified-only',
    ]);
  });

  it('detects the model type and records the full path', () => {
    const [qwen, gemma] = infos;
    expect(qwen!.discovered).toEqual({
      name: 'alpha-qwen35',
      path: join(modelsDir, 'alpha-qwen35'),
      modelType: 'qwen3_5',
    });
    expect(gemma!.discovered.modelType).toBe('gemma4');
  });

  it('builds an agent model entry with dir name as id and name and zero cost', () => {
    for (const info of infos) {
      expect(info.agentModel.id).toBe(info.discovered.name);
      expect(info.agentModel.name).toBe(info.discovered.name);
      expect(info.agentModel.cost).toEqual({ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 });
    }
  });

  it('advertises images for Gemma and Qwen checkpoints with a valid vision_config', () => {
    expect(infos[0]!.agentModel.input).toEqual(['text', 'image']);
    expect(infos[1]!.agentModel.input).toEqual(['text', 'image']);
    expect(infos[5]!.agentModel.input).toEqual(['text', 'image']);
  });

  it('accepts unified_vision_config only for Gemma', () => {
    expect(infos[6]!.agentModel.input).toEqual(['text', 'image']);
    expect(infos[7]!.agentModel.input).toEqual(['text']);
  });

  it('stays text-only without a valid multimodal vision_config', () => {
    expect(infos[2]!.agentModel.input).toEqual(['text']);
    expect(infos[3]!.agentModel.input).toEqual(['text']);
    expect(infos[4]!.agentModel.input).toEqual(['text']);
  });

  it('flags reasoning for Qwen3.5, Gemma4, and LFM2 MoE', () => {
    const [qwen, gemma, fallback, moe] = infos;
    expect(qwen!.agentModel.reasoning).toBe(true);
    expect(gemma!.agentModel.reasoning).toBe(true);
    expect(fallback!.agentModel.reasoning).toBe(true);
    expect(moe!.agentModel.reasoning).toBe(true);
  });

  it('exposes only Gemma4 distinct thinking modes', () => {
    expect(infos[1]!.agentModel.thinkingLevelMap).toEqual({
      minimal: 'minimal',
      low: null,
      medium: null,
      high: 'high',
    });
    expect(infos[0]!.agentModel.thinkingLevelMap).toBeUndefined();
  });

  it('discovers lfm2_moe with lfm2-family traits and the first-class MoE preset', () => {
    const moe = infos[3]!;
    expect(moe.discovered).toEqual({
      name: 'lfm-moe',
      path: join(modelsDir, 'lfm-moe'),
      modelType: 'lfm2_moe',
    });
    expect(moe.agentModel.reasoning).toBe(true);
    expect(moe.agentModel.contextWindow).toBe(128000); // LFM2.5 family fallback window
    expect(moe.agentModel.maxTokens).toBe(8192); // agent-local lfm2_moe preset maxOutputTokens
  });

  it('reads contextWindow from text_config.max_position_embeddings (qwen3_5 nesting)', () => {
    expect(infos[0]!.agentModel.contextWindow).toBe(32768);
  });

  it('prefers the root max_position_embeddings over text_config', () => {
    expect(infos[1]!.agentModel.contextWindow).toBe(8192);
  });

  it('falls back to the documented family default when config carries no window', () => {
    expect(infos[2]!.agentModel.contextWindow).toBe(262144);
  });

  it('sources maxTokens from the family launch preset', () => {
    const [qwen, gemma, fallback] = infos;
    expect(qwen!.agentModel.maxTokens).toBe(81920);
    expect(gemma!.agentModel.maxTokens).toBe(16384);
    expect(fallback!.agentModel.maxTokens).toBe(81920);
  });

  it('returns an empty list for an unreadable models dir', async () => {
    expect(await discoverMlxModels(join(modelsDir, 'does-not-exist'))).toEqual([]);
  });

  it('discovers Qwen3.8 variants without persisting automatic draft paths or exposing a draft model', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-shared-dflash-'));
    try {
      const target = join(root, 'qwen3.8-27b-mxfp4-mlx');
      const draft = join(root, 'qwen3.8-27b-dflash2');
      await mkdir(target);
      await mkdir(draft);
      await writeFile(join(target, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      await writeFile(
        join(draft, 'config.json'),
        JSON.stringify({ model_type: 'qwen3', architectures: ['DFlash2DraftModel'] }),
      );
      await writeFile(join(draft, 'model.safetensors'), 'weights');
      await writeFile(join(root, 'Qwen3.8-27B-UD-Q4_K_XL.gguf'), minimalGguf('qwen35'));
      const models = await discoverMlxModels(root);
      expect(models).toHaveLength(2);
      expect(models.every((model) => model.discovered.draftModelPath === undefined)).toBe(true);
      expect(models.some((model) => model.discovered.path === draft)).toBe(false);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it.each(['qwen4_exp', 'qwen4_exp_text'])('advertises %s images only with a vision config', async (model_type) => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-qwen4-vision-'));
    try {
      const model = join(root, 'model');
      await mkdir(model);
      await writeFile(join(model, 'model.safetensors'), 'weights');
      for (const vision_config of [{ hidden_size: 16 }, {}, null]) {
        await writeFile(join(model, 'config.json'), JSON.stringify({ model_type, vision_config }));
        const [entry] = await discoverMlxModels(root);
        expect(entry!.discovered.modelType).toBe('qwen4_exp');
        expect(entry!.agentModel.input).toEqual(vision_config?.hidden_size ? ['text', 'image'] : ['text']);
      }
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('discovers Qwen4 GGUF variants and first splits without sidecars, preferring converted targets', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-qwen4-splits-'));
    try {
      const direct = join(root, 'direct.GGUF');
      const split = join(root, 'split');
      await mkdir(split);
      const first = join(split, 'UD-Q4_K_XL-00001-of-00002.GgUf');
      for (const path of [direct, first, join(split, 'UD-Q4_K_XL-00002-of-00002.gguf'), join(split, 'mmproj.gguf')]) {
        await writeFile(path, minimalGguf('qwen4exp'));
      }
      const entries = await discoverMlxModels(root);
      expect(entries.map((e) => e.discovered.path).sort()).toEqual([direct, first].sort());
      expect(entries.map((e) => e.agentModel.id).sort()).toEqual(['direct', 'split-UD-Q4_K_XL']);
      expect(entries.every((e) => e.discovered.modelType === 'qwen4_exp' && e.agentModel.input.length === 1)).toBe(
        true,
      );
      await writeFile(join(split, 'config.json'), JSON.stringify({ model_type: 'qwen4_exp' }));
      await writeFile(join(split, 'model.safetensors'), 'converted weights');
      expect((await discoverMlxModels(root)).map((e) => e.discovered.path).sort()).toEqual([direct, split].sort());
      await rm(join(split, 'model.safetensors'));
      await writeFile(first, minimalGguf('qwen35'));
      expect((await discoverMlxModels(root)).map((e) => e.discovered.path)).toEqual([direct]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('discovers every nested Q<number>_K_XL and Q<number>_K_M target by its direct GGUF path', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-xl-gguf-'));
    try {
      const repo = join(root, 'qwen38-gguf');
      await mkdir(repo, { recursive: true });
      await writeFile(
        join(repo, 'config.json'),
        JSON.stringify({ model_type: 'qwen3_5', text_config: { max_position_embeddings: 65536 } }),
      );
      const draft = join(repo, 'draft');
      await mkdir(draft, { recursive: true });
      await writeFile(
        join(draft, 'config.json'),
        JSON.stringify({
          model_type: 'qwen3',
          architectures: ['DFlash2DraftModel'],
          dflash_config: { block_size: 8 },
        }),
      );
      await writeFile(join(draft, 'model.safetensors'), 'draft weights');
      await Promise.all([
        writeFile(join(repo, 'Qwen3.8-27B-UD-Q3_K_XL.gguf'), minimalGguf('qwen35')),
        writeFile(join(repo, 'Qwen3.8-27B-UD-Q4_K_XL.gguf'), minimalGguf('qwen35')),
        writeFile(join(repo, 'Qwen3.8-27B-UD-Q4_K_M.gguf'), minimalGguf('qwen35')),
        writeFile(join(repo, 'Qwen3.8-27B-Q4_K_S.gguf'), 'ordinary variant'),
        writeFile(join(repo, 'imatrix_unsloth.gguf'), 'imatrix'),
        writeFile(join(repo, 'mmproj-Q4_K_XL.gguf'), 'mmproj'),
        writeFile(join(repo, 'dflash-Q4_K_XL.gguf'), 'draft'),
      ]);

      const discovered = await discoverMlxModels(root);
      expect(discovered.map((model) => model.discovered)).toEqual([
        {
          name: 'Qwen3.8-27B-UD-Q3_K_XL',
          path: join(repo, 'Qwen3.8-27B-UD-Q3_K_XL.gguf'),
          modelType: 'qwen3_5',
        },
        {
          name: 'Qwen3.8-27B-UD-Q4_K_M',
          path: join(repo, 'Qwen3.8-27B-UD-Q4_K_M.gguf'),
          modelType: 'qwen3_5',
        },
        {
          name: 'Qwen3.8-27B-UD-Q4_K_XL',
          path: join(repo, 'Qwen3.8-27B-UD-Q4_K_XL.gguf'),
          modelType: 'qwen3_5',
        },
      ]);
      expect(discovered.map((model) => model.agentModel.contextWindow)).toEqual([65536, 65536, 65536]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('discovers Gemma4 QAT and K-quant targets while excluding their media projectors', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-gemma-gguf-'));
    try {
      const repo = join(root, 'gemma4-gguf');
      await mkdir(repo);
      await writeFile(
        join(repo, 'config.json'),
        JSON.stringify({
          model_type: 'gemma4_unified',
          text_config: { max_position_embeddings: 262144 },
          vision_config: { model_type: 'gemma4_unified_vision' },
        }),
      );
      for (const name of ['gemma-4-12b-it-qat-q4_0.gguf', 'gemma-4-12b-Q6_K.gguf']) {
        await writeFile(join(repo, name), minimalGguf('gemma4'));
      }
      await writeFile(join(repo, 'mmproj-gemma-4-12b-it-qat-q4_0.gguf'), minimalGguf('clip'));
      await writeFile(join(root, 'gemma-4-Q4_K_M.gguf'), minimalGguf('gemma4'));
      await writeFile(join(root, 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
      await writeFile(join(root, 'tokenizer.json'), '{}');
      await writeFile(join(repo, 'tokenizer.json'), '{}');
      const found = await discoverMlxModels(root);
      expect(found.map((entry) => entry.discovered.name)).toEqual([
        'gemma-4-12b-Q6_K',
        'gemma-4-12b-it-qat-q4_0',
        'gemma-4-Q4_K_M',
      ]);
      expect(found.every((entry) => entry.discovered.modelType === 'gemma4')).toBe(true);
      expect(found[0].agentModel.input).toEqual(['text', 'image']);
      expect(found[0].agentModel.contextWindow).toBe(262144);

      // A converted checkpoint remains selectable even when its source XL
      // GGUF is retained beside the SafeTensors weights.
      await writeFile(join(repo, 'model.safetensors'), '');
      await writeFile(join(repo, 'gemma-4-Q4_K_XL.gguf'), minimalGguf('gemma4'));
      const converted = await discoverMlxModels(root);
      expect(converted.map((entry) => entry.discovered.name)).toEqual(['gemma-4-Q4_K_M', 'gemma4-gguf']);
      expect(converted[1].discovered.path).toBe(repo);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  // MUTATION: count the sibling config.json's vision marker for these GGUFs again -> the no-mmproj rows go red.
  it.each([
    ['qwen3_5', 'qwen35', 'Qwen3.8-27B-UD-Q4_K_XL.gguf', true],
    ['gemma4', 'gemma4', 'gemma-4-12b-Q6_K.gguf', true],
    ['qwen3_5_moe', 'qwen35moe', 'Qwen3.8-35B-A3B-UD-Q4_K_XL.gguf', false],
  ])(
    'a %s GGUF sees images only with a sibling mmproj the load can use, not from config.json alone',
    async (model_type, architecture, file, withMmproj) => {
      const root = await mkdtemp(join(tmpdir(), 'mlx-gguf-images-'));
      try {
        const repo = join(root, 'repo');
        await mkdir(repo);
        await writeFile(
          join(repo, 'config.json'),
          JSON.stringify({ model_type, vision_config: { model_type, hidden_size: 1152 } }),
        );
        await writeFile(join(repo, 'tokenizer.json'), '{}');
        await writeFile(join(repo, file), minimalGguf(architecture));
        const inputs = async () => (await discoverMlxModels(root)).map((entry) => entry.agentModel.input);
        expect(await inputs()).toEqual([['text']]);
        await writeFile(join(repo, 'mmproj-F16.gguf'), minimalGguf('clip'));
        expect(await inputs()).toEqual([withMmproj ? ['text', 'image'] : ['text']]);
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    },
  );

  // A Gemma4 GGUF load looks for a projector only when config.json declares a vision tower.
  it.each([
    ['a text-only config', { model_type: 'gemma4_text' }, ['text']],
    [
      'vision_config',
      { model_type: 'gemma4', vision_config: { model_type: 'gemma4_vision', hidden_size: 768 } },
      ['text', 'image'],
    ],
  ])('a gemma4 GGUF with %s and a sibling mmproj', async (_label, config, input) => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-gguf-gemma4-images-'));
    try {
      const repo = join(root, 'repo');
      await mkdir(repo);
      await writeFile(join(repo, 'config.json'), JSON.stringify(config));
      await writeFile(join(repo, 'tokenizer.json'), '{}');
      await writeFile(join(repo, 'gemma-4-12b-Q6_K.gguf'), minimalGguf('gemma4'));
      await writeFile(join(repo, 'mmproj-BF16.gguf'), minimalGguf('clip'));
      expect((await discoverMlxModels(root)).map((entry) => entry.agentModel.input)).toEqual([input]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it.each(['top-level', 'nested'])('rejects %s GGUF headers that disagree with sibling assets', async (layout) => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-mixed-gguf-'));
    try {
      const repo = layout === 'top-level' ? root : join(root, 'gemma-assets');
      await mkdir(repo, { recursive: true });
      await writeFile(join(repo, 'config.json'), JSON.stringify({ model_type: 'gemma4' }));
      await writeFile(join(repo, 'tokenizer.json'), '{}');
      await writeFile(join(repo, 'gemma-Q4_K_XL.gguf'), minimalGguf('gemma4'));
      await writeFile(join(repo, 'qwen-Q4_K_XL.gguf'), minimalGguf('qwen35'));
      await writeFile(join(repo, 'renamed-projector.gguf'), minimalGguf('clip'));
      await writeFile(join(repo, 'broken.gguf'), 'broken');
      expect((await discoverMlxModels(root)).map((model) => model.discovered)).toEqual([
        { name: 'gemma-Q4_K_XL', path: join(repo, 'gemma-Q4_K_XL.gguf'), modelType: 'gemma4' },
      ]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it.each(['model.safetensors', 'weights.safetensors', 'model-00001-of-00002.safetensors'])(
    'keeps a converted Qwen directory with %s and a retained XL GGUF selectable',
    async (weights) => {
      const root = await mkdtemp(join(tmpdir(), 'mlx-converted-qwen-'));
      try {
        const repo = join(root, 'qwen3.8-mxfp4-mlx');
        await mkdir(repo);
        await writeFile(join(repo, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
        await writeFile(join(repo, weights), 'converted weights');
        await writeFile(join(repo, 'source-Q4_K_XL.gguf'), minimalGguf('qwen35'));
        expect((await discoverMlxModels(root)).map((model) => model.discovered)).toEqual([
          { name: 'qwen3.8-mxfp4-mlx', path: repo, modelType: 'qwen3_5' },
        ]);
      } finally {
        await rm(root, { recursive: true, force: true });
      }
    },
  );

  it('lists all Muse GGUF variants by filename and ignores renamed companions and broken files', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-muse-gguf-'));
    try {
      const repo = join(root, 'muse-glimmer-30b-gguf');
      await mkdir(repo);
      await writeFile(
        join(repo, 'config.json'),
        JSON.stringify({ model_type: 'muse_glimmer', vision_config: { hidden_size: 1536 } }),
      );
      await writeFile(join(repo, 'tokenizer.json'), '{}');
      const names = [
        'Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf',
        'Muse-Glimmer-30B-KQuant-Dynamic-Q4_K_XL.gguf',
        'muse-glimmer-30B-kquant-17gb.gguf',
        'muse-glimmer-30B-kquant-dynamic.gguf',
      ];
      for (const name of names) await writeFile(join(repo, name), minimalGguf('muse-glimmer'));
      for (const [name, arch] of [
        ['dflash-kquant.gguf', 'dflash'],
        ['mmproj-kquant.gguf', 'clip'],
        ['renamed-companion.gguf', 'dflash'],
        ['renamed-projector.gguf', 'clip'],
        ['unrelated-Q4_K_XL.gguf', 'llama'],
      ])
        await writeFile(join(repo, name), minimalGguf(arch));
      await writeFile(join(repo, 'broken.gguf'), 'incomplete download');
      const found = await discoverMlxModels(root);
      expect(found.map((entry) => entry.discovered)).toEqual(
        names.map((name) => ({
          name: name.slice(0, -5),
          path: join(repo, name),
          modelType: 'muse_glimmer',
        })),
      );
      expect(found.every((entry) => entry.agentModel.input.join() === 'text')).toBe(true);

      // Retaining the downloaded XL alongside an imported model must not
      // hide the usable SafeTensors directory or switch it to another variant.
      await writeFile(join(repo, 'model.safetensors'), 'weights');
      expect((await discoverMlxModels(root)).map((entry) => entry.discovered.path)).toEqual([repo]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it.each([1, 2])('keeps %i Muse GGUF targets selectable beside companion SafeTensors', async (count) => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-muse-companion-'));
    try {
      const repo = join(root, 'muse-gguf');
      await mkdir(repo);
      await writeFile(join(repo, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
      await writeFile(join(repo, 'tokenizer.json'), '{}');
      for (const name of ['draft.safetensors', 'vision.safetensors', 'mmproj.safetensors']) {
        await writeFile(join(repo, name), 'companion');
      }
      const targets = ['Muse-Q4_K_XL.gguf', 'Muse-Q6_K.gguf'].slice(0, count).map((name) => join(repo, name));
      for (const target of targets) await writeFile(target, minimalGguf('muse-glimmer'));
      expect((await discoverMlxModels(root)).map((entry) => entry.discovered.path)).toEqual(targets);

      for (const primary of ['model.safetensors', 'weights.safetensors', 'model-00001-of-00002.safetensors']) {
        await writeFile(join(repo, primary), 'primary weights');
        expect((await discoverMlxModels(root)).map((entry) => entry.discovered.path)).toEqual([repo]);
        await rm(join(repo, primary));
      }
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it.each(
    ['gemma4', 'muse_glimmer'].flatMap((family) => ['top-level', 'nested'].map((layout) => ({ family, layout }))),
  )('requires sibling config and tokenizer files for $layout $family GGUFs', async ({ family, layout }) => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-gemma-assets-'));
    try {
      const repo = layout === 'top-level' ? root : join(root, 'gemma-gguf');
      await mkdir(repo, { recursive: true });
      const gguf = join(repo, 'gemma-4-Q4_K_M.gguf');
      await writeFile(gguf, minimalGguf(family === 'muse_glimmer' ? 'muse-glimmer' : 'gemma4'));
      const configPath = join(repo, 'config.json');
      const tokenizerPath = join(repo, 'tokenizer.json');
      const config = JSON.stringify({ model_type: family });

      expect(await discoverMlxModels(root)).toEqual([]);
      await writeFile(configPath, config);
      expect(await discoverMlxModels(root)).toEqual([]);
      await rm(configPath);
      await writeFile(tokenizerPath, '{}');
      expect(await discoverMlxModels(root)).toEqual([]);
      await writeFile(configPath, config);
      expect((await discoverMlxModels(root)).map((entry) => entry.discovered.path)).toEqual([gguf]);

      if (family === 'muse_glimmer') {
        await writeFile(join(repo, 'renamed-companion.gguf'), minimalGguf('dflash'));
        expect((await discoverMlxModels(root)).map((entry) => entry.discovered.path)).toEqual([gguf]);
      }

      // A directory with the required name is not a usable tokenizer file.
      await rm(tokenizerPath);
      await mkdir(tokenizerPath);
      expect(await discoverMlxModels(root)).toEqual([]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('discovers a standalone top-level XL GGUF from its qwen35 header', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-standalone-gguf-'));
    try {
      const gguf = join(root, 'Qwen3.8-27B-UD-Q6_K_XL.gguf');
      await writeFile(gguf, minimalGguf('qwen35'));

      const [discovered] = await discoverMlxModels(root);
      expect(discovered?.discovered).toEqual({
        name: 'Qwen3.8-27B-UD-Q6_K_XL',
        path: gguf,
        modelType: 'qwen3_5',
      });
      expect(discovered?.agentModel.contextWindow).toBe(262144);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('discovers dense qwen3 and sparse qwen3_moe standalone and split GGUFs without sidecars', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-qwen3-gguf-'));
    try {
      const denseDir = join(root, 'qwen3-gguf');
      const moeDir = join(root, 'qwen3-moe-gguf');
      await mkdir(denseDir, { recursive: true });
      await mkdir(moeDir, { recursive: true });

      const denseQ4 = join(denseDir, 'Qwen3-0.6B-Q4_K_M.gguf');
      const denseQ5 = join(denseDir, 'Qwen3-0.6B-UD-Q5_K_XL.gguf');
      const dense8b = join(root, 'Qwen3-8B-UD-Q4_K_XL.gguf');
      const moeSingle = join(moeDir, 'Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf');
      const moeSplit1 = join(moeDir, 'Qwen3-235B-A22B-UD-Q4_K_XL-00001-of-00002.gguf');
      const moeSplit2 = join(moeDir, 'Qwen3-235B-A22B-UD-Q4_K_XL-00002-of-00002.gguf');
      const legacyHybrid = join(root, 'Qwen3.5-Legacy-Hybrid-Q4_K_M.gguf');

      await Promise.all([
        writeFile(denseQ4, minimalGguf('qwen3')),
        writeFile(denseQ5, minimalGguf('qwen3')),
        writeFile(dense8b, minimalGguf('qwen3')),
        writeFile(moeSingle, minimalGguf('qwen3moe')),
        writeFile(moeSplit1, minimalGguf('qwen3moe')),
        writeFile(moeSplit2, 'shard'),
        writeFile(
          legacyHybrid,
          Buffer.concat([
            Buffer.from('GGUF'),
            u32(3),
            u64(0),
            u64(2),
            ggufString('general.architecture'),
            u32(8),
            ggufString('qwen3'),
            ggufString('qwen3.full_attention_interval'),
            u32(4),
            u32(4),
          ]),
        ),
      ]);

      const discovered = await discoverMlxModels(root);
      expect(discovered.map((model) => model.discovered)).toEqual([
        { name: 'Qwen3-0.6B-Q4_K_M', path: denseQ4, modelType: 'qwen3' },
        { name: 'Qwen3-0.6B-UD-Q5_K_XL', path: denseQ5, modelType: 'qwen3' },
        { name: 'Qwen3-235B-A22B-UD-Q4_K_XL', path: moeSplit1, modelType: 'qwen3_moe' },
        { name: 'Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL', path: moeSingle, modelType: 'qwen3_moe' },
        { name: 'Qwen3-8B-UD-Q4_K_XL', path: dense8b, modelType: 'qwen3' },
      ]);
      expect(discovered.find((m) => m.discovered.modelType === 'qwen3')?.agentModel.contextWindow).toBe(40960);
      expect(discovered.find((m) => m.discovered.modelType === 'qwen3_moe')?.agentModel.contextWindow).toBe(262144);
      expect(discovered.every((m) => m.agentModel.input.join() === 'text')).toBe(true);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('does not advertise DFlash2 companions or XL files from unsupported direct-GGUF families', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-nontarget-gguf-'));
    try {
      const draft = join(root, 'qwen38-dflash2');
      await mkdir(draft, { recursive: true });
      await writeFile(
        join(draft, 'config.json'),
        JSON.stringify({ model_type: 'qwen3', architectures: ['DFlash2DraftModel'] }),
      );

      const lfm2 = join(root, 'lfm2-gguf');
      await mkdir(lfm2, { recursive: true });
      await writeFile(join(lfm2, 'config.json'), JSON.stringify({ model_type: 'lfm2' }));
      await writeFile(join(lfm2, 'LFM2-8B-UD-Q5_K_XL.gguf'), 'unsupported direct lfm2');

      const nemotron = join(root, 'nemotron-gguf');
      await mkdir(nemotron, { recursive: true });
      await writeFile(join(nemotron, 'config.json'), JSON.stringify({ model_type: 'nemotron_h' }));
      await writeFile(join(nemotron, 'Nemotron-30B-UD-Q4_K_XL.gguf'), 'unsupported direct nemotron_h');

      const ordinary = join(root, 'qwen38-q4km-gguf');
      await mkdir(ordinary, { recursive: true });
      await writeFile(join(ordinary, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      await writeFile(join(ordinary, 'Qwen3.8-27B-Q4_K_M.gguf'), 'unsupported direct variant');

      expect(await discoverMlxModels(root)).toEqual([]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('keeps a converted SafeTensors model discoverable when it retains an imatrix GGUF', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-converted-imatrix-'));
    try {
      const converted = join(root, 'qwen38-mlx');
      await mkdir(converted, { recursive: true });
      await writeFile(join(converted, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      await writeFile(join(converted, 'model.safetensors'), 'weights');
      await writeFile(join(converted, 'imatrix_unsloth.gguf'), 'calibration');

      expect((await discoverMlxModels(root)).map((model) => model.discovered.name)).toEqual(['qwen38-mlx']);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });

  it('assigns colliding XL model IDs in sorted directory order', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-agent-colliding-xl-'));
    try {
      // Create zeta first so filesystem insertion order disagrees with the
      // stable lexical order discovery must use for persisted model IDs.
      const zeta = join(root, 'zeta-repo');
      const alpha = join(root, 'alpha-repo');
      for (const repo of [zeta, alpha]) {
        await mkdir(repo, { recursive: true });
        await writeFile(join(repo, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
        await writeFile(join(repo, 'Shared-Qwen3.8-UD-Q4_K_XL.gguf'), minimalGguf('qwen35'));
      }

      expect((await discoverMlxModels(root)).map((model) => model.discovered)).toEqual([
        {
          name: 'Shared-Qwen3.8-UD-Q4_K_XL',
          path: join(alpha, 'Shared-Qwen3.8-UD-Q4_K_XL.gguf'),
          modelType: 'qwen3_5',
        },
        {
          name: 'zeta-repo-Shared-Qwen3.8-UD-Q4_K_XL',
          path: join(zeta, 'Shared-Qwen3.8-UD-Q4_K_XL.gguf'),
          modelType: 'qwen3_5',
        },
      ]);
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  });
});
