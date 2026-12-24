import { mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  IMAGE_TASK_ROLES,
  discoverImageModels,
  findImageFiles,
  hasPromptRewriter,
  imageFileRole,
  missingImageRoles,
} from '../src/catalog.js';
import {
  PROMPT_REWRITE_PROFILES,
  PROMPT_REWRITE_SYSTEM_PROMPTS,
  PROMPT_REWRITE_SYSTEM_PROMPT_EDIT,
  PROMPT_REWRITE_SYSTEM_PROMPT_T2I,
  QWEN_IMAGE_2K_SIZES,
  calculateDimensions,
  parseRewriteAnswer,
  resolvePromptRewriteSystemPrompt,
  resolvePromptRewriteSystemPromptAsync,
  resolveRewriteSize,
  splitThinking,
} from '../src/prompt-rewrite.js';

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  await Promise.all(tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

const VAE_21_CONFIG = JSON.stringify({ _class_name: 'AutoencoderKLQwenImage21', z_dim: 64, out_channels: 4 });

function ggufString(text: string): Buffer {
  const bytes = Buffer.from(text, 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length), 0);
  return Buffer.concat([len, bytes]);
}

function ggufKv(key: string, value: string | boolean | number): Buffer {
  const type = Buffer.alloc(4);
  if (typeof value === 'string') {
    type.writeUInt32LE(8, 0);
    return Buffer.concat([ggufString(key), type, ggufString(value)]);
  }
  if (typeof value === 'boolean') {
    type.writeUInt32LE(7, 0);
    return Buffer.concat([ggufString(key), type, Buffer.from([value ? 1 : 0])]);
  }
  type.writeUInt32LE(4, 0);
  const val = Buffer.alloc(4);
  val.writeUInt32LE(value, 0);
  return Buffer.concat([ggufString(key), type, val]);
}

function makeGguf(kvs: Record<string, string | boolean | number>, tensorCount = 1n): Buffer {
  const entries = Object.entries(kvs);
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 'ascii');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(tensorCount, 8);
  header.writeBigUInt64LE(BigInt(entries.length), 16);
  return Buffer.concat([header, ...entries.map(([k, v]) => ggufKv(k, v))]);
}

function makeClipProjector(projectionDim = 4096): Buffer {
  return makeGguf({
    'general.architecture': 'clip',
    'clip.has_vision_encoder': true,
    'clip.projector_type': 'qwen3vl_merger',
    'clip.vision.projection_dim': projectionDim,
  });
}

async function writeCoreQwenImage21(root: string, opts: { flat?: boolean; withVisionProjector?: boolean } = {}) {
  const { flat = false, withVisionProjector = true } = opts;
  const ditDir = flat ? root : join(root, 'Qwen-Image-2.1-GGUF');
  const encDir = flat ? root : join(root, 'Qwen3-VL-8B-Instruct-GGUF');
  const vaeRoot = flat ? root : join(root, 'Qwen-Image-2.1');
  await mkdir(ditDir, { recursive: true });
  await mkdir(encDir, { recursive: true });
  await mkdir(join(vaeRoot, 'vae'), { recursive: true });
  await mkdir(join(vaeRoot, 'processor'), { recursive: true });

  const transformer = join(ditDir, 'Qwen-Image-2.1-Q4_K_M.gguf');
  const textEncoder = join(encDir, 'Qwen3-VL-8B-Instruct-Q8_0.gguf');
  const visionProjector = join(encDir, 'mmproj-BF16.gguf');
  await writeFile(transformer, makeGguf({ 'general.architecture': 'qwen_image' }));
  await writeFile(textEncoder, makeGguf({ 'general.architecture': 'qwen3vl', 'qwen3vl.embedding_length': 4096 }));
  if (withVisionProjector) {
    await writeFile(visionProjector, makeClipProjector(4096));
  }
  await writeFile(join(vaeRoot, 'vae', 'config.json'), VAE_21_CONFIG);
  await writeFile(join(vaeRoot, 'vae', 'diffusion_pytorch_model.safetensors'), Buffer.from('weights'));
  await writeFile(join(vaeRoot, 'processor', 'tokenizer.json'), '{}');

  return { transformer, textEncoder, visionProjector };
}

describe('prompt-rewrite module hygiene and profiles', () => {
  it('stays addon-free (never imports @mlx-node/core)', async () => {
    const src = await readFile(new URL('../src/prompt-rewrite.ts', import.meta.url), 'utf8');
    const promptsSrc = await readFile(new URL('../src/prompt-rewrite-prompts.ts', import.meta.url), 'utf8');
    expect(src).not.toContain('@mlx-node/core');
    expect(promptsSrc).not.toContain('@mlx-node/core');
  });

  it('matches upstream Qwen-Image-2.1 production sampling profiles', () => {
    expect(PROMPT_REWRITE_PROFILES.create).toEqual({
      task: 'create',
      temperature: 1.0,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 1.5,
      presenceContextSize: 16256,
      maxNewTokens: 16256,
      takesImages: false,
      hasRatioFollow: false,
    });
    expect(PROMPT_REWRITE_PROFILES.edit).toEqual({
      task: 'edit',
      temperature: 1.0,
      topP: 0.95,
      topK: 20,
      minP: 0,
      presencePenalty: 0,
      presenceContextSize: 20,
      maxNewTokens: 24000,
      imageMaxPixels: 1024 * 1024,
      takesImages: true,
      hasRatioFollow: true,
    });
    expect(PROMPT_REWRITE_SYSTEM_PROMPTS.create).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_T2I);
    expect(PROMPT_REWRITE_SYSTEM_PROMPTS.edit).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_EDIT);
    expect(PROMPT_REWRITE_SYSTEM_PROMPT_T2I).toContain('# Image Prompt Rewriting Expert');
    expect(PROMPT_REWRITE_SYSTEM_PROMPT_EDIT).toContain('# Edit Prompt Enhancer');
  });
});

describe('splitThinking', () => {
  it('splits pre-filled thinking closed by </think>', () => {
    expect(splitThinking('  step 1\nstep 2  </think>\n{"rewritten_prompt": "ok", "wh_ratio": "3:2"}  ')).toEqual({
      thinking: 'step 1\nstep 2',
      answer: '{"rewritten_prompt": "ok", "wh_ratio": "3:2"}',
    });
  });

  it('strips an explicit leading <think> tag before </think>', () => {
    expect(splitThinking('<think>\nreasoning here\n</think>\nfinal answer')).toEqual({
      thinking: 'reasoning here',
      answer: 'final answer',
    });
  });

  it('treats an unterminated <think> block as all thinking and empty answer', () => {
    expect(splitThinking('<think>ran out of token budget while thinking')).toEqual({
      thinking: 'ran out of token budget while thinking',
      answer: '',
    });
  });

  it('returns empty thinking when no tags are present', () => {
    expect(splitThinking('  {"rewritten_prompt": "plain"}  ')).toEqual({
      thinking: '',
      answer: '{"rewritten_prompt": "plain"}',
    });
  });
});

describe('parseRewriteAnswer', () => {
  it('parses clean JSON for create and strips ratio_follow', () => {
    const raw = JSON.stringify({
      rewritten_prompt: 'A wide cinematic photograph of a misty mountain lake.',
      wh_ratio: '16:9',
      ratio_follow: '<image1>',
    });
    expect(parseRewriteAnswer(raw, 'create')).toEqual({
      rewrittenPrompt: 'A wide cinematic photograph of a misty mountain lake.',
      whRatio: '16:9',
      ratioFollow: '',
      parseOk: true,
    });
  });

  it('parses clean JSON for edit and preserves ratio_follow', () => {
    const raw = JSON.stringify({
      rewritten_prompt: 'Replace the red jacket in <image1> with a navy linen coat.',
      wh_ratio: '',
      ratio_follow: '<image1>',
    });
    expect(parseRewriteAnswer(raw, 'edit')).toEqual({
      rewrittenPrompt: 'Replace the red jacket in <image1> with a navy linen coat.',
      whRatio: '',
      ratioFollow: '<image1>',
      parseOk: true,
    });
  });

  it('repairs trailing commas and raw newlines/tabs inside string literals', () => {
    const raw = '{\n  "rewritten_prompt": "Line one\nLine two\twith tab",\n  "wh_ratio": "3:2",\n}';
    expect(parseRewriteAnswer(raw, 'create')).toEqual({
      rewrittenPrompt: 'Line one\nLine two\twith tab',
      whRatio: '3:2',
      ratioFollow: '',
      parseOk: true,
    });
  });

  it('ignores braces inside JSON string literals and trailing prose braces', () => {
    const raw =
      'Here is the output:\n{"rewritten_prompt": "A chalk sign reading {OPEN} on a brick wall.", "wh_ratio": "2:3"} trailing {noise';
    expect(parseRewriteAnswer(raw, 'create')).toEqual({
      rewrittenPrompt: 'A chalk sign reading {OPEN} on a brick wall.',
      whRatio: '2:3',
      ratioFollow: '',
      parseOk: true,
    });
  });

  it('accepts the upstream rewrited_prompt typo', () => {
    const raw = '{"rewrited_prompt": "A serene bamboo grove at dawn.", "wh_ratio": "4:3"}';
    expect(parseRewriteAnswer(raw, 'create')).toEqual({
      rewrittenPrompt: 'A serene bamboo grove at dawn.',
      whRatio: '4:3',
      ratioFollow: '',
      parseOk: true,
    });
  });

  it('scans multiple top-level JSON objects last-first', () => {
    const raw = [
      '{"rewritten_prompt": "Earlier draft", "wh_ratio": "1:1"}',
      'Revised:',
      '{"rewritten_prompt": "Final polished prompt", "wh_ratio": "3:2"}',
      '{"unrelated": true}',
    ].join('\n');
    expect(parseRewriteAnswer(raw, 'create')).toEqual({
      rewrittenPrompt: 'Final polished prompt',
      whRatio: '3:2',
      ratioFollow: '',
      parseOk: true,
    });
  });

  it('falls back to raw trimmed answer with parseOk=false when non-JSON', () => {
    expect(parseRewriteAnswer('  Just a plain text description with no JSON  ', 'edit')).toEqual({
      rewrittenPrompt: 'Just a plain text description with no JSON',
      whRatio: '',
      ratioFollow: '',
      parseOk: false,
    });
  });
});

describe('resolveRewriteSize', () => {
  it('returns the exact official 2K preset table when targetResolution === 2048', () => {
    for (const [ratio, [width, height]] of Object.entries(QWEN_IMAGE_2K_SIZES)) {
      expect(resolveRewriteSize({ whRatio: ratio, targetResolution: 2048 }), ratio).toEqual({ width, height });
    }
  });

  it('computes 1K multiple-of-32 dimensions by default', () => {
    expect(resolveRewriteSize({ whRatio: '1:1' })).toEqual({ width: 1024, height: 1024 });
    expect(resolveRewriteSize({ whRatio: '16:9' })).toEqual({ width: 1376, height: 768 });
    expect(resolveRewriteSize({ whRatio: '3:2' })).toEqual({ width: 1248, height: 832 });
    expect(resolveRewriteSize({ whRatio: '2:3' })).toEqual({ width: 832, height: 1248 });
  });

  it('computes arbitrary ratios like 21:9 at both 1K and 2K', () => {
    const size1k = resolveRewriteSize({ whRatio: '21:9' });
    expect(size1k).toEqual(calculateDimensions(1024 * 1024, 21 / 9));
    expect(size1k!.width % 32).toBe(0);
    expect(size1k!.height % 32).toBe(0);

    const size2k = resolveRewriteSize({ whRatio: '21:9', targetResolution: 2048 });
    expect(size2k).toEqual(calculateDimensions(2048 * 2048, 21 / 9));
    expect(size2k!.width % 32).toBe(0);
    expect(size2k!.height % 32).toBe(0);
  });

  it('resolves ratio_follow against 1-indexed sourceDimensions', () => {
    const dims = [
      { width: 1000, height: 1000 },
      { width: 1920, height: 1080 },
    ];
    expect(resolveRewriteSize({ ratioFollow: '<image1>', sourceDimensions: dims })).toEqual({
      width: 1024,
      height: 1024,
    });
    expect(resolveRewriteSize({ ratioFollow: '<image2>', sourceDimensions: dims })).toEqual({
      width: 1376,
      height: 768,
    });
    expect(resolveRewriteSize({ ratioFollow: '<image2>', sourceDimensions: dims, targetResolution: 2048 })).toEqual(
      calculateDimensions(2048 * 2048, 1920 / 1080),
    );
  });

  it('clamps extreme ratios to [256, 4096] multiples of 32', () => {
    const wide = resolveRewriteSize({ whRatio: '100:1' });
    expect(wide).toEqual({ width: 4096, height: 256 });
    const tall = resolveRewriteSize({ whRatio: '1:100' });
    expect(tall).toEqual({ width: 256, height: 4096 });
  });

  it('returns undefined for out-of-range or invalid inputs', () => {
    const dims = [{ width: 800, height: 600 }];
    expect(resolveRewriteSize({})).toBeUndefined();
    expect(resolveRewriteSize({ ratioFollow: '<image0>', sourceDimensions: dims })).toBeUndefined();
    expect(resolveRewriteSize({ ratioFollow: '<image2>', sourceDimensions: dims })).toBeUndefined();
    expect(resolveRewriteSize({ ratioFollow: '<image1>' })).toBeUndefined();
    expect(resolveRewriteSize({ whRatio: '0:9' })).toBeUndefined();
    expect(resolveRewriteSize({ whRatio: 'not-a-ratio' })).toBeUndefined();
    expect(resolveRewriteSize({ whRatio: '16:9', targetResolution: 0 })).toBeUndefined();
  });
});

describe('resolvePromptRewriteSystemPrompt', () => {
  it('prefers sibling system_prompt.txt for both GGUF file paths and checkpoint directories', async () => {
    const dir = await makeTempDir('pe-sysprompt-');
    const ggufPath = join(dir, 'Qwen-Image-2.1-PE-T2I-Q8_0.gguf');
    await writeFile(ggufPath, 'stub');
    await writeFile(join(dir, 'system_prompt.txt'), '  Custom checkpoint prompt  \n');

    expect(resolvePromptRewriteSystemPrompt('create', ggufPath)).toBe('Custom checkpoint prompt');
    expect(resolvePromptRewriteSystemPrompt('create', dir)).toBe('Custom checkpoint prompt');
  });

  it('falls back to embedded official prompts when system_prompt.txt is missing or empty', async () => {
    const dir = await makeTempDir('pe-sysprompt-empty-');
    expect(resolvePromptRewriteSystemPrompt('create', dir)).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_T2I);
    expect(resolvePromptRewriteSystemPrompt('edit', dir)).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_EDIT);

    await writeFile(join(dir, 'system_prompt.txt'), '   \n\t  ');
    expect(resolvePromptRewriteSystemPrompt('create', dir)).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_T2I);
    expect(resolvePromptRewriteSystemPrompt('edit')).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_EDIT);
  });

  it('resolvePromptRewriteSystemPromptAsync reads sibling system_prompt.txt asynchronously and falls back cleanly', async () => {
    const dir = await makeTempDir('pe-sysprompt-async-');
    const ggufPath = join(dir, 'Qwen-Image-2.1-PE-I2I-Q8_0.gguf');
    await writeFile(ggufPath, 'stub');

    expect(await resolvePromptRewriteSystemPromptAsync('edit', ggufPath)).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_EDIT);
    expect(await resolvePromptRewriteSystemPromptAsync('create')).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_T2I);

    await writeFile(join(dir, 'system_prompt.txt'), '  Async custom prompt  \n');
    expect(await resolvePromptRewriteSystemPromptAsync('edit', ggufPath)).toBe('Async custom prompt');
    expect(await resolvePromptRewriteSystemPromptAsync('edit', dir)).toBe('Async custom prompt');

    await writeFile(join(dir, 'system_prompt.txt'), ' \n\t ');
    expect(await resolvePromptRewriteSystemPromptAsync('create', dir)).toBe(PROMPT_REWRITE_SYSTEM_PROMPT_T2I);
  });
});

describe('catalog prompt rewriter discovery', () => {
  it('classifies PE-T2I and PE-I2I GGUF filenames without misclassifying mmproj files', () => {
    expect(imageFileRole('Qwen-Image-2.1-PE-T2I-Q8_0.gguf')).toBe('promptRewriterCreate');
    expect(imageFileRole('Qwen-Image-2.1-PE-T2I.Q8_0.gguf')).toBe('promptRewriterCreate');
    expect(imageFileRole('Qwen-Image-2.1-PE-I2I-Q8_0.gguf')).toBe('promptRewriterEdit');
    expect(imageFileRole('Qwen-Image-2.1-PE-I2I.Q8_0.gguf')).toBe('promptRewriterEdit');
    expect(imageFileRole('Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf')).toBeUndefined();
    expect(imageFileRole('mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf')).toBeUndefined();
    expect(imageFileRole('Qwen-Image-2.1-Q4_K_M.gguf')).toBe('transformer');
    expect(imageFileRole('Qwen3-VL-8B-Instruct-Q8_0.gguf')).toBe('textEncoder');
  });

  it('keeps core Qwen-Image-2.1 ready without any PE checkpoints installed', async () => {
    expect(IMAGE_TASK_ROLES.create).toEqual(['transformer', 'textEncoder', 'vae', 'tokenizer']);
    expect(IMAGE_TASK_ROLES.edit).toEqual(['transformer', 'textEncoder', 'visionProjector', 'vae', 'tokenizer']);

    const root = await makeTempDir('image-core-only-');
    await writeCoreQwenImage21(root);

    const files = await findImageFiles(root);
    expect(missingImageRoles('create', files)).toEqual([]);
    expect(missingImageRoles('edit', files)).toEqual([]);
    expect(hasPromptRewriter('create', files)).toBe(false);
    expect(hasPromptRewriter('edit', files)).toBe(false);

    const models = await discoverImageModels(root);
    expect(models).toHaveLength(1);
    expect(models[0]!.tasks).toEqual(['create', 'edit']);
    expect(models[0]!.files.promptRewriterCreate).toBeUndefined();
    expect(models[0]!.files.promptRewriterEdit).toBeUndefined();
    expect(models[0]!.files.promptRewriterEditProjector).toBeUndefined();
  });

  it('discovers LightX2V PE-T2I & PE-I2I Q8_0 GGUF + mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf without colliding with Qwen3-VL mmproj', async () => {
    const root = await makeTempDir('image-lightx2v-pe-');
    const core = await writeCoreQwenImage21(root);

    const peT2iDir = join(root, 'Qwen-Image-2.1-PE-T2I-GGUF');
    const peI2iDir = join(root, 'Qwen-Image-2.1-PE-I2I-GGUF');
    await mkdir(peT2iDir, { recursive: true });
    await mkdir(peI2iDir, { recursive: true });

    const peT2i = join(peT2iDir, 'Qwen-Image-2.1-PE-T2I-Q8_0.gguf');
    const peI2i = join(peI2iDir, 'Qwen-Image-2.1-PE-I2I-Q8_0.gguf');
    const peI2iProj = join(peI2iDir, 'mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf');

    await writeFile(peT2i, makeGguf({ 'general.architecture': 'qwen35', 'qwen35.embedding_length': 4096 }));
    await writeFile(peI2i, makeGguf({ 'general.architecture': 'qwen35', 'qwen35.embedding_length': 4096 }));
    await writeFile(peI2iProj, makeClipProjector(4096));

    const files = await findImageFiles(root);
    expect(files.visionProjector).toBe(core.visionProjector);
    expect(files.promptRewriterCreate).toBe(peT2i);
    expect(files.promptRewriterEdit).toBe(peI2i);
    expect(files.promptRewriterEditProjector).toBe(peI2iProj);
    expect(hasPromptRewriter('create', files)).toBe(true);
    expect(hasPromptRewriter('edit', files)).toBe(true);

    const models = await discoverImageModels(root);
    expect(models).toHaveLength(1);
    expect(models[0]!.files.visionProjector).toBe(core.visionProjector);
    expect(models[0]!.files.promptRewriterCreate).toBe(peT2i);
    expect(models[0]!.files.promptRewriterEdit).toBe(peI2i);
    expect(models[0]!.files.promptRewriterEditProjector).toBe(peI2iProj);
  });

  it('discovers prithivMLmods *.mmproj-bf16.gguf and isolates projectors even in a flat folder', async () => {
    const root = await makeTempDir('image-prithiv-flat-');
    const core = await writeCoreQwenImage21(root, { flat: true });

    const peI2i = join(root, 'Qwen-Image-2.1-PE-I2I.Q8_0.gguf');
    const peI2iProj = join(root, 'Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf');
    await writeFile(peI2i, makeGguf({ 'general.architecture': 'qwen35', 'qwen35.embedding_length': 4096 }));
    await writeFile(peI2iProj, makeClipProjector(4096));

    const files = await findImageFiles(root);
    expect(files.textEncoder).toBe(core.textEncoder);
    expect(files.visionProjector).toBe(core.visionProjector);
    expect(files.promptRewriterEdit).toBe(peI2i);
    expect(files.promptRewriterEditProjector).toBe(peI2iProj);
    expect(hasPromptRewriter('edit', files)).toBe(true);
  });

  it('marks PE-I2I GGUF without its sibling mmproj as not usable for edit', async () => {
    const root = await makeTempDir('image-pe-i2i-no-mmproj-');
    await writeCoreQwenImage21(root);

    const peI2iDir = join(root, 'Qwen-Image-2.1-PE-I2I-GGUF');
    await mkdir(peI2iDir, { recursive: true });
    const peI2i = join(peI2iDir, 'Qwen-Image-2.1-PE-I2I-Q8_0.gguf');
    await writeFile(peI2i, makeGguf({ 'general.architecture': 'qwen35', 'qwen35.embedding_length': 4096 }));

    const files = await findImageFiles(root);
    expect(files.promptRewriterEdit).toBe(peI2i);
    expect(files.promptRewriterEditProjector).toBeUndefined();
    expect(hasPromptRewriter('edit', files)).toBe(false);
  });

  it('discovers safetensors PE-T2I and PE-I2I directories (model_type === qwen3_5) without separate mmproj', async () => {
    const root = await makeTempDir('image-pe-safetensors-');
    await writeCoreQwenImage21(root);

    const t2iDir = join(root, 'Qwen-Image-2.1-PE-T2I');
    const i2iDir = join(root, 'Qwen-Image-2.1-PE-I2I');
    await mkdir(t2iDir, { recursive: true });
    await mkdir(i2iDir, { recursive: true });

    await writeFile(join(t2iDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
    await writeFile(join(t2iDir, 'model.safetensors'), Buffer.from('weights'));
    await writeFile(join(i2iDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5', vision_config: {} }));
    await writeFile(join(i2iDir, 'model-00001-of-00002.safetensors'), Buffer.from('weights-1'));
    await writeFile(join(i2iDir, 'model-00002-of-00002.safetensors'), Buffer.from('weights-2'));

    const files = await findImageFiles(root);
    expect(files.promptRewriterCreate).toBe(t2iDir);
    expect(files.promptRewriterEdit).toBe(i2iDir);
    expect(files.promptRewriterEditProjector).toBeUndefined();
    expect(hasPromptRewriter('create', files)).toBe(true);
    expect(hasPromptRewriter('edit', files)).toBe(true);
  });

  it('ignores sidecar-only or incomplete safetensors PE directories so they do not shadow a valid GGUF install', async () => {
    const root = await makeTempDir('image-pe-safetensors-incomplete-');
    await writeCoreQwenImage21(root);

    // Sorts alphabetically ahead of `z-pe-i2i-gguf`:
    // 1) index pointing only to vision.safetensors
    const brokenDir = join(root, 'a-Qwen-Image-2.1-PE-I2I');
    await mkdir(brokenDir, { recursive: true });
    await writeFile(join(brokenDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5', vision_config: {} }));
    await writeFile(join(brokenDir, 'vision.safetensors'), Buffer.from('sidecar-only'));
    await writeFile(
      join(brokenDir, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'visual.patch_embed': 'vision.safetensors' } }),
    );
    // 2) mismatched shard set (1-of-2 + 1-of-3) that cannot form a complete contiguous set
    const mixedShardDir = join(root, 'b-Qwen-Image-2.1-PE-I2I');
    await mkdir(mixedShardDir, { recursive: true });
    await writeFile(join(mixedShardDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5', vision_config: {} }));
    await writeFile(join(mixedShardDir, 'model-00001-of-00002.safetensors'), Buffer.from('s1'));
    await writeFile(join(mixedShardDir, 'model-00001-of-00003.safetensors'), Buffer.from('s2'));

    const goodDir = join(root, 'z-pe-i2i-gguf');
    await mkdir(goodDir, { recursive: true });
    const peI2i = join(goodDir, 'Qwen-Image-2.1-PE-I2I-Q8_0.gguf');
    const peI2iProj = join(goodDir, 'mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf');
    await writeFile(peI2i, makeGguf({ 'general.architecture': 'qwen35', 'qwen35.embedding_length': 4096 }));
    await writeFile(peI2iProj, makeClipProjector(4096));

    const files = await findImageFiles(root);
    expect(files.promptRewriterEdit).toBe(peI2i);
    expect(files.promptRewriterEditProjector).toBe(peI2iProj);
    expect(hasPromptRewriter('edit', files)).toBe(true);
  });

  it('discovers official HF safetensors PE directories with model-00001..00004.safetensors + model.safetensors.index.json and rejects incomplete or sidecar indices', async () => {
    const root = await makeTempDir('image-pe-hf-index-');
    await writeCoreQwenImage21(root);

    // Official HF layout: model-00001.safetensors..model-00004.safetensors (no `-of-NNNNN` suffix) + index
    const t2iDir = join(root, 'Qwen-Image-2.1-PE-T2I');
    const i2iDir = join(root, 'Qwen-Image-2.1-PE-I2I');
    await mkdir(t2iDir, { recursive: true });
    await mkdir(i2iDir, { recursive: true });

    const shards = [
      'model-00001.safetensors',
      'model-00002.safetensors',
      'model-00003.safetensors',
      'model-00004.safetensors',
    ];
    const indexJson = JSON.stringify({
      metadata: { total_size: 18_000_000_000 },
      weight_map: {
        'model.embed_tokens.weight': 'model-00001.safetensors',
        'model.layers.0.self_attn.q_proj.weight': 'model-00002.safetensors',
        'model.layers.16.mlp.gate_proj.weight': 'model-00003.safetensors',
        'lm_head.weight': 'model-00004.safetensors',
      },
    });

    await writeFile(join(t2iDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
    await writeFile(join(t2iDir, 'model.safetensors.index.json'), indexJson);
    await writeFile(join(i2iDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5', vision_config: {} }));
    await writeFile(join(i2iDir, 'model.safetensors.index.json'), indexJson);
    for (const shard of shards) {
      await writeFile(join(t2iDir, shard), Buffer.from(`t2i-${shard}`));
      await writeFile(join(i2iDir, shard), Buffer.from(`i2i-${shard}`));
    }

    const files = await findImageFiles(root);
    expect(files.promptRewriterCreate).toBe(t2iDir);
    expect(files.promptRewriterEdit).toBe(i2iDir);
    expect(hasPromptRewriter('create', files)).toBe(true);
    expect(hasPromptRewriter('edit', files)).toBe(true);

    // Removing one referenced shard immediately invalidates the indexed directory.
    await rm(join(t2iDir, 'model-00004.safetensors'));
    const afterMissingShard = await findImageFiles(root);
    expect(afterMissingShard.promptRewriterCreate).toBeUndefined();
    expect(afterMissingShard.promptRewriterEdit).toBe(i2iDir);

    // An index referencing sidecar vision.safetensors (even alongside model-00001.safetensors) must be rejected.
    await writeFile(join(t2iDir, 'model-00004.safetensors'), Buffer.from('restored'));
    await writeFile(join(t2iDir, 'vision.safetensors'), Buffer.from('sidecar'));
    await writeFile(
      join(t2iDir, 'model.safetensors.index.json'),
      JSON.stringify({
        weight_map: {
          'model.embed_tokens.weight': 'model-00001.safetensors',
          'visual.patch_embed': 'vision.safetensors',
        },
      }),
    );
    expect((await findImageFiles(root)).promptRewriterCreate).toBeUndefined();
  });
});
