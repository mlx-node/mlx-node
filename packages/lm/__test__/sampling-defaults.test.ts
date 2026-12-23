/// <reference types="node" />

import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { ChatConfig, ChatMessage, ChatResult, ToolCallResult } from '@mlx-node/core';
import { afterAll, describe, expect, it, vi } from 'vite-plus/test';

import { ChatSession, type SessionCapableModel } from '../src/chat-session.js';
import {
  DEEPSEEK_V41_SAMPLING_DEFAULTS,
  GEMMA4_SAMPLING_DEFAULTS,
  HY_V4_FLASH_SAMPLING_DEFAULTS,
  INKLING2_SAMPLING_DEFAULTS,
  K2_SAMPLING_DEFAULTS,
  LFM2_SAMPLING_DEFAULTS,
  MUSE_GLIMMER_15_SAMPLING_DEFAULTS,
  MUSE_GLIMMER_SAMPLING_DEFAULTS,
  NEMOTRON_SAMPLING_DEFAULTS,
  QWEN3_NON_THINKING_SAMPLING_DEFAULTS,
  QWEN35_SAMPLING_DEFAULTS,
  QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
  QWEN4_EXP_SAMPLING_DEFAULTS,
  QWEN_SAMPLING_DEFAULTS,
  launchPresetFor,
} from '../src/family-data.js';
import { readGgufDiscoveryMetadata, readGgufDiscoveryMetadataSync } from '../src/gguf-metadata.js';
import { discoverLocalChatModels } from '../src/model-discovery.js';
import type { ChatStreamEvent } from '../src/stream.js';

vi.mock('@mlx-node/core', () => ({}));

interface CapturingModel extends SessionCapableModel {
  startConfigs: Array<ChatConfig | null | undefined>;
  continueConfigs: Array<ChatConfig | null | undefined>;
  streamStartConfigs: Array<ChatConfig | null | undefined>;
}

function createCapturingModel(opts?: { contextLimits?: SessionCapableModel['contextLimits'] }): CapturingModel {
  const emptyResult: ChatResult = {
    text: 'ok',
    toolCalls: [] as ToolCallResult[],
    thinking: undefined,
    thinkingEnabled: false,
    numTokens: 1,
    promptTokens: 4,
    cachedTokens: 0,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: 'ok',
  };

  const startConfigs: Array<ChatConfig | null | undefined> = [];
  const continueConfigs: Array<ChatConfig | null | undefined> = [];
  const streamStartConfigs: Array<ChatConfig | null | undefined> = [];

  async function* emptyStream(): AsyncGenerator<ChatStreamEvent> {
    yield {
      done: true,
      text: 'ok',
      rawText: 'ok',
      thinking: null,
      thinkingEnabled: false,
      finishReason: 'stop',
      toolCalls: [],
      numTokens: 1,
      promptTokens: 4,
      reasoningTokens: 0,
    };
  }

  const model: CapturingModel = {
    startConfigs,
    continueConfigs,
    streamStartConfigs,
    ...(opts?.contextLimits
      ? {
          contextLimits: opts.contextLimits,
          applyChatTemplate: () => new Uint32Array([1, 2, 3, 4]),
        }
      : {}),
    chatSessionStart: vi.fn(async (_messages: ChatMessage[], config?: ChatConfig | null) => {
      startConfigs.push(config);
      return emptyResult;
    }),
    chatSessionContinue: vi.fn(async (_messages: ChatMessage[], config?: ChatConfig | null) => {
      continueConfigs.push(config);
      return emptyResult;
    }),
    chatSessionContinueTool: vi.fn().mockResolvedValue(emptyResult),
    chatStreamSessionStart: vi.fn((_messages: ChatMessage[], config?: ChatConfig | null) => {
      streamStartConfigs.push(config);
      return emptyStream();
    }),
    chatStreamSessionContinue: vi.fn(() => emptyStream()),
    chatStreamSessionContinueTool: vi.fn(() => emptyStream()),
    resetCaches: vi.fn().mockResolvedValue(undefined),
  };
  return model;
}

describe('official family launch sampling presets', () => {
  it('matches official Qwen4 (qwen4_exp) thinking and non-thinking defaults', () => {
    const preset = launchPresetFor('qwen4_exp')!;
    expect(preset.sampling).toEqual(QWEN4_EXP_SAMPLING_DEFAULTS);
    expect(preset.sampling).toEqual({
      temperature: 1.0,
      topP: 0.95,
      topK: 20,
      minP: 0.0,
      presencePenalty: 0.0,
      repetitionPenalty: 1.0,
    });
    expect(preset.nonThinkingSampling).toEqual(QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS);
    expect(preset.nonThinkingSampling).toEqual({
      temperature: 0.7,
      topP: 0.8,
      topK: 20,
      minP: 0.0,
      presencePenalty: 1.5,
      repetitionPenalty: 1.0,
    });
    expect(preset.maxOutputTokens).toBe(32768);
  });

  it('matches official Gemma4 defaults (temperature 1.0, topP 0.95, topK 64)', () => {
    expect(GEMMA4_SAMPLING_DEFAULTS).toEqual({
      temperature: 1.0,
      topP: 0.95,
      topK: 64,
      minP: 0.0,
      presencePenalty: 0.0,
      repetitionPenalty: 1.0,
    });
    expect(launchPresetFor('gemma4')!.sampling).toEqual(GEMMA4_SAMPLING_DEFAULTS);
    expect(launchPresetFor('gemma4')!.nonThinkingSampling).toBeUndefined();
  });

  it('matches official Qwen3.5 / Qwen3.5 MoE (and Qwen3.6/3.8) thinking and non-thinking defaults', () => {
    for (const family of ['qwen3_5', 'qwen3_5_moe'] as const) {
      const preset = launchPresetFor(family)!;
      expect(preset.sampling).toEqual(QWEN35_SAMPLING_DEFAULTS);
      expect(preset.sampling).toEqual({
        temperature: 1.0,
        topP: 0.95,
        topK: 20,
        minP: 0.0,
        presencePenalty: 0.0,
        repetitionPenalty: 1.0,
      });
      expect(preset.nonThinkingSampling).toEqual(QWEN_SAMPLING_DEFAULTS.instructGeneral);
      expect(preset.nonThinkingSampling).toEqual({
        temperature: 0.7,
        topP: 0.8,
        topK: 20,
        minP: 0.0,
        presencePenalty: 1.5,
        repetitionPenalty: 1.0,
      });
    }
    // Preserves the exported QWEN_SAMPLING_DEFAULTS.thinkingCoding constant at 0.6.
    expect(QWEN_SAMPLING_DEFAULTS.thinkingCoding.temperature).toBe(0.6);
  });

  it('matches official Qwen3 / Qwen3 MoE thinking and non-thinking defaults', () => {
    for (const family of ['qwen3', 'qwen3_moe'] as const) {
      const preset = launchPresetFor(family)!;
      expect(preset.sampling).toEqual(QWEN_SAMPLING_DEFAULTS.thinkingCoding);
      expect(preset.nonThinkingSampling).toEqual(QWEN3_NON_THINKING_SAMPLING_DEFAULTS);
      expect(preset.nonThinkingSampling).toEqual({
        temperature: 0.7,
        topP: 0.8,
        topK: 20,
        minP: 0.0,
        presencePenalty: 0.0,
        repetitionPenalty: 1.0,
      });
    }
  });

  it('keeps other family sampling presets intact', () => {
    expect(launchPresetFor('inkling2')!.sampling).toEqual(INKLING2_SAMPLING_DEFAULTS);
    expect(launchPresetFor('hy_v4_flash')!.sampling).toEqual(HY_V4_FLASH_SAMPLING_DEFAULTS);
    expect(launchPresetFor('lfm2')!.sampling).toEqual(LFM2_SAMPLING_DEFAULTS);
    expect(launchPresetFor('lfm2_moe')!.sampling).toEqual({
      temperature: 0.2,
      topP: 1.0,
      topK: 80,
      minP: 0.0,
      presencePenalty: 0.0,
      repetitionPenalty: 1.05,
    });
    expect(launchPresetFor('deepseek_v41')!.sampling).toEqual(DEEPSEEK_V41_SAMPLING_DEFAULTS);
    expect(launchPresetFor('k2_horizon')!.sampling).toEqual(K2_SAMPLING_DEFAULTS);
    expect(launchPresetFor('muse_glimmer')!.sampling).toEqual(MUSE_GLIMMER_SAMPLING_DEFAULTS);
    expect(launchPresetFor('nemotron_h')!.sampling).toEqual(NEMOTRON_SAMPLING_DEFAULTS);
  });
});

describe('ChatSession non-thinking sampling defaults', () => {
  it('uses thinking defaults by default and for thinking reasoning efforts', async () => {
    const model = createCapturingModel();
    const session = new ChatSession(model, {
      defaultConfig: QWEN4_EXP_SAMPLING_DEFAULTS,
      nonThinkingSamplingDefaults: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
    });

    await session.send('turn 1');
    await session.send('turn 2', { config: { reasoningEffort: 'high' } });

    expect(model.startConfigs[0]).toMatchObject({
      ...QWEN4_EXP_SAMPLING_DEFAULTS,
      reuseCache: true,
    });
    expect(model.continueConfigs[0]).toMatchObject({
      ...QWEN4_EXP_SAMPLING_DEFAULTS,
      reasoningEffort: 'high',
      reuseCache: true,
    });
  });

  it.each(['none', 'off'] as const)(
    'switches to nonThinkingSamplingDefaults when reasoningEffort is "%s"',
    async (effort) => {
      const model = createCapturingModel();
      const session = new ChatSession(model, {
        defaultConfig: { ...QWEN4_EXP_SAMPLING_DEFAULTS, maxNewTokens: 4096 },
        nonThinkingSamplingDefaults: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
      });

      await session.send('quick answer', { config: { reasoningEffort: effort } });

      expect(model.startConfigs[0]).toMatchObject({
        temperature: 0.7,
        topP: 0.8,
        topK: 20,
        minP: 0.0,
        presencePenalty: 1.5,
        repetitionPenalty: 1.0,
        maxNewTokens: 4096,
        reasoningEffort: effort,
        reuseCache: true,
      });
    },
  );

  it('preserves explicit caller overrides on top of nonThinkingSamplingDefaults', async () => {
    const model = createCapturingModel();
    const session = new ChatSession(model, {
      defaultConfig: QWEN4_EXP_SAMPLING_DEFAULTS,
      nonThinkingSamplingDefaults: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
    });

    await session.send('override temp', {
      config: { reasoningEffort: 'none', temperature: 0.2 },
    });

    expect(model.startConfigs[0]).toMatchObject({
      temperature: 0.2,
      topP: 0.8,
      topK: 20,
      minP: 0.0,
      presencePenalty: 1.5,
      repetitionPenalty: 1.0,
      reasoningEffort: 'none',
      reuseCache: true,
    });
  });

  it('does not let explicit undefined overlay keys wipe sampling defaults', async () => {
    const model = createCapturingModel();
    const session = new ChatSession(model, {
      defaultConfig: QWEN4_EXP_SAMPLING_DEFAULTS,
      nonThinkingSamplingDefaults: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
    });

    await session.send('sparse overlay', {
      config: { reasoningEffort: 'none', temperature: undefined, presencePenalty: undefined },
    });

    expect(model.startConfigs[0]).toMatchObject({
      temperature: 0.7,
      topP: 0.8,
      topK: 20,
      minP: 0.0,
      presencePenalty: 1.5,
      repetitionPenalty: 1.0,
      reasoningEffort: 'none',
    });
  });

  it('falls back to defaultConfig.reasoningEffort when overlay omits reasoningEffort', async () => {
    const model = createCapturingModel();
    const session = new ChatSession(model, {
      defaultConfig: { ...QWEN4_EXP_SAMPLING_DEFAULTS, reasoningEffort: 'none' },
      nonThinkingSamplingDefaults: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
    });

    await session.send('default non-thinking');
    await session.send('override to thinking', { config: { reasoningEffort: 'xhigh' } });

    expect(model.startConfigs[0]).toMatchObject({
      ...QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
      reasoningEffort: 'none',
    });
    expect(model.continueConfigs[0]).toMatchObject({
      ...QWEN4_EXP_SAMPLING_DEFAULTS,
      reasoningEffort: 'xhigh',
    });
  });

  it('applies non-thinking defaults consistently through preflightContextCapacity + startFromHistoryStream', async () => {
    const model = createCapturingModel({
      contextLimits: () => ({
        trainedWindowTokens: 4096,
        effectiveWindowTokens: 4096,
        pagedBlockCapacity: 256,
        pagedBlockSize: 16,
      }),
    });
    const session = new ChatSession(model, {
      defaultConfig: QWEN4_EXP_SAMPLING_DEFAULTS,
      nonThinkingSamplingDefaults: QWEN4_EXP_NON_THINKING_SAMPLING_DEFAULTS,
    });

    const messages: ChatMessage[] = [{ role: 'user', content: 'hello' }];
    const constrained = await session.preflightContextCapacity(messages, {
      reasoningEffort: 'none',
      temperature: 0.25,
    });
    expect(constrained).toMatchObject({
      temperature: 0.25,
      topP: 0.8,
      topK: 20,
      minP: 0.0,
      presencePenalty: 1.5,
      repetitionPenalty: 1.0,
      reasoningEffort: 'none',
    });

    session.primeHistory(messages);
    for await (const _event of session.startFromHistoryStream(constrained)) {
      // drain
    }

    expect(model.streamStartConfigs[0]).toMatchObject({
      temperature: 0.25,
      topP: 0.8,
      topK: 20,
      minP: 0.0,
      presencePenalty: 1.5,
      repetitionPenalty: 1.0,
      reasoningEffort: 'none',
      reuseCache: true,
    });
  });
});

describe('discoverLocalChatModels generation_config.json sampling overlay', () => {
  const tmp = mkdtempSync(join(tmpdir(), 'mlx-gen-config-sampling-'));
  afterAll(() => rmSync(tmp, { recursive: true, force: true }));

  function writeModelDir(
    rootName: string,
    modelName: string,
    config: Record<string, unknown>,
    generationConfig?: Record<string, unknown>,
  ): string {
    const root = join(tmp, rootName);
    const dir = join(root, modelName);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'config.json'), JSON.stringify(config));
    if (generationConfig !== undefined) {
      writeFileSync(join(dir, 'generation_config.json'), JSON.stringify(generationConfig));
    }
    return root;
  }

  it('overlays finite sampling fields when generation_config.json sets do_sample: true without mutating shared presets', async () => {
    const qwen35Snapshot = { ...launchPresetFor('qwen3_5')!.sampling };
    const lfm2Snapshot = { ...launchPresetFor('lfm2')!.sampling };

    const root = writeModelDir(
      'do-sample-true',
      'Qwen3.5-27B',
      { model_type: 'qwen3_5' },
      {
        do_sample: true,
        temperature: 0.6,
        top_p: 0.95,
        top_k: 20,
        presence_penalty: 0.0,
      },
    );
    const lfmDir = join(root, 'LFM2.5-2.6B');
    mkdirSync(lfmDir, { recursive: true });
    writeFileSync(join(lfmDir, 'config.json'), JSON.stringify({ model_type: 'lfm2' }));
    writeFileSync(
      join(lfmDir, 'generation_config.json'),
      JSON.stringify({
        do_sample: true,
        temperature: 0.1,
        repetition_penalty: 1.1,
        top_k: 50,
        min_p: null,
      }),
    );

    const models = await discoverLocalChatModels(root);
    const qwen = models.find((m) => m.name === 'Qwen3.5-27B')!;
    const lfm = models.find((m) => m.name === 'LFM2.5-2.6B')!;

    expect(qwen.preset.sampling).toEqual({
      temperature: 0.6,
      topP: 0.95,
      topK: 20,
      minP: 0.0,
      presencePenalty: 0.0,
      repetitionPenalty: 1.0,
    });
    expect(qwen.preset.nonThinkingSampling).toEqual(QWEN_SAMPLING_DEFAULTS.instructGeneral);

    expect(lfm.preset.sampling).toEqual({
      temperature: 0.1,
      topP: 1.0,
      topK: 50,
      minP: 0.0,
      presencePenalty: 0.0,
      repetitionPenalty: 1.1,
    });

    // Shared family presets must never be mutated.
    expect(launchPresetFor('qwen3_5')!.sampling).toEqual(qwen35Snapshot);
    expect(launchPresetFor('lfm2')!.sampling).toEqual(lfm2Snapshot);
  });

  it('skips overlay when do_sample is false or omitted (e.g. muse-glimmer placeholder)', async () => {
    const root = writeModelDir(
      'do-sample-false',
      'Muse-Glimmer',
      { model_type: 'muse_glimmer' },
      {
        do_sample: false,
        temperature: 0.0,
        top_p: 0.5,
        top_k: 1,
      },
    );
    const omittedDir = join(root, 'Qwen3.8-27B');
    mkdirSync(omittedDir, { recursive: true });
    writeFileSync(join(omittedDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
    writeFileSync(join(omittedDir, 'generation_config.json'), JSON.stringify({ temperature: 0.3 }));

    const models = await discoverLocalChatModels(root);
    expect(models.find((m) => m.name === 'Muse-Glimmer')!.preset.sampling).toEqual(MUSE_GLIMMER_SAMPLING_DEFAULTS);
    expect(models.find((m) => m.name === 'Qwen3.8-27B')!.preset.sampling).toEqual(QWEN35_SAMPLING_DEFAULTS);
  });

  it('applies Muse-Glimmer 1.5 sampling (temp 1.0, top_p 0.95, top_k 64) over 1.0 defaults via generation_config.json or 1.5 chat template', async () => {
    const muse15Template =
      "{% set reasoning_effort_map = {'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'xhigh'} %}";
    const root = writeModelDir(
      'muse-glimmer-15-sampling',
      'Muse-Glimmer-1.5-30B-INT4',
      { model_type: 'muse_glimmer', quantization_config: { quant_method: 'fractional_q4' } },
      { do_sample: true, temperature: 1.0, top_p: 0.95, top_k: 64 },
    );
    // Template-only 1.5 checkpoint (without do_sample: true) still gets 1.5 defaults instead of 1.0's topK: 20.
    const templateOnlyDir = join(root, 'Muse-Glimmer-1.5-30B-NVFP4');
    mkdirSync(templateOnlyDir, { recursive: true });
    writeFileSync(join(templateOnlyDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
    writeFileSync(join(templateOnlyDir, 'chat_template.jinja'), muse15Template);

    const models = await discoverLocalChatModels(root);
    expect(models.find((m) => m.name === 'Muse-Glimmer-1.5-30B-INT4')!.preset.sampling).toEqual(
      MUSE_GLIMMER_15_SAMPLING_DEFAULTS,
    );
    expect(models.find((m) => m.name === 'Muse-Glimmer-1.5-30B-NVFP4')!.preset.sampling).toEqual(
      MUSE_GLIMMER_15_SAMPLING_DEFAULTS,
    );
  });

  it('ignores malformed, negative, oversized, or non-regular (FIFO) generation_config.json files without stalling', async () => {
    const root = writeModelDir(
      'malformed-fields',
      'Qwen3.8-Custom',
      { model_type: 'qwen3_5' },
      {
        do_sample: true,
        temperature: 0.85,
        top_k: 20.5,
        top_p: 'invalid',
        min_p: -0.1,
        repetition_penalty: 0,
      },
    );

    // Oversized (> 256 KiB) generation_config.json falls back cleanly to family defaults.
    const oversizedDir = join(root, 'Qwen3.8-Oversized');
    mkdirSync(oversizedDir, { recursive: true });
    writeFileSync(join(oversizedDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
    writeFileSync(
      join(oversizedDir, 'generation_config.json'),
      JSON.stringify({ do_sample: true, temperature: 0.2, padding: 'x'.repeat(300 * 1024) }),
    );

    // Non-regular FIFO (and symlink to FIFO) must never block discovery.
    const fifoDirs: string[] = [];
    if (process.platform !== 'win32') {
      const fifoTargetDir = join(root, 'Qwen3.8-Fifo');
      const fifoLinkDir = join(root, 'Qwen3.8-FifoLink');
      mkdirSync(fifoTargetDir, { recursive: true });
      mkdirSync(fifoLinkDir, { recursive: true });
      writeFileSync(join(fifoTargetDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      writeFileSync(join(fifoLinkDir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      const fifoPath = join(fifoTargetDir, 'generation_config.json');
      execFileSync('mkfifo', [fifoPath]);
      symlinkSync(fifoPath, join(fifoLinkDir, 'generation_config.json'));
      fifoDirs.push('Qwen3.8-Fifo', 'Qwen3.8-FifoLink');
    }

    const models = await discoverLocalChatModels(root);
    expect(models.find((m) => m.name === 'Qwen3.8-Custom')!.preset.sampling).toEqual({
      temperature: 0.85,
      topP: 0.95,
      topK: 20,
      minP: 0.0,
      presencePenalty: 0.0,
      repetitionPenalty: 1.0,
    });
    expect(models.find((m) => m.name === 'Qwen3.8-Oversized')!.preset.sampling).toEqual(QWEN35_SAMPLING_DEFAULTS);
    for (const name of fifoDirs) {
      expect(models.find((m) => m.name === name)!.preset.sampling).toEqual(QWEN35_SAMPLING_DEFAULTS);
    }
  });
});

type GgufKv =
  | { key: string; type: 'string'; value: string }
  | { key: string; type: 'u32'; value: number }
  | { key: string; type: 'i32'; value: number }
  | { key: string; type: 'f32'; value: number }
  | { key: string; type: 'f64'; value: number };

function encodeGgufString(text: string): Buffer {
  const bytes = Buffer.from(text, 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length), 0);
  return Buffer.concat([len, bytes]);
}

function buildMinimalGguf(kvs: readonly GgufKv[]): Buffer {
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 'ascii');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(0n, 8);
  header.writeBigUInt64LE(BigInt(kvs.length), 16);

  const parts: Buffer[] = [header];
  for (const kv of kvs) {
    parts.push(encodeGgufString(kv.key));
    const typeBuf = Buffer.alloc(4);
    if (kv.type === 'string') {
      typeBuf.writeUInt32LE(8, 0);
      parts.push(typeBuf, encodeGgufString(kv.value));
    } else if (kv.type === 'u32') {
      typeBuf.writeUInt32LE(4, 0);
      const val = Buffer.alloc(4);
      val.writeUInt32LE(kv.value, 0);
      parts.push(typeBuf, val);
    } else if (kv.type === 'i32') {
      typeBuf.writeUInt32LE(5, 0);
      const val = Buffer.alloc(4);
      val.writeInt32LE(kv.value, 0);
      parts.push(typeBuf, val);
    } else if (kv.type === 'f32') {
      typeBuf.writeUInt32LE(6, 0);
      const val = Buffer.alloc(4);
      val.writeFloatLE(kv.value, 0);
      parts.push(typeBuf, val);
    } else {
      typeBuf.writeUInt32LE(12, 0);
      const val = Buffer.alloc(8);
      val.writeDoubleLE(kv.value, 0);
      parts.push(typeBuf, val);
    }
  }
  return Buffer.concat(parts);
}

describe('GGUF general.sampling.* discovery overlay and native parity', () => {
  const tmp = mkdtempSync(join(tmpdir(), 'mlx-gguf-sampling-'));
  afterAll(() => rmSync(tmp, { recursive: true, force: true }));

  it('extracts general.sampling.* identically in async/sync readers and overlays qwen4_exp server presets', async () => {
    const root = join(tmp, 'models');
    const dir = join(root, 'Qwen4-35B-A3B-Custom');
    mkdirSync(dir, { recursive: true });
    const ggufPath = join(dir, 'Qwen4-35B-A3B-Q6_K.gguf');
    writeFileSync(
      ggufPath,
      buildMinimalGguf([
        { key: 'general.architecture', type: 'string', value: 'qwen4exp' },
        { key: 'general.sampling.temp', type: 'f32', value: 0.5 },
        { key: 'general.sampling.top_k', type: 'u32', value: 1 },
        { key: 'general.sampling.top_p', type: 'f64', value: 0.85 },
        { key: 'general.sampling.min_p', type: 'f32', value: 0.05 },
        { key: 'general.sampling.penalty_repeat', type: 'f32', value: 1.1 },
      ]),
    );
    // Native `qwen4_exp` GGUFs ignore adjacent JSON sidecars; server discovery must match.
    writeFileSync(
      join(dir, 'generation_config.json'),
      JSON.stringify({ do_sample: true, temperature: 0.1, top_k: 99 }),
    );

    const asyncMeta = await readGgufDiscoveryMetadata(ggufPath);
    const syncMeta = readGgufDiscoveryMetadataSync(ggufPath);
    expect(syncMeta).toEqual(asyncMeta);
    expect(asyncMeta.sampling).toBeDefined();
    expect(asyncMeta.sampling!.temperature).toBeCloseTo(0.5, 6);
    expect(asyncMeta.sampling!.topK).toBe(1);
    expect(asyncMeta.sampling!.topP).toBeCloseTo(0.85, 6);
    expect(asyncMeta.sampling!.minP).toBeCloseTo(0.05, 6);
    expect(asyncMeta.sampling!.repetitionPenalty).toBeCloseTo(1.1, 6);

    const models = await discoverLocalChatModels(root);
    const discovered = models.find((m) => m.path === ggufPath)!;
    expect(discovered).toBeDefined();
    expect(discovered.preset.sampling.temperature).toBeCloseTo(0.5, 6);
    expect(discovered.preset.sampling.topK).toBe(1);
    expect(discovered.preset.sampling.topP).toBeCloseTo(0.85, 6);
    expect(discovered.preset.sampling.minP).toBeCloseTo(0.05, 6);
    expect(discovered.preset.sampling.repetitionPenalty).toBeCloseTo(1.1, 6);
    expect(discovered.preset.sampling.presencePenalty).toBe(0.0);

    // Explicit caller override via ChatSession still wins over GGUF metadata defaults.
    const model = createCapturingModel();
    const session = new ChatSession(model, {
      defaultConfig: discovered.preset.sampling,
      nonThinkingSamplingDefaults: discovered.preset.nonThinkingSampling,
    });
    await session.send('hello');
    await session.send('override', { config: { topK: 40, temperature: 0.9 } });
    expect(model.startConfigs[0]?.topK).toBe(1);
    expect(model.continueConfigs[0]?.topK).toBe(40);
    expect(model.continueConfigs[0]?.temperature).toBe(0.9);
  });

  it('ignores invalid negative or non-positive GGUF general.sampling.* values', async () => {
    const ggufPath = join(tmp, 'invalid-sampling.gguf');
    writeFileSync(
      ggufPath,
      buildMinimalGguf([
        { key: 'general.architecture', type: 'string', value: 'qwen4exp' },
        { key: 'general.sampling.temp', type: 'f32', value: -0.2 },
        { key: 'general.sampling.top_k', type: 'i32', value: -1 },
        { key: 'general.sampling.top_p', type: 'f32', value: Number.NaN },
        { key: 'general.sampling.min_p', type: 'f32', value: -0.1 },
        { key: 'general.sampling.penalty_repeat', type: 'f32', value: 0.0 },
      ]),
    );

    expect((await readGgufDiscoveryMetadata(ggufPath)).sampling).toBeUndefined();
    expect(readGgufDiscoveryMetadataSync(ggufPath).sampling).toBeUndefined();
  });

  it('overrides Muse-Glimmer 1.0 topK: 20 via GGUF general.sampling.* for Muse-Glimmer 1.5 GGUFs', async () => {
    const root = join(tmp, 'muse15-gguf-models');
    const dir = join(root, 'muse-glimmer-1.5-30b-gguf');
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
    writeFileSync(join(dir, 'tokenizer.json'), '{}');
    const ggufPath = join(dir, 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
    writeFileSync(
      ggufPath,
      buildMinimalGguf([
        { key: 'general.architecture', type: 'string', value: 'muse-glimmer' },
        { key: 'general.sampling.temp', type: 'f32', value: 1.0 },
        { key: 'general.sampling.top_p', type: 'f32', value: 0.95 },
        { key: 'general.sampling.top_k', type: 'u32', value: 64 },
      ]),
    );

    const models = await discoverLocalChatModels(root);
    const discovered = models.find((m) => m.path === ggufPath)!;
    expect(discovered).toBeDefined();
    expect(discovered.preset.sampling.temperature).toBeCloseTo(1.0, 6);
    expect(discovered.preset.sampling.topP).toBeCloseTo(0.95, 6);
    expect(discovered.preset.sampling.topK).toBe(64);
  });
});
