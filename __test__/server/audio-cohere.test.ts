import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { AsrCapabilities, AsrResult, AsrTranscribeOptions } from '@mlx-node/asr';
import { COHERE_ASR_V2_LANGUAGES } from '@mlx-node/asr/catalog';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import type { AsrModel } from '../../packages/server/src/audio-registry.js';
import { discoverAudioModels } from '../../packages/server/src/host/audio-models.js';
import { createServer, type ServerInstance } from '../../packages/server/src/server.js';

const servers: ServerInstance[] = [];
const tempDirs: string[] = [];

afterEach(async () => {
  for (const s of servers.splice(0)) await s.close({ timeoutMs: 100 });
  for (const dir of tempDirs.splice(0)) await rm(dir, { recursive: true, force: true });
});

async function startServer() {
  const server = await createServer({
    port: 0,
    host: '127.0.0.1',
    disableStore: true,
    idleClearCacheMs: 0,
  });
  servers.push(server);
  return { server, url: `http://127.0.0.1:${(server.server.address() as AddressInfo).port}` };
}

/** Pure-JS 16-bit PCM mono WAV buffer so tests don't require the native addon. */
function makeWav(sampleRate = 16000, seconds = 0.05): Buffer<ArrayBuffer> {
  const frames = Math.max(1, Math.round(sampleRate * seconds));
  const dataBytes = frames * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write('RIFF', 0, 'ascii');
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write('WAVE', 8, 'ascii');
  buf.write('fmt ', 12, 'ascii');
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36, 'ascii');
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < frames; i++) buf.writeInt16LE(4096, 44 + i * 2);
  return buf;
}

function makeCohereModel(overrides?: {
  capabilities?: Partial<AsrCapabilities>;
  result?: Partial<AsrResult>;
  error?: Error;
}) {
  const calls: { samples: Float32Array; options?: AsrTranscribeOptions }[] = [];
  const capabilities: AsrCapabilities = {
    family: 'cohere_asr_v2',
    variant: '2.0',
    sampleRate: 16000,
    streaming: 'none',
    wordTimestamps: true,
    languages: [...COHERE_ASR_V2_LANGUAGES],
    modes: ['verbatim', 'clean'],
    inputFormats: ['wav'],
    ...overrides?.capabilities,
  };
  const model: AsrModel = {
    capabilities,
    startTranscription: vi.fn((samples: Float32Array, options?: AsrTranscribeOptions) => {
      calls.push({ samples, options });
      return {
        cancel: vi.fn(),
        result: async (): Promise<AsrResult> => {
          if (overrides?.error) throw overrides.error;
          return {
            text: 'hello world',
            language: 'EN',
            words:
              options?.timestamps === 'word'
                ? [
                    { word: 'hello', start: 0.05, end: 0.42 },
                    { word: 'world', start: 0.45, end: 0.88 },
                  ]
                : undefined,
            tokenIds: [10, 20],
            reachedMaxTokens: false,
            chunks: 1,
            audioSeconds: 1.25,
            featureMs: 1,
            prefillMs: 5,
            decodeMs: 10,
            totalMs: 16,
            ...overrides?.result,
          };
        },
      };
    }),
    dispose: vi.fn(async () => {}),
  };
  return { model, calls };
}

describe('Cohere-ASR v2 HTTP contract', () => {
  it('returns verbose_json with word timestamps via repeated multipart timestamp_granularities[]', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel();
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    const form = new FormData();
    form.set('file', new Blob([makeWav()]), 'sample.wav');
    form.set('model', 'cohere');
    form.set('response_format', 'verbose_json');
    form.append('timestamp_granularities[]', 'word');
    form.append('timestamp_granularities[]', 'word');
    form.set('mode', 'clean');
    form.set('punctuation', 'false');

    const res = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: form });
    expect(res.status).toBe(200);
    expect(res.headers.get('content-type')).toBe('application/json');
    expect(await res.json()).toEqual({
      task: 'transcribe',
      language: 'en',
      duration: 1.25,
      text: 'hello world',
      finish_reason: 'stop',
      words: [
        { word: 'hello', start: 0.05, end: 0.42 },
        { word: 'world', start: 0.45, end: 0.88 },
      ],
    });
    expect(fake.calls).toHaveLength(1);
    expect(fake.calls[0].options).toMatchObject({
      sampleRate: 16000,
      timestamps: 'word',
      mode: 'clean',
      punctuation: false,
    });
  });

  it('accepts timestamp_granularities[] and JSON array query parameters for audio/wav', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel();
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    for (const query of [
      'model=cohere&response_format=verbose_json&timestamp_granularities[]=word',
      `model=cohere&response_format=verbose_json&timestamp_granularities=${encodeURIComponent('["word"]')}`,
    ]) {
      const res = await fetch(`${url}/v1/audio/transcriptions?${query}`, {
        method: 'POST',
        headers: { 'Content-Type': 'audio/wav' },
        body: makeWav(),
      });
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.task).toBe('transcribe');
      expect(body.words).toEqual([
        { word: 'hello', start: 0.05, end: 0.42 },
        { word: 'world', start: 0.45, end: 0.88 },
      ]);
    }
    expect(fake.calls).toHaveLength(2);
    expect(fake.calls[0].options?.timestamps).toBe('word');
    expect(fake.calls[1].options?.timestamps).toBe('word');
  });

  it('omits language and words in verbose_json when absent on the result', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel({ result: { language: undefined, words: undefined } });
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    const res = await fetch(`${url}/v1/audio/transcriptions?model=cohere&response_format=verbose_json`, {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: makeWav(),
    });
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body).toEqual({
      task: 'transcribe',
      duration: 1.25,
      text: 'hello world',
      finish_reason: 'stop',
    });
    expect(body).not.toHaveProperty('language');
    expect(body).not.toHaveProperty('words');
  });

  it('rejects timestamp_granularities without response_format=verbose_json', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel();
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    for (const query of [
      'model=cohere&timestamp_granularities[]=word',
      'model=cohere&response_format=json&timestamp_granularities[]=word',
      'model=cohere&response_format=text&timestamp_granularities[]=word',
    ]) {
      const res = await fetch(`${url}/v1/audio/transcriptions?${query}`, {
        method: 'POST',
        headers: { 'Content-Type': 'audio/wav' },
        body: makeWav(),
      });
      expect(res.status).toBe(400);
      expect((await res.json()).error).toMatchObject({
        code: 'invalid_request',
        param: 'timestamp_granularities',
      });
    }
    expect(fake.calls).toHaveLength(0);
  });

  it('rejects unsupported timestamp granularities, mixed keys, and duplicate non-array multipart fields', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel();
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    const unsupported = await fetch(
      `${url}/v1/audio/transcriptions?model=cohere&response_format=verbose_json&timestamp_granularities[]=segment`,
      { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: makeWav() },
    );
    expect(unsupported.status).toBe(400);
    expect((await unsupported.json()).error).toMatchObject({
      code: 'invalid_request',
      param: 'timestamp_granularities',
    });

    const mixed = await fetch(
      `${url}/v1/audio/transcriptions?model=cohere&response_format=verbose_json&timestamp_granularities=word&timestamp_granularities[]=word`,
      { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: makeWav() },
    );
    expect(mixed.status).toBe(400);
    expect((await mixed.json()).error).toMatchObject({
      code: 'invalid_request',
      param: 'timestamp_granularities',
    });

    const dupForm = new FormData();
    dupForm.set('file', new Blob([makeWav()]), 'sample.wav');
    dupForm.append('model', 'cohere');
    dupForm.append('model', 'cohere');
    const dup = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: dupForm });
    expect(dup.status).toBe(400);
    expect((await dup.json()).error).toMatchObject({ code: 'invalid_request', param: 'model' });
    expect(fake.calls).toHaveLength(0);
  });

  it('rejects timestamp_granularities[]=word on a model without wordTimestamps', async () => {
    const { server, url } = await startServer();
    const noWords = makeCohereModel({ capabilities: { wordTimestamps: false } });
    server.registry.audio.register('cohere-no-ts', { kind: 'asr', model: noWords.model });

    // Legacy mock without capabilities defaults to wordTimestamps: false.
    const legacyStart = vi.fn();
    server.registry.audio.register('legacy-qwen', {
      kind: 'asr',
      model: { startTranscription: legacyStart, dispose: vi.fn(async () => {}) },
    });

    for (const model of ['cohere-no-ts', 'legacy-qwen']) {
      const res = await fetch(
        `${url}/v1/audio/transcriptions?model=${model}&response_format=verbose_json&timestamp_granularities[]=word`,
        { method: 'POST', headers: { 'Content-Type': 'audio/wav' }, body: makeWav() },
      );
      expect(res.status).toBe(400);
      expect((await res.json()).error).toMatchObject({
        code: 'unsupported_feature',
        param: 'timestamp_granularities',
      });
    }
    expect(noWords.calls).toHaveLength(0);
    expect(legacyStart).not.toHaveBeenCalled();
  });

  it('rejects stream=true on a model with streaming: none', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel();
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    const res = await fetch(`${url}/v1/audio/transcriptions?model=cohere&stream=true`, {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: makeWav(),
    });
    expect(res.status).toBe(400);
    expect((await res.json()).error).toMatchObject({
      code: 'unsupported_streaming',
      param: 'stream',
    });
    expect(fake.calls).toHaveLength(0);
  });

  it('maps Cohere-ASR unsupported language errors to 400 unsupported_language and lists per-model capabilities', async () => {
    const { server, url } = await startServer();
    const fake = makeCohereModel({ error: new Error('Unsupported Cohere-ASR language: tlh') });
    server.registry.audio.register('cohere', { kind: 'asr', model: fake.model });

    const models = await (await fetch(`${url}/v1/models`)).json();
    expect(models.data[0]).toMatchObject({
      id: 'cohere',
      modality: 'audio',
      task: 'asr',
      capabilities: {
        family: 'cohere_asr_v2',
        variant: '2.0',
        transcription: true,
        streaming: 'none',
        word_timestamps: true,
        native_sample_rate: 16000,
        modes: ['verbatim', 'clean'],
      },
    });

    const res = await fetch(`${url}/v1/audio/transcriptions?model=cohere&language=tlh`, {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: makeWav(),
    });
    expect(res.status).toBe(400);
    expect((await res.json()).error).toMatchObject({
      code: 'unsupported_language',
      param: 'language',
    });
  });
});

describe('discoverAudioModels for cohere_asr_v2', () => {
  it('discovers 2.0 and nano variants with and without alignment_tokenizer/tokenizer.json', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-cohere-discover-'));
    tempDirs.push(root);

    const writeCheckpoint = async (
      name: string,
      config: Record<string, unknown>,
      opts: { withAlignmentTokenizer?: boolean; omitWeights?: boolean } = {},
    ) => {
      const dir = join(root, name);
      await mkdir(dir, { recursive: true });
      await writeFile(join(dir, 'config.json'), JSON.stringify(config));
      await writeFile(join(dir, 'tokenizer.json'), '{}');
      if (!opts.omitWeights) await writeFile(join(dir, 'model.safetensors'), 'weights');
      if (opts.withAlignmentTokenizer) {
        await mkdir(join(dir, 'alignment_tokenizer'), { recursive: true });
        await writeFile(join(dir, 'alignment_tokenizer/tokenizer.json'), '{}');
      }
    };

    await writeCheckpoint(
      'cohere-full-aligned',
      {
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 48, hidden_size: 1280 },
        decoder_config: { num_hidden_layers: 8, hidden_size: 1024 },
        alignment_head_config: { word_timestamp_layer: 8, word_boundary_layer: 24 },
      },
      { withAlignmentTokenizer: true },
    );

    await writeCheckpoint('cohere-full-no-align-tok', {
      model_type: 'cohere_asr_v2',
      encoder_config: { num_hidden_layers: 48, hidden_size: 1280 },
      decoder_config: { num_hidden_layers: 8, hidden_size: 1024 },
      alignment_head_config: { word_timestamp_layer: 8, word_boundary_layer: 24 },
    });

    await writeCheckpoint(
      'cohere-nano-aligned',
      {
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 24, hidden_size: 768 },
        decoder_config: { num_hidden_layers: 6, hidden_size: 768 },
        alignment_head_config: { word_timestamp_layer: 8, word_boundary_layer: 20 },
      },
      { withAlignmentTokenizer: true },
    );

    await writeCheckpoint(
      'cohere-nano-no-align-tok',
      {
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 24, hidden_size: 768 },
        decoder_config: { num_hidden_layers: 6, hidden_size: 768 },
        alignment_head_config: { word_timestamp_layer: 8, word_boundary_layer: 20 },
      },
      { withAlignmentTokenizer: false },
    );

    await writeCheckpoint(
      'cohere-incomplete',
      {
        model_type: 'cohere_asr_v2',
        encoder_config: { num_hidden_layers: 48, hidden_size: 1280 },
        decoder_config: {},
      },
      { omitWeights: true },
    );

    const discovered = await discoverAudioModels(root);
    expect(discovered.map((m) => m.name)).toEqual([
      'cohere-full-aligned',
      'cohere-full-no-align-tok',
      'cohere-nano-aligned',
      'cohere-nano-no-align-tok',
    ]);

    const byName = new Map(discovered.map((m) => [m.name, m]));
    expect(byName.get('cohere-full-aligned')).toMatchObject({
      modelType: 'cohere_asr_v2',
      kind: 'asr',
      capabilities: {
        family: 'cohere_asr_v2',
        variant: '2.0',
        streaming: 'none',
        word_timestamps: true,
        native_sample_rate: 16000,
        modes: ['verbatim', 'clean'],
      },
    });
    expect(byName.get('cohere-full-no-align-tok')).toMatchObject({
      modelType: 'cohere_asr_v2',
      kind: 'asr',
      capabilities: {
        family: 'cohere_asr_v2',
        variant: '2.0',
        streaming: 'none',
        word_timestamps: false,
      },
    });
    expect(byName.get('cohere-nano-aligned')).toMatchObject({
      modelType: 'cohere_asr_v2',
      kind: 'asr',
      capabilities: {
        family: 'cohere_asr_v2',
        variant: 'nano',
        streaming: 'none',
        word_timestamps: true,
      },
    });
    expect(byName.get('cohere-nano-no-align-tok')).toMatchObject({
      modelType: 'cohere_asr_v2',
      kind: 'asr',
      capabilities: {
        family: 'cohere_asr_v2',
        variant: 'nano',
        streaming: 'none',
        word_timestamps: false,
      },
    });
  });

  it('surfaces alignment_status=degraded and alignment_error in verbose_json on partial or fallback alignment', async () => {
    const { server, url } = await startServer();
    const model: AsrModel = {
      capabilities: {
        family: 'cohere_asr_v2',
        variant: '2.0',
        sampleRate: 16000,
        streaming: 'none',
        wordTimestamps: true,
        languages: COHERE_ASR_V2_LANGUAGES,
        modes: ['verbatim', 'clean'],
        inputFormats: ['wav'],
      },
      startTranscription() {
        return {
          cancel() {},
          async result(): Promise<AsrResult> {
            return {
              text: 'first chunk second chunk',
              language: 'en',
              words: [
                { word: 'first', start: 0.1, end: 0.4 },
                { word: 'chunk', start: 0.4, end: 0.8 },
              ],
              alignmentError: 'Infeasible word boundary placement: falling back to CTC timestamps.',
              tokenIds: [10, 20, 30],
              reachedMaxTokens: false,
              audioSeconds: 1.0,
              featureMs: 1.0,
              prefillMs: 10.0,
              decodeMs: 20.0,
              totalMs: 31.0,
            };
          },
        };
      },
      async dispose() {},
    };
    server.registry.audio.register('cohere-degraded', { kind: 'asr', model });

    const form = new FormData();
    form.append('file', new Blob([makeWav()], { type: 'audio/wav' }), 'clip.wav');
    form.append('model', 'cohere-degraded');
    form.append('response_format', 'verbose_json');
    form.append('timestamp_granularities[]', 'word');
    const res = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: form });
    expect(res.status).toBe(200);
    const body = (await res.json()) as Record<string, unknown>;
    expect(body.alignment_status).toBe('degraded');
    expect(body.alignment_error).toContain('Infeasible word boundary placement');
    expect(body.words).toEqual([
      { word: 'first', start: 0.1, end: 0.4 },
      { word: 'chunk', start: 0.4, end: 0.8 },
    ]);
  });

  it('rejects unsupported model-specific options (prompt on Cohere, mode/punctuation on Qwen3)', async () => {
    const { server, url } = await startServer();
    const cohereModel: AsrModel = {
      capabilities: {
        family: 'cohere_asr_v2',
        variant: '2.0',
        sampleRate: 16000,
        streaming: 'none',
        wordTimestamps: true,
        languages: COHERE_ASR_V2_LANGUAGES,
        modes: ['verbatim', 'clean'],
        inputFormats: ['wav'],
      },
      startTranscription() {
        throw new Error('should not dispatch');
      },
      async dispose() {},
    };
    const qwenModel: AsrModel = {
      capabilities: {
        family: 'qwen3_asr',
        variant: 'qwen3_asr',
        sampleRate: 16000,
        streaming: 'revision',
        wordTimestamps: false,
        languages: [],
        modes: [],
        inputFormats: ['wav'],
      },
      startTranscription() {
        throw new Error('should not dispatch');
      },
      async dispose() {},
    };
    server.registry.audio.register('cohere', { kind: 'asr', model: cohereModel });
    server.registry.audio.register('qwen', { kind: 'asr', model: qwenModel });

    // prompt on Cohere -> 400
    const f1 = new FormData();
    f1.append('file', new Blob([makeWav()], { type: 'audio/wav' }), 'clip.wav');
    f1.append('model', 'cohere');
    f1.append('prompt', 'custom vocabulary');
    const r1 = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: f1 });
    expect(r1.status).toBe(400);
    expect((await r1.json()) as Record<string, unknown>).toMatchObject({
      error: { code: 'unsupported_feature', param: 'prompt' },
    });

    // mode on Qwen3 -> 400
    const f2 = new FormData();
    f2.append('file', new Blob([makeWav()], { type: 'audio/wav' }), 'clip.wav');
    f2.append('model', 'qwen');
    f2.append('mode', 'clean');
    const r2 = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: f2 });
    expect(r2.status).toBe(400);
    expect((await r2.json()) as Record<string, unknown>).toMatchObject({
      error: { code: 'unsupported_feature', param: 'mode' },
    });

    // punctuation on Qwen3 -> 400
    const f3 = new FormData();
    f3.append('file', new Blob([makeWav()], { type: 'audio/wav' }), 'clip.wav');
    f3.append('model', 'qwen');
    f3.append('punctuation', 'false');
    const r3 = await fetch(`${url}/v1/audio/transcriptions`, { method: 'POST', body: f3 });
    expect(r3.status).toBe(400);
    expect((await r3.json()) as Record<string, unknown>).toMatchObject({
      error: { code: 'unsupported_feature', param: 'punctuation' },
    });
  });
});
