import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

import type { ChatMessage, ChatResult, ResponseStore, StoredResponseRecord, ToolCallResult } from '@mlx-node/core';
import { FishOmniModel, type SessionCapableModel } from '@mlx-node/lm';
import { createHandler, ModelRegistry } from '@mlx-node/server';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  MAX_WAV_CLIP_DURATION_SECONDS,
  MAX_WAV_SAMPLE_RATE,
  MAX_WAV_TOTAL_DURATION_SECONDS,
  MIN_WAV_SAMPLE_RATE,
  TARGET_AUDIO_SAMPLE_RATE,
  validateRequestAudio,
  validateWavBytes,
} from '../../packages/server/src/audio-preflight.js';

// ---------------------------------------------------------------------------
// WAV fixture builders (pure DataView / byte helpers, no native addon)
// ---------------------------------------------------------------------------

const EXTENSIBLE_GUID_TAIL = [0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113] as const;

function writeAscii4(buf: Uint8Array, offset: number, tag: string): void {
  buf[offset] = tag.charCodeAt(0);
  buf[offset + 1] = tag.charCodeAt(1);
  buf[offset + 2] = tag.charCodeAt(2);
  buf[offset + 3] = tag.charCodeAt(3);
}

interface BuildWavOptions {
  audioFormat?: number;
  channels?: number;
  sampleRate?: number;
  bitsPerSample?: number;
  data: Uint8Array;
  overrideBlockAlign?: number;
  overrideByteRate?: number;
  extraChunksBeforeData?: Array<{ id: string; body: Uint8Array }>;
  omitFmt?: boolean;
  omitData?: boolean;
  rawFmtBody?: Uint8Array;
}

function buildWav(opts: BuildWavOptions): Uint8Array {
  const audioFormat = opts.audioFormat ?? 1;
  const channels = opts.channels ?? 1;
  const sampleRate = opts.sampleRate ?? 16_000;
  const bitsPerSample = opts.bitsPerSample ?? 16;
  const blockAlign = opts.overrideBlockAlign ?? channels * Math.floor(bitsPerSample / 8);
  const byteRate = opts.overrideByteRate ?? sampleRate * blockAlign;

  const chunks: Array<{ id: string; body: Uint8Array }> = [];
  if (!opts.omitFmt) {
    if (opts.rawFmtBody) {
      chunks.push({ id: 'fmt ', body: opts.rawFmtBody });
    } else {
      const fmtBody = new Uint8Array(16);
      const fv = new DataView(fmtBody.buffer);
      fv.setUint16(0, audioFormat, true);
      fv.setUint16(2, channels, true);
      fv.setUint32(4, sampleRate, true);
      fv.setUint32(8, byteRate, true);
      fv.setUint16(12, blockAlign, true);
      fv.setUint16(14, bitsPerSample, true);
      chunks.push({ id: 'fmt ', body: fmtBody });
    }
  }
  if (opts.extraChunksBeforeData) {
    for (const chunk of opts.extraChunksBeforeData) {
      chunks.push(chunk);
    }
  }
  if (!opts.omitData) {
    chunks.push({ id: 'data', body: opts.data });
  }

  let totalLen = 12;
  for (const chunk of chunks) {
    totalLen += 8 + chunk.body.byteLength + (chunk.body.byteLength & 1);
  }

  const out = new Uint8Array(totalLen);
  const view = new DataView(out.buffer);
  writeAscii4(out, 0, 'RIFF');
  view.setUint32(4, totalLen - 8, true);
  writeAscii4(out, 8, 'WAVE');

  let pos = 12;
  for (const chunk of chunks) {
    writeAscii4(out, pos, chunk.id);
    view.setUint32(pos + 4, chunk.body.byteLength, true);
    out.set(chunk.body, pos + 8);
    pos += 8 + chunk.body.byteLength + (chunk.body.byteLength & 1);
  }
  return out;
}

interface BuildExtensibleWavOptions {
  subFormat: number;
  channels?: number;
  sampleRate?: number;
  bitsPerSample: number;
  validBits: number;
  data: Uint8Array;
  cbSize?: number;
  guidTail?: readonly number[];
  fmtLength?: number;
}

function buildExtensibleWav(opts: BuildExtensibleWavOptions): Uint8Array {
  const channels = opts.channels ?? 2;
  const sampleRate = opts.sampleRate ?? 48_000;
  const blockAlign = channels * (opts.bitsPerSample / 8);
  const byteRate = sampleRate * blockAlign;
  const fmtLength = opts.fmtLength ?? 40;
  const fmtBody = new Uint8Array(fmtLength);
  const view = new DataView(fmtBody.buffer);
  view.setUint16(0, 0xfffe, true);
  view.setUint16(2, channels, true);
  view.setUint32(4, sampleRate, true);
  view.setUint32(8, byteRate, true);
  view.setUint16(12, blockAlign, true);
  view.setUint16(14, opts.bitsPerSample, true);
  if (fmtLength >= 18) {
    view.setUint16(16, opts.cbSize ?? 22, true);
  }
  if (fmtLength >= 20) {
    view.setUint16(18, opts.validBits, true);
  }
  if (fmtLength >= 28) {
    view.setUint32(24, opts.subFormat, true);
  }
  if (fmtLength >= 40) {
    const tail = opts.guidTail ?? EXTENSIBLE_GUID_TAIL;
    for (let i = 0; i < tail.length; i++) {
      fmtBody[28 + i] = tail[i]!;
    }
  }
  return buildWav({ rawFmtBody: fmtBody, data: opts.data });
}

function buildPcmWav(frames: number, sampleRate: number, bitsPerSample: 8 | 16 | 24 | 32, channels = 1): Uint8Array {
  const bytesPerSample = bitsPerSample / 8;
  const data = new Uint8Array(frames * channels * bytesPerSample);
  // Put deterministic non-zero bytes in the first frame so byte-identity checks are non-trivial.
  if (data.byteLength > 0) {
    data[0] = 0x2a;
  }
  return buildWav({
    audioFormat: 1,
    channels,
    sampleRate,
    bitsPerSample,
    data,
  });
}

function buildFloat32Wav(samples: number[], sampleRate = 16_000, channels = 1): Uint8Array {
  const data = new Uint8Array(samples.length * 4);
  const view = new DataView(data.buffer);
  for (let i = 0; i < samples.length; i++) {
    view.setFloat32(i * 4, samples[i]!, true);
  }
  return buildWav({
    audioFormat: 3,
    channels,
    sampleRate,
    bitsPerSample: 32,
    data,
  });
}

function buildFloat64Wav(samples: number[], sampleRate = 16_000, channels = 1): Uint8Array {
  const data = new Uint8Array(samples.length * 8);
  const view = new DataView(data.buffer);
  for (let i = 0; i < samples.length; i++) {
    view.setFloat64(i * 8, samples[i]!, true);
  }
  return buildWav({
    audioFormat: 3,
    channels,
    sampleRate,
    bitsPerSample: 64,
    data,
  });
}

function toBase64(bytes: Uint8Array): string {
  return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
}

// ---------------------------------------------------------------------------
// Server & recording mock-model helpers
// ---------------------------------------------------------------------------

interface RecordedDispatch {
  method: 'chatSessionStart' | 'chatSessionContinue' | 'chatStreamSessionStart' | 'chatStreamSessionContinue';
  messages: ChatMessage[];
}

function cloneMessages(messages: ChatMessage[]): ChatMessage[] {
  return messages.map((m) => ({
    ...m,
    ...(m.images ? { images: m.images.map((b) => new Uint8Array(b)) } : {}),
    ...(m.audio ? { audio: m.audio.map((b) => new Uint8Array(b)) } : {}),
  }));
}

function makeChatResult(text: string): ChatResult {
  return {
    text,
    toolCalls: [] as ToolCallResult[],
    thinkingEnabled: false,
    numTokens: 4,
    promptTokens: 12,
    reasoningTokens: 0,
    finishReason: 'stop',
    rawText: text,
    cachedTokens: 0,
    performance: undefined,
  };
}

function createRecordingAudioModel() {
  let turnCounter = 0;
  const dispatches: RecordedDispatch[] = [];

  const nextReply = () => `reply-${++turnCounter}`;

  const chatSessionStart = vi.fn(async (messages: ChatMessage[]) => {
    dispatches.push({ method: 'chatSessionStart', messages: cloneMessages(messages) });
    return makeChatResult(nextReply());
  });
  const chatSessionContinue = vi.fn(async (messages: ChatMessage[]) => {
    dispatches.push({ method: 'chatSessionContinue', messages: cloneMessages(messages) });
    return makeChatResult(nextReply());
  });
  const chatSessionContinueTool = vi.fn(async () => makeChatResult(nextReply()));

  async function* makeStream(text: string) {
    yield { done: false, text, isReasoning: false };
    yield {
      done: true,
      text,
      finishReason: 'stop',
      toolCalls: [] as ToolCallResult[],
      thinking: null,
      thinkingEnabled: false,
      numTokens: 4,
      promptTokens: 12,
      reasoningTokens: 0,
      rawText: text,
    };
  }

  const chatStreamSessionStart = vi.fn((messages: ChatMessage[]) => {
    dispatches.push({ method: 'chatStreamSessionStart', messages: cloneMessages(messages) });
    return makeStream(nextReply());
  });
  const chatStreamSessionContinue = vi.fn((messages: ChatMessage[]) => {
    dispatches.push({ method: 'chatStreamSessionContinue', messages: cloneMessages(messages) });
    return makeStream(nextReply());
  });
  const chatStreamSessionContinueTool = vi.fn(() => makeStream(nextReply()));
  const resetCaches = vi.fn().mockResolvedValue(undefined);

  const model = {
    chatSessionStart,
    chatSessionContinue,
    chatSessionContinueTool,
    chatStreamSessionStart,
    chatStreamSessionContinue,
    chatStreamSessionContinueTool,
    resetCaches,
    supportsAudio: () => true,
  } as unknown as SessionCapableModel;

  return {
    model,
    dispatches,
    spies: {
      chatSessionStart,
      chatSessionContinue,
      chatSessionContinueTool,
      chatStreamSessionStart,
      chatStreamSessionContinue,
      chatStreamSessionContinueTool,
      resetCaches,
    },
  };
}

function createInMemoryStore() {
  const records = new Map<string, StoredResponseRecord>();
  const store = {
    store: vi.fn((record: StoredResponseRecord) => {
      records.set(record.id, record);
      return Promise.resolve();
    }),
    getChain: vi.fn((id: string) => {
      const out: StoredResponseRecord[] = [];
      let cursor: string | undefined = id;
      while (cursor) {
        const rec = records.get(cursor);
        if (!rec) break;
        out.unshift(rec);
        cursor = rec.previousResponseId;
      }
      return Promise.resolve(out);
    }),
    cleanupExpired: vi.fn(),
  } as unknown as ResponseStore;
  return { store, records };
}

function extractCompletedResponseIdFromSse(sseBody: string): string {
  for (const line of sseBody.split('\n')) {
    if (!line.startsWith('data: ')) continue;
    const payload = line.slice('data: '.length).trim();
    if (!payload || payload === '[DONE]') continue;
    const parsed = JSON.parse(payload) as { type?: string; response?: { id?: string } };
    if (parsed.type === 'response.completed' && typeof parsed.response?.id === 'string') {
      return parsed.response.id;
    }
  }
  throw new Error(`No response.completed event found in SSE body:\n${sseBody}`);
}

const openServers: Server[] = [];

afterEach(async () => {
  await Promise.all(
    openServers.splice(0).map(
      (srv) =>
        new Promise<void>((resolve) => {
          srv.closeAllConnections();
          srv.close(() => resolve());
        }),
    ),
  );
});

async function startTestServer(registry: ModelRegistry, store: ResponseStore | null): Promise<string> {
  const server = createServer(createHandler(registry, { store }));
  openServers.push(server);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return `http://127.0.0.1:${port}`;
}

async function postResponses(baseUrl: string, body: Record<string, unknown>): Promise<Response> {
  return await fetch(`${baseUrl}/v1/responses`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
}

// ---------------------------------------------------------------------------
// 1. Unit tests for audio-preflight.ts
// ---------------------------------------------------------------------------

describe('validateWavBytes & validateRequestAudio', () => {
  it('accepts PCM 8/16/24/32-bit mono and stereo WAVs and computes estimated 16 kHz samples', () => {
    for (const bits of [8, 16, 24, 32] as const) {
      for (const channels of [1, 2]) {
        const wav = buildPcmWav(480, 48_000, bits, channels);
        const result = validateWavBytes(wav);
        expect(result).toEqual({
          sampleRate: 48_000,
          frameCount: 480,
          estimated16kSamples: 160,
        });
      }
    }
  });

  it('accepts IEEE float 32-bit and 64-bit WAVs with finite samples', () => {
    const f32 = buildFloat32Wav([0, 0.25, -0.5, 1.0], 16_000, 2);
    expect(validateWavBytes(f32)).toEqual({
      sampleRate: 16_000,
      frameCount: 2,
      estimated16kSamples: 2,
    });

    const f64 = buildFloat64Wav([0, -0.125, 0.75, 0.5], 32_000, 2);
    expect(validateWavBytes(f64)).toEqual({
      sampleRate: 32_000,
      frameCount: 2,
      estimated16kSamples: 1,
    });
  });

  it('accepts valid WAVE_FORMAT_EXTENSIBLE PCM (including lower validBits) and IEEE float', () => {
    const pcm20in24 = buildExtensibleWav({
      subFormat: 1,
      channels: 2,
      sampleRate: 48_000,
      bitsPerSample: 24,
      validBits: 20,
      data: new Uint8Array(2 * 3 * 48), // 48 frames
    });
    expect(validateWavBytes(pcm20in24)).toEqual({
      sampleRate: 48_000,
      frameCount: 48,
      estimated16kSamples: 16,
    });

    const pcm24in32 = buildExtensibleWav({
      subFormat: 1,
      channels: 1,
      sampleRate: 16_000,
      bitsPerSample: 32,
      validBits: 24,
      data: new Uint8Array(4 * 10),
    });
    expect(validateWavBytes(pcm24in32).frameCount).toBe(10);

    for (const bits of [32, 64] as const) {
      const floatExt = buildExtensibleWav({
        subFormat: 3,
        channels: 1,
        sampleRate: 16_000,
        bitsPerSample: bits,
        validBits: bits,
        data: new Uint8Array((bits / 8) * 4),
      });
      expect(validateWavBytes(floatExt).frameCount).toBe(4);
    }
  });

  it('skips unknown odd-length chunks and supports Uint8Array views with non-zero byteOffset', () => {
    const raw = buildWav({
      audioFormat: 1,
      channels: 1,
      sampleRate: 16_000,
      bitsPerSample: 16,
      extraChunksBeforeData: [
        { id: 'JUNK', body: new Uint8Array([1, 2, 3]) }, // odd size -> 1 pad byte
        { id: 'fact', body: new Uint8Array([8, 0, 0, 0]) },
      ],
      data: new Uint8Array(16),
    });
    const padded = new Uint8Array(raw.byteLength + 17);
    padded.set(raw, 13);
    const slice = padded.subarray(13, 13 + raw.byteLength);
    expect(slice.byteOffset).toBe(13);
    expect(validateWavBytes(slice)).toEqual({
      sampleRate: 16_000,
      frameCount: 8,
      estimated16kSamples: 8,
    });
  });

  it('accepts exact sample rate bounds (8 kHz and 192 kHz) and rejects out-of-range rates', () => {
    expect(validateWavBytes(buildPcmWav(800, MIN_WAV_SAMPLE_RATE, 16))).toEqual({
      sampleRate: 8_000,
      frameCount: 800,
      estimated16kSamples: 1_600,
    });
    expect(validateWavBytes(buildPcmWav(19_200, MAX_WAV_SAMPLE_RATE, 16))).toEqual({
      sampleRate: 192_000,
      frameCount: 19_200,
      estimated16kSamples: 1_600,
    });

    for (const badRate of [0, 1, MIN_WAV_SAMPLE_RATE - 1, MAX_WAV_SAMPLE_RATE + 1, 384_000]) {
      expect(() => validateWavBytes(buildPcmWav(16, badRate, 16))).toThrow('unsupported WAV sample rate');
    }
  });

  it('rejects malformed containers, headers, formats, extensible chunks, and non-finite float samples', () => {
    // Truncated RIFF header
    expect(() => validateWavBytes(new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x24, 0x00]))).toThrow(
      'not a RIFF/WAVE file',
    );
    // Non-WAV garbage
    expect(() => validateWavBytes(new TextEncoder().encode('this is not a wav container'))).toThrow(
      'not a RIFF/WAVE file',
    );
    // Truncated chunk (declared data size exceeds buffer)
    const valid = buildPcmWav(16, 16_000, 16);
    expect(() => validateWavBytes(valid.subarray(0, valid.byteLength - 4))).toThrow('truncated WAV chunk');
    // Short fmt chunk
    expect(() => buildWav({ rawFmtBody: new Uint8Array(12), data: new Uint8Array(4) })).not.toThrow();
    expect(() => validateWavBytes(buildWav({ rawFmtBody: new Uint8Array(12), data: new Uint8Array(4) }))).toThrow(
      'fmt chunk too short',
    );
    // Missing fmt / missing data
    expect(() => validateWavBytes(buildWav({ omitFmt: true, data: new Uint8Array(4) }))).toThrow('missing fmt chunk');
    expect(() => validateWavBytes(buildWav({ omitData: true, data: new Uint8Array(0) }))).toThrow('missing data chunk');
    // Invalid channels
    expect(() =>
      validateWavBytes(
        buildWav({ channels: 0, overrideBlockAlign: 2, overrideByteRate: 32_000, data: new Uint8Array(4) }),
      ),
    ).toThrow('unsupported WAV channel count');
    expect(() => validateWavBytes(buildWav({ channels: 33, data: new Uint8Array(66) }))).toThrow(
      'unsupported WAV channel count',
    );
    // Unsupported encoding / bit depth
    expect(() => validateWavBytes(buildWav({ audioFormat: 6, bitsPerSample: 8, data: new Uint8Array(4) }))).toThrow(
      'unsupported WAV format',
    );
    expect(() => validateWavBytes(buildWav({ audioFormat: 3, bitsPerSample: 16, data: new Uint8Array(4) }))).toThrow(
      'unsupported WAV format',
    );
    // Mismatched blockAlign / byteRate
    expect(() =>
      validateWavBytes(buildWav({ channels: 1, bitsPerSample: 16, overrideBlockAlign: 4, data: new Uint8Array(4) })),
    ).toThrow('block_align');
    expect(() =>
      validateWavBytes(buildWav({ channels: 1, bitsPerSample: 16, overrideByteRate: 12_345, data: new Uint8Array(4) })),
    ).toThrow('byte_rate');
    // Invalid WAVE_FORMAT_EXTENSIBLE variants
    expect(() =>
      validateWavBytes(
        buildExtensibleWav({ subFormat: 1, bitsPerSample: 16, validBits: 16, fmtLength: 36, data: new Uint8Array(4) }),
      ),
    ).toThrow('invalid WAVE_FORMAT_EXTENSIBLE');
    expect(() =>
      validateWavBytes(
        buildExtensibleWav({ subFormat: 1, bitsPerSample: 16, validBits: 16, cbSize: 10, data: new Uint8Array(4) }),
      ),
    ).toThrow('invalid WAVE_FORMAT_EXTENSIBLE');
    expect(() =>
      validateWavBytes(
        buildExtensibleWav({
          subFormat: 1,
          bitsPerSample: 16,
          validBits: 16,
          guidTail: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
          data: new Uint8Array(4),
        }),
      ),
    ).toThrow('subformat GUID');
    expect(() =>
      validateWavBytes(buildExtensibleWav({ subFormat: 1, bitsPerSample: 24, validBits: 0, data: new Uint8Array(6) })),
    ).toThrow('valid bits');
    expect(() =>
      validateWavBytes(buildExtensibleWav({ subFormat: 1, bitsPerSample: 24, validBits: 25, data: new Uint8Array(6) })),
    ).toThrow('valid bits');
    expect(() =>
      validateWavBytes(buildExtensibleWav({ subFormat: 3, bitsPerSample: 32, validBits: 24, data: new Uint8Array(8) })),
    ).toThrow('valid bits');
    // Empty data & incomplete frame
    expect(() => validateWavBytes(buildWav({ data: new Uint8Array(0) }))).toThrow('contains no samples');
    expect(() => validateWavBytes(buildWav({ channels: 1, bitsPerSample: 16, data: new Uint8Array(3) }))).toThrow(
      'incomplete sample frame',
    );
    // Non-finite IEEE float samples (32-bit NaN / +/-Inf, 64-bit NaN / f32-overflowing 1e300)
    expect(() => validateWavBytes(buildFloat32Wav([0.5, Number.NaN]))).toThrow('non-finite IEEE float');
    expect(() => validateWavBytes(buildFloat32Wav([Number.POSITIVE_INFINITY]))).toThrow('non-finite IEEE float');
    expect(() => validateWavBytes(buildFloat32Wav([Number.NEGATIVE_INFINITY]))).toThrow('non-finite IEEE float');
    expect(() => validateWavBytes(buildFloat64Wav([0.1, Number.NaN]))).toThrow('non-finite IEEE float');
    expect(() => validateWavBytes(buildFloat64Wav([1e300]))).toThrow('non-finite IEEE float');
  });

  it('enforces single-clip 600s and cumulative 1800s duration budgets', () => {
    const exact600sFramesAt8k = MAX_WAV_CLIP_DURATION_SECONDS * MIN_WAV_SAMPLE_RATE; // 4,800,000 frames -> 9,600,000 @ 16k
    const clip600s = buildPcmWav(exact600sFramesAt8k, MIN_WAV_SAMPLE_RATE, 8);
    expect(validateWavBytes(clip600s)).toEqual({
      sampleRate: 8_000,
      frameCount: exact600sFramesAt8k,
      estimated16kSamples: MAX_WAV_CLIP_DURATION_SECONDS * TARGET_AUDIO_SAMPLE_RATE,
    });

    const clipOver600s = buildPcmWav(exact600sFramesAt8k + 1, MIN_WAV_SAMPLE_RATE, 8);
    expect(() => validateWavBytes(clipOver600s)).toThrow('clip duration exceeds maximum');

    // Exact cumulative 1800s (3 x 600s) is allowed.
    const fullCount = MAX_WAV_TOTAL_DURATION_SECONDS / MAX_WAV_CLIP_DURATION_SECONDS;
    const threeFullClips = Array.from({ length: fullCount }, () => clip600s);
    const exactTotalMsgs: ChatMessage[] = [{ role: 'user', content: 'three clips', audio: threeFullClips }];
    expect(() => validateRequestAudio(exactTotalMsgs, exactTotalMsgs)).not.toThrow();

    // Adding even 1 extra sample on top of 1800s (across prior + new turns) is rejected.
    const tinyClip = buildPcmWav(1, 16_000, 16);
    const priorMsgs: ChatMessage[] = [{ role: 'user', content: 'prior', audio: threeFullClips }];
    const newMsgs: ChatMessage[] = [{ role: 'user', content: 'new', audio: [tinyClip] }];
    expect(() => validateRequestAudio(newMsgs, [...priorMsgs, ...newMsgs])).toThrow(
      'total WAV audio duration exceeds maximum',
    );
  });
});

// ---------------------------------------------------------------------------
// 2. /v1/responses warm vs cold identical repeated input_audio
// ---------------------------------------------------------------------------

describe('/v1/responses repeated identical input_audio parity (warm vs cold)', () => {
  for (const stream of [false, true]) {
    it(`preserves identical repeated input_audio on warm previous_response_id continuation (stream=${String(stream)})`, async () => {
      const clipA = buildPcmWav(320, 16_000, 16);
      const clipAB64 = toBase64(clipA);

      const { model, dispatches, spies } = createRecordingAudioModel();
      const registry = new ModelRegistry();
      registry.register('audio-model', model);
      const { store } = createInMemoryStore();
      const baseUrl = await startTestServer(registry, store);

      // Turn 1: store audio clip A.
      const res1 = await postResponses(baseUrl, {
        model: 'audio-model',
        store: true,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'turn 1' },
              { type: 'input_audio', input_audio: { data: clipAB64, format: 'wav' } },
            ],
          },
        ],
      });
      expect(res1.status).toBe(200);
      const resp1Id = stream
        ? extractCompletedResponseIdFromSse(await res1.text())
        : ((await res1.json()) as { id: string }).id;

      expect(dispatches).toHaveLength(1);
      expect(dispatches[0]!.method).toBe(stream ? 'chatStreamSessionStart' : 'chatSessionStart');
      const turn1AudioMsgs = dispatches[0]!.messages.filter((m) => (m.audio?.length ?? 0) > 0);
      expect(turn1AudioMsgs).toHaveLength(1);
      expect(turn1AudioMsgs[0]!.audio).toHaveLength(1);
      expect(Array.from(turn1AudioMsgs[0]!.audio![0]!)).toEqual(Array.from(clipA));

      const resetCachesAfterTurn1 = spies.resetCaches.mock.calls.length;

      // Turn 2 (WARM continuation): resend the EXACT SAME clip A bytes.
      const res2Warm = await postResponses(baseUrl, {
        model: 'audio-model',
        previous_response_id: resp1Id,
        store: true,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'turn 2 repeat' },
              { type: 'input_audio', input_audio: { data: clipAB64, format: 'wav' } },
            ],
          },
        ],
      });
      expect(res2Warm.status).toBe(200);
      expect(res2Warm.headers.get('x-session-cache')).toBe('hit');
      const resp2WarmId = stream
        ? extractCompletedResponseIdFromSse(await res2Warm.text())
        : ((await res2Warm.json()) as { id: string }).id;

      // Warm Turn 2 routes through `ChatSession.send` / `sendStream` -> `runStartPath`
      // so repeated explicit audio is attached while preserving prior history; on
      // non-paged models `prepareStartPath` calls `resetCaches` before the restart.
      expect(spies.resetCaches.mock.calls.length).toBe(resetCachesAfterTurn1 + 1);
      // Must NOT have taken the text-only delta continue shortcut that drops repeated audio.
      expect(spies.chatSessionContinue).not.toHaveBeenCalled();
      expect(spies.chatStreamSessionContinue).not.toHaveBeenCalled();

      expect(dispatches).toHaveLength(2);
      const warmTurn2 = dispatches[1]!;
      expect(warmTurn2.method).toBe(stream ? 'chatStreamSessionStart' : 'chatSessionStart');
      expect(warmTurn2.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
      const warmUserMsgs = warmTurn2.messages.filter((m) => m.role === 'user');
      expect(warmUserMsgs).toHaveLength(2);
      expect(warmUserMsgs[0]!.audio).toHaveLength(1);
      expect(warmUserMsgs[1]!.audio).toHaveLength(1);
      expect(Array.from(warmUserMsgs[0]!.audio![0]!)).toEqual(Array.from(clipA));
      expect(Array.from(warmUserMsgs[1]!.audio![0]!)).toEqual(Array.from(clipA));

      // Turn 3: text-only follow-up after warm Turn 2 takes the cheap continue delta path.
      const res3 = await postResponses(baseUrl, {
        model: 'audio-model',
        previous_response_id: resp2WarmId,
        store: true,
        stream,
        input: 'summarize both clips',
      });
      expect(res3.status).toBe(200);
      expect(res3.headers.get('x-session-cache')).toBe('hit');
      await res3.text();
      expect(stream ? spies.chatStreamSessionContinue : spies.chatSessionContinue).toHaveBeenCalledTimes(1);

      // Cold replay against resp1Id with identical Turn 2 payload must dispatch the exact same messages.
      registry.getSessionRegistry('audio-model')!.clear();
      const res2Cold = await postResponses(baseUrl, {
        model: 'audio-model',
        previous_response_id: resp1Id,
        store: false,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'turn 2 repeat' },
              { type: 'input_audio', input_audio: { data: clipAB64, format: 'wav' } },
            ],
          },
        ],
      });
      expect(res2Cold.status).toBe(200);
      expect(res2Cold.headers.get('x-session-cache')).toBe('cold_replay');
      await res2Cold.text();

      const coldTurn2 = dispatches[dispatches.length - 1]!;
      expect(coldTurn2.method).toBe(warmTurn2.method);
      // Warm session history retains native `thinkingEnabled` metadata on the
      // live assistant turn, whereas cold replay reconstructs from ResponseStore.
      // Roles, text contents, and exact audio clip bytes must match identically.
      const normalizeForParity = (msgs: ChatMessage[]) =>
        msgs.map((m) => ({
          role: m.role,
          content: m.content,
          audio: m.audio?.map((clip) => Array.from(clip)),
        }));
      expect(normalizeForParity(coldTurn2.messages)).toEqual(normalizeForParity(warmTurn2.messages));
    });
  }
});

// ---------------------------------------------------------------------------
// 3. /v1/responses invalid WAV preflight returns HTTP 400 before dispatch / SSE
// ---------------------------------------------------------------------------

describe('/v1/responses invalid WAV preflight (HTTP 400 before dispatch & before SSE commit)', () => {
  const invalidCases: Array<{ name: string; wav: Uint8Array; expectedSubstring: string }> = [
    {
      name: 'truncated RIFF header',
      wav: new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x24, 0x00]),
      expectedSubstring: 'RIFF/WAVE',
    },
    {
      name: 'non-WAV garbage bytes',
      wav: new TextEncoder().encode('not-a-wav-payload-at-all-123456'),
      expectedSubstring: 'RIFF/WAVE',
    },
    {
      name: 'unsupported sample rate below min (1 Hz)',
      wav: buildPcmWav(16, 1, 16),
      expectedSubstring: 'unsupported WAV sample rate',
    },
    {
      name: 'unsupported sample rate above max (384000 Hz)',
      wav: buildPcmWav(16, 384_000, 16),
      expectedSubstring: 'unsupported WAV sample rate',
    },
    {
      name: 'empty data chunk',
      wav: buildWav({ audioFormat: 1, channels: 1, sampleRate: 16_000, bitsPerSample: 16, data: new Uint8Array(0) }),
      expectedSubstring: 'contains no samples',
    },
    {
      name: 'incomplete PCM16 frame',
      wav: buildWav({ audioFormat: 1, channels: 1, sampleRate: 16_000, bitsPerSample: 16, data: new Uint8Array(3) }),
      expectedSubstring: 'incomplete sample frame',
    },
    {
      name: 'non-finite IEEE float (NaN sample)',
      wav: buildFloat32Wav([0.25, Number.NaN, -0.25]),
      expectedSubstring: 'non-finite IEEE float',
    },
    {
      name: 'over-budget single clip (> 600s at 8 kHz)',
      // 8-bit mono PCM at 8 kHz: 4,800,001 bytes (~6.1 MiB base64, well under the 10 MiB HTTP body cap).
      wav: buildPcmWav(MAX_WAV_CLIP_DURATION_SECONDS * MIN_WAV_SAMPLE_RATE + 1, MIN_WAV_SAMPLE_RATE, 8),
      expectedSubstring: 'clip duration exceeds maximum',
    },
  ];

  for (const stream of [false, true]) {
    for (const testCase of invalidCases) {
      it(`rejects ${testCase.name} with JSON 400 before dispatch (stream=${String(stream)})`, async () => {
        const { model, spies } = createRecordingAudioModel();
        const registry = new ModelRegistry();
        registry.register('audio-model', model);
        const baseUrl = await startTestServer(registry, null);

        const res = await postResponses(baseUrl, {
          model: 'audio-model',
          stream,
          input: [
            {
              role: 'user',
              content: [
                { type: 'input_text', text: 'transcribe' },
                { type: 'input_audio', input_audio: { data: toBase64(testCase.wav), format: 'wav' } },
              ],
            },
          ],
        });

        expect(res.status).toBe(400);
        const contentType = res.headers.get('content-type') ?? '';
        expect(contentType).toContain('application/json');
        expect(contentType).not.toContain('text/event-stream');

        const rawBody = await res.text();
        expect(rawBody).not.toContain('event:');
        const json = JSON.parse(rawBody) as { error: { type: string; param?: string; message: string } };
        expect(json.error.type).toBe('invalid_request_error');
        expect(json.error.param).toBe('input');
        expect(json.error.message).toContain(testCase.expectedSubstring);

        expect(spies.chatSessionStart).not.toHaveBeenCalled();
        expect(spies.chatSessionContinue).not.toHaveBeenCalled();
        expect(spies.chatStreamSessionStart).not.toHaveBeenCalled();
        expect(spies.chatStreamSessionContinue).not.toHaveBeenCalled();
        expect(spies.resetCaches).not.toHaveBeenCalled();
      });
    }

    it(`rejects cumulative audio > 1800s across previous_response_id chain with JSON 400 before dispatch (stream=${String(stream)})`, async () => {
      const clip600sB64 = toBase64(
        buildPcmWav(MAX_WAV_CLIP_DURATION_SECONDS * MIN_WAV_SAMPLE_RATE, MIN_WAV_SAMPLE_RATE, 8),
      );
      const tinyClipB64 = toBase64(buildPcmWav(16, 16_000, 16));

      const { model, spies } = createRecordingAudioModel();
      const registry = new ModelRegistry();
      registry.register('audio-model', model);
      const { store } = createInMemoryStore();
      const baseUrl = await startTestServer(registry, store);

      // Accumulate 3 x 600s = 1800s across 3 stored turns.
      let prevId: string | undefined;
      for (let i = 0; i < 3; i++) {
        const turnRes = await postResponses(baseUrl, {
          model: 'audio-model',
          ...(prevId ? { previous_response_id: prevId } : {}),
          store: true,
          stream: false,
          input: [
            {
              role: 'user',
              content: [{ type: 'input_audio', input_audio: { data: clip600sB64, format: 'wav' } }],
            },
          ],
        });
        expect(turnRes.status).toBe(200);
        prevId = ((await turnRes.json()) as { id: string }).id;
      }

      const startCallsBefore = spies.chatSessionStart.mock.calls.length;
      const streamStartCallsBefore = spies.chatStreamSessionStart.mock.calls.length;

      // Turn 4 pushes cumulative audio past 1800s -> must fail with JSON 400 before dispatch / SSE commit.
      const res4 = await postResponses(baseUrl, {
        model: 'audio-model',
        previous_response_id: prevId,
        stream,
        input: [
          {
            role: 'user',
            content: [{ type: 'input_audio', input_audio: { data: tinyClipB64, format: 'wav' } }],
          },
        ],
      });

      expect(res4.status).toBe(400);
      const contentType = res4.headers.get('content-type') ?? '';
      expect(contentType).toContain('application/json');
      expect(contentType).not.toContain('text/event-stream');
      const rawBody = await res4.text();
      expect(rawBody).not.toContain('event:');
      const json = JSON.parse(rawBody) as { error: { type: string; param?: string; message: string } };
      expect(json.error.type).toBe('invalid_request_error');
      expect(json.error.param).toBe('input');
      expect(json.error.message).toContain('total WAV audio duration exceeds maximum');

      expect(spies.chatSessionStart.mock.calls.length).toBe(startCallsBefore);
      expect(spies.chatStreamSessionStart.mock.calls.length).toBe(streamStartCallsBefore);
    });
  }
});

// ---------------------------------------------------------------------------
// 4. /v1/responses tier-2 prompt_cache_key warm audio follow-up
// ---------------------------------------------------------------------------

describe('/v1/responses tier-2 prompt_cache_key warm audio follow-up', () => {
  for (const stream of [false, true]) {
    it(`preserves earlier turns and repeated identical audio on tier-2 prompt_cache_key follow-up (stream=${String(stream)})`, async () => {
      const clipA = buildPcmWav(320, 16_000, 16);
      const clipAB64 = toBase64(clipA);
      const cacheKey = `fish-tier2-audio-key-repeat-${stream ? 'stream' : 'sync'}`;

      const { model, dispatches, spies } = createRecordingAudioModel();
      const registry = new ModelRegistry();
      registry.register('audio-model', model);
      const baseUrl = await startTestServer(registry, null);

      // Turn 1: establish a warm tier-2 session (no previous_response_id, store: false).
      const res1 = await postResponses(baseUrl, {
        model: 'audio-model',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'tier2 turn 1' },
              { type: 'input_audio', input_audio: { data: clipAB64, format: 'wav' } },
            ],
          },
        ],
      });
      expect(res1.status).toBe(200);
      await res1.text();
      expect(dispatches).toHaveLength(1);
      expect(dispatches[0]!.messages.map((m) => m.role)).toEqual(['user']);

      // Turn 2: same prompt_cache_key, NO previous_response_id, single user message carrying identical clipA.
      const res2 = await postResponses(baseUrl, {
        model: 'audio-model',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'tier2 turn 2 repeat' },
              { type: 'input_audio', input_audio: { data: clipAB64, format: 'wav' } },
            ],
          },
        ],
      });
      expect(res2.status).toBe(200);
      await res2.text();

      expect(spies.chatSessionContinue).not.toHaveBeenCalled();
      expect(spies.chatStreamSessionContinue).not.toHaveBeenCalled();
      expect(dispatches).toHaveLength(2);
      const turn2 = dispatches[1]!;
      expect(turn2.method).toBe(stream ? 'chatStreamSessionStart' : 'chatSessionStart');
      // Earlier Turn 1 (user + assistant) MUST be preserved alongside Turn 2 and its audio clip.
      expect(turn2.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
      expect(turn2.messages[0]!.content).toBe('tier2 turn 1');
      expect(turn2.messages[0]!.audio).toHaveLength(1);
      expect(Array.from(turn2.messages[0]!.audio![0]!)).toEqual(Array.from(clipA));
      expect(turn2.messages[1]!.content).toBe('reply-1');
      expect(turn2.messages[2]!.content).toBe('tier2 turn 2 repeat');
      expect(turn2.messages[2]!.audio).toHaveLength(1);
      expect(Array.from(turn2.messages[2]!.audio![0]!)).toEqual(Array.from(clipA));

      // Turn 3: text-only tier-2 follow-up takes the cheap continue delta path with full history.
      const res3 = await postResponses(baseUrl, {
        model: 'audio-model',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: 'tier2 turn 3 text only',
      });
      expect(res3.status).toBe(200);
      await res3.text();
      expect(stream ? spies.chatStreamSessionContinue : spies.chatSessionContinue).toHaveBeenCalledTimes(1);
      const turn3 = dispatches[2]!;
      expect(turn3.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'assistant', 'user']);
    });

    it(`preserves an earlier text turn on tier-2 prompt_cache_key audio follow-up (stream=${String(stream)})`, async () => {
      const clipA = buildPcmWav(320, 16_000, 16);
      const clipAB64 = toBase64(clipA);
      const cacheKey = `fish-tier2-audio-key-text-first-${stream ? 'stream' : 'sync'}`;

      const { model, dispatches } = createRecordingAudioModel();
      const registry = new ModelRegistry();
      registry.register('audio-model', model);
      const baseUrl = await startTestServer(registry, null);

      const res1 = await postResponses(baseUrl, {
        model: 'audio-model',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: 'remember the code word banana',
      });
      expect(res1.status).toBe(200);
      await res1.text();

      const res2 = await postResponses(baseUrl, {
        model: 'audio-model',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'now listen to this clip' },
              { type: 'input_audio', input_audio: { data: clipAB64, format: 'wav' } },
            ],
          },
        ],
      });
      expect(res2.status).toBe(200);
      await res2.text();

      expect(dispatches).toHaveLength(2);
      const turn2 = dispatches[1]!;
      expect(turn2.method).toBe(stream ? 'chatStreamSessionStart' : 'chatSessionStart');
      expect(turn2.messages.map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
      expect(turn2.messages[0]!.content).toBe('remember the code word banana');
      expect(turn2.messages[1]!.content).toBe('reply-1');
      expect(turn2.messages[2]!.content).toBe('now listen to this clip');
      expect(turn2.messages[2]!.audio).toHaveLength(1);
      expect(Array.from(turn2.messages[2]!.audio![0]!)).toEqual(Array.from(clipA));
    });
  }
});

// ---------------------------------------------------------------------------
// 5. /v1/responses Fish Omni expanded audio token context-overflow preflight
// ---------------------------------------------------------------------------

describe('/v1/responses Fish Omni audio token expansion context overflow (HTTP 400 before dispatch / SSE)', () => {
  function createCapacityGuardedAudioModel(effectiveWindowTokens: number, templateTokens = 20) {
    const base = createRecordingAudioModel();
    const applyChatTemplate = vi.fn(async () => new Uint32Array(templateTokens));
    const expandedPromptTokenCount = vi.fn((promptTokens: Uint32Array, messages: ChatMessage[]) =>
      FishOmniModel.prototype.expandedPromptTokenCount.call(
        { config: () => ({ sampleRate: 16_000 }) },
        promptTokens,
        messages,
      ),
    );
    const model = Object.assign(base.model, {
      contextLimits: () => ({
        trainedWindowTokens: 262_144,
        effectiveWindowTokens,
        pagedBlockCapacity: 0,
        pagedBlockSize: 0,
        restOfWindowOutputBudget: true,
      }),
      applyChatTemplate,
      expandedPromptTokenCount,
    }) as SessionCapableModel;

    return {
      ...base,
      model,
      spies: {
        ...base.spies,
        applyChatTemplate,
        expandedPromptTokenCount,
      },
    };
  }

  for (const stream of [false, true]) {
    it(`rejects near-limit 5s WAV after audio token expansion with JSON 400 before dispatch (stream=${String(stream)})`, async () => {
      // 5.0s @ 16 kHz = 80,000 samples -> 65 audio tokens -> +64 expansion.
      // Unexpanded prompt = 20 < 60, expanded = 20 + 64 = 84 >= 60 -> must reject with HTTP 400 JSON.
      const wav5s = buildPcmWav(80_000, 16_000, 16);
      const { model, spies } = createCapacityGuardedAudioModel(60, 20);
      const registry = new ModelRegistry();
      registry.register('fish-omni', model);
      const baseUrl = await startTestServer(registry, null);

      const res = await postResponses(baseUrl, {
        model: 'fish-omni',
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'transcribe' },
              { type: 'input_audio', input_audio: { data: toBase64(wav5s), format: 'wav' } },
            ],
          },
        ],
      });

      expect(res.status).toBe(400);
      const contentType = res.headers.get('content-type') ?? '';
      expect(contentType).toContain('application/json');
      expect(contentType).not.toContain('text/event-stream');

      const rawBody = await res.text();
      expect(rawBody).not.toContain('event:');
      const json = JSON.parse(rawBody) as { error: { type: string; message: string } };
      expect(json.error.type).toBe('invalid_request_error');
      expect(json.error.message).toContain('context_length_exceeded');
      expect(json.error.message).toContain('84');

      expect(spies.expandedPromptTokenCount).toHaveBeenCalledTimes(1);
      expect(spies.chatSessionStart).not.toHaveBeenCalled();
      expect(spies.chatSessionContinue).not.toHaveBeenCalled();
      expect(spies.chatStreamSessionStart).not.toHaveBeenCalled();
      expect(spies.chatStreamSessionContinue).not.toHaveBeenCalled();
      if (stream) {
        // Streaming preflights before session.reset() so native caches stay untouched.
        expect(spies.resetCaches).not.toHaveBeenCalled();
      }
    });

    it(`rejects warm tier-2 audio follow-up overflowing combined expanded history before dispatch/SSE (stream=${String(stream)})`, async () => {
      // Turn 1: 1.0s @ 16 kHz (16,000 samples -> 13 audio tokens -> +12): 20 + 12 = 32 < 60 (fits).
      // Turn 2: 3.0s @ 16 kHz (48,000 samples -> 39 audio tokens -> +38):
      //   Turn 2 alone would be 20 + 38 = 58 < 60, and unexpanded is 20 < 60,
      //   but combined Turn 1 + Turn 2 expanded is 20 + 12 + 38 = 70 >= 60 -> HTTP 400 JSON before SSE!
      const wav1s = buildPcmWav(16_000, 16_000, 16);
      const wav3s = buildPcmWav(48_000, 16_000, 16);
      const cacheKey = `fish-tier2-capacity-${stream ? 'stream' : 'sync'}`;
      const { model, spies } = createCapacityGuardedAudioModel(60, 20);
      const registry = new ModelRegistry();
      registry.register('fish-omni', model);
      const baseUrl = await startTestServer(registry, null);

      const res1 = await postResponses(baseUrl, {
        model: 'fish-omni',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'first clip' },
              { type: 'input_audio', input_audio: { data: toBase64(wav1s), format: 'wav' } },
            ],
          },
        ],
      });
      expect(res1.status).toBe(200);
      await res1.text();

      const startCallsAfterTurn1 = spies.chatSessionStart.mock.calls.length;
      const streamStartCallsAfterTurn1 = spies.chatStreamSessionStart.mock.calls.length;
      const resetCallsAfterTurn1 = spies.resetCaches.mock.calls.length;

      const res2 = await postResponses(baseUrl, {
        model: 'fish-omni',
        prompt_cache_key: cacheKey,
        store: false,
        stream,
        input: [
          {
            role: 'user',
            content: [
              { type: 'input_text', text: 'second clip' },
              { type: 'input_audio', input_audio: { data: toBase64(wav3s), format: 'wav' } },
            ],
          },
        ],
      });

      expect(res2.status).toBe(400);
      const contentType = res2.headers.get('content-type') ?? '';
      expect(contentType).toContain('application/json');
      expect(contentType).not.toContain('text/event-stream');

      const rawBody = await res2.text();
      expect(rawBody).not.toContain('event:');
      const json = JSON.parse(rawBody) as { error: { type: string; message: string } };
      expect(json.error.type).toBe('invalid_request_error');
      expect(json.error.message).toContain('context_length_exceeded');
      expect(json.error.message).toContain('70');

      expect(spies.chatSessionStart.mock.calls.length).toBe(startCallsAfterTurn1);
      expect(spies.chatStreamSessionStart.mock.calls.length).toBe(streamStartCallsAfterTurn1);
      expect(spies.resetCaches.mock.calls.length).toBe(resetCallsAfterTurn1);
    });
  }
});
