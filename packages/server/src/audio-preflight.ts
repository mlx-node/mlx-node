/**
 * Pure-TS WAV container, format, sample, and duration-budget preflight for
 * audio-bearing chat requests.
 *
 * Mirrors `crates/mlx-audio/src/wav.rs::decode_wav_mono_f32` and the native
 * `FishOmni` sample-rate / duration budgets so malformed or over-budget WAV
 * payloads fail deterministically with HTTP 400 JSON before inference dispatch
 * or SSE header commit.
 */

import type { ChatMessage } from '@mlx-node/core';

/** Minimum supported input WAV sample rate in Hz. */
export const MIN_WAV_SAMPLE_RATE = 8_000;
/** Maximum supported input WAV sample rate in Hz. */
export const MAX_WAV_SAMPLE_RATE = 192_000;
/** Target frontend sample rate in Hz used for duration-budget accounting. */
export const TARGET_AUDIO_SAMPLE_RATE = 16_000;
/** Maximum permitted duration in seconds for a single input WAV clip (10 minutes). */
export const MAX_WAV_CLIP_DURATION_SECONDS = 600;
/** Maximum permitted cumulative WAV audio duration in seconds per request (30 minutes). */
export const MAX_WAV_TOTAL_DURATION_SECONDS = 1_800;

/**
 * 12-byte tail of the Microsoft `KSDATAFORMAT_SUBTYPE_*` GUID required by
 * `WAVE_FORMAT_EXTENSIBLE` (offsets 28..40 inside the `fmt ` chunk body).
 */
const EXTENSIBLE_GUID_TAIL = [0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113] as const;

const MAX_WAV_CLIP_16K_SAMPLES_BIG = BigInt(MAX_WAV_CLIP_DURATION_SECONDS) * BigInt(TARGET_AUDIO_SAMPLE_RATE);
const MAX_WAV_TOTAL_16K_SAMPLES = MAX_WAV_TOTAL_DURATION_SECONDS * TARGET_AUDIO_SAMPLE_RATE;

export interface WavValidationResult {
  sampleRate: number;
  frameCount: number;
  estimated16kSamples: number;
}

function matchesTag(bytes: Uint8Array, offset: number, tag: string): boolean {
  return (
    bytes[offset] === tag.charCodeAt(0) &&
    bytes[offset + 1] === tag.charCodeAt(1) &&
    bytes[offset + 2] === tag.charCodeAt(2) &&
    bytes[offset + 3] === tag.charCodeAt(3)
  );
}

function parseAndValidateWav(bytes: Uint8Array, scanFloatSamples: boolean): WavValidationResult {
  const len = bytes.byteLength;
  if (len < 12 || !matchesTag(bytes, 0, 'RIFF') || !matchesTag(bytes, 8, 'WAVE')) {
    throw new Error('Could not process audio: not a RIFF/WAVE file (missing RIFF/WAVE header)');
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, len);
  let fmtStart = -1;
  let fmtLen = 0;
  let dataStart = -1;
  let dataLen = 0;

  let pos = 12;
  while (pos + 8 <= len) {
    const chunkSize = view.getUint32(pos + 4, true);
    const bodyStart = pos + 8;
    const bodyEnd = bodyStart + chunkSize;
    if (bodyEnd > len) {
      throw new Error('Could not process audio: truncated WAV chunk (declared size exceeds file)');
    }

    if (matchesTag(bytes, pos, 'fmt ')) {
      if (chunkSize < 16) {
        throw new Error('Could not process audio: WAV fmt chunk too short (need >= 16 bytes)');
      }
      fmtStart = bodyStart;
      fmtLen = chunkSize;
    } else if (matchesTag(bytes, pos, 'data')) {
      dataStart = bodyStart;
      dataLen = chunkSize;
    }

    // Advance past payload + 1-byte alignment pad for odd-length chunks.
    pos = bodyEnd + (chunkSize & 1);
  }

  if (fmtStart < 0) {
    throw new Error('Could not process audio: WAV file is missing fmt chunk');
  }
  if (dataStart < 0) {
    throw new Error('Could not process audio: WAV file is missing data chunk');
  }

  let encoding = view.getUint16(fmtStart, true);
  const channels = view.getUint16(fmtStart + 2, true);
  const sampleRate = view.getUint32(fmtStart + 4, true);
  const byteRate = view.getUint32(fmtStart + 8, true);
  const blockAlign = view.getUint16(fmtStart + 12, true);
  const bitsPerSample = view.getUint16(fmtStart + 14, true);

  if (encoding === 0xfffe) {
    if (fmtLen < 40 || view.getUint16(fmtStart + 16, true) < 22) {
      throw new Error('Could not process audio: invalid WAVE_FORMAT_EXTENSIBLE fmt chunk');
    }
    for (let i = 0; i < EXTENSIBLE_GUID_TAIL.length; i++) {
      if (bytes[fmtStart + 28 + i] !== EXTENSIBLE_GUID_TAIL[i]) {
        throw new Error('Could not process audio: unsupported WAVE_FORMAT_EXTENSIBLE subformat GUID');
      }
    }
    encoding = view.getUint32(fmtStart + 24, true);
    const validBits = view.getUint16(fmtStart + 18, true);
    if (validBits === 0 || validBits > bitsPerSample || (encoding !== 1 && validBits !== bitsPerSample)) {
      throw new Error('Could not process audio: invalid WAVE_FORMAT_EXTENSIBLE valid bits per sample');
    }
  }

  if (channels < 1 || channels > 32) {
    throw new Error(`Could not process audio: unsupported WAV channel count ${channels} (supported range: 1..=32)`);
  }
  if (sampleRate < MIN_WAV_SAMPLE_RATE || sampleRate > MAX_WAV_SAMPLE_RATE) {
    throw new Error(
      `Could not process audio: unsupported WAV sample rate ${sampleRate} Hz ` +
        `(supported range: ${MIN_WAV_SAMPLE_RATE}..=${MAX_WAV_SAMPLE_RATE} Hz)`,
    );
  }

  const validEncoding =
    (encoding === 1 && (bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 24 || bitsPerSample === 32)) ||
    (encoding === 3 && (bitsPerSample === 32 || bitsPerSample === 64));
  if (!validEncoding) {
    throw new Error(
      `Could not process audio: unsupported WAV format (encoding=${encoding}, bits_per_sample=${bitsPerSample})`,
    );
  }

  const sampleWidth = bitsPerSample / 8;
  if (blockAlign !== channels * sampleWidth) {
    throw new Error('Could not process audio: WAV block_align does not match channels * bytes_per_sample');
  }
  if (byteRate !== sampleRate * blockAlign) {
    throw new Error('Could not process audio: WAV byte_rate does not match sample_rate * block_align');
  }

  if (dataLen === 0) {
    throw new Error('Could not process audio: WAV data chunk contains no samples');
  }
  if (dataLen % blockAlign !== 0) {
    throw new Error('Could not process audio: WAV data chunk contains an incomplete sample frame');
  }

  const frameCount = dataLen / blockAlign;
  const estimated16kSamplesBig =
    (BigInt(frameCount) * BigInt(TARGET_AUDIO_SAMPLE_RATE) + BigInt(sampleRate - 1)) / BigInt(sampleRate);
  if (estimated16kSamplesBig > MAX_WAV_CLIP_16K_SAMPLES_BIG) {
    throw new Error(
      `Could not process audio: WAV clip duration exceeds maximum of ${MAX_WAV_CLIP_DURATION_SECONDS}s ` +
        `(estimated ${estimated16kSamplesBig.toString()} samples at ${TARGET_AUDIO_SAMPLE_RATE} Hz ` +
        `from ${frameCount} frames at ${sampleRate} Hz)`,
    );
  }
  const estimated16kSamples = Number(estimated16kSamplesBig);

  if (scanFloatSamples && encoding === 3) {
    const dataEnd = dataStart + dataLen;
    if (sampleWidth === 4) {
      for (let off = dataStart; off < dataEnd; off += 4) {
        if (!Number.isFinite(view.getFloat32(off, true))) {
          throw new Error('Could not process audio: WAV data contains a non-finite IEEE float sample');
        }
      }
    } else {
      for (let off = dataStart; off < dataEnd; off += 8) {
        // Mirror Rust `f64 as f32` finiteness check so values that overflow f32
        // (e.g. 1e300) are rejected alongside NaN and +/-Infinity.
        if (!Number.isFinite(Math.fround(view.getFloat64(off, true)))) {
          throw new Error('Could not process audio: WAV data contains a non-finite IEEE float sample');
        }
      }
    }
  }

  return { sampleRate, frameCount, estimated16kSamples };
}

/**
 * Validate a single WAV payload (container, `fmt `, `data` alignment, sample
 * rate, per-clip duration budget, and IEEE float finiteness).
 */
export function validateWavBytes(bytes: Uint8Array): WavValidationResult {
  return parseAndValidateWav(bytes, true);
}

/**
 * Validate newly submitted audio clips in full and enforce the cumulative
 * request duration budget across `allMessages` (prior + new turns).
 */
export function validateRequestAudio(newMessages: readonly ChatMessage[], allMessages: readonly ChatMessage[]): void {
  const validated = new Map<Uint8Array, WavValidationResult>();
  for (const message of newMessages) {
    if (!message.audio || message.audio.length === 0) continue;
    for (const clip of message.audio) {
      if (!validated.has(clip)) {
        validated.set(clip, validateWavBytes(clip));
      }
    }
  }

  let cumulative16kSamples = 0;
  for (const message of allMessages) {
    if (!message.audio || message.audio.length === 0) continue;
    for (const clip of message.audio) {
      let info = validated.get(clip);
      if (info === undefined) {
        info = parseAndValidateWav(clip, false);
        validated.set(clip, info);
      }
      cumulative16kSamples += info.estimated16kSamples;
      if (cumulative16kSamples > MAX_WAV_TOTAL_16K_SAMPLES) {
        throw new Error(
          `Could not process audio: total WAV audio duration exceeds maximum of ${MAX_WAV_TOTAL_DURATION_SECONDS}s ` +
            `(estimated ${cumulative16kSamples} samples at ${TARGET_AUDIO_SAMPLE_RATE} Hz, ` +
            `max ${MAX_WAV_TOTAL_16K_SAMPLES})`,
        );
      }
    }
  }
}
