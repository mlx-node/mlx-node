/** Records one clip from the microphone, as the WAV text the host takes. */

export const CLIP_SECONDS = 120;
const RATE = 16_000;
/** A shorter clip holds no word. */
const LEAST_SECONDS = 0.2;
/** Chromium cannot decode a recording of a few milliseconds; a longer one that does not decode is a real failure. */
const UNDECODABLE_MS = 1000;

export type MicProblem = 'denied' | 'missing' | 'failed';

export class MicError extends Error {
  readonly problem: MicProblem;

  constructor(problem: MicProblem) {
    super(problem);
    this.name = 'MicError';
    this.problem = problem;
  }
}

export interface Capture {
  /** Epoch ms. */
  startedAt: number;
  /** How loud it is now, 0 to 1. */
  level: () => number;
  /** Ends the recording and lets go of the microphone. */
  finish: () => void;
}

export interface CaptureEvents {
  onStart: (capture: Capture) => void;
  /** The microphone is off, and the clip still has to be read. `cut`: nobody ended it, so words may be missing. */
  onEnd: (cut: boolean) => void;
}

function micProblem(error: unknown): MicProblem {
  const name = error instanceof Error ? error.name : '';
  if (name === 'NotAllowedError' || name === 'SecurityError') return 'denied';
  return name === 'NotFoundError' || name === 'OverconstrainedError' ? 'missing' : 'failed';
}

/** Speech at a normal distance is about -40 to -15 dB; the noise of a quiet room is under -54 dB. */
function loudness(samples: Float32Array): number {
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  const db = 10 * Math.log10(sum / samples.length + 1e-12);
  return Math.min(1, Math.max(0, (db + 54) / 40));
}

/** Reads the level of `stream`. A meter that cannot start reads 0 and never stops the recording. */
function meterOf(stream: MediaStream): { level: () => number; stop: () => void } {
  try {
    const context = new AudioContext();
    const analyser = context.createAnalyser();
    analyser.fftSize = 1024;
    context.createMediaStreamSource(stream).connect(analyser);
    void context.resume().catch(() => undefined);
    const samples = new Float32Array(analyser.fftSize);
    return {
      level: () => {
        analyser.getFloatTimeDomainData(samples);
        return loudness(samples);
      },
      stop: () => void context.close().catch(() => undefined),
    };
  } catch {
    return { level: () => 0, stop: () => undefined };
  }
}

/** The mean of all channels: a microphone may put the voice on any one of them. */
function mono(audio: AudioBuffer): Float32Array {
  const samples = new Float32Array(Math.min(audio.length, CLIP_SECONDS * RATE));
  for (let channel = 0; channel < audio.numberOfChannels; channel += 1) {
    const data = audio.getChannelData(channel);
    for (let i = 0; i < samples.length; i += 1) samples[i] += data[i] / audio.numberOfChannels;
  }
  return samples;
}

function pcmWav(samples: Float32Array): Uint8Array {
  const bytes = new Uint8Array(44 + samples.length * 2);
  const view = new DataView(bytes.buffer);
  const write = (offset: number, word: string) => bytes.set(new TextEncoder().encode(word), offset);
  write(0, 'RIFF');
  view.setUint32(4, bytes.length - 8, true);
  write(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, RATE, true);
  view.setUint32(28, RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, 'data');
  view.setUint32(40, bytes.length - 44, true);
  for (let i = 0; i < samples.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return bytes;
}

function base64(bytes: Uint8Array): string {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 16384) binary += String.fromCharCode(...bytes.subarray(i, i + 16384));
  return btoa(binary);
}

async function record(stream: MediaStream, signal: AbortSignal, events: CaptureEvents): Promise<Blob> {
  const chunks: Blob[] = [];
  const recorder = new MediaRecorder(stream);
  const meter = meterOf(stream);
  let on = true;
  let asked = false;
  const release = (): void => {
    if (!on) return;
    on = false;
    for (const track of stream.getTracks()) track.stop();
    meter.stop();
    if (!signal.aborted) events.onEnd(!asked);
  };
  const end = (): void => {
    if (recorder.state !== 'inactive') recorder.stop();
    release();
  };
  const finish = (): void => {
    asked = true;
    end();
  };
  const limit = setTimeout(end, CLIP_SECONDS * 1000);
  signal.addEventListener('abort', finish, { once: true });
  try {
    await new Promise<void>((resolve) => {
      recorder.ondataavailable = (event) => chunks.push(event.data);
      // A recorder that fails, or whose microphone is unplugged, still hands over what it has and stops.
      recorder.onstop = () => resolve();
      recorder.start();
      events.onStart({ startedAt: Date.now(), level: meter.level, finish });
    });
  } finally {
    clearTimeout(limit);
    signal.removeEventListener('abort', finish);
    release();
  }
  return new Blob(chunks);
}

/**
 * The clip in base64, or null when nothing was said into it. Aborting `signal` lets go of the microphone, also when
 * access is granted only after that. Rejects with a {@link MicError}.
 */
export async function recordClip(signal: AbortSignal, events: CaptureEvents): Promise<string | null> {
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 }, video: false });
  } catch (error) {
    signal.throwIfAborted();
    throw new MicError(micProblem(error));
  }
  if (signal.aborted) {
    for (const track of stream.getTracks()) track.stop();
    signal.throwIfAborted();
  }
  const startedAt = performance.now();
  let blob: Blob;
  try {
    blob = await record(stream, signal, events);
  } catch {
    for (const track of stream.getTracks()) track.stop();
    signal.throwIfAborted();
    throw new MicError('failed');
  }
  const lasted = performance.now() - startedAt;
  signal.throwIfAborted();
  let audio: AudioBuffer;
  try {
    audio = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer());
  } catch {
    signal.throwIfAborted();
    if (lasted < UNDECODABLE_MS) return null;
    throw new MicError('failed');
  }
  signal.throwIfAborted();
  return audio.duration < LEAST_SECONDS ? null : base64(pcmWav(mono(audio)));
}
