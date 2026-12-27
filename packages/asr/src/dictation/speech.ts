// Adapted from Voxt internal/vad and internal/dsp (Apache-2.0, see ../../NOTICE).

const FRAME_MS = 20;
/** Loud frames in a row that start speech: a key click is shorter. */
const ONSET_FRAMES = 3;
const ONSET_DB = 10;
const MIN_LEVEL_DB = -60;
const INITIAL_FLOOR_DB = -50;
/** Under one bit of dither: no signal, so it must not pull the noise floor down. */
const DIGITAL_SILENCE_DB = -96;
const FLOOR_FALL = 0.5;
const FLOOR_RISE = 1 - Math.exp(-FRAME_MS / 750);
const FLAT_FRAMES = 25;
const FLAT_SPREAD_DB = 4;
const FLAT_CEILING_DB = -24;

const HIGH_PASS_HZ = 80;
/** The two sections of a fourth-order Butterworth filter. */
const BUTTERWORTH_Q = [0.541196100146197, 1.3065629648763766];

interface Sound {
  rate: number;
  /** One channel, in the units of PCM16. */
  samples: Float64Array;
}

/** The sound of a PCM16 WAV as the mean of its channels; undefined for any other file. */
function readWav(wav: DataView): Sound | undefined {
  const name = (at: number) => String.fromCharCode(...[0, 1, 2, 3].map((i) => wav.getUint8(at + i)));
  if (wav.byteLength < 12 || name(0) !== 'RIFF' || name(8) !== 'WAVE') return undefined;
  let rate = 0;
  let channels = 0;
  for (let at = 12; at + 8 <= wav.byteLength;) {
    const size = wav.getUint32(at + 4, true);
    const start = at + 8;
    if (name(at) === 'fmt ' && start + 16 <= wav.byteLength) {
      if (wav.getUint16(start, true) !== 1 || wav.getUint16(start + 14, true) !== 16) return undefined;
      channels = wav.getUint16(start + 2, true);
      rate = wav.getUint32(start + 4, true);
    }
    if (name(at) === 'data') {
      if (!rate || !channels) return undefined;
      const step = channels * 2;
      const samples = new Float64Array(Math.floor(Math.min(size, wav.byteLength - start) / step));
      for (let i = 0; i < samples.length; i++) {
        for (let c = 0; c < channels; c++) samples[i] += wav.getInt16(start + i * step + c * 2, true) / channels;
      }
      return { rate, samples };
    }
    at = start + size + (size % 2);
  }
  return undefined;
}

/** Takes out hum, which hides quiet speech from the detector. */
function highPass({ rate, samples }: Sound): Sound {
  const angle = (2 * Math.PI * Math.min(HIGH_PASS_HZ, rate / 5)) / rate;
  const cos = Math.cos(angle);
  let out = samples;
  for (const q of BUTTERWORTH_Q) {
    const alpha = Math.sin(angle) / (2 * q);
    const b = (1 + cos) / 2 / (1 + alpha);
    const a1 = (-2 * cos) / (1 + alpha);
    const a2 = (1 - alpha) / (1 + alpha);
    let s1 = 0;
    let s2 = 0;
    out = out.map((x) => {
      const y = b * x + s1;
      s1 = -2 * b * x - a1 * y + s2;
      s2 = b * x - a2 * y;
      return y;
    });
  }
  return { rate, samples: out };
}

function frameLevels({ rate, samples }: Sound): number[] {
  const size = Math.max(1, Math.floor((rate * FRAME_MS) / 1000));
  const levels: number[] = [];
  for (let start = 0; start + size <= samples.length; start += size) {
    let sum = 0;
    for (let i = start; i < start + size; i++) sum += samples[i] ** 2;
    levels.push(10 * Math.log10(Math.max(sum / size / 32768 ** 2, 1e-12)));
  }
  return levels;
}

function noiseFloor(levels: readonly number[]): number {
  const sorted = levels.filter((level) => level > DIGITAL_SILENCE_DB).sort((a, b) => a - b);
  if (sorted.length === 0) return INITIAL_FLOOR_DB;
  const low = sorted[Math.floor((sorted.length - 1) * 0.1)];
  const high = sorted[Math.floor((sorted.length - 1) * 0.9)];
  // Steady noise, such as a fan, has no pause that shows its level.
  if (sorted.length >= FLAT_FRAMES && high - low <= FLAT_SPREAD_DB && high <= FLAT_CEILING_DB) return low;
  return Math.min(low, INITIAL_FLOOR_DB);
}

function hearsSpeech(sound: Sound): boolean {
  const levels = frameLevels(sound);
  let floor = noiseFloor(levels);
  let loud = 0;
  for (const level of levels) {
    if (level > floor + ONSET_DB && level > MIN_LEVEL_DB) {
      if (++loud >= ONSET_FRAMES) return true;
      continue;
    }
    loud = 0;
    if (level > DIGITAL_SILENCE_DB) floor += (level - floor) * (level < floor ? FLOOR_FALL : FLOOR_RISE);
  }
  return false;
}

/**
 * Whether a WAV holds anything that can be speech. Ask before a speech model: for a clip without speech it answers
 * "Okay, thank you for your time." or the terms of its prompt. Yes for a WAV that is not PCM16: a lost word is worse
 * than a needless request.
 */
export function hasSpeech(wav: Uint8Array): boolean {
  const sound = readWav(new DataView(wav.buffer, wav.byteOffset, wav.byteLength));
  return !sound || hearsSpeech(sound) || hearsSpeech(highPass(sound));
}
