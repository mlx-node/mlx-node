/** Portato's ASR endpoint accepts uncompressed WAV. Decode Chromium's recording at 16 kHz. */
export function pcmWav(samples: Float32Array): Uint8Array {
  const bytes = new Uint8Array(44 + samples.length * 2);
  const view = new DataView(bytes.buffer);
  const write = (offset: number, word: string) => bytes.set(new TextEncoder().encode(word), offset);
  write(0, 'RIFF');
  view.setUint32(4, bytes.length - 8, true);
  write(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true);
  view.setUint32(28, 32000, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  write(36, 'data');
  view.setUint32(40, bytes.length - 44, true);
  for (let i = 0; i < samples.length; i++) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return bytes;
}

export const CLIP_SECONDS = 120;

/** Closing the panel releases the device even if access is granted after dismissal. */
export async function recordClip(signal: AbortSignal, started: (finish: () => void) => void): Promise<string> {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 }, video: false });
  const chunks: Blob[] = [];
  try {
    signal.throwIfAborted();
    const recorder = new MediaRecorder(stream);
    const finish = () => {
      if (recorder.state !== 'inactive') recorder.stop();
    };
    const timeout = setTimeout(finish, CLIP_SECONDS * 1000);
    signal.addEventListener('abort', finish, { once: true });
    try {
      await new Promise<void>((resolve, reject) => {
        recorder.ondataavailable = (e) => chunks.push(e.data);
        recorder.onerror = () => reject(new Error('Recording failed'));
        recorder.onstop = () => resolve();
        recorder.start();
        started(finish);
      });
    } finally {
      clearTimeout(timeout);
      signal.removeEventListener('abort', finish);
    }
  } finally {
    for (const track of stream.getTracks()) track.stop();
  }
  signal.throwIfAborted();
  const context = new OfflineAudioContext(1, 1, 16000);
  const decoded = await context.decodeAudioData(await new Blob(chunks).arrayBuffer());
  signal.throwIfAborted();
  const samples = decoded.getChannelData(0).subarray(0, CLIP_SECONDS * 16000);
  const bytes = pcmWav(samples);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 16384) binary += String.fromCharCode(...bytes.subarray(i, i + 16384));
  return btoa(binary);
}
