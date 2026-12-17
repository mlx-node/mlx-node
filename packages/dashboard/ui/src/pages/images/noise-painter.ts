/**
 * The picture that is not there yet: noise over the engine's preview, less of it after each step. An edit starts on the
 * picture it changes, which stays in view until the noise covers it. At the end the noise goes and leaves the new one.
 */

const GRAIN = 160;
const GROUND = '#6b6b6b';
/** How much noise lies over the preview after the first step, at 1/4, 1/2, 3/4 and all of the steps. */
const VEIL = [0.62, 0.52, 0.34, 0.18, 0.06] as const;
/** The noise over the picture an edit changes, before its first step ends. */
const BASE_VEIL = { start: 0.12, rise: 0.6, over: 1_600 };
const MIX_MS = 500;
const GRAIN_MS = 90;
const SETTLE_MS = 560;
const MAX_WIDTH = 900;

export interface PaintState {
  /** Finished steps over all steps, 0 to 1. */
  share: number;
  /** The run draws now; before that only a little noise lies over the picture it changes. */
  drawing: boolean;
}

interface Layer {
  image: HTMLImageElement;
  at: number;
}

const ready = (image: HTMLImageElement | null): image is HTMLImageElement =>
  image !== null && image.complete && image.naturalWidth > 0;

/** The engine's first preview is clear already, so the first step opens the noise, also in a run of 50. */
function veilAt(share: number): number {
  if (share <= 0) return 1;
  const at = Math.min(1, share) * (VEIL.length - 1);
  const low = Math.floor(at);
  const high = Math.min(VEIL.length - 1, low + 1);
  return VEIL[low]! + (VEIL[high]! - VEIL[low]!) * (at - low);
}

const part = (now: number, since: number, over: number): number => Math.min(1, Math.max(0, (now - since) / over));

export class NoisePainter {
  private readonly grain = document.createElement('canvas');
  private grainAt = Number.NEGATIVE_INFINITY;
  private base: HTMLImageElement | null = null;
  private last: Layer | null = null;
  private current: Layer | null = null;
  private state: PaintState = { share: 0, drawing: false };
  private veil = { from: 1, to: 1, at: Number.NEGATIVE_INFINITY };
  private drawnAt: number | null = null;
  private settleAt: number | null = null;
  private dirty = true;

  setBase(url: string | null): void {
    if (url === null) {
      this.base = null;
      return;
    }
    const image = new Image();
    image.src = url;
    image.onload = () => {
      this.base = image;
      this.dirty = true;
    };
  }

  setPreview(dataUrl: string, onReady: () => void): void {
    const image = new Image();
    image.src = dataUrl;
    image.onload = () => {
      this.last = this.current;
      this.current = { image, at: performance.now() };
      this.dirty = true;
      onReady();
    };
  }

  setState(state: PaintState): void {
    const now = performance.now();
    if (state.drawing && this.drawnAt === null) this.drawnAt = now;
    if (state.share !== this.state.share) this.veil = { from: this.veilNow(now), to: veilAt(state.share), at: now };
    this.state = state;
    this.dirty = true;
  }

  settle(): void {
    this.settleAt ??= performance.now();
  }

  settled(now: number): boolean {
    return this.settleAt !== null && now - this.settleAt >= SETTLE_MS;
  }

  private veilNow(now: number): number {
    if (this.base !== null && this.state.share === 0) {
      const since = this.drawnAt === null ? 0 : part(now, this.drawnAt, BASE_VEIL.over);
      return BASE_VEIL.start + BASE_VEIL.rise * since;
    }
    return this.veil.from + (this.veil.to - this.veil.from) * part(now, this.veil.at, MIX_MS);
  }

  /** Whether something other than the grain moves now. */
  private moving(now: number): boolean {
    return (
      this.settleAt !== null ||
      now - this.veil.at < MIX_MS ||
      (this.current !== null && now - this.current.at < MIX_MS) ||
      (this.base !== null && this.drawnAt !== null && now - this.drawnAt < BASE_VEIL.over)
    );
  }

  private drawGrain(): void {
    const { grain } = this;
    if (grain.width !== GRAIN) {
      grain.width = GRAIN;
      grain.height = GRAIN;
    }
    const ctx = grain.getContext('2d', { willReadFrequently: true });
    if (ctx === null) return;
    const data = ctx.createImageData(GRAIN, GRAIN);
    for (let i = 0; i < data.data.length; i += 4) {
      const level = 84 + Math.random() * 84;
      data.data[i] = level + Math.random() * 34 - 17;
      data.data[i + 1] = level;
      data.data[i + 2] = level + Math.random() * 34 - 17;
      data.data[i + 3] = 255;
    }
    ctx.putImageData(data, 0, 0);
  }

  /** Draws one frame. `still` keeps the first grain and skips every crossfade. */
  paint(canvas: HTMLCanvasElement, now: number, still: boolean): void {
    const { clientWidth, clientHeight } = canvas;
    if (clientWidth === 0 || clientHeight === 0) return;
    const width = Math.round(Math.min(MAX_WIDTH, clientWidth * 1.5));
    const height = Math.max(1, Math.round((width * clientHeight) / clientWidth));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      this.dirty = true;
    }
    const newGrain = this.grainAt === Number.NEGATIVE_INFINITY || (!still && now - this.grainAt > GRAIN_MS);
    if (!newGrain && !this.dirty && !this.moving(now)) return;
    if (newGrain) {
      this.grainAt = now;
      this.drawGrain();
    }
    this.dirty = false;
    const ctx = canvas.getContext('2d');
    if (ctx === null) return;

    const gone = this.settleAt === null ? 0 : part(now, this.settleAt, SETTLE_MS);
    const left = (1 - gone) ** 2;
    ctx.clearRect(0, 0, width, height);
    ctx.globalAlpha = left;
    ctx.fillStyle = GROUND;
    ctx.fillRect(0, 0, width, height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    const cover = (image: HTMLImageElement, alpha: number): void => {
      if (alpha <= 0) return;
      const scale = Math.max(width / image.naturalWidth, height / image.naturalHeight);
      const w = image.naturalWidth * scale;
      const h = image.naturalHeight * scale;
      ctx.globalAlpha = alpha * left;
      ctx.drawImage(image, (width - w) / 2, (height - h) / 2, w, h);
    };
    const { current, last, base } = this;
    const mix = current === null ? 0 : still ? 1 : part(now, current.at, MIX_MS);
    if (mix < 1) {
      if (last !== null && ready(last.image)) cover(last.image, 1);
      else if (ready(base)) cover(base, 1);
    }
    if (current !== null && ready(current.image)) cover(current.image, mix);

    const veil = still && this.state.share > 0 ? this.veil.to : this.veilNow(now);
    const cell = width / GRAIN;
    const rows = Math.ceil(height / cell);
    ctx.globalAlpha = veil * (1 - gone);
    ctx.imageSmoothingEnabled = false;
    for (let top = 0; top < rows; top += GRAIN) {
      ctx.drawImage(this.grain, 0, 0, GRAIN, GRAIN, 0, top * cell, width, GRAIN * cell);
    }
    ctx.globalAlpha = 1;
  }
}
