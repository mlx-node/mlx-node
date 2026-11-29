/**
 * Adapted from the Arc Pro block `activity-terrain` (licensed Arc Pro source, not MIT; see `components/arc/PROVENANCE.md`).
 * A cols by rows bar terrain drawn on canvas 2D with its own perspective camera and spring integrator. The Top view is
 * the same bars, flattened, seen from straight above. Everything that moves per frame lives here in typed arrays; React
 * only hears about discrete changes.
 */

import { MotionGlobalConfig } from 'motion/react';

import { clipBoxes, fitLeft, fitTop, type Box } from '../../../lib/float-box';
import { motionX, springCoefficients } from '../motion/motion';
import {
  cellOf,
  indexOf,
  type TerrainCell,
  type TerrainKind,
  type TerrainLayer,
  type TerrainTick,
} from './terrain-grid';

export interface TerrainEvents {
  onHover(cell: TerrainCell | null): void;
  onPick(cell: TerrainCell | null): void;
  onMoved(moved: boolean): void;
  /** Text of the pill on the column axis for the highlighted cell. */
  colPill(cell: TerrainCell): string;
}

export interface TerrainInit {
  cols: number;
  rows: number;
  kinds: readonly TerrainKind[];
  layer: TerrainLayer;
  top: boolean;
  /** Long and one-letter text per row. */
  rowLabels: readonly (readonly [string, string])[];
  colTicks: readonly TerrainTick[];
  marked: TerrainCell | null;
}

export interface Terrain {
  setLayer(layer: TerrainLayer, kinds: readonly TerrainKind[], origin: TerrainCell | null): void;
  setAxis(colTicks: readonly TerrainTick[], marked: TerrainCell | null): void;
  setView(top: boolean): void;
  setFocus(cell: TerrainCell | null): void;
  setActive(cell: TerrainCell | null): void;
  orbit(dYaw: number, dPitch: number): void;
  zoom(factor: number): void;
  reset(): void;
  destroy(): void;
}

export interface TerrainParts {
  root: HTMLElement;
  plot: HTMLElement;
  canvas: HTMLCanvasElement;
  /** The floating readout: `position: fixed`, in a layer on the body. */
  panel: HTMLElement;
}

type Rgb = [number, number, number];
type Cfg = { k: number; c: number };
type Param = { x: number; v: number; to: number; cfg: Cfg; mode: 'spring' | 'coast' | 'held'; eps: number };

const DEG = Math.PI / 180;
/** World units: one cell pitch is 1, a full-scale bar is H tall. */
const H = 5.4;
const FOOT = 0.41;
const MIN_H = 0.035;
const LIFT = 0.42;
const DIST = 92;
const HOME = { yaw: -14 * DEG, narrowYaw: -58 * DEG, pitch: 30 * DEG, ty: H * 0.16 };
const PITCH: [number, number] = [10 * DEG, 84 * DEG];
const TOP: [number, number] = [90 * DEG, 90 * DEG];
const ZOOM: [number, number] = [0.7, 2.8];
/** Velocity decay per second while the camera coasts after a throw. */
const FRICTION = 3.2;
const STEP = 1 / 240;
const SENS_PITCH = 0.0055;
/** Light from the upper left front; side faces darken by how far they turn away from it. */
const LIGHT = [-0.52, 0.74, 0.42];
/** px of the Top view's label bands: weekdays left of the cells, months under them. The plot's CSS height uses both. */
const BAND = { left: 32, bottom: 22 };
const VALUE = 0;
const EMPTY = 1;
const OFF = 2;
const KIND_CODE: Record<TerrainKind, number> = { value: VALUE, empty: EMPTY, off: OFF };
const LABEL_SIZE = 11;
const RADIUS_CAP = 3;

const T = motionX.terrain;
const CFG = {
  rise: springCoefficients(T.rise),
  reshape: springCoefficients(T.reshape),
  camera: springCoefficients(T.camera),
  zoom: springCoefficients(T.zoom),
  back: springCoefficients(T.back),
  lift: springCoefficients(T.lift),
  dim: springCoefficients(T.dim),
  panel: springCoefficients(T.panel),
  frame: springCoefficients(T.frame),
};

const clamp = (v: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, v));
const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
const smooth = (e0: number, e1: number, x: number): number => {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
};
/** Apple's rubber band: resistance grows the further you pull past the edge. */
const rubber = (over: number, dim: number): number => (1 - 1 / ((over * 0.55) / dim + 1)) * dim;
const band = (x: number, [lo, hi]: [number, number], dim: number): number =>
  x < lo ? lo - rubber(lo - x, dim) : x > hi ? hi + rubber(x - hi, dim) : x;
const wrap = (a: number): number => Math.atan2(Math.sin(a), Math.cos(a));

const param = (x: number, cfg: Cfg, eps: number): Param => ({ x, v: 0, to: x, cfg, mode: 'spring', eps });
function go(p: Param, to: number, cfg: Cfg, instant: boolean): void {
  p.to = to;
  p.cfg = cfg;
  p.mode = 'spring';
  if (instant) {
    p.x = to;
    p.v = 0;
  }
}

/* Colors: CSS variables resolve through a 1 px canvas, ramps interpolate in OKLab. */
const lin = (c: number): number => {
  const v = c / 255;
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
};
const gam = (c: number): number => 255 * clamp(c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055, 0, 1);
function toLab([r8, g8, b8]: Rgb): Rgb {
  const r = lin(r8);
  const g = lin(g8);
  const b = lin(b8);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}
function fromLab([L, A, B]: Rgb): Rgb {
  const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3;
  const m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3;
  const s = (L - 0.0894841775 * A - 1.291485548 * B) ** 3;
  return [
    gam(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    gam(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    gam(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}
const mixLab = (a: Rgb, b: Rgb, t: number): Rgb => {
  const x = toLab(a);
  const y = toLab(b);
  return fromLab([lerp(x[0], y[0], t), lerp(x[1], y[1], t), lerp(x[2], y[2], t)]);
};
const RAMP = 64;
function fillRamp(out: Float32Array, low: Rgb, high: Rgb): void {
  for (let i = 0; i <= RAMP; i++) out.set(mixLab(low, high, (i / RAMP) ** 0.9), i * 3);
}
const css = (r: number, g: number, b: number, a = 1): string =>
  a >= 1 ? `rgb(${r | 0} ${g | 0} ${b | 0})` : `rgb(${r | 0} ${g | 0} ${b | 0} / ${a.toFixed(3)})`;

/** A CSS length token in px: custom properties keep their `rem` unit when read back. */
function lengthPx(value: string, rootPx: number): number {
  const n = Number.parseFloat(value);
  if (!Number.isFinite(n)) return RADIUS_CAP;
  return value.endsWith('rem') || value.endsWith('em') ? n * rootPx : n;
}

export function createTerrain(parts: TerrainParts, events: TerrainEvents, init: TerrainInit): Terrain {
  const { root, plot, canvas, panel } = parts;
  const cols = init.cols;
  const rows = init.rows;
  const count = cols * rows;
  const halfW = cols / 2;
  const halfD = rows / 2;
  const ROW = Uint8Array.from({ length: count }, (_, i) => Math.floor(i / cols));
  const COL = Uint8Array.from({ length: count }, (_, i) => i % cols);
  /** Wave position along time, then down the week: 0 at the first cell, 1 at the last. */
  const WAVE = Float64Array.from(
    { length: count },
    (_, i) => (COL[i] / Math.max(1, cols - 1)) * 0.78 + (ROW[i] / Math.max(1, rows - 1)) * 0.22,
  );
  const colX = (c: number): number => c - (cols - 1) / 2;
  const rowZ = (r: number): number => r - (rows - 1) / 2;

  const ctx = canvas.getContext('2d');
  const motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');
  const reduceNow = (): boolean => motionQuery.matches || MotionGlobalConfig.skipAnimations === true;
  let reduce = reduceNow();
  let w = 0;
  let hgt = 0;
  let dpr = 1;
  let narrow = false;
  let sized = false;
  let top = init.top;
  let introduced = false;
  let visible = typeof IntersectionObserver !== 'function';
  let moved = false;
  let active: TerrainCell | null = null;
  let focus: TerrainCell | null = null;
  let hoverIdx = -1;
  let panelShown = false;
  let pw = 208;
  let ph = 150;
  let boxes: { view: Box; limits: Box } | null = null;
  let unit = init.layer.unit;
  const rowLabels = init.rowLabels;
  let colTicks = init.colTicks;
  let markedIdx = init.marked === null ? -1 : indexOf(init.marked, cols);

  const kind = Uint8Array.from({ length: count }, (_, i) => KIND_CODE[init.kinds[i] ?? 'off']);
  const heightT = Float64Array.from({ length: count }, (_, i) => init.layer.height[i] ?? 0);
  const tintT = Float64Array.from({ length: count }, (_, i) => init.layer.tint[i] ?? 0);
  const hx = new Float64Array(count);
  const hv = new Float64Array(count);
  const hto = new Float64Array(count);
  const cx = new Float64Array(count);
  const cv = new Float64Array(count);
  const cto = new Float64Array(count);
  const delay = new Float64Array(count);
  const lx = new Float64Array(count);
  const lv = new Float64Array(count);
  const lto = new Float64Array(count);
  const mx = new Float64Array(count);
  const mv = new Float64Array(count);
  const mto = new Float64Array(count);
  let hcfg = CFG.rise;
  /** Narrow plots look along the week at a steeper angle, so the long axis recedes instead of shrinking. */
  const homeYaw = (): number => (narrow ? HOME.narrowYaw : HOME.yaw);

  const yaw = param(top ? 0 : HOME.yaw, CFG.camera, 1e-4);
  const pitch = param(top ? TOP[0] : HOME.pitch, CFG.camera, 1e-4);
  const zoom = param(1, CFG.camera, 1e-4);
  const tx = param(0, CFG.camera, 1e-3);
  const ty = param(HOME.ty, CFG.camera, 1e-3);
  const tz = param(0, CFG.camera, 1e-3);
  const flat = param(top ? 1 : 0, CFG.camera, 1e-4);
  const px = param(0, CFG.panel, 0.05);
  const py = param(0, CFG.panel, 0.05);
  const fitF = param(0, CFG.frame, 0.01);
  const fitX = param(0, CFG.frame, 0.05);
  const fitY = param(0, CFG.frame, 0.05);
  const params = [yaw, pitch, zoom, tx, ty, tz, flat, px, py, fitF, fitX, fitY];

  // Per frame geometry kept for hit testing and the value panel.
  const order = Array.from({ length: count }, (_, i) => i);
  const dist2 = new Float64Array(count);
  const faces = new Float64Array(count * 24);
  const faceCount = new Uint8Array(count);
  const tops = new Float64Array(count * 2);
  const pts = new Float64Array(16);
  const depth = new Float64Array(8);

  // Theme
  const ramp = new Float32Array((RAMP + 1) * 3);
  let bg: Rgb = [255, 255, 255];
  let fg: Rgb = [20, 20, 20];
  let muted: Rgb = [120, 120, 120];
  let floor: Rgb = [245, 245, 245];
  let emptyColor: Rgb = [240, 240, 240];
  let radiusMark = RADIUS_CAP;
  let font = 'sans-serif';
  const probe = document.createElement('canvas');
  probe.width = probe.height = 1;
  const pctx = probe.getContext('2d', { willReadFrequently: true });
  function rgb(value: string, fallback: Rgb): Rgb {
    if (!pctx || !value) return fallback;
    pctx.clearRect(0, 0, 1, 1);
    pctx.fillStyle = '#000';
    pctx.fillStyle = value;
    pctx.fillRect(0, 0, 1, 1);
    const d = pctx.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2]];
  }
  function readTheme(): void {
    const cs = getComputedStyle(root);
    const v = (name: string, fallback: Rgb): Rgb => rgb(cs.getPropertyValue(name).trim(), fallback);
    bg = v('--surface', bg);
    fg = v('--foreground', fg);
    muted = v('--text-muted', muted);
    const soft = v('--surface-muted', floor);
    const strong = v('--border-strong', muted);
    floor = mixLab(bg, soft, 0.75);
    emptyColor = mixLab(soft, strong, 0.15);
    fillRamp(ramp, mixLab(soft, strong, 0.5), v('--series-1', fg));
    const rootPx = Number.parseFloat(getComputedStyle(document.documentElement).fontSize) || 16;
    radiusMark = Math.min(RADIUS_CAP, lengthPx(cs.getPropertyValue('--radius-mark').trim(), rootPx));
    font = cs.fontFamily || font;
  }

  /* Camera, rebuilt every frame from the springs. */
  const cam = {
    cx: 0,
    cy: 0,
    cz: 0,
    rx: 1,
    rz: 0,
    ux: 0,
    uy: 1,
    uz: 0,
    fx: 0,
    fy: 0,
    fz: -1,
    focal: 1,
    ox: 0,
    oy: 0,
    dist: DIST,
  };
  let framed = false;
  function updateCamera(): void {
    const fl = flat.x;
    const sy = Math.sin(yaw.x);
    const cy = Math.cos(yaw.x);
    const sp = Math.sin(pitch.x);
    const cp = Math.cos(pitch.x);
    // Top view backs the camera away while the framing scales up to compensate: a dolly zoom that flattens perspective into a heatmap.
    const dist = DIST * (1 + 2.8 * fl);
    const hy = HOME.ty * (1 - fl);
    const squash = H * (1 - 0.975 * fl);
    // Framing is measured from a fixed heading, so orbiting feels rigid while tilt, flattening and new data reframe the shot.
    const fyaw = lerp(homeYaw(), 0, fl);
    const s0 = Math.sin(fyaw);
    const c0 = Math.cos(fyaw);
    const ex = dist * s0 * cp;
    const ey = hy + dist * sp;
    const ez = dist * c0 * cp;
    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    const extend = (x: number, y: number, z: number): void => {
      const dx = x - ex;
      const dy = y - ey;
      const dz = z - ez;
      const Z = Math.max(0.5, -dx * s0 * cp - dy * sp - dz * c0 * cp);
      const X = (dx * c0 - dz * s0) / Z;
      const Y = (-dx * s0 * sp + dy * cp - dz * c0 * sp) / Z;
      x0 = Math.min(x0, X);
      x1 = Math.max(x1, X);
      y0 = Math.min(y0, Y);
      y1 = Math.max(y1, Y);
    };
    // The box and the pads blend with the flatten factor: at 1 the cells alone fill the plot inside the label bands, so
    // the plot's CSS height (7 pitches plus the month band) frames them exactly.
    const boxW = lerp(halfW + 1.3, halfW, fl);
    const boxD = lerp(halfD + 1.2, halfD, fl);
    for (let k = 0; k < 4; k++) extend((k & 1 ? 1 : -1) * boxW, 0, (k & 2 ? 1 : -1) * boxD);
    for (let i = 0; i < count; i++)
      if (kind[i] === VALUE) extend(colX(COL[i]), Math.max(hto[i], 0) * squash, rowZ(ROW[i]));
    const side = narrow ? 18 : 26;
    const padL = lerp(side, BAND.left, fl);
    const padR = lerp(side, 0, fl);
    const padT = lerp(18, 0, fl);
    const padB = lerp(18, BAND.bottom, fl);
    const F = Math.max(1, Math.min((w - padL - padR) / (x1 - x0), (hgt - padT - padB) / (y1 - y0)));
    const OX = padL + (w - padL - padR) / 2 - (F * (x0 + x1)) / 2;
    const OY = padT + (hgt - padT - padB) / 2 + (F * (y0 + y1)) / 2;
    if (!framed || reduce) {
      go(fitF, F, CFG.frame, true);
      go(fitX, OX, CFG.frame, true);
      go(fitY, OY, CFG.frame, true);
      framed = true;
    } else if (Math.abs(fitF.to - F) > 0.01 || Math.abs(fitX.to - OX) > 0.05 || Math.abs(fitY.to - OY) > 0.05) {
      fitF.to = F;
      fitX.to = OX;
      fitY.to = OY;
      kick();
    }
    Object.assign(cam, {
      cx: tx.x + dist * sy * cp,
      cy: ty.x * (1 - fl) + dist * sp,
      cz: tz.x + dist * cy * cp,
      rx: cy,
      rz: -sy,
      ux: -sy * sp,
      uy: cp,
      uz: -cy * sp,
      fx: -sy * cp,
      fy: -sp,
      fz: -cy * cp,
      focal: fitF.x * zoom.x,
      ox: fitX.x,
      oy: fitY.x,
      dist,
    });
  }
  function project(x: number, y: number, z: number, out: Float64Array, k: number): number {
    const dx = x - cam.cx;
    const dy = y - cam.cy;
    const dz = z - cam.cz;
    const Z = dx * cam.fx + dy * cam.fy + dz * cam.fz;
    const s = cam.focal / Math.max(Z, 0.5);
    out[k] = cam.ox + (dx * cam.rx + dz * cam.rz) * s;
    out[k + 1] = cam.oy - (dx * cam.ux + dy * cam.uy + dz * cam.uz) * s;
    return Z;
  }
  const scratch = new Float64Array(8);
  function quad(
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number],
  ): void {
    if (!ctx) return;
    project(...a, scratch, 0);
    project(...b, scratch, 2);
    project(...c, scratch, 4);
    project(...d, scratch, 6);
    ctx.beginPath();
    ctx.moveTo(scratch[0], scratch[1]);
    ctx.lineTo(scratch[2], scratch[3]);
    ctx.lineTo(scratch[4], scratch[5]);
    ctx.lineTo(scratch[6], scratch[7]);
    ctx.closePath();
  }
  function line(a: [number, number, number], b: [number, number, number]): void {
    if (!ctx) return;
    project(...a, scratch, 0);
    project(...b, scratch, 2);
    ctx.beginPath();
    ctx.moveTo(scratch[0], scratch[1]);
    ctx.lineTo(scratch[2], scratch[3]);
  }
  /** The four points at `o` of `buf` as one path; corners rounded by `radius` px, on any projected quad. */
  function trace(buf: Float64Array, o: number, radius: number): void {
    if (!ctx) return;
    ctx.beginPath();
    if (radius <= 0.05) {
      ctx.moveTo(buf[o], buf[o + 1]);
      ctx.lineTo(buf[o + 2], buf[o + 3]);
      ctx.lineTo(buf[o + 4], buf[o + 5]);
      ctx.lineTo(buf[o + 6], buf[o + 7]);
      ctx.closePath();
      return;
    }
    ctx.moveTo((buf[o + 6] + buf[o]) / 2, (buf[o + 7] + buf[o + 1]) / 2);
    for (let e = 0; e < 4; e++) {
      const a = o + e * 2;
      const b = o + ((e + 1) % 4) * 2;
      ctx.arcTo(buf[a], buf[a + 1], buf[b], buf[b + 1], radius);
    }
    ctx.closePath();
  }

  function draw(): void {
    if (!ctx || !w || !hgt) return;
    updateCamera();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, hgt);
    const fl = flat.x;
    const show = active ?? focus;
    const sy = Math.sin(yaw.x);
    const cy = Math.cos(yaw.x);
    // Axis labels sit on whichever edges face the camera, crossfading as it orbits past them.
    const right = smooth(0.15, 0.45, sy);
    const back = smooth(-0.15, -0.45, cy);
    const sideX = right > 0.5 ? 1 : -1;
    const sideZ = back > 0.5 ? -1 : 1;

    // Floor plate (3D only) and the lanes that run from the active bar out to its axes.
    if (fl < 0.999) {
      ctx.fillStyle = css(...floor, 1 - fl);
      quad(
        [-halfW - 0.3, 0, -halfD - 0.3],
        [halfW + 0.3, 0, -halfD - 0.3],
        [halfW + 0.3, 0, halfD + 0.3],
        [-halfW - 0.3, 0, halfD + 0.3],
      );
      ctx.fill();
    }
    if (show) {
      const x = colX(show.col);
      const z = rowZ(show.row);
      const ex = sideX * (halfW + 0.55);
      const ez = sideZ * (halfD + 0.55);
      ctx.fillStyle = css(...fg, 0.05);
      if (unit === 'column') {
        const far = -sideZ * halfD;
        quad(
          [x - 0.5, 0, Math.min(far, ez)],
          [x + 0.5, 0, Math.min(far, ez)],
          [x + 0.5, 0, Math.max(far, ez)],
          [x - 0.5, 0, Math.max(far, ez)],
        );
        ctx.fill();
      } else {
        quad(
          [Math.min(x, ex), 0, z - 0.5],
          [Math.max(x, ex), 0, z - 0.5],
          [Math.max(x, ex), 0, z + 0.5],
          [Math.min(x, ex), 0, z + 0.5],
        );
        ctx.fill();
        quad(
          [x - 0.5, 0, Math.min(z, ez)],
          [x + 0.5, 0, Math.min(z, ez)],
          [x + 0.5, 0, Math.max(z, ez)],
          [x - 0.5, 0, Math.max(z, ez)],
        );
        ctx.fill();
        ctx.strokeStyle = css(...fg, 0.55);
        ctx.lineWidth = 1;
        line([x, 0, z], [ex, 0, z]);
        ctx.stroke();
        line([x, 0, z], [x, 0, ez]);
        ctx.stroke();
      }
    }

    // Painter's order: equal footprints on a grid sort cleanly by horizontal distance from the camera.
    for (let i = 0; i < count; i++) dist2[i] = (colX(COL[i]) - cam.cx) ** 2 + (rowZ(ROW[i]) - cam.cz) ** 2;
    order.sort((a, b) => dist2[b] - dist2[a]);
    ringR = -1;
    for (const i of order) drawBar(i, fl, show);
    if (ringR >= 0) {
      trace(ring, 0, ringR);
      ctx.strokeStyle = css(...muted);
      ctx.lineWidth = 1;
      ctx.stroke();
    }
    if (show && faceCount[indexOf(show, cols)] > 0) strokeOutline(0.5, true);

    drawLabels(right, back, show);
    placePanel(show, false);
  }

  /** The active bar's top edge; drawn again dashed over everything, so a bar hidden behind taller ones still shows where it is. */
  const outline = new Float64Array(8);
  let outlineR = 0;
  /** The marked cell's top edge, stroked after every bar. */
  const ring = new Float64Array(8);
  let ringR = -1;

  function drawBar(i: number, fl: number, show: TerrainCell | null): void {
    if (!ctx) return;
    const code = kind[i];
    faceCount[i] = 0;
    if (code === OFF) return;
    const r = ROW[i];
    const c = COL[i];
    const bx = colX(c);
    const bz = rowZ(r);
    // Flattening sweeps along time so the terrain melts into the heatmap instead of dropping all at once.
    const f = smooth(0, 1, (fl - WAVE[i] * 0.3) / 0.7);
    const isValue = code === VALUE;
    const value = isValue ? clamp(hx[i], 0, 1.25) : 0;
    const height = isValue ? Math.max(MIN_H, value * H * (1 - 0.975 * f)) : 0;
    const y0 = isValue ? lx[i] : 0;
    const y1 = y0 + height;
    const x0 = bx - FOOT;
    const x1 = bx + FOOT;
    const z0 = bz - FOOT;
    const z1 = bz + FOOT;
    for (let k = 0; k < 8; k++) depth[k] = project(k & 1 ? x1 : x0, k & 2 ? y1 : y0, k & 4 ? z1 : z0, pts, k * 2);

    // A flat cell hides its own shadow, except at its rounded corners.
    if (y0 > 0.005 && f < 0.9) {
      ctx.fillStyle = css(...fg, 0.1 * clamp(y0 / LIFT, 0, 1));
      quad([x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]);
      ctx.fill();
    }

    const base: Rgb = [0, 0, 0];
    if (isValue) {
      const t = clamp(cx[i], 0, 1) * RAMP;
      const k0 = Math.floor(t);
      const k1 = Math.min(RAMP, k0 + 1);
      const kf = t - k0;
      for (let ch = 0; ch < 3; ch++) base[ch] = lerp(ramp[k0 * 3 + ch], ramp[k1 * 3 + ch], kf);
    } else {
      base[0] = emptyColor[0];
      base[1] = emptyColor[1];
      base[2] = emptyColor[2];
    }
    const Z = (depth[0] + depth[7]) / 2;
    // The Top view's camera is far above every cell; fog there would wash the heatmap off the legend's colors.
    const fog = clamp((Z - (cam.dist - 12)) / 70, 0, 1) * 0.2 * (1 - fl);
    const fade = clamp(mx[i], 0, 1) * 0.72 + fog;
    const shade = (dark: number): string => {
      const rr = base[0] * (1 - dark);
      const gg = base[1] * (1 - dark);
      const bb = base[2] * (1 - dark);
      return css(lerp(rr, bg[0], fade), lerp(gg, bg[1], fade), lerp(bb, bg[2], fade));
    };
    const size = Math.hypot(pts[6] - pts[4], pts[7] - pts[5]);
    const radius = f >= 0.9 ? Math.min(radiusMark, 0.22 * size) * smooth(0.9, 1, f) : 0;

    let n = 0;
    const face = (a: number, b: number, cc: number, e: number, dark: number, round: number): void => {
      const o = i * 24 + n * 8;
      faces[o] = pts[a * 2];
      faces[o + 1] = pts[a * 2 + 1];
      faces[o + 2] = pts[b * 2];
      faces[o + 3] = pts[b * 2 + 1];
      faces[o + 4] = pts[cc * 2];
      faces[o + 5] = pts[cc * 2 + 1];
      faces[o + 6] = pts[e * 2];
      faces[o + 7] = pts[e * 2 + 1];
      const color = shade(dark);
      ctx.fillStyle = color;
      trace(faces, o, round);
      ctx.fill();
      // A thin stroke in the fill color closes the seams between the faces of one bar; a flat cell has none.
      if (f < 0.9) {
        ctx.strokeStyle = color;
        ctx.stroke();
      }
      n++;
    };
    const side = (dot: number): number => 0.24 - 0.2 * dot;
    ctx.lineWidth = 0.6;
    ctx.lineJoin = 'round';
    if (isValue) {
      if (cam.cx < x0) face(0, 2, 6, 4, side(-LIGHT[0]), 0);
      else if (cam.cx > x1) face(1, 3, 7, 5, side(LIGHT[0]), 0);
      if (cam.cz < z0) face(0, 1, 3, 2, side(-LIGHT[2]), 0);
      else if (cam.cz > z1) face(4, 5, 7, 6, side(LIGHT[2]), 0);
    }
    const topAt = i * 24 + n * 8;
    const hasTop = cam.cy > y1;
    if (hasTop) face(2, 3, 7, 6, 0, radius);
    faceCount[i] = n;
    project(bx, y1, bz, tops, i * 2);

    if (i === markedIdx && hasTop) {
      ring.set(faces.subarray(topAt, topAt + 8));
      ringR = radius;
    }
    if (!show || !hasTop) return;
    const isShow = show.row === r && show.col === c;
    const on = isShow || (unit === 'column' && isValue && show.col === c);
    if (!on) return;
    if (isShow) {
      outline.set(faces.subarray(topAt, topAt + 8));
      outlineR = radius;
    }
    ctx.strokeStyle = css(...fg, 0.9);
    ctx.lineWidth = 1.25;
    trace(faces, topAt, radius);
    ctx.stroke();
  }

  function strokeOutline(alpha: number, xray: boolean): void {
    if (!ctx) return;
    ctx.strokeStyle = css(...fg, alpha);
    ctx.lineWidth = 1.25;
    ctx.setLineDash(xray ? [3, 3] : []);
    trace(outline, 0, outlineR);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function labelAt(text: string, sx: number, sy: number, alpha: number, on: boolean): void {
    if (!ctx || alpha < 0.02) return;
    if (on) {
      ctx.font = `500 ${LABEL_SIZE}px ${font}`;
      const tw = ctx.measureText(text).width;
      ctx.fillStyle = css(...fg, alpha);
      ctx.beginPath();
      ctx.roundRect(sx - tw / 2 - 7, sy - 10, tw + 14, 20, 10);
      ctx.fill();
      ctx.fillStyle = css(...bg, alpha);
    } else {
      ctx.font = `400 ${LABEL_SIZE}px ${font}`;
      ctx.fillStyle = css(...muted, alpha);
    }
    ctx.fillText(text, sx, sy + 0.5);
  }
  /** The smallest label step whose spacing on screen clears the label's footprint along that axis. */
  function axisStep(gaps: number, tw: number, th: number, steps: readonly number[]): number {
    const dx = (scratch[2] - scratch[0]) / gaps;
    const dy = (scratch[3] - scratch[1]) / gaps;
    const len = Math.hypot(dx, dy) || 1e-6;
    const need = (Math.abs(dx) / len) * tw + (Math.abs(dy) / len) * th + 6;
    return steps.find((s) => len * s >= need) ?? 0;
  }
  /** Pill text of the highlighted cell, asked of React once per highlight. */
  let pill: { cell: TerrainCell; text: string } | null = null;
  function pillText(cell: TerrainCell): string {
    if (pill === null || pill.cell.row !== cell.row || pill.cell.col !== cell.col)
      pill = { cell, text: events.colPill(cell) };
    return pill.text;
  }
  function drawLabels(right: number, back: number, show: TerrainCell | null): void {
    if (!ctx) return;
    const fl = flat.x;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    // px per world unit on the plane; the Top view keeps its labels a fixed px distance inside the bands.
    project(colX(0), 0, 0, scratch, 0);
    project(colX(cols - 1), 0, 0, scratch, 2);
    const unitPx = Math.max(1e-3, Math.hypot(scratch[2] - scratch[0], scratch[3] - scratch[1]) / Math.max(1, cols - 1));
    const rowShow = unit === 'cell' ? show : null;

    for (const [sideSign, a] of [
      [-1, 1 - right],
      [1, right],
    ] as const) {
      if (a < 0.02) continue;
      const x = sideSign * (halfW + lerp(1.25, BAND.left / 2 / unitPx, fl));
      project(x, 0, rowZ(0), scratch, 0);
      project(x, 0, rowZ(rows - 1), scratch, 2);
      const rowPx = Math.hypot(scratch[2] - scratch[0], scratch[3] - scratch[1]) / Math.max(1, rows - 1);
      const short = rowPx < 11;
      const step = axisStep(rows - 1, short ? 8 : 24, 13, [2, 3]) || rows - 1;
      for (let r = 0; r < rows; r++) {
        const on = rowShow?.row === r;
        if (!on && (r % step || (rowShow && step > 1 && Math.abs(r - rowShow.row) < step))) continue;
        const text = rowLabels[r]?.[short ? 1 : 0] ?? '';
        project(x, 0, rowZ(r), scratch, 4);
        labelAt(text, scratch[4], scratch[5], a, on);
      }
    }

    for (const [sideSign, a] of [
      [-1, back],
      [1, 1 - back],
    ] as const) {
      if (a < 0.02) continue;
      const z = sideSign * (halfD + lerp(1.05, BAND.bottom / 2 / unitPx, fl));
      project(colX(0), 0, z, scratch, 0);
      project(colX(cols - 1), 0, z, scratch, 2);
      const colPx = Math.hypot(scratch[2] - scratch[0], scratch[3] - scratch[1]) / Math.max(1, cols - 1);
      let pillBox: { x: number; y: number; w: number } | null = null;
      if (show) {
        const text = pillText(show);
        ctx.font = `500 ${LABEL_SIZE}px ${font}`;
        project(colX(show.col), 0, z, scratch, 4);
        pillBox = { x: scratch[4], y: scratch[5], w: ctx.measureText(text).width + 14 };
      }
      ctx.font = `400 ${LABEL_SIZE}px ${font}`;
      let lastX = -Infinity;
      let lastY = 0;
      let lastW = 0;
      for (let t = 0; t < colTicks.length; t++) {
        const tick = colTicks[t];
        const next = colTicks[t + 1];
        const span = ((next?.col ?? cols) - tick.col) * colPx;
        const text = span < 26 ? tick.short : tick.text;
        const tw = ctx.measureText(text).width;
        project(colX(tick.col), 0, z, scratch, 4);
        const sx = scratch[4];
        const sy = scratch[5];
        if (Math.hypot(sx - lastX, sy - lastY) < (lastW + tw) / 2 + 6) continue;
        if (pillBox && Math.hypot(sx - pillBox.x, sy - pillBox.y) < (pillBox.w + tw) / 2 + 6) continue;
        labelAt(text, sx, sy, a, false);
        lastX = sx;
        lastY = sy;
        lastW = tw;
      }
      if (show && pillBox) labelAt(pillText(show), pillBox.x, pillBox.y, a, true);
    }
  }

  function placePanel(show: TerrainCell | null, jump: boolean): void {
    if (!show) {
      panelShown = false;
      return;
    }
    const i = indexOf(show, cols);
    const rect = plot.getBoundingClientRect();
    if (boxes === null) boxes = clipBoxes(plot);
    const ax = rect.left + tops[i * 2];
    const ay = rect.top + tops[i * 2 + 1];
    const { view, limits } = boxes;
    panel.toggleAttribute(
      'data-out',
      !visible || ax < view.left || ax > view.right || ay < view.top || ay > view.bottom,
    );
    // Beside and above the cell when there is room, below it when not; never over the cell itself.
    let left = ax + 22;
    if (left + pw > limits.right - 8) left = ax - 22 - pw;
    left = fitLeft(left, pw, limits);
    const { y } = fitTop(ay - ph - 16, ay + 16, ph, limits);
    // The springs run in plot coordinates, so the panel scrolls with the plot instead of gliding after it.
    const lx0 = left - rect.left;
    const ly0 = y - rect.top;
    px.to = lx0;
    py.to = ly0;
    // A panel that appears starts beside its cell; only later moves glide.
    if (!panelShown || reduce || jump) {
      px.x = lx0;
      py.x = ly0;
      px.v = py.v = 0;
      panelShown = true;
    } else if (Math.abs(px.x - lx0) > 0.05 || Math.abs(py.x - ly0) > 0.05) kick();
    panel.style.transform = `translate3d(${(rect.left + px.x).toFixed(2)}px, ${(rect.top + py.x).toFixed(2)}px, 0)`;
  }

  /* Simulation */
  function stepParam(p: Param, dt: number): void {
    if (p.mode === 'spring') {
      p.v += (-p.cfg.k * (p.x - p.to) - p.cfg.c * p.v) * dt;
      p.x += p.v * dt;
    } else if (p.mode === 'coast') {
      p.x += p.v * dt;
      p.v *= Math.exp(-FRICTION * dt);
    }
  }
  const limitsOf = (p: Param): [number, number] | null =>
    p === pitch ? (top ? TOP : PITCH) : p === yaw ? (top ? [0, 0] : null) : p === zoom ? ZOOM : null;
  function step(dt: number): boolean {
    let busy = (drag !== null && !drag.frozen) || pinch !== null;
    for (let i = 0; i < count; i++)
      if (delay[i] > 0) {
        delay[i] -= dt;
        busy = true;
      }
    const n = Math.max(1, Math.ceil(dt / STEP));
    const s = dt / n;
    for (let k = 0; k < n; k++) {
      for (const p of params) {
        stepParam(p, s);
        const lim = p.mode === 'coast' ? limitsOf(p) : null;
        // A throw that runs past a limit hands its velocity to a spring, so it bounces off the edge.
        if (lim && (p.x < lim[0] || p.x > lim[1])) {
          p.mode = 'spring';
          p.to = clamp(p.x, lim[0], lim[1]);
          p.cfg = CFG.back;
        }
      }
      for (let i = 0; i < count; i++) {
        if (delay[i] <= 0) {
          hv[i] += (-hcfg.k * (hx[i] - hto[i]) - hcfg.c * hv[i]) * s;
          hx[i] += hv[i] * s;
          cv[i] += (-hcfg.k * (cx[i] - cto[i]) - hcfg.c * cv[i]) * s;
          cx[i] += cv[i] * s;
        }
        lv[i] += (-CFG.lift.k * (lx[i] - lto[i]) - CFG.lift.c * lv[i]) * s;
        lx[i] += lv[i] * s;
        mv[i] += (-CFG.dim.k * (mx[i] - mto[i]) - CFG.dim.c * mv[i]) * s;
        mx[i] += mv[i] * s;
      }
    }
    for (const p of params) {
      if (p.mode === 'held') continue;
      if (p.mode === 'coast') {
        if (Math.abs(p.v) < 0.01) {
          p.mode = 'spring';
          p.to = p.x;
          p.v = 0;
        } else busy = true;
        continue;
      }
      if (Math.abs(p.x - p.to) < p.eps && Math.abs(p.v) < p.eps * 10) {
        p.x = p.to;
        p.v = 0;
      } else busy = true;
    }
    for (let i = 0; i < count; i++) {
      if (Math.abs(hx[i] - hto[i]) < 1e-4 && Math.abs(hv[i]) < 1e-3) {
        hx[i] = hto[i];
        hv[i] = 0;
      } else busy = true;
      if (Math.abs(cx[i] - cto[i]) < 1e-4 && Math.abs(cv[i]) < 1e-3) {
        cx[i] = cto[i];
        cv[i] = 0;
      } else busy = true;
      if (Math.abs(lx[i] - lto[i]) < 1e-4 && Math.abs(lv[i]) < 1e-3) {
        lx[i] = lto[i];
        lv[i] = 0;
      } else busy = true;
      if (Math.abs(mx[i] - mto[i]) < 1e-4 && Math.abs(mv[i]) < 1e-3) {
        mx[i] = mto[i];
        mv[i] = 0;
      } else busy = true;
    }
    return busy;
  }

  let raf = 0;
  let last = 0;
  function frame(now: number): void {
    raf = 0;
    const dt = Math.min(0.05, Math.max(0, (now - last) / 1000));
    last = now;
    const busy = step(dt);
    draw();
    // Drawing can ask for another frame itself (a panel that must catch up), so never queue two.
    if (busy && !raf && visible && !document.hidden) raf = requestAnimationFrame(frame);
  }
  function kick(): void {
    if (raf || !visible || document.hidden) return;
    last = performance.now();
    raf = requestAnimationFrame(frame);
  }

  function emphasize(): void {
    const show = active ?? focus;
    for (let i = 0; i < count; i++) {
      if (kind[i] === OFF) {
        mto[i] = 0;
        lto[i] = 0;
      } else {
        const r = ROW[i];
        const c = COL[i];
        const lit = unit === 'column' ? !show || c === show.col : !show || r === show.row || c === show.col;
        const on =
          kind[i] === VALUE && show !== null && (unit === 'column' ? c === show.col : r === show.row && c === show.col);
        mto[i] = lit ? 0 : active ? 0.36 : 0.5;
        lto[i] = on ? LIFT : 0;
      }
      if (reduce) {
        mx[i] = mto[i];
        lx[i] = lto[i];
        mv[i] = lv[i] = 0;
      }
    }
    kick();
  }
  function markMoved(): void {
    if (!moved) {
      moved = true;
      events.onMoved(true);
    }
  }

  function intro(): void {
    if (introduced) return;
    introduced = true;
    hcfg = CFG.rise;
    for (let i = 0; i < count; i++) {
      hto[i] = heightT[i];
      cto[i] = tintT[i];
      if (reduce) {
        hx[i] = hto[i];
        cx[i] = cto[i];
        delay[i] = 0;
      } else delay[i] = WAVE[i] * T.wave.intro;
    }
    kick();
  }

  function flyTo(cell: TerrainCell): void {
    const i = indexOf(cell, cols);
    go(tx, colX(cell.col), CFG.camera, reduce);
    go(tz, rowZ(cell.row), CFG.camera, reduce);
    go(ty, Math.max(HOME.ty, (kind[i] === VALUE ? heightT[i] : 0) * H * 0.5), CFG.camera, reduce);
    go(zoom, clamp(Math.max(zoom.to, narrow ? 1.8 : 1.5), ...ZOOM), CFG.camera, reduce);
  }
  function release(): void {
    go(tx, 0, CFG.camera, reduce);
    go(tz, 0, CFG.camera, reduce);
    go(ty, HOME.ty, CFG.camera, reduce);
    go(zoom, 1, CFG.camera, reduce);
  }

  /* Input */
  type Drag = {
    id: number;
    x0: number;
    y0: number;
    yaw0: number;
    pitch0: number;
    moved: boolean;
    touch: boolean;
    caught: boolean;
    /** Top view: the press only tells a click from a drag; the camera stays. */
    frozen: boolean;
    samples: { t: number; x: number; y: number }[];
  };
  let drag: Drag | null = null;
  let pinch: { d0: number; z0: number } | null = null;
  const pointers = new Map<number, { x: number; y: number }>();
  const local = (e: PointerEvent | WheelEvent): { x: number; y: number } => {
    const r = plot.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const sensYaw = (): number => (Math.PI * 1.1) / Math.max(360, w);

  function hitTest(x: number, y: number): number {
    for (let k = count - 1; k >= 0; k--) {
      const i = order[k];
      for (let f = 0; f < faceCount[i]; f++) {
        const o = i * 24 + f * 8;
        let pos = 0;
        let neg = 0;
        for (let e = 0; e < 4; e++) {
          const ax = faces[o + e * 2];
          const ay = faces[o + e * 2 + 1];
          const bx = faces[o + ((e + 1) % 4) * 2];
          const by = faces[o + ((e + 1) % 4) * 2 + 1];
          const cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
          if (cross > 0) pos++;
          else if (cross < 0) neg++;
        }
        if (!pos || !neg) return i;
      }
    }
    return -1;
  }
  function hover(i: number): void {
    if (i === hoverIdx) return;
    hoverIdx = i;
    active = i < 0 ? null : cellOf(i, cols);
    plot.toggleAttribute('data-over', i >= 0);
    emphasize();
    events.onHover(active);
  }
  function throwParam(p: Param, v0: number): void {
    const lim = limitsOf(p) ?? [-Infinity, Infinity];
    const v = reduce ? 0 : clamp(v0, -14, 14);
    if (p.x < lim[0] || p.x > lim[1]) {
      p.mode = 'spring';
      p.to = clamp(p.x, lim[0], lim[1]);
      p.cfg = CFG.back;
      p.v = v;
      if (reduce) {
        p.x = p.to;
        p.v = 0;
      }
    } else if (Math.abs(v) > 0.05) {
      p.mode = 'coast';
      p.v = v;
    } else {
      p.mode = 'spring';
      p.to = p.x;
      p.v = 0;
    }
  }

  function onDown(e: PointerEvent): void {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const p = local(e);
    pointers.set(e.pointerId, p);
    try {
      plot.setPointerCapture(e.pointerId);
    } catch {
      /* capture is best effort */
    }
    intro();
    const fresh = {
      id: e.pointerId,
      x0: p.x,
      y0: p.y,
      yaw0: yaw.x,
      pitch0: pitch.x,
      moved: false,
      touch: e.pointerType === 'touch',
      caught: false,
      frozen: top,
      samples: [{ t: e.timeStamp, ...p }],
    };
    if (top) {
      drag = pointers.size === 1 ? fresh : null;
      return;
    }
    if (pointers.size === 2) {
      const [a, b] = [...pointers.values()];
      pinch = { d0: Math.hypot(a.x - b.x, a.y - b.y) || 1, z0: zoom.x };
      drag = null;
      plot.removeAttribute('data-dragging');
      return;
    }
    if (pointers.size > 2) return;
    // Touching a coasting terrain catches it.
    const caught = yaw.mode === 'coast' || pitch.mode === 'coast';
    if (caught) {
      yaw.mode = pitch.mode = 'held';
      yaw.v = pitch.v = 0;
      yaw.to = yaw.x;
      pitch.to = pitch.x;
    }
    drag = { ...fresh, caught };
  }
  function onMove(e: PointerEvent): void {
    const p = local(e);
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, p);
    if (pinch && pointers.size >= 2) {
      const [a, b] = [...pointers.values()];
      zoom.mode = 'held';
      zoom.v = 0;
      zoom.x = zoom.to = band((pinch.z0 * Math.hypot(a.x - b.x, a.y - b.y)) / pinch.d0, ZOOM, 0.5);
      markMoved();
      kick();
      return;
    }
    if (drag && drag.id === e.pointerId) {
      if (!drag.moved && Math.hypot(p.x - drag.x0, p.y - drag.y0) > (drag.touch ? 8 : 4)) {
        Object.assign(drag, { moved: true, x0: p.x, y0: p.y, yaw0: yaw.x, pitch0: pitch.x });
        if (!drag.frozen) {
          hover(-1);
          plot.setAttribute('data-dragging', '');
        }
      }
      if (!drag.moved || drag.frozen) return;
      yaw.mode = 'held';
      yaw.v = 0;
      yaw.x = yaw.to = band(drag.yaw0 - (p.x - drag.x0) * sensYaw(), limitsOf(yaw) ?? [-Infinity, Infinity], 0.5);
      // Touch keeps vertical swipes for page scroll, so only mice and pens tilt the camera.
      if (!drag.touch) {
        pitch.mode = 'held';
        pitch.v = 0;
        pitch.x = pitch.to = band(drag.pitch0 + (p.y - drag.y0) * SENS_PITCH, limitsOf(pitch) ?? PITCH, 0.4);
      }
      drag.samples.push({ t: e.timeStamp, x: p.x, y: p.y });
      while (drag.samples.length > 2 && e.timeStamp - drag.samples[0].t > 100) drag.samples.shift();
      markMoved();
      kick();
      return;
    }
    if (e.pointerType === 'mouse' && !pointers.size) hover(hitTest(p.x, p.y));
  }
  function onUp(e: PointerEvent): void {
    const p = local(e);
    const cancelled = e.type === 'pointercancel';
    pointers.delete(e.pointerId);
    if (pinch) {
      if (pointers.size < 2) {
        pinch = null;
        go(zoom, clamp(zoom.x, ...ZOOM), CFG.back, reduce);
        kick();
      }
      drag = null;
      return;
    }
    if (!drag || drag.id !== e.pointerId) return;
    const d = drag;
    drag = null;
    plot.removeAttribute('data-dragging');
    if (d.moved) {
      if (!d.frozen) {
        const s = d.samples;
        const a = s[0];
        const b = s[s.length - 1];
        const span = (b.t - a.t) / 1000;
        const recent = span > 0.005 && e.timeStamp - b.t < 60;
        throwParam(yaw, recent ? (-(b.x - a.x) / span) * sensYaw() : 0);
        throwParam(pitch, recent && !d.touch ? ((b.y - a.y) / span) * SENS_PITCH : 0);
      }
    } else {
      if (d.caught) {
        throwParam(yaw, 0);
        throwParam(pitch, 0);
      }
      if (!cancelled) {
        const i = hitTest(p.x, p.y);
        if (e.pointerType === 'mouse') hover(i);
        events.onPick(i < 0 ? null : cellOf(i, cols));
      }
    }
    kick();
  }
  function onLeave(e: PointerEvent): void {
    if (e.pointerType === 'mouse' && !drag) hover(-1);
  }
  function onWheel(e: WheelEvent): void {
    // A pinch always zooms; a plain wheel zooms once the chart has focus, and hands the scroll back at the limits.
    if (top || (!e.ctrlKey && document.activeElement !== plot)) return;
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : 1);
    const next = clamp(zoom.to * Math.exp(-delta * (e.ctrlKey ? 0.01 : 0.0018)), ...ZOOM);
    if (!e.ctrlKey && Math.abs(next - zoom.to) < 1e-4) return;
    e.preventDefault();
    intro();
    go(zoom, next, CFG.zoom, reduce);
    markMoved();
    kick();
  }

  /* Environment */
  const resize =
    typeof ResizeObserver === 'function'
      ? new ResizeObserver(() => {
          const r = plot.getBoundingClientRect();
          const wasNarrow = narrow;
          w = r.width;
          hgt = r.height;
          dpr = Math.min(2, window.devicePixelRatio || 1);
          narrow = w < 560;
          if (narrow !== wasNarrow && !moved && !top) go(yaw, homeYaw(), CFG.camera, reduce || !sized);
          sized = true;
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(hgt * dpr);
          framed = false;
          boxes = null;
          draw();
        })
      : null;
  const panelSize =
    typeof ResizeObserver === 'function'
      ? new ResizeObserver(() => {
          pw = panel.offsetWidth || pw;
          ph = panel.offsetHeight || ph;
        })
      : null;
  const inView =
    typeof IntersectionObserver === 'function'
      ? new IntersectionObserver(
          ([entry]) => {
            visible = entry.isIntersecting;
            if (!visible) panel.setAttribute('data-out', '');
            if (visible && entry.intersectionRatio >= 0.3) intro();
            if (visible) kick();
          },
          { threshold: [0, 0.3, 0.6] },
        )
      : null;
  const theme = new MutationObserver(() => {
    readTheme();
    draw();
  });
  const scheme = window.matchMedia('(prefers-color-scheme: dark)');
  const onScheme = (): void => {
    readTheme();
    draw();
  };
  const onMotion = (): void => {
    reduce = reduceNow();
    if (reduce) {
      intro();
      emphasize();
    }
  };
  const onVisibility = (): void => {
    if (!document.hidden) kick();
  };
  // The panel is fixed to the window: a page scroll or a window resize places it again at once.
  const onScroll = (): void => {
    boxes = null;
    if (panelShown) placePanel(active ?? focus, true);
  };

  readTheme();
  resize?.observe(plot);
  panelSize?.observe(panel);
  inView?.observe(plot);
  theme.observe(document.documentElement, {
    attributes: true,
    attributeFilter: ['data-theme', 'data-accent', 'class', 'style'],
  });
  scheme.addEventListener('change', onScheme);
  motionQuery.addEventListener('change', onMotion);
  document.addEventListener('visibilitychange', onVisibility);
  window.addEventListener('scroll', onScroll, { capture: true, passive: true });
  window.addEventListener('resize', onScroll);
  void document.fonts?.ready.then(() => draw());
  plot.addEventListener('pointerdown', onDown);
  plot.addEventListener('pointermove', onMove);
  plot.addEventListener('pointerup', onUp);
  plot.addEventListener('pointercancel', onUp);
  plot.addEventListener('pointerleave', onLeave);
  plot.addEventListener('wheel', onWheel, { passive: false });
  if (reduce || inView === null) intro();
  emphasize();

  return {
    setLayer(layer, kinds, origin) {
      unit = layer.unit;
      pill = null;
      for (let i = 0; i < count; i++) {
        kind[i] = KIND_CODE[kinds[i] ?? 'off'];
        heightT[i] = kind[i] === VALUE ? (layer.height[i] ?? 0) : 0;
        tintT[i] = kind[i] === VALUE ? (layer.tint[i] ?? 0) : 0;
      }
      if (focus && !top) go(ty, Math.max(HOME.ty, heightT[indexOf(focus, cols)] * H * 0.5), CFG.camera, reduce);
      if (!introduced) {
        intro();
        emphasize();
        return;
      }
      hcfg = CFG.reshape;
      const reach = Math.hypot(cols - 1, rows - 1);
      for (let i = 0; i < count; i++) {
        if (hto[i] === heightT[i] && cto[i] === tintT[i]) continue;
        const inFlight = Math.abs(hv[i]) > 0.02 || Math.abs(cv[i]) > 0.02;
        hto[i] = heightT[i];
        cto[i] = tintT[i];
        if (reduce) {
          hx[i] = hto[i];
          cx[i] = cto[i];
          hv[i] = cv[i] = 0;
          delay[i] = 0;
          continue;
        }
        // The change ripples out from the cell you are looking at, or sweeps along time when nothing is highlighted.
        delay[i] = inFlight
          ? 0
          : origin
            ? (Math.hypot(COL[i] - origin.col, ROW[i] - origin.row) / reach) * T.wave.ripple
            : WAVE[i] * T.wave.sweep;
      }
      emphasize();
    },
    setAxis(ticks, marked) {
      colTicks = ticks;
      markedIdx = marked === null ? -1 : indexOf(marked, cols);
      pill = null;
      draw();
    },
    setView(next) {
      if (next === top) return;
      top = next;
      intro();
      yaw.x = wrap(yaw.x);
      yaw.to = wrap(yaw.to);
      go(flat, top ? 1 : 0, CFG.camera, reduce);
      go(yaw, top ? 0 : homeYaw(), CFG.camera, reduce);
      go(pitch, top ? TOP[0] : HOME.pitch, CFG.camera, reduce);
      if (top) {
        release();
        if (moved) {
          moved = false;
          events.onMoved(false);
        }
      } else if (focus) flyTo(focus);
      else go(zoom, 1, CFG.camera, reduce);
      kick();
    },
    setFocus(cell) {
      focus = cell;
      intro();
      if (!top) {
        if (cell) flyTo(cell);
        else release();
      }
      emphasize();
    },
    setActive(cell) {
      hoverIdx = cell ? indexOf(cell, cols) : -1;
      active = cell;
      emphasize();
    },
    orbit(dYaw, dPitch) {
      if (top) return;
      intro();
      go(yaw, yaw.to + dYaw, CFG.camera, reduce);
      go(pitch, clamp(pitch.to + dPitch, ...PITCH), CFG.camera, reduce);
      markMoved();
      kick();
    },
    zoom(factor) {
      if (top) return;
      intro();
      go(zoom, clamp(zoom.to * factor, ...ZOOM), CFG.zoom, reduce);
      markMoved();
      kick();
    },
    reset() {
      yaw.x = wrap(yaw.x);
      go(yaw, top ? 0 : homeYaw(), CFG.camera, reduce);
      go(pitch, top ? TOP[0] : HOME.pitch, CFG.camera, reduce);
      go(zoom, 1, CFG.camera, reduce);
      moved = false;
      events.onMoved(false);
      kick();
    },
    destroy() {
      cancelAnimationFrame(raf);
      resize?.disconnect();
      panelSize?.disconnect();
      inView?.disconnect();
      theme.disconnect();
      scheme.removeEventListener('change', onScheme);
      motionQuery.removeEventListener('change', onMotion);
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('scroll', onScroll, { capture: true });
      window.removeEventListener('resize', onScroll);
      plot.removeEventListener('pointerdown', onDown);
      plot.removeEventListener('pointermove', onMove);
      plot.removeEventListener('pointerup', onUp);
      plot.removeEventListener('pointercancel', onUp);
      plot.removeEventListener('pointerleave', onLeave);
      plot.removeEventListener('wheel', onWheel);
    },
  };
}
