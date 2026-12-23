import { motionTokens } from '../../arc/motion-tokens';

export const motionX = {
  spring: {
    /** Heights that open and close, widths that follow new text, list rows that enter. */
    expand: motionTokens.spring.snappy,
    /** Sidebar width, shared highlights, tool rows. Slower than any Arc free preset; measured on the reference. */
    glide: { type: 'spring', visualDuration: 0.48, bounce: 0 },
    /** A surface that changes shape where it stands: trigger -> confirm panel -> success pill, loader strokes. */
    morph: motionTokens.spring.morph,
    /** A surface that crosses the page while it resizes: KPI tile -> detail panel, rows that re-sort. Measured on the reference. */
    travel: { type: 'spring', visualDuration: 0.6, bounce: 0 },
    /** Chart marks that change to new data: path samples, bar rectangles, share bars. */
    reshape: motionTokens.spring.smooth,
  },
  swap: {
    out: { duration: motionTokens.duration.instant, ease: motionTokens.ease.standard },
    in: { duration: motionTokens.duration.fast, ease: motionTokens.ease.enter },
    /** px the new whole text rises. */
    rise: 2,
    /** px one character travels, out and in. */
    shift: 4,
  },
  reveal: {
    duration: motionTokens.duration.standard,
    ease: motionTokens.ease.enter,
    /** px the arriving content rises. */
    rise: 4,
    step: motionTokens.stagger.item,
    maxSteps: 8,
    /** From the start of the last part until it is in. */
    over: 1,
  },
  page: {
    out: {
      duration: motionTokens.duration.exit,
      ease: motionTokens.ease.standard,
      y: -6,
      blur: motionTokens.blur.subtle,
    },
    in: { duration: motionTokens.duration.standard, ease: motionTokens.ease.enter, y: 6 },
  },
  /** A modal layer (the command palette): arc/dialog's rise and scale, in and out. */
  layer: {
    in: { y: 8, scale: 0.96 },
    out: { y: 4, scale: 0.98 },
  },
  /** Seconds a staggered entrance may take in total. A step is min(nominal step, budget / count). */
  staggerBudget: motionTokens.duration.considered,
  /** Seconds a changed chip keeps its tint before it drains (flash). */
  flashHold: 0.43,
  /** Seconds a success face stays before its surface returns to rest. 0 under useStaticMotion(). */
  successHold: 0.9,
  /** Seconds the check beside a control of a generated view stays after it sent a message. */
  sentHold: 1.2,
  /** Ticker drift, px per second. */
  drift: 32,
  /** Seconds the pointer rests on an item before its hover panel opens. Equals --duration-hold. */
  hoverHold: 0.14,
  /** Seconds per turn of a JS-driven ring (MorphLoader). Equals --duration-spin. */
  spin: 0.8,
  orb: {
    /** Draws per second of a WaitOrb canvas. */
    rate: 30,
    /** Seconds on the orb's clock of the still frame (static motion, a stopped loop). */
    still: 0.6,
    /** Clock multiplier of the `hold` orb. */
    holdPace: 0.45,
  },
  /** x positions both paths are resampled to before a line reshape. */
  morphSamples: 48,
  /** Code that moves from one version to the next. The iPhone app has the same numbers. */
  codeSteps: {
    /** Words that stay, the line numbers and the height of the block. */
    glide: { duration: 0.6, ease: motionTokens.ease.inOut },
    /** A word that goes fades and rises by `lift` of a line. */
    leave: { duration: motionTokens.duration.exit, ease: motionTokens.ease.standard, lift: 0.28 },
    /** New words: they start `after` the glide began, `each` character takes its time, all of them `least` to `most`. */
    type: { after: motionTokens.duration.standard, each: 0.012, least: 0.16, most: 0.9 },
    band: motionTokens.duration.fast,
    /** The caret after the last character. */
    caretOut: 0.2,
    /** Play rests this long on each step. */
    rest: 3.2,
    /** The dots and the pill that slides over them. */
    pill: motionTokens.spring.morph,
    /** The share of a move a drag must reach to keep it, or its speed in px per ms once it is past `start`. */
    drag: { keep: 0.36, flick: 0.45, start: 0.04 },
  },
  /** The map of a route. The iPhone app has the same numbers. */
  route: {
    /** Places, lines, names and the height of the map go to a new scale. */
    glide: motionTokens.spring.smooth,
    /** A line draws from its start to its end; then its place pops in from this size. */
    leg: { duration: motionTokens.duration.considered, ease: motionTokens.ease.inOut },
    from: 0.7,
    /** The dot that goes along the line to the stop somebody picked, and the ring around its place when it is there. */
    trip: { duration: 0.6, ease: motionTokens.ease.inOut },
    ping: { duration: 0.9, ease: motionTokens.ease.enter, opacity: 0.9, scale: 1.9 },
    /** The words of the card. */
    swap: { in: motionTokens.duration.standard, out: motionTokens.duration.fast, blur: motionTokens.blur.subtle },
  },
  /** The pull of a reel's spring, which has no overshoot: after a flick or a drag, and for a key. */
  reel: { land: 260, key: 300 },
  /** The canvas springs of the activity terrain. A 3D chart and its camera keep the longer chart timings. */
  terrain: {
    rise: { type: 'spring', visualDuration: 0.7, bounce: 0 },
    camera: { type: 'spring', visualDuration: 0.9, bounce: 0 },
    back: { type: 'spring', visualDuration: 0.5, bounce: 0 },
    frame: { type: 'spring', visualDuration: 0.6, bounce: 0 },
    zoom: { type: 'spring', visualDuration: motionTokens.duration.considered, bounce: 0 },
    reshape: motionTokens.spring.smooth,
    lift: motionTokens.spring.snappy,
    dim: motionTokens.spring.smooth,
    panel: motionTokens.spring.snappy,
    /** Seconds a wave takes to cross the grid: first fill, a layer change with no origin, a ripple from a cell. */
    wave: { intro: 0.8, sweep: 0.32, ripple: 0.36 },
  },
} as const;

export interface SpringPreset {
  readonly visualDuration: number;
  readonly bounce: number;
}

/** Motion's mapping of a spring's duration and bounce to its constants, so a canvas spring matches the DOM ones. */
export function springCoefficients(spring: SpringPreset): {
  k: number;
  c: number;
} {
  const root = (2 * Math.PI) / (spring.visualDuration * 1.2);
  const k = root * root;
  return { k, c: 2 * Math.min(1, Math.max(0.05, 1 - spring.bounce)) * Math.sqrt(k) };
}
