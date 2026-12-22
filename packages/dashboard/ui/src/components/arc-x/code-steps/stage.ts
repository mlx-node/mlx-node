import { animate, cubicBezier, type AnimationPlaybackControls } from 'motion/react';

import { motionX } from '../motion/motion';
import styles from './code-steps.module.css';
import { characterEnds, isAscii, moveTimes, typedCount, type MoveTimes } from './move-times';
import { pairWords, type CodeBand, type CodeWord } from './words';

/** What the stage knows of one version of the code. */
export interface StageStep {
  code: string;
  lines: readonly string[];
  words: readonly CodeWord[];
  bands: readonly CodeBand[];
}

export interface StageNodes {
  root: HTMLElement;
  /** Scrolls sideways when the code is too wide for the smallest type. */
  scroller: HTMLElement;
  /** As wide as the widest step, with the padding around the code. */
  plane: HTMLElement;
  /** Holds the panes and the layer, at the left edge of the code. Its height moves. */
  text: HTMLElement;
  layer: HTMLElement;
  bands: HTMLElement;
  numbers: HTMLElement;
  /** Hidden: the text of all steps in the base size, with the room of the numbers before it. */
  probe: HTMLElement;
}

export interface StageScene {
  nodes: StageNodes;
  /** The version to show. */
  shown: string;
  /** The versions a drag can go to, in order. */
  order: readonly string[];
  step: (id: string) => StageStep | undefined;
  pane: (id: string) => HTMLElement | undefined;
  /** Nothing may travel. */
  still: boolean;
  /** A move began or ended. */
  onMoving: (moving: boolean) => void;
}

/** A run of one color, by its length. */
interface Run {
  length: number;
  color: string;
}

/** The words of one version as they stand on the page now. */
interface Standing {
  words: readonly CodeWord[];
  lines: readonly string[];
  x: number[];
  y: number[];
  alpha: number[];
  /** Characters that show of a word still being typed; -1 for a whole word. */
  cut: number[];
  runs: Run[][];
}

/** Words that keep their places among each other, as one element. */
interface Piece {
  el: HTMLElement;
  /** Index in the words the move came from and goes to, -1 for none, with the spaces before the word. */
  words: { from: number; to: number; gap: string }[];
}

/** Pieces that go the same way, moved as one. */
interface Group {
  el: HTMLElement;
  dx: number;
  dy: number;
  alpha: number;
  /** It travels: painted on a layer of its own, else in the page like the real text. */
  lifted: boolean;
}

/** A word that is cut to its first characters. */
interface Typed {
  el: HTMLElement;
  x: number;
  y: number;
  /** Where each whole character ends, in px from the start of the word. */
  ends: number[];
  /** The characters that show now. */
  shown: number;
}

interface Leaving {
  el: HTMLElement;
  alpha: number;
  lift: number;
}

interface Fading {
  el: HTMLElement;
  alpha: number;
}

interface Tint {
  el: HTMLElement;
  from: string;
  to: string;
}

interface Move {
  from: string;
  to: string;
  fromCode: string | undefined;
  toCode: string;
  /** The move began at rest: going back is the same move backwards. */
  whole: boolean;
  /** 1 forward, -1 back, 0 held by a finger. */
  way: 1 | -1 | 0;
  time: number;
  times: MoveTimes;
  before: Standing;
  after: Standing;
  /** For each word of `after` its index in `before`, or -1. */
  pairs: number[];
  /** For each word of `after` its place in `typed`, or -1. */
  typedAt: number[];
  row: number;
  pieces: Piece[];
  groups: Group[];
  typed: Typed[];
  /** Words that were half typed and stay: they go with their group and fill up. */
  growing: { word: Typed; first: number }[];
  leaving: Leaving[];
  /** Index in `before` of the words that go. */
  gone: number[];
  tints: Tint[];
  caret: HTMLElement;
  fading: Fading[];
  rising: HTMLElement[];
  linesFrom: number;
  linesTo: number;
  scrolled: number;
  stretch: number;
}

const { glide, leave, band, caretOut, drag } = motionX.codeSteps;
const glideEase = cubicBezier(...glide.ease);
const leaveEase = cubicBezier(...leave.ease);

/** The smallest type is 11 for a base of 12. */
const LEAST = 11 / 12;
/** Groups past this many are painted with the page: each one of its own costs a layer. */
const LAYERS_MAX = 48;

const part = (value: number): number => Math.min(1, Math.max(0, value));
const between = (from: number, to: number, share: number): number => from + (to - from) * share;
/** How far the code gives when there is no step in that direction. */
const rubber = (by: number): number => Math.sign(by) * (1 - 1 / (1 + Math.abs(by) * 0.012)) * 40;
const mixed = (from: string, to: string, share: number): string =>
  share <= 0
    ? from
    : share >= 1
      ? to
      : `color-mix(in oklab, ${from} ${((1 - share) * 100).toFixed(1)}%, ${to} ${(share * 100).toFixed(1)}%)`;

function span(className: string): HTMLElement {
  const el = document.createElement('span');
  el.className = className;
  return el;
}

/** The text of a pane by its text nodes, with the color each one has. */
interface Sheet {
  parts: { node: Text; start: number; end: number; color: string }[];
  /** The highlighter has answered. */
  colored: boolean;
}

function sheetOf(pane: HTMLElement): Sheet {
  const parts: Sheet['parts'] = [];
  const colors = new Map<string, string>();
  const walker = document.createTreeWalker(pane, NodeFilter.SHOW_TEXT);
  let at = 0;
  for (let node = walker.nextNode(); node !== null; node = walker.nextNode()) {
    const text = node as Text;
    const parent = text.parentElement ?? pane;
    let color = colors.get(parent.className);
    if (color === undefined) {
      color = getComputedStyle(parent).color;
      colors.set(parent.className, color);
    }
    parts.push({ node: text, start: at, end: at + text.data.length, color });
    at += text.data.length;
  }
  return { parts, colored: colors.size > 1 || pane.querySelector('code > *') !== null };
}

/** Calls back for each word with the text nodes it covers. */
function eachWord(
  step: StageStep,
  sheet: Sheet,
  visit: (index: number, from: number, to: number, first: number) => void,
): void {
  const starts: number[] = [];
  let at = 0;
  for (const line of step.lines) {
    starts.push(at);
    at += line.length + 1;
  }
  let first = 0;
  step.words.forEach((word, index) => {
    const from = starts[word.line] + word.start;
    while (first < sheet.parts.length - 1 && sheet.parts[first].end <= from) first += 1;
    visit(index, from, from + word.text.length, first);
  });
}

function runsOf(step: StageStep, sheet: Sheet): Run[][] {
  const out: Run[][] = [];
  eachWord(step, sheet, (index, from, to, first) => {
    const runs: Run[] = [];
    for (let i = first; i < sheet.parts.length && sheet.parts[i].start < to; i += 1) {
      const piece = sheet.parts[i];
      const length = Math.min(to, piece.end) - Math.max(from, piece.start);
      if (length > 0) runs.push({ length, color: piece.color });
    }
    out[index] = runs;
  });
  return out;
}

/** The place of every word in the real text of a pane. Only reads. */
function readPane(step: StageStep, pane: HTMLElement, left: number, row: number): Standing & { sheet: Sheet } {
  const sheet = sheetOf(pane);
  const range = document.createRange();
  const x: number[] = [];
  eachWord(step, sheet, (index, from, to, first) => {
    let last = first;
    while (last < sheet.parts.length - 1 && sheet.parts[last].end < to) last += 1;
    const a = sheet.parts[first];
    const b = sheet.parts[last];
    range.setStart(a.node, from - a.start);
    range.setEnd(b.node, Math.min(b.node.data.length, to - b.start));
    x[index] = range.getBoundingClientRect().left - left;
  });
  return {
    sheet,
    words: step.words,
    lines: step.lines,
    x,
    y: step.words.map((word) => word.line * row),
    alpha: step.words.map(() => 1),
    cut: step.words.map(() => -1),
    runs: runsOf(step, sheet),
  };
}

/** Where each whole character of one word ends, in px from the start of the word. Only reads. */
function readEnds(step: StageStep, sheet: Sheet, index: number): number[] {
  const word = step.words[index];
  let from = word.start;
  for (let line = 0; line < word.line; line += 1) from += step.lines[line].length + 1;
  const range = document.createRange();
  let first = 0;
  while (first < sheet.parts.length - 1 && sheet.parts[first].end <= from) first += 1;
  let last = first;
  const right = (end: number): number => {
    while (last < sheet.parts.length - 1 && sheet.parts[last].end < end) last += 1;
    range.setEnd(sheet.parts[last].node, end - sheet.parts[last].start);
    return range.getBoundingClientRect().width;
  };
  range.setStart(sheet.parts[first].node, from - sheet.parts[first].start);
  const ends = characterEnds(word.text);
  // The letters of the code font are all as wide as each other.
  if (isAscii(word.text)) {
    const width = right(from + word.text.length);
    return ends.map((end) => (width * end) / word.text.length);
  }
  return ends.map((end) => right(from + end));
}

/** The colors of one word on the way from `a` to `b`, cut where either one changes. */
function mixRuns(a: readonly Run[], b: readonly Run[]): { length: number; from: string; to: string }[] {
  const out: { length: number; from: string; to: string }[] = [];
  let i = 0;
  let j = 0;
  let leftA = a[0]?.length ?? 0;
  let leftB = b[0]?.length ?? 0;
  while (i < a.length && j < b.length) {
    const length = Math.min(leftA, leftB);
    out.push({ length, from: a[i].color, to: b[j].color });
    leftA -= length;
    leftB -= length;
    if (leftA === 0) leftA = a[++i]?.length ?? 0;
    if (leftB === 0) leftB = b[++j]?.length ?? 0;
  }
  return out;
}

/**
 * Moves code from one version to the next. At rest the page shows the real text of one pane and nothing runs here. For a
 * move the words of both versions are measured where they stand, single words take the place of the text and travel, and
 * the real text of the next version is back in the frame that ends the move.
 */
export class CodeStage {
  private scene: StageScene | null = null;
  /** The version whose text shows, or that the running move began from. */
  private at: string | null = null;
  private move: Move | null = null;
  private frame = 0;
  private last = 0;
  private watcher: IntersectionObserver | null = null;
  /** Type size in px, and whether the code is wider than its place in the smallest one. */
  private size = 0;
  private measured = '';
  private wide = false;
  /** The number that is only partly there. */
  private faint: HTMLElement | null = null;
  private bandsOf = '';
  private colors: MutationObserver | null = null;
  private dragFrom: number | null = null;
  private pulled = 0;
  private back: AnimationPlaybackControls | null = null;

  /** True when the code does not scroll sideways, so that a drag can move it. */
  get drags(): boolean {
    return !this.wide && (this.scene?.order.length ?? 0) > 1;
  }

  /** The version the code stands on or goes to. */
  private get heading(): string | null {
    const move = this.move;
    if (move === null) return this.at;
    return move.way === 1 ? move.to : move.from;
  }

  /** After each commit, before the page paints: fits the type and shows, or moves to, the version of the scene. */
  sync(scene: StageScene): void {
    this.scene = scene;
    const size = this.size;
    const fitted = this.fit();
    const { shown } = scene;
    if (this.at === null) {
      this.rest(shown);
      return;
    }
    if (this.heading !== shown) {
      this.go(shown, fitted && size > 0 ? size / this.size : 1);
      return;
    }
    const move = this.move;
    if (move === null) this.rest(shown);
    else if (fitted || scene.step(move.to)?.code !== move.toCode || scene.step(move.from)?.code !== move.fromCode) {
      this.finish();
    }
  }

  /** The room or the fonts changed. */
  resize(): void {
    if (this.scene !== null && this.fit()) this.finish();
  }

  dispose(): void {
    this.back?.stop();
    this.back = null;
    this.stopFrames();
    this.move = null;
    this.at = null;
    this.bandsOf = '';
    this.scene?.nodes.layer.replaceChildren();
    this.scene = null;
  }

  /** A drag of `by` px since it started: the move follows the finger. */
  drag(by: number, width: number): void {
    const { scene } = this;
    if (scene === null || this.at === null) return;
    if (this.move !== null && this.move.way !== 0) {
      this.dragFrom = null;
      return;
    }
    this.dragFrom ??= by;
    const on = by - this.dragFrom;
    const to = scene.order[scene.order.indexOf(this.at) + (on < 0 ? 1 : -1)] as string | undefined;
    if (this.move !== null && this.move.to !== to) this.land(this.at);
    if (to === undefined || Math.abs(on) < 1) {
      this.pull(to === undefined ? rubber(on) : 0);
      return;
    }
    this.pull(0);
    if (scene.still) return;
    if (this.move === null) this.begin(to, 0, 1);
    const move = this.move as Move | null;
    if (move === null) return;
    move.time = part(Math.abs(on) / Math.min(380, Math.max(160, width * 0.55))) * move.times.end;
    this.paint(move);
  }

  /** The finger lifts at `speed` px per ms. The version the drag goes on to, or null when it goes back. */
  release(by: number, speed: number): string | null {
    const { scene, move } = this;
    this.dragFrom = null;
    if (this.pulled !== 0 && scene !== null) {
      this.back = animate(scene.nodes.text, { x: [this.pulled, 0] }, motionX.spring.expand);
      this.pulled = 0;
    }
    if (scene === null || this.at === null) return null;
    const next = by < 0 ? 1 : -1;
    if (scene.still) {
      return Math.abs(by) > 48 ? (scene.order[scene.order.indexOf(this.at) + next] ?? null) : null;
    }
    if (move === null || move.way !== 0) return null;
    const share = move.time / move.times.end;
    const onward = scene.order.indexOf(move.to) > scene.order.indexOf(move.from) ? -1 : 1;
    const flicked = Math.sign(speed) === onward && Math.abs(speed) > drag.flick && share > drag.start;
    move.way = share > drag.keep || flicked ? 1 : -1;
    this.run();
    return move.way === 1 ? move.to : null;
  }

  /** The code gives a little where no step is left. */
  private pull(by: number): void {
    if (by === this.pulled) return;
    this.back?.stop();
    this.back = null;
    this.pulled = by;
    const text = this.scene?.nodes.text;
    if (text !== undefined) text.style.transform = by === 0 ? '' : `translateX(${by.toFixed(2)}px)`;
  }

  /** The largest type up to the base one in which the widest step fits. True when it changed. */
  private fit(): boolean {
    const nodes = this.scene?.nodes;
    if (nodes === undefined) return false;
    const wideOf = (el: HTMLElement): number => el.getBoundingClientRect().width;
    const room = wideOf(nodes.scroller);
    const widest = wideOf(nodes.probe);
    const key = `${room.toFixed(2)} ${widest.toFixed(2)}`;
    if (room === 0 || key === this.measured) return false;
    this.measured = key;
    const base = Number.parseFloat(getComputedStyle(nodes.probe).fontSize);
    const inside = room - (wideOf(nodes.plane) - wideOf(nodes.text) - wideOf(nodes.numbers)) - 1;
    const size = widest === 0 ? base : Math.min(base, Math.max(base * LEAST, (base * inside) / widest - 0.01));
    const wide = (widest * size) / base > inside + 0.5;
    if (Math.abs(size - this.size) < 0.01 && wide === this.wide) return false;
    this.size = size;
    this.wide = wide;
    nodes.plane.style.setProperty('--code-size', `${size.toFixed(3)}px`);
    nodes.plane.style.minWidth = wide ? `${String(Math.ceil((widest * size) / base + room - inside))}px` : '';
    nodes.scroller.toggleAttribute('data-wide', wide);
    return true;
  }

  /** The real text of a version, its bands and its numbers. */
  private rest(id: string): void {
    const { scene } = this;
    const pane = scene?.pane(id);
    const step = scene?.step(id);
    if (scene === null || pane === undefined || step === undefined) return;
    this.at = id;
    if (!pane.hasAttribute('data-shown')) {
      for (const other of scene.nodes.text.querySelectorAll('[data-shown]')) other.removeAttribute('data-shown');
      pane.setAttribute('data-shown', '');
    }
    this.number(step.lines.length);
    const bands = JSON.stringify(step.bands);
    if (bands !== this.bandsOf) {
      this.bandsOf = bands;
      scene.nodes.bands.replaceChildren(...step.bands.map((one) => this.band(one)));
    }
  }

  private band([line, count]: CodeBand): HTMLElement {
    const el = span(styles.band);
    el.style.setProperty('--line', String(line));
    el.style.setProperty('--count', String(count));
    return el;
  }

  /** Numbers for `lines` lines; the last one is as clear as its line has come. */
  private number(lines: number): void {
    const box = this.scene?.nodes.numbers;
    if (box === undefined) return;
    const count = Math.ceil(lines - 0.001);
    while (box.childElementCount > count) box.lastElementChild?.remove();
    while (box.childElementCount < count) {
      const el = span(styles.number);
      el.textContent = String(box.childElementCount + 1);
      box.append(el);
    }
    if (this.faint !== null) this.faint.style.opacity = '';
    const rest = count - lines;
    this.faint = rest > 0.001 ? (box.lastElementChild as HTMLElement | null) : null;
    if (this.faint !== null) this.faint.style.opacity = (1 - rest).toFixed(3);
  }

  private go(id: string, stretch: number): void {
    const { move, scene } = this;
    if (move !== null && (id === move.to || (id === move.from && move.whole))) {
      move.way = id === move.to ? 1 : -1;
      if (stretch !== 1) this.finish();
      else this.run();
      return;
    }
    if (scene === null || scene.still || !this.inSight()) {
      this.land(id);
      return;
    }
    this.begin(id, 1, stretch);
  }

  private inSight(): boolean {
    const box = this.scene?.nodes.root.getBoundingClientRect();
    return (
      box !== undefined && !document.hidden && box.height > 0 && box.bottom > 0 && box.top < globalThis.innerHeight
    );
  }

  /** What the reader sees in the middle of a move, as the words of the version it goes to. */
  private standing(move: Move): Standing {
    const k = this.glided(move);
    const gone = 1 - leaveEase(part(move.time / leave.duration));
    const out: Standing = { words: [], lines: [], x: [], y: [], alpha: [], cut: [], runs: [] };
    const words: CodeWord[] = [];
    out.words = words;
    const add = (word: CodeWord, x: number, y: number, alpha: number, cut: number, runs: Run[]): void => {
      words.push(word);
      out.x.push(x);
      out.y.push(y);
      out.alpha.push(alpha);
      out.cut.push(cut);
      out.runs.push(runs);
    };
    const { before, after, pairs } = move;
    const kept = (word: CodeWord, i: number, j: number): void => {
      const cut = before.cut[i] < 0 || k === 1 ? -1 : Math.round(between(before.cut[i], word.text.length, k));
      add(
        word,
        between(before.x[i], after.x[j], k),
        between(before.y[i], after.y[j], k),
        between(before.alpha[i], 1, k),
        cut,
        mixRuns(before.runs[i], after.runs[j]).map((run) => ({
          length: run.length,
          color: run.from === run.to ? run.to : mixed(run.from, run.to, k),
        })),
      );
    };
    if (move.way === -1) {
      out.lines = before.lines;
      const to = new Map(pairs.map((i, j) => [i, j]));
      before.words.forEach((word, i) => {
        const j = to.get(i);
        if (j !== undefined && i >= 0) kept(word, i, j);
        else if (gone > 0.02) {
          add(
            word,
            before.x[i],
            before.y[i] - leave.lift * move.row * (1 - gone),
            before.alpha[i] * gone,
            before.cut[i],
            before.runs[i],
          );
        }
      });
      return out;
    }
    out.lines = after.lines;
    after.words.forEach((word, j) => {
      if (pairs[j] >= 0) {
        kept(word, pairs[j], j);
        return;
      }
      const typed = move.typed[move.typedAt[j]];
      if (typed.shown === 0) return;
      add(word, after.x[j], after.y[j], 1, typed.shown < typed.ends.length ? typed.shown : -1, after.runs[j]);
    });
    return out;
  }

  private glided(move: Move): number {
    return glideEase(part(move.time / glide.duration));
  }

  private begin(to: string, way: 1 | 0, stretch: number): void {
    const { scene, at } = this;
    const step = scene?.step(to);
    const pane = scene?.pane(to);
    const old = this.move;
    const first = at === null ? undefined : scene?.step(at);
    const firstPane = at === null ? undefined : scene?.pane(at);
    if (scene === null || at === null || step === undefined || pane === undefined || first === undefined) {
      this.land(to);
      return;
    }
    const { nodes } = scene;

    // Reads, before the first write.
    const { left } = nodes.text.getBoundingClientRect();
    const row = Number.parseFloat(getComputedStyle(nodes.text).lineHeight);
    let before: Standing;
    if (old !== null) before = this.standing(old);
    else if (firstPane !== undefined) before = readPane(first, firstPane, left, row);
    else {
      this.land(to);
      return;
    }
    const after = readPane(step, pane, left, row);
    if (old !== null && stretch !== 1) before.x = before.x.map((x) => x / stretch);
    const pairs = pairWords(before.words, after.words);
    // Its colors are not there yet: a word that stays keeps the one it has.
    if (!after.sheet.colored) pairs.forEach((i, j) => void (i >= 0 && (after.runs[j] = before.runs[i])));
    const typedAt = pairs.map(() => -1);
    const typedWords: number[] = [];
    pairs.forEach((i, j) => {
      if (i >= 0) return;
      typedAt[j] = typedWords.length;
      typedWords.push(j);
    });
    const ends = typedWords.map((j) => readEnds(step, after.sheet, j));
    const growing = new Map<number, number[]>();
    pairs.forEach((i, j) => {
      if (i >= 0 && before.cut[i] >= 0) growing.set(j, readEnds(step, after.sheet, j));
    });
    const used = new Set(pairs);
    const gone = before.words.map((_, i) => i).filter((i) => !used.has(i));
    const linesFrom = old === null ? first.lines.length : this.linesAt(old);
    const leaving = old === null ? [] : this.stillLeaving(old);
    const glides =
      Math.abs(linesFrom - step.lines.length) > 0.001 ||
      stretch !== 1 ||
      pairs.some(
        (i, j) =>
          i >= 0 &&
          (Math.abs(before.x[i] - after.x[j]) > 0.01 ||
            Math.abs(before.y[i] - after.y[j]) > 0.01 ||
            before.alpha[i] < 1 ||
            before.cut[i] >= 0),
      );
    const times = moveTimes({
      glides,
      leaves: gone.length + leaving.length > 0,
      typed: ends.map((list) => list.length),
      bands: step.bands.map(([line, count]) =>
        typedWords.findIndex((j) => after.words[j].line >= line && after.words[j].line < line + count),
      ),
    });
    if (times.end === 0) {
      if (way === 1) {
        this.land(to);
        return;
      }
      times.end = glide.duration;
    }
    const fading: Fading[] = [];
    for (const el of nodes.bands.children) {
      if (el instanceof HTMLElement) fading.push({ el, alpha: el.style.opacity === '' ? 1 : Number(el.style.opacity) });
    }

    const move: Move = {
      from: old === null ? at : (this.heading ?? at),
      to,
      fromCode: undefined,
      toCode: step.code,
      whole: old === null,
      way,
      time: 0,
      times,
      before,
      after,
      pairs,
      typedAt,
      row,
      pieces: [],
      groups: [],
      typed: [],
      growing: [],
      leaving,
      gone,
      tints: [],
      caret: span(styles.caret),
      fading,
      rising: step.bands.map((one) => this.band(one)),
      linesFrom,
      linesTo: step.lines.length,
      scrolled: nodes.scroller.scrollLeft,
      stretch,
    };
    move.fromCode = scene.step(move.from)?.code;
    this.build(move, ends, growing);

    this.move = move;
    this.at = move.from;
    this.bandsOf = '';
    nodes.layer.replaceChildren(...this.layerOf(move));
    nodes.bands.append(...move.rising);
    for (const other of nodes.text.querySelectorAll('[data-shown]')) other.removeAttribute('data-shown');
    this.paint(move);
    if (old === null) {
      this.watch();
      scene.onMoving(true);
    }
    this.colors?.disconnect();
    for (const shown of [firstPane, pane]) {
      if (shown !== undefined) this.colors?.observe(shown, { childList: true, characterData: true, subtree: true });
    }
    if (way === 1) this.run();
  }

  /** The words that were on their way out go on from where they are. */
  private stillLeaving(move: Move): Leaving[] {
    const r = leaveEase(part(move.time / leave.duration));
    if (move.way === -1 || r > 0.98) return [];
    return move.leaving.map((one) => ({
      el: one.el,
      alpha: one.alpha * (1 - r),
      lift: one.lift + leave.lift * move.row * r,
    }));
  }

  /** The elements of a move: words with the same way to go are one group, neighbors in it one piece. */
  private build(move: Move, ends: number[][], growing: ReadonlyMap<number, number[]>): void {
    const { before, after, pairs, typedAt } = move;
    const groups = new Map<string, Group>();
    const groupFor = (dx: number, dy: number, alpha: number, own: string): Group => {
      const key = `${dx.toFixed(2)} ${dy.toFixed(2)} ${alpha.toFixed(2)} ${own}`;
      let group = groups.get(key);
      if (group === undefined) {
        group = { el: span(styles.group), dx, dy, alpha, lifted: false };
        groups.set(key, group);
      }
      return group;
    };
    const place = (x: number, y: number): HTMLElement => {
      const el = span(styles.piece);
      el.style.left = `${x.toFixed(3)}px`;
      el.style.top = `${y.toFixed(3)}px`;
      return el;
    };
    const gapBefore = (list: Standing, index: number): string | null => {
      const word = list.words[index];
      const last = list.words[index - 1] as CodeWord | undefined;
      if (last === undefined || last.line !== word.line) return null;
      return list.lines[word.line].slice(last.start + last.text.length, word.start);
    };

    let open: { group: Group; piece: Piece; from: number; to: number } | null = null;
    after.words.forEach((_, j) => {
      const i = pairs[j];
      if (i < 0) {
        open = null;
        const el = place(after.x[j], after.y[j]);
        const list = ends[typedAt[j]];
        move.typed.push({ el, x: after.x[j], y: after.y[j], ends: list, shown: -1 });
        move.pieces.push({ el, words: [{ from: -1, to: j, gap: '' }] });
        return;
      }
      const grows = growing.get(j);
      const dx = after.x[j] - before.x[i];
      const dy = after.y[j] - before.y[i];
      const group = groupFor(dx, dy, before.alpha[i], grows === undefined ? '' : `grows ${String(j)}`);
      const gap = gapBefore(after, j);
      if (
        open !== null &&
        open.group === group &&
        open.to === j - 1 &&
        open.from === i - 1 &&
        gap !== null &&
        gapBefore(before, i) === gap
      ) {
        open.piece.words.push({ from: i, to: j, gap });
        open.from = i;
        open.to = j;
        return;
      }
      const el = place(before.x[i], before.y[i]);
      group.el.append(el);
      const piece: Piece = { el, words: [{ from: i, to: j, gap: '' }] };
      move.pieces.push(piece);
      if (grows !== undefined) {
        const cut = Math.max(1, before.cut[i]);
        move.growing.push({ word: { el, x: 0, y: 0, ends: grows, shown: -1 }, first: cut });
        open = null;
        return;
      }
      open = { group, piece, from: i, to: j };
    });
    move.groups = [...groups.values()];

    if (move.gone.length > 0) {
      const el = span(styles.group);
      move.gone.forEach((i) => {
        const word = place(before.x[i], before.y[i]);
        if (before.alpha[i] < 1) word.style.opacity = before.alpha[i].toFixed(3);
        move.pieces.push({ el: word, words: [{ from: i, to: -1, gap: '' }] });
        el.append(word);
      });
      move.leaving.push({ el, alpha: 1, lift: 0 });
    }
    this.color(move);
  }

  /** The text of every piece in the colors of both versions. */
  private color(move: Move): void {
    const { before, after } = move;
    move.tints = [];
    for (const piece of move.pieces) {
      const parts: { text: string; from: string; to: string }[] = [];
      for (const { from, to, gap } of piece.words) {
        const whole = to >= 0 ? after.words[to].text : before.words[from].text;
        const cut = to >= 0 ? -1 : before.cut[from];
        const text = cut < 0 ? whole : whole.slice(0, characterEnds(whole)[cut - 1]);
        const runs = mixRuns(
          from >= 0 ? before.runs[from] : after.runs[to],
          to >= 0 ? after.runs[to] : before.runs[from],
        );
        let at = 0;
        runs.forEach((run, index) => {
          const words = (index === 0 ? gap : '') + text.slice(at, at + run.length);
          at += run.length;
          const last = parts.at(-1);
          if (last !== undefined && last.from === run.from && last.to === run.to) last.text += words;
          else parts.push({ text: words, from: run.from, to: run.to });
        });
      }
      piece.el.replaceChildren(
        ...parts.map((one) => {
          const el = document.createElement('span');
          el.textContent = one.text;
          el.style.color = one.from;
          if (one.from !== one.to) move.tints.push({ el, from: one.from, to: one.to });
          return el;
        }),
      );
    }
  }

  private layerOf(move: Move): HTMLElement[] {
    return [
      ...move.leaving.map((one) => one.el),
      ...move.groups.map((group) => group.el),
      ...move.typed.map((word) => word.el),
      move.caret,
    ];
  }

  private linesAt(move: Move): number {
    return between(move.linesFrom, move.linesTo, this.glided(move));
  }

  private paint(move: Move): void {
    const nodes = this.scene?.nodes;
    if (nodes === undefined) return;
    const { time, times, row } = move;
    const k = this.glided(move);
    for (const group of move.groups) {
      const { el, dx, dy, alpha } = group;
      // At both ends it is painted in the page like the real text, so the switch to it changes no pixel.
      const lift = k > 0 && k < 1 && !isHome(group);
      if (lift !== group.lifted) {
        group.lifted = lift;
        el.toggleAttribute('data-moves', lift && move.groups.length <= LAYERS_MAX);
        el.style.transform = '';
      }
      el.style.left = lift || k === 0 ? '' : `${dx.toFixed(3)}px`;
      el.style.top = lift || k === 0 ? '' : `${dy.toFixed(3)}px`;
      if (lift) el.style.transform = `translate(${(dx * k).toFixed(3)}px, ${(dy * k).toFixed(3)}px)`;
      if (alpha < 1) el.style.opacity = between(alpha, 1, k).toFixed(3);
    }
    for (const { el, from, to } of move.tints) el.style.color = mixed(from, to, k);
    const r = leaveEase(part(time / leave.duration));
    for (const { el, alpha, lift } of move.leaving) {
      el.style.opacity = (alpha * (1 - r)).toFixed(3);
      el.style.transform = `translateY(${(-lift - leave.lift * row * r).toFixed(3)}px)`;
    }
    for (const { word, first } of move.growing) cutTo(word, Math.round(between(first, word.ends.length, k)));
    move.typed.forEach((word, i) => {
      cutTo(word, typedCount(time, times.words[i], times.each, word.ends.length));
    });
    for (const { el, alpha } of move.fading) el.style.opacity = (alpha * (1 - part(time / band))).toFixed(3);
    move.rising.forEach((el, i) => {
      el.style.opacity = part((time - times.bands[i]) / band).toFixed(3);
    });

    const caret = move.typed.findLast((word) => word.shown > 0);
    const clear = caret === undefined ? 0 : 1 - part((time - times.typeEnd) / caretOut);
    move.caret.style.opacity = clear.toFixed(3);
    if (caret !== undefined) {
      const x = caret.x + caret.ends[caret.shown - 1];
      move.caret.style.transform = `translate(${x.toFixed(2)}px, ${caret.y.toFixed(2)}px)`;
    }

    const lines = this.linesAt(move);
    nodes.text.style.height = `${(lines * row).toFixed(3)}px`;
    this.number(lines);
    if (move.stretch !== 1) nodes.layer.style.transform = `scaleX(${between(move.stretch, 1, k).toFixed(5)})`;
    if (move.scrolled > 0) nodes.scroller.scrollLeft = move.scrolled * (1 - k);
  }

  /** Goes on with the move in its direction. */
  private run(): void {
    if (this.frame !== 0) return;
    this.last = performance.now();
    this.frame = requestAnimationFrame(this.tick);
  }

  private readonly tick = (now: number): void => {
    this.frame = 0;
    const { move } = this;
    if (move === null || move.way === 0) return;
    const step = Math.min(0.05, Math.max(0, (now - this.last) / 1000));
    this.last = now;
    move.time = Math.min(move.times.end, Math.max(0, move.time + move.way * step));
    if (move.time === (move.way === 1 ? move.times.end : 0)) {
      this.finish();
      return;
    }
    this.paint(move);
    this.frame = requestAnimationFrame(this.tick);
  };

  /** The running move is over at once, at the version it goes to. */
  private finish(): void {
    if (this.move !== null && this.heading !== null) this.land(this.heading);
  }

  /** The real text of a version, in this frame. */
  private land(id: string): void {
    const { scene, move } = this;
    this.stopFrames();
    this.move = null;
    if (scene === null) return;
    const { nodes } = scene;
    if (move !== null) {
      nodes.layer.replaceChildren();
      nodes.layer.style.transform = '';
      nodes.text.style.height = '';
      this.bandsOf = '';
    }
    if (move !== null && move.scrolled > 0) nodes.scroller.scrollLeft = id === move.from ? move.scrolled : 0;
    else if (move === null && id !== this.at) nodes.scroller.scrollLeft = 0;
    this.rest(id);
    if (move !== null) scene.onMoving(false);
  }

  private stopFrames(): void {
    if (this.frame !== 0) cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.watcher?.disconnect();
    this.watcher = null;
    this.colors?.disconnect();
    this.colors = null;
    document.removeEventListener('visibilitychange', this.onHidden);
  }

  /** While a move runs: it ends when the reader cannot see it, and colors that come late go into the words. */
  private watch(): void {
    const { scene } = this;
    if (scene === null) return;
    this.watcher = new IntersectionObserver((entries) => {
      if (entries.at(-1)?.isIntersecting === false) this.finish();
    });
    this.watcher.observe(scene.nodes.root);
    document.addEventListener('visibilitychange', this.onHidden);
    this.colors = new MutationObserver(() => {
      this.recolor();
    });
  }

  private readonly onHidden = (): void => {
    if (document.hidden) this.finish();
  };

  private recolor(): void {
    const { scene, move } = this;
    if (scene === null || move === null) return;
    const read = (id: string): Run[][] | null => {
      const pane = scene.pane(id);
      const step = scene.step(id);
      if (pane === undefined || step === undefined) return null;
      const sheet = sheetOf(pane);
      return sheet.colored ? runsOf(step, sheet) : null;
    };
    move.after.runs = read(move.to) ?? move.after.runs;
    if (move.whole) move.before.runs = read(move.from) ?? move.before.runs;
    this.color(move);
    this.paint(move);
  }
}

function isHome(group: Group): boolean {
  return Math.abs(group.dx) < 0.01 && Math.abs(group.dy) < 0.01;
}

/** Shows the first `count` characters of a word. */
function cutTo(word: Typed, count: number): void {
  if (count === word.shown) return;
  word.shown = count;
  word.el.style.visibility = count === 0 ? 'hidden' : '';
  word.el.style.clipPath =
    count === 0 || count === word.ends.length
      ? ''
      : `inset(-4px calc(100% - ${word.ends[count - 1].toFixed(2)}px) -4px -4px)`;
}
