import { motionTokens } from '@/components/arc/lib/motion-tokens';
import { NumberValue } from '@dashboard/components/arc-x/number-value/number-value';
import { animate } from 'motion/react';
import { useEffect } from 'react';
import { createPortal, flushSync } from 'react-dom';
import { createRoot } from 'react-dom/client';

/**
 * The stage attributes. PLAY marks a stage the island found (Stage.tsx writes it); PLAYING lays the frames over each
 * other (Stage.module.css); MOVING lets the app's own animations and transitions run inside the picture (portato.css
 * stops them everywhere else); ON is the one frame to show.
 */
const PLAY = 'data-bento-play';
const PLAYING = 'data-playing';
const MOVING = 'data-portato-play';
const ON = 'data-on';
const FINAL = 'final';

/** The share of a cell that must be on screen before its picture plays. */
const SEEN = 0.3;
/** The longest an entrance of the app may take before the island stops waiting for its last mark to end. */
const ENTRANCE_MS = 2_000;
/** The time motion takes to write an ended animation's last keyframe. */
const SETTLE_MS = 60;
/** How long the app's count-up wheels need: Arc's AnimatedCounter settles well inside this. */
const COUNT_MS = 2_200;

const seconds = (value: number): number => value * 1_000;
const FADE = { duration: motionTokens.duration.standard, ease: motionTokens.ease.enter } as const;

/** One run of a play: its timers and animations stop when the island unmounts. */
interface Run {
  readonly stopped: boolean;
  wait(ms: number): Promise<void>;
  /** Calls `step` with 0 to 1 on every frame for `ms`. */
  over(ms: number, step: (share: number) => void): Promise<void>;
  /** Runs `undo` when the play ends or the island unmounts, newest first. */
  onEnd(undo: () => void): void;
}

interface Play {
  /** The frame shown from the moment the island starts until the cell is seen. */
  first?: string;
  /** Before the cell is seen: put the picture in its start state. */
  arm?(stage: HTMLElement, run: Run): void;
  /** The cell is seen. Resolves when the picture is back in its final state. */
  run(stage: HTMLElement, run: Run, config: Record<string, unknown>): Promise<void>;
}

function frame(stage: HTMLElement, name: string): HTMLElement {
  const found = stage.querySelector<HTMLElement>(`:scope > [data-frame="${name}"]`);
  if (found === null) throw new Error(`portato: the ${stage.getAttribute(PLAY)} picture has no ${name} frame`);
  return found;
}

function show(stage: HTMLElement, name: string): void {
  for (const child of stage.children) child.toggleAttribute(ON, child.getAttribute('data-frame') === name);
}

/** Shows `name` over the frame that is on, fading it in, then takes the other off. */
async function fadeTo(stage: HTMLElement, name: string, run: Run): Promise<void> {
  const next = frame(stage, name);
  next.setAttribute(ON, '');
  run.onEnd(() => unstyle(next, 'opacity'));
  await animate(next, { opacity: [0, 1] }, FADE);
  show(stage, name);
}

/** Takes inline properties off; an element the server sent without a style attribute ends without one. */
function unstyle(element: HTMLElement, ...properties: string[]): void {
  for (const property of properties) element.style.removeProperty(property);
  if (element.getAttribute('style') === '') element.removeAttribute('style');
}

function need<T extends Element>(root: Element, selector: string): T {
  const found = root.querySelector<T>(selector);
  if (found === null) throw new Error(`portato: a picture has no ${selector}`);
  return found;
}

// ---------- the app's entrances ----------

/**
 * The app's charts and bars draw themselves once when they come on screen: their root carries data-entrance, 'pending'
 * until seen, 'run' while the CSS animations play, then 'done' (components/arc-x/motion/use-entrance.ts). The server
 * HTML is 'done'. These two functions walk the same three states.
 */
function armEntrances(stage: HTMLElement, run: Run): void {
  for (const root of stage.querySelectorAll('[data-entrance="done"]')) {
    root.setAttribute('data-entrance', 'pending');
    run.onEnd(() => root.setAttribute('data-entrance', 'done'));
  }
}

async function runEntrances(stage: HTMLElement, run: Run): Promise<void> {
  const roots = [...stage.querySelectorAll('[data-entrance="pending"]')];
  await Promise.all(
    roots.map(
      (root) =>
        new Promise<void>((resolve) => {
          const done = (): void => {
            root.removeEventListener('animationend', onEnd);
            resolve();
          };
          const onEnd = (event: Event): void => {
            if (event.target instanceof Element && event.target.hasAttribute('data-entrance-last')) done();
          };
          root.addEventListener('animationend', onEnd);
          root.setAttribute('data-entrance', 'run');
          // A root that is not drawn (the chart in a narrow cell) never ends its animation.
          void run.wait(ENTRANCE_MS).then(done);
        }),
    ),
  );
}

// ---------- the app's count-up ----------

/**
 * A stat tile's value counts up from zero the first time it is on screen (NumberValue, Arc's AnimatedCounter). The
 * server HTML holds the value as text. Armed, the text is unseen; seen, the app's own NumberValue is drawn in its
 * place with the same text, unit and classes, and when its wheels rest the text comes back.
 */
function armCounts(stage: HTMLElement, run: Run): void {
  for (const reading of stage.querySelectorAll<HTMLElement>('[data-stat-value]')) {
    reading.style.visibility = 'hidden';
    run.onEnd(() => unstyle(reading, 'visibility'));
  }
}

async function runCounts(stage: HTMLElement, run: Run): Promise<void> {
  const readings = [...stage.querySelectorAll<HTMLElement>('[data-stat-value]')];
  for (const reading of readings) {
    const still = reading.firstElementChild;
    if (!(still instanceof HTMLElement) || reading.offsetParent === null) continue;
    const text = still.textContent ?? '';
    const unit = still.nextElementSibling?.textContent ?? undefined;
    const slot = document.createElement('span');
    slot.style.display = 'contents';
    still.replaceWith(slot);
    unstyle(reading, 'visibility');
    const root = createRoot(document.createElement('div'));
    flushSync(() =>
      root.render(createPortal(<NumberValue text={text} unit={unit} className={still.className} />, slot)),
    );
    run.onEnd(() => {
      root.unmount();
      slot.replaceWith(still);
    });
  }
  if (readings.length > 0) await run.wait(COUNT_MS);
}

// ---------- chat ----------

/** `m:ss`, the live Thought row's clock (the app's `elapsedClock`). */
function clock(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1_000));
  const rest = total % 60;
  return `${Math.floor(total / 60)}:${rest < 10 ? '0' : ''}${rest}`;
}

/** Splits a text into words, each with the white space after it. */
function words(text: string): string[] {
  const out: string[] = [];
  let at = 0;
  while (at < text.length) {
    let end = at;
    while (end < text.length && text[end] !== ' ' && text[end] !== '\n') end += 1;
    while (end < text.length && (text[end] === ' ' || text[end] === '\n')) end += 1;
    out.push(text.slice(at, end));
    at = end;
  }
  return out;
}

/**
 * Makes every word of the answer an unseen span, in reading order, and every table row unseen until its first word.
 * The answer keeps its final layout, so nothing moves while the words arrive.
 */
function unseenWords(answer: HTMLElement): { word: HTMLElement; row: HTMLElement | null }[] {
  const texts: Text[] = [];
  const walker = document.createTreeWalker(answer, NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node !== null; node = walker.nextNode()) {
    if ((node.nodeValue ?? '').trim() !== '') texts.push(node as Text);
  }
  const out: { word: HTMLElement; row: HTMLElement | null }[] = [];
  for (const text of texts) {
    const row = text.parentElement?.closest<HTMLElement>('tr') ?? null;
    if (row !== null) row.style.visibility = 'hidden';
    const parts = document.createDocumentFragment();
    for (const part of words(text.nodeValue ?? '')) {
      const word = document.createElement('span');
      word.textContent = part;
      word.style.opacity = '0';
      word.style.transition = `opacity ${seconds(motionTokens.duration.fast)}ms`;
      parts.append(word);
      out.push({ word, row });
    }
    text.replaceWith(parts);
  }
  return out;
}

const chat: Play = {
  first: 'thinking',
  async run(stage, run, config) {
    const thinkMs = Number(config.thinkMs);
    const cells = [...frame(stage, 'thinking').querySelectorAll('[data-live] [data-granularity="char"] > span > span')];
    await run.over(seconds(Number(config.thinkSeconds)), (share) => {
      const text = clock(thinkMs * share);
      if (text.length !== cells.length) return;
      for (const [at, cell] of cells.entries()) if (cell.textContent !== text[at]) cell.textContent = text[at]!;
    });
    run.onEnd(() => {
      for (const [at, cell] of cells.entries()) cell.textContent = clock(0)[at]!;
    });
    if (run.stopped) return;

    const answer = need<HTMLElement>(frame(stage, FINAL), 'article[data-role="assistant"]');
    const footer = answer.nextElementSibling;
    if (!(footer instanceof HTMLElement)) throw new Error('portato: the answer has no stats line');
    const whole = answer.cloneNode(true);
    const streamed = unseenWords(answer);
    footer.style.visibility = 'hidden';
    run.onEnd(() => {
      answer.replaceWith(whole);
      unstyle(footer, 'visibility', 'opacity');
    });
    show(stage, FINAL);
    let shown = 0;
    await run.over(seconds(Number(config.answerSeconds)), (share) => {
      const upTo = Math.ceil(share * streamed.length);
      for (; shown < upTo; shown += 1) {
        const { word, row } = streamed[shown]!;
        row?.style.removeProperty('visibility');
        word.style.opacity = '1';
      }
    });
    if (run.stopped) return;
    footer.style.removeProperty('visibility');
    await animate(footer, { opacity: [0, 1] }, FADE);
  },
};

// ---------- work ----------

const work: Play = {
  first: 'running',
  async run(stage, run, config) {
    await run.wait(Number(config.runMs));
    if (run.stopped) return;
    // The Output field under the Command field: the row grows by it, on the spring the app opens a row with.
    const field = need<HTMLElement>(frame(stage, FINAL), 'figure[aria-label="Output"]').parentElement!;
    show(stage, FINAL);
    const height = field.offsetHeight;
    field.style.overflow = 'hidden';
    run.onEnd(() => unstyle(field, 'overflow', 'height', 'opacity'));
    await Promise.all([
      animate(field, { height: [0, height] }, motionTokens.spring.snappy),
      animate(field, { opacity: [0, 1] }, FADE),
    ]);
  },
};

// ---------- models ----------

interface Step {
  pct: number;
  text: string;
}

const models: Play = {
  first: 'install',
  async run(stage, run, config) {
    const steps = config.steps as Step[];
    const job = frame(stage, 'job');
    const line = need<HTMLElement>(job, '[data-row="build"] p span > span');
    const bar = need<HTMLElement>(job, '[data-phase]');
    const meter = need<HTMLElement>(job, '[role="progressbar"]');
    const fill = need<HTMLElement>(meter, '[style*="translateX"]');
    const percent = bar.parentElement?.nextElementSibling ?? null;
    const set = ({ pct, text }: Step): void => {
      line.textContent = text;
      bar.style.setProperty('--pct', `${pct}%`);
      meter.setAttribute('aria-valuenow', String(pct));
      meter.setAttribute('aria-valuetext', `${pct}%`);
      fill.style.transform = `translateX(${pct - 100}%)`;
      // The app writes the number and the sign as two text nodes; only the number changes.
      if (percent?.firstChild != null) percent.firstChild.nodeValue = String(pct);
    };
    // Back to the first step, with the two style attributes as the server wrote them.
    const styles = [bar, fill].map((element) => [element, element.getAttribute('style') ?? ''] as const);
    run.onEnd(() => {
      set(steps[0]!);
      for (const [element, style] of styles) element.setAttribute('style', style);
    });

    await run.wait(seconds(Number(config.leadSeconds)));
    if (run.stopped) return;
    show(stage, 'job');
    let at = 0;
    await run.over(seconds(Number(config.seconds)), (share) => {
      const next = Math.min(steps.length - 1, Math.floor(share * (steps.length - 1) + 0.5));
      if (next !== at) set(steps[(at = next)]!);
    });
    if (run.stopped) return;
    line.textContent = String(config.finishing);
    await run.wait(seconds(Number(config.finishSeconds)));
    if (run.stopped) return;
    await fadeTo(stage, FINAL, run);
  },
};

// ---------- the pictures without frames ----------

/** Tiles count up; charts and bars draw themselves. */
const drawn: Play = {
  arm(stage, run) {
    armEntrances(stage, run);
    armCounts(stage, run);
  },
  async run(stage, run) {
    await Promise.all([runEntrances(stage, run), runCounts(stage, run)]);
  },
};

const PLAYS: Record<string, Play> = { chat, work, models, metrics: drawn, speculation: drawn, local: drawn };

/** Starts one stage's play; returns what stops it and puts the picture back in its final state. */
function stageRun(stage: HTMLElement, play: Play): () => void {
  let stopped = false;
  const undo: (() => void)[] = [];
  const timers = new Set<number>();
  let raf = 0;
  const settle: (() => void)[] = [];
  const run: Run = {
    get stopped() {
      return stopped;
    },
    wait: (ms) =>
      new Promise((resolve) => {
        settle.push(resolve);
        const timer = window.setTimeout(() => {
          timers.delete(timer);
          resolve();
        }, ms);
        timers.add(timer);
      }),
    over: (ms, step) =>
      new Promise((resolve) => {
        settle.push(resolve);
        const start = performance.now();
        const tick = (now: number): void => {
          if (stopped) return;
          const share = Math.min(1, (now - start) / ms);
          step(share);
          if (share < 1) raf = requestAnimationFrame(tick);
          else resolve();
        };
        raf = requestAnimationFrame(tick);
      }),
    onEnd: (fn) => undo.push(fn),
  };

  const frames = [...stage.children].filter((child) => child.getAttribute('data-frame') !== FINAL);
  const rest = (): void => {
    if (stopped) return;
    stopped = true;
    observer.disconnect();
    for (const timer of timers) clearTimeout(timer);
    cancelAnimationFrame(raf);
    for (const resolve of settle) resolve();
    for (let at = undo.length - 1; at >= 0; at -= 1) undo[at]!();
    for (const child of frames) child.setAttribute('hidden', '');
    for (const child of stage.children) child.removeAttribute(ON);
    stage.removeAttribute(PLAYING);
    stage.removeAttribute(MOVING);
  };

  for (const child of frames) child.removeAttribute('hidden');
  stage.setAttribute(MOVING, '');
  if (play.first !== undefined) {
    stage.setAttribute(PLAYING, '');
    show(stage, play.first);
  }
  play.arm?.(stage, run);

  const config = JSON.parse(stage.getAttribute('data-config') ?? '{}') as Record<string, unknown>;
  const observer = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      observer.disconnect();
      // motion writes an animation's last keyframe to the element just after its promise settles; the picture is put
      // back once that is done, so nothing motion wrote stays.
      const played = play.run(stage, run, config).then(() => run.wait(SETTLE_MS));
      played.then(rest, (error: unknown) => {
        rest();
        reportError(error);
      });
    },
    // A cell taller than the window never shows 30 % of itself in a short window, so the share is of the smaller.
    { threshold: Math.min(SEEN, (SEEN * window.innerHeight) / Math.max(1, stage.offsetHeight)) },
  );
  observer.observe(stage);
  return rest;
}

/**
 * The bento's island. It draws nothing itself. Each picture of the bento is static HTML in its final state; a picture
 * that is below the window when the page is idle is put in its start state and plays once when its cell scrolls in:
 * the chat answer arrives at the recorded speed, the command runs for its recorded time, the model installs, the
 * tiles count up and the bars draw themselves, each ending on the HTML the server sent. A picture already on screen
 * is left as it is, so nothing jumps under the reader. With reduced motion nothing plays.
 */
export default function BentoPlay() {
  useEffect(() => {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const stops: (() => void)[] = [];
    for (const stage of document.querySelectorAll<HTMLElement>(`[${PLAY}]`)) {
      const play = PLAYS[stage.getAttribute(PLAY) ?? ''];
      if (play === undefined || stage.getBoundingClientRect().top < window.innerHeight) continue;
      stops.push(stageRun(stage, play));
    }
    return () => {
      for (const stop of stops) stop();
    };
  }, []);
  return null;
}
