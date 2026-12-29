import { useEffect, useRef, useState, type ReactNode } from 'react';

import { ACTIONS } from './actions';
import { Desk, Draft, Selected } from './Desk';
import styles from './DeskDemo.module.css';
import { Chevron, Close, Done } from './icons';
import {
  ActionIcon,
  Answer,
  CheckAnswer,
  Diff,
  Languages,
  Panel,
  Pill,
  Reasons,
  WaitLines,
  type PanelProps,
  type PillPlace,
} from './Panel';
import panel from './Panel.module.css';
import { EXPLAINED, FIXED, PIECES, SHORT, SOUNDS, TEXT, TRANSLATIONS, type Piece, type Translation } from './sample';

type DemoAction = 'improve' | 'check' | 'translate' | 'explain' | 'shorten' | 'sounds';

const CHOICES: readonly DemoAction[] = ['improve', 'check', 'translate', 'explain', 'shorten', 'sounds'];
/** What the scene shows by itself, one after the other, until the reader picks. */
const TOUR: readonly DemoAction[] = ['improve', 'translate', 'check'];
/** The answer is only to read, so it has no Replace. */
const NOTES: readonly DemoAction[] = ['explain', 'sounds'];
/** They write the text again, so the app can show what changed. */
const REWRITES: readonly DemoAction[] = ['improve', 'shorten'];

/**
 * rest: the whole answer. pill: the panel is closed and the bar waits beside the text. pressed: the scene presses it by
 * itself. working, writing: the answer comes. replaced: the answer is in the message.
 */
type Phase = 'rest' | 'pill' | 'pressed' | 'working' | 'writing' | 'replaced';

/** From here the panel stands beside the message (Desk.module.css). */
const WIDE = 880;

const PACE = { rest: 5600, pill: 1100, pressed: 380, working: 950, word: 34, copied: 1600 } as const;
/** So many words are still on their way in (DeskDemo.module.css, .fresh). */
const FRESH = 5;

/** The answer that stood there before, in its language. */
interface Seen {
  text: string;
  tag?: string;
}

function answerOf(action: DemoAction, translation: Translation): string {
  if (action === 'translate') return translation.text;
  if (action === 'shorten') return SHORT;
  if (action === 'explain') return EXPLAINED;
  if (action === 'sounds') return SOUNDS;
  return FIXED;
}

/** The answer in the steps in which it comes in: a word, or two signs of a language without spaces. */
function stepsOf(action: DemoAction, translation: Translation): Piece[] {
  if (action === 'check')
    return PIECES.flatMap((piece): Piece[] => (typeof piece === 'string' ? words(piece) : [piece]));
  const text = answerOf(action, translation);
  if (action !== 'translate' || (translation.tag !== 'ja' && translation.tag !== 'zh-Hans')) return words(text);
  const signs = [...text];
  return signs.flatMap((_, index) => (index % 2 === 0 ? [signs.slice(index, index + 2).join('')] : []));
}

function words(text: string): string[] {
  return text.split(' ').map((word, index) => (index === 0 ? word : ` ${word}`));
}

/** The button of the pill for an action. Check is in the menu of the last one. */
function pillItem(action: DemoAction): PillPlace['picked'] {
  return action === 'translate' || action === 'improve' || action === 'explain' ? action : 'more';
}

/** Where the pill stands, seen from the closed panel. */
function placeOf(room: HTMLElement, panel: HTMLElement, picked: PillPlace['picked']): PillPlace | undefined {
  const pill = room.firstElementChild?.getBoundingClientRect();
  const base = panel.offsetParent?.getBoundingClientRect();
  if (pill === undefined || base === undefined) return undefined;
  const icon = room.querySelector(`[data-item='${picked}'] [data-tone]`)?.getBoundingClientRect();
  return {
    x: pill.left - base.left - panel.offsetLeft,
    y: pill.top - base.top - panel.offsetTop,
    width: pill.width,
    height: pill.height,
    room: room.offsetWidth,
    picked,
    // The icon of the head: 18 px from the left, and its middle 24 px from the top.
    icon: icon && { x: icon.left - pill.left - 18, y: icon.top + icon.height / 2 - pill.top - 24 },
  };
}

/** Text beside text as one, so the page holds no split sentence. */
function joined(pieces: Piece[]): Piece[] {
  const whole: Piece[] = [];
  for (const piece of pieces) {
    const last = whole[whole.length - 1];
    if (typeof piece === 'string' && typeof last === 'string') whole[whole.length - 1] = last + piece;
    else whole.push(piece);
  }
  return whole;
}

/** Its height follows what is in it, as the panel of the app does. `still`: it takes the new height at once. */
function Grow({ still, children }: { still: boolean; children: ReactNode }) {
  const inside = useRef<HTMLDivElement | null>(null);
  const [height, setHeight] = useState<number>();
  useEffect(() => {
    const box = inside.current;
    if (box === null) return;
    const observer = new ResizeObserver(() => setHeight(box.offsetHeight));
    observer.observe(box);
    return () => observer.disconnect();
  }, []);
  return (
    <div className={styles.grow} data-still={still ? '' : undefined} style={{ height }}>
      <div ref={inside}>{children}</div>
    </div>
  );
}

/**
 * Legato for Mac at work on a message, with the app's own sample answers. A choice above the scene, or a press on the
 * bar beside the text, runs an action; Replace writes the answer into the message. Until the reader does something the
 * scene goes through three actions, and it waits while the pointer or the focus is in it, off screen and in a hidden
 * tab. With reduced motion each answer is there at once and nothing runs by itself. The server HTML is the finished
 * Improve answer.
 */
export default function DeskDemo() {
  const [action, setAction] = useState<DemoAction>('improve');
  const [translation, setTranslation] = useState<Translation>(TRANSLATIONS[0]);
  const [phase, setPhase] = useState<Phase>('rest');
  const [count, setCount] = useState(0);
  const [live, setLive] = useState(false);
  const [still, setStill] = useState(true);
  const [held, setHeld] = useState(true);
  const [chosen, setChosen] = useState(false);
  const [copied, setCopied] = useState(false);
  const [motion, setMotion] = useState<PanelProps['motion']>();
  const [place, setPlace] = useState<PillPlace>();
  const [old, setOld] = useState<Seen>();
  const root = useRef<HTMLDivElement | null>(null);
  const bar = useRef<HTMLDivElement | null>(null);
  const plate = useRef<HTMLDivElement | null>(null);

  const steps = stepsOf(action, translation);
  const answer = answerOf(action, translation);
  const tag = action === 'translate' ? translation.tag : undefined;
  const isNote = NOTES.includes(action);
  const isOpen = phase !== 'pill' && phase !== 'pressed' && phase !== 'replaced';
  const upcoming = TOUR[(TOUR.indexOf(action) + 1) % TOUR.length] ?? 'improve';

  /** Runs an action: in the open panel, or in one that comes out of the pill. */
  const start = (next: DemoAction): void => {
    const from =
      isOpen || bar.current === null || plate.current === null
        ? undefined
        : placeOf(bar.current, plate.current, pillItem(next));
    setPlace(from);
    if (still) setMotion(undefined);
    else if (!isOpen) setMotion(from === undefined ? 'open' : 'grow');
    else setMotion(next === action ? undefined : 'change');
    // The last answer to the same text stays until the first words of the new one. Check has the text itself.
    if (!isOpen || action === 'check') setOld(undefined);
    else if (phase === 'rest') setOld({ text: answer, tag });
    setCopied(false);
    setAction(next);
    setPhase(still ? 'rest' : 'working');
  };

  useEffect(() => {
    setLive(true);
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const apply = (): void => setStill(query.matches);
    apply();
    query.addEventListener('change', apply);
    return () => query.removeEventListener('change', apply);
  }, []);

  useEffect(() => {
    const box = root.current;
    if (box === null) return;
    let hover = false;
    let focus = false;
    let seen = false;
    const apply = (): void => setHeld(hover || focus || !seen || document.hidden);
    const enter = (event: PointerEvent): void => {
      hover = event.pointerType === 'mouse';
      apply();
    };
    const leave = (): void => {
      hover = false;
      apply();
    };
    const focusIn = (): void => {
      focus = true;
      apply();
    };
    const focusOut = (): void => {
      focus = false;
      apply();
    };
    const observer = new IntersectionObserver((entries) => {
      seen = entries.some((entry) => entry.isIntersecting);
      apply();
    });
    observer.observe(box);
    box.addEventListener('pointerenter', enter);
    box.addEventListener('pointerleave', leave);
    box.addEventListener('focusin', focusIn);
    box.addEventListener('focusout', focusOut);
    document.addEventListener('visibilitychange', apply);
    return () => {
      observer.disconnect();
      box.removeEventListener('pointerenter', enter);
      box.removeEventListener('pointerleave', leave);
      box.removeEventListener('focusin', focusIn);
      box.removeEventListener('focusout', focusOut);
      document.removeEventListener('visibilitychange', apply);
    };
  }, []);

  // One timer for the step the scene is in.
  useEffect(() => {
    const later = (ms: number, next: () => void): (() => void) => {
      const timer = window.setTimeout(next, ms);
      return () => window.clearTimeout(timer);
    };
    if (phase === 'working')
      return later(PACE.working, () => {
        setCount(0);
        setPhase('writing');
      });
    if (phase === 'writing')
      return later(PACE.word, () => {
        if (count >= steps.length) setPhase('rest');
        else setCount(count + 1);
      });
    if (chosen || still || held) return;
    if (phase === 'rest')
      return later(PACE.rest, () => {
        // Where the panel is under the message, the scene would be half empty without it.
        if ((root.current?.clientWidth ?? 0) < WIDE) start(upcoming);
        else setPhase('pill');
      });
    if (phase === 'pill') return later(PACE.pill, () => setPhase('pressed'));
    if (phase === 'pressed') return later(PACE.pressed, () => start(upcoming));
  }, [phase, count, steps.length, chosen, still, held, action]);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), PACE.copied);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const run = (next: DemoAction): void => {
    setChosen(true);
    start(next);
  };
  const go = (next: Phase): void => {
    setChosen(true);
    setPhase(next);
  };
  const copy = (): void => {
    setChosen(true);
    void navigator.clipboard.writeText(answer).then(
      () => setCopied(true),
      () => setCopied(false),
    );
  };

  const pill = (
    <div className={styles.pill}>
      <Pill
        ref={bar}
        item={(item, content) => (
          <button
            key={item}
            type="button"
            className={`${panel.item} ${styles.item}`}
            data-item={item}
            data-pressed={phase === 'pressed' && item === pillItem(upcoming) ? '' : undefined}
            aria-label={item === 'more' ? 'More: check the text' : undefined}
            onClick={() => run(item === 'translate' || item === 'improve' || item === 'explain' ? item : 'check')}
          >
            {content}
          </button>
        )}
      />
    </div>
  );

  const buttons = live ? (
    <>
      <button
        type="button"
        className={`${panel.button} ${styles.press} ${isNote ? panel.main : ''}`}
        data-main={isNote ? '' : undefined}
        aria-label={copied ? 'Copied' : 'Copy'}
        disabled={phase !== 'rest'}
        onClick={copy}
      >
        <span className={styles.copy} data-off={copied ? '' : undefined}>
          Copy
        </span>
        {copied ? <Done className={isNote ? styles.done : `${styles.done} ${panel.done}`} /> : null}
      </button>
      {isNote ? null : (
        <button
          type="button"
          className={`${panel.button} ${panel.main} ${styles.press}`}
          data-main=""
          disabled={phase !== 'rest'}
          onClick={() => go('replaced')}
        >
          Replace
        </button>
      )}
    </>
  ) : undefined;

  const languages =
    action === 'translate' ? (
      <Languages from="English">
        <span className={styles.choose}>
          <select
            className={`${panel.language} ${styles.language}`}
            aria-label="Translate into"
            value={translation.tag}
            onChange={(event) => {
              const next = TRANSLATIONS.find((item) => item.tag === event.target.value);
              if (next === undefined) return;
              setTranslation(next);
              run('translate');
            }}
          >
            {TRANSLATIONS.map((item) => (
              <option key={item.tag} value={item.tag}>
                {item.language}
              </option>
            ))}
          </select>
          <Chevron size={13} className={panel.chevron} />
        </span>
      </Languages>
    ) : null;

  return (
    <div ref={root} className={styles.root}>
      <div className={styles.choices} role="group" aria-label="Try an action" data-js-only="">
        {CHOICES.map((choice) => (
          <button
            key={choice}
            type="button"
            className={styles.choice}
            aria-pressed={choice === action}
            onClick={() => run(choice)}
          >
            <ActionIcon action={choice} />
            {ACTIONS[choice].name}
          </button>
        ))}
      </div>
      <Desk
        window={
          <Draft
            below={
              phase === 'replaced' ? (
                <button type="button" className={`${panel.button} ${styles.press}`} onClick={() => go('pill')}>
                  Put the old text back
                </button>
              ) : isOpen ? null : (
                pill
              )
            }
          >
            {phase === 'replaced' ? (
              <span className={styles.new} lang={tag} dir="auto">
                {answer}
              </span>
            ) : (
              <Selected>{TEXT}</Selected>
            )}
          </Draft>
        }
        panel={
          <>
            {/* The largest panel keeps the height, so the page never moves. */}
            <div className={`${styles.slot} ${styles.ghost}`} aria-hidden="true">
              <Panel action="check" source={TEXT}>
                <CheckAnswer />
              </Panel>
            </div>
            <div className={styles.slot} data-closed={isOpen ? undefined : ''}>
              <Panel
                ref={plate}
                action={action}
                source={TEXT}
                motion={isOpen ? motion : undefined}
                pill={place}
                buttons={buttons}
                close={
                  live ? (
                    <button
                      type="button"
                      className={`${panel.tool} ${styles.close}`}
                      aria-label="Close"
                      onClick={() => go('pill')}
                    >
                      <Close />
                    </button>
                  ) : undefined
                }
              >
                <Grow still={still || (phase === 'working' && motion !== 'change')}>
                  {languages}
                  <Answer
                    kind={action === 'check' ? 'check' : REWRITES.includes(action) ? 'rewrite' : 'text'}
                    more={action === 'check' && phase === 'rest' ? <Reasons /> : undefined}
                    busy={live ? phase === 'working' || phase === 'writing' : undefined}
                    copied={copied}
                  >
                    {action === 'check' ? (
                      <Checked
                        steps={steps}
                        count={phase === 'working' ? 0 : phase === 'writing' ? count : undefined}
                      />
                    ) : (
                      <Words phase={phase} steps={steps} count={count} tag={tag} old={old} />
                    )}
                  </Answer>
                </Grow>
              </Panel>
            </div>
          </>
        }
      />
      <p className="sr-only" role="status">
        {chosen && phase === 'rest' ? `${ACTIONS[action].name}: ${answer}` : ''}
      </p>
    </div>
  );
}

/** The answer as it comes. Before its first word, the last answer stands there, or the waiting lines. */
function Words({
  phase,
  steps,
  count,
  tag,
  old,
}: {
  phase: Phase;
  steps: Piece[];
  count: number;
  tag?: string;
  old?: Seen;
}) {
  const waits = phase === 'working';
  const comes = phase === 'writing';
  const settled = comes ? Math.max(0, count - FRESH) : steps.length;
  return (
    <span className={styles.stack}>
      {/* What stood there keeps its room until the end, so the panel does not get smaller and larger again. */}
      {!waits && !comes ? null : old === undefined ? (
        <WaitLines gone={comes} />
      ) : (
        <span className={styles.old} data-gone={comes ? '' : undefined} lang={old.tag} dir="auto" aria-hidden="true">
          {old.text}
        </span>
      )}
      {waits ? null : (
        <span data-comes={comes ? '' : undefined} className={styles.words} lang={tag} dir="auto">
          {steps.slice(0, settled).join('')}
          {comes
            ? steps.slice(settled, count).map((step, index) => (
                <span key={settled + index} className={styles.fresh}>
                  {String(step)}
                </span>
              ))
            : null}
        </span>
      )}
    </span>
  );
}

/** The text of the person, with its corrections as far as the model is. `count` undefined: with all of them. */
function Checked({ steps, count }: { steps: Piece[]; count?: number }) {
  const pieces = steps.map((step, index) =>
    count === undefined || index < count || typeof step === 'string' ? step : step.was,
  );
  return (
    <span className={count === undefined ? styles.words : `${styles.words} ${styles.marks} ${panel.checking}`}>
      <Diff pieces={joined(pieces)} />
    </span>
  );
}
