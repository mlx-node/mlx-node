import { X } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { ACTIONS, type ActionId } from './actions';
import { Desk, Draft, Selected } from './Desk';
import styles from './DeskDemo.module.css';
import { LegatoMark } from './Mark';
import { ActionIcon, Answer, CheckAnswer, Diff, Languages, Panel, Pill, Reasons } from './Panel';
import panel from './Panel.module.css';
import { EXPLAINED, FIXED, PIECES, SHORT, SOUNDS, TEXT, TRANSLATIONS, type Piece, type Translation } from './sample';

type DemoAction = 'improve' | 'check' | 'translate' | 'explain' | 'shorten' | 'sounds';

const CHOICES: readonly DemoAction[] = ['improve', 'check', 'translate', 'explain', 'shorten', 'sounds'];
/** What the scene shows by itself, one after the other, until the reader picks. */
const TOUR: readonly DemoAction[] = ['improve', 'translate', 'check'];
/** The answer is only to read, so it has no Replace. */
const NOTES: readonly DemoAction[] = ['explain', 'sounds'];

/**
 * rest: the whole answer. pill: the panel is closed and the bar waits beside the text. pressed: the scene presses it by
 * itself. working, writing: the answer comes. replaced: the answer is in the message.
 */
type Phase = 'rest' | 'pill' | 'pressed' | 'working' | 'writing' | 'replaced';

/** From here the panel stands beside the message (Desk.module.css). */
const WIDE = 880;

const PACE = { rest: 5600, pill: 1100, pressed: 380, working: 950, word: 34 } as const;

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
  const root = useRef<HTMLDivElement | null>(null);

  const steps = stepsOf(action, translation);
  const answer = answerOf(action, translation);
  const isNote = NOTES.includes(action);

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
        setAction(TOUR[(TOUR.indexOf(action) + 1) % TOUR.length] ?? 'improve');
        // Where the panel is under the message, the scene would be half empty without it.
        setPhase((root.current?.clientWidth ?? 0) < WIDE ? 'working' : 'pill');
      });
    if (phase === 'pill') return later(PACE.pill, () => setPhase('pressed'));
    if (phase === 'pressed') return later(PACE.pressed, () => setPhase('working'));
  }, [phase, count, steps.length, chosen, still, held, action]);

  const run = (next: DemoAction): void => {
    setChosen(true);
    setCopied(false);
    setAction(next);
    setPhase(still ? 'rest' : 'working');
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

  const isOpen = phase !== 'pill' && phase !== 'pressed' && phase !== 'replaced';
  const shown = joined(phase === 'writing' ? steps.slice(0, count) : steps);
  const bar = action === 'translate' || action === 'improve' || action === 'explain' ? action : 'more';

  const pill = (
    <div className={styles.pill} key="pill">
      <Pill
        item={(item, content) => (
          <button
            key={item}
            type="button"
            className={`${panel.item} ${styles.item}`}
            data-pressed={phase === 'pressed' && item === bar ? '' : undefined}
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
      <button type="button" className={`${panel.button} ${styles.press} ${isNote ? panel.main : ''}`} onClick={copy}>
        {copied ? 'Copied' : 'Copy'}
      </button>
      {isNote ? null : (
        <button
          type="button"
          className={`${panel.button} ${panel.main} ${styles.press}`}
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
        <select
          className={styles.language}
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
      </Languages>
    ) : undefined;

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
            <ActionIcon action={choice} size={16} />
            {ACTIONS[choice].name}
          </button>
        ))}
      </div>
      <Desk
        window={
          <Draft
            below={
              phase === 'replaced' ? (
                <button type="button" className={`${styles.back} ${styles.press}`} onClick={() => go('pill')}>
                  Put the old text back
                </button>
              ) : isOpen ? null : (
                pill
              )
            }
          >
            {phase === 'replaced' ? (
              <span className={styles.new} lang={action === 'translate' ? translation.tag : undefined} dir="auto">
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
            {isOpen ? (
              <div className={styles.slot} data-live={live ? '' : undefined}>
                <Panel
                  action={action as ActionId}
                  source={TEXT}
                  languages={languages}
                  buttons={buttons}
                  close={
                    live ? (
                      <button type="button" className={styles.close} aria-label="Close" onClick={() => go('pill')}>
                        <X size={15} strokeWidth={1.6} aria-hidden="true" />
                      </button>
                    ) : undefined
                  }
                >
                  <Answer more={action === 'check' && phase === 'rest' ? <Reasons /> : undefined}>
                    {phase === 'working' ? (
                      <span className={styles.working}>
                        <LegatoMark size={20} working />
                        {action === 'check' ? 'Checking' : 'Writing'}
                      </span>
                    ) : (
                      <span
                        className={styles.words}
                        lang={action === 'translate' ? translation.tag : undefined}
                        dir="auto"
                      >
                        <Diff pieces={shown} />
                      </span>
                    )}
                  </Answer>
                </Panel>
              </div>
            ) : null}
          </>
        }
      />
      <p className="sr-only" role="status">
        {chosen && phase === 'rest' ? `${ACTIONS[action].name}: ${answer}` : ''}
      </p>
    </div>
  );
}
