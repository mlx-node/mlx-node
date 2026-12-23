// Adapted from the Arc Pro component code-magic-move (not MIT); see components/arc/PROVENANCE.md.
import { ChevronLeft, ChevronRight, FileCode, Pause, Play } from 'lucide-react';
import { animate, AnimatePresence, motion } from 'motion/react';
import {
  memo,
  useCallback,
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
} from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { CODE_LANGUAGES, codeLanguage, type CodeLang } from '../../../lib/code-lang';
import { CopyButton } from '../../arc/copy-button/copy-button';
import { motionTokens } from '../../arc/motion-tokens';
import { HighlightedCode } from '../code-panel/highlighted-code';
import { IconButton } from '../icon-button/icon-button';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { InPanel } from '../panel/panel';
import { useOwnHeight } from '../stage-swap/use-own-height';
import { SwapText } from '../swap-text/swap-text';
import styles from './code-steps.module.css';
import { shownStep } from './move-times';
import { CodeStage, type StageStep } from './stage';
import { changedBands, changedLines, pairWords, wordsOf, type LineCounts } from './words';

export interface CodeStep {
  /** Stable while the step grows. */
  id: string;
  /** No tabs. */
  code: string;
  title?: string;
  note?: string;
  /** Over the file of all steps. */
  file?: string;
  /** The code still grows: the step has no dot yet. */
  partial: boolean;
}

export interface CodeStepsProps {
  /** At least one. */
  steps: readonly CodeStep[];
  /** A word that names the language. */
  language?: string;
  file?: string;
  /** The steps came while the reader was here: the code goes on to each one that is ready, until they pick one. */
  follows: boolean;
  /** The step somebody picked. */
  picked: string | undefined;
  onPick: (id: string) => void;
  /** Something covers it: Play is over. */
  covered: boolean;
}

const { pill, glide, rest } = motionX.codeSteps;

/** px: the place of a dot, the dot, the pill of the step that shows, and the free place around the pill. */
const SLOT = 16;
const PILL = 24;
const SIDE = 5;
const WIDER = PILL + 2 * SIDE - SLOT;

interface Facts extends StageStep {
  before: string | null;
  counts: LineCounts;
}

/** What is worked out from the code of a step and the one before it, once for each. */
function useFacts(): (id: string, code: string, before: string | null) => Facts {
  const [known] = useState(() => new Map<string, Facts>());
  return (id, code, before) => {
    const old = known.get(id);
    if (old !== undefined && old.code === code && old.before === before) return old;
    const words = old !== undefined && old.code === code ? old.words : wordsOf(code);
    const facts: Facts = {
      code,
      before,
      lines: code.split('\n'),
      words,
      bands: before === null ? [] : changedBands(words, pairWords(wordsOf(before), words)),
      counts: before === null ? { added: 0, removed: 0 } : changedLines(before, code),
    };
    known.set(id, facts);
    return facts;
  };
}

function digitsOf(steps: readonly CodeStep[]): number {
  let most = 1;
  for (const step of steps) {
    let lines = 1;
    for (let at = step.code.indexOf('\n'); at !== -1; at = step.code.indexOf('\n', at + 1)) lines += 1;
    most = Math.max(most, lines);
  }
  // Room for two from the start: the code does not step aside at line 10.
  return Math.max(2, String(most).length);
}

const countsText = ({ added, removed }: LineCounts): string =>
  fill(added === 1 ? CHAT.genui.lineChanged : CHAT.genui.linesChanged, { added, removed });

/** A long path breaks after a slash before it breaks in a name. */
function pathWithBreaks(path: string): ReactNode {
  return path.split('/').flatMap((part, index) => (index === 0 ? [part] : ['/', <wbr key={index} />, part]));
}

/** Lines with no color, in the same boxes the highlighter makes. */
function PlainLines({ code }: { code: string }): ReactElement[] {
  return code.split('\n').map((line, index) => (
    <span key={index} className={styles.plainLine}>
      {line}
      {'\n'}
    </span>
  ));
}

/**
 * The real text of one step. Only the stage says which one shows. It ends in a line feed: then the last line has a box of
 * its own like the others, and the pointer knows its words from the free place beside them.
 */
const Pane = memo(function Pane(props: {
  id: string;
  code: string;
  language: CodeLang | undefined;
  ahead: boolean;
  onNode: (id: string, node: HTMLElement | null) => void;
}): ReactElement {
  const { id, code, language, onNode } = props;
  const hold = useCallback((node: HTMLElement | null) => onNode(id, node), [id, onNode]);
  return (
    <pre ref={hold} className={styles.pane} data-ahead={props.ahead ? '' : undefined}>
      <code>
        {language === undefined ? (
          <PlainLines code={code} />
        ) : (
          <HighlightedCode code={`${code}\n`} language={language} ownText={false} />
        )}
      </code>
    </pre>
  );
});

/** Code in versions: the words that stay go to their new place, the others go, and the new ones are typed. */
export function CodeSteps({
  steps,
  language,
  file,
  follows,
  picked,
  onPick,
  covered,
}: CodeStepsProps): ReactElement | null {
  const inPanel = useContext(InPanel);
  const still = useStaticMotion();
  const hintId = useId();
  const root = useRef<HTMLElement>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const plane = useRef<HTMLDivElement>(null);
  const numbers = useRef<HTMLDivElement>(null);
  const layer = useRef<HTMLDivElement>(null);
  const bands = useRef<HTMLDivElement>(null);
  const probe = useRef<HTMLPreElement>(null);
  const ownHeight = useOwnHeight();
  const text = ownHeight.ref;
  const [panes] = useState(() => new Map<string, HTMLElement>());
  const [stage] = useState(() => new CodeStage());
  const factsOf = useFacts();

  const [playing, setPlaying] = useState(false);
  if (covered && playing) setPlaying(false);
  const [moving, setMoving] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [said, setSaid] = useState('');
  /** The step under the pointer: its colors are prepared. */
  const [near, setNear] = useState<string | null>(null);

  const ready = steps.filter((step) => !step.partial);
  const target = shownStep(steps, picked ?? null, follows) ?? '';
  // The step the code comes from stays on the page until it has gone.
  const [view, setView] = useState<{ id: string; from: string | null }>({ id: target, from: null });
  if (view.id !== target) setView({ id: target, from: view.id });
  const shown = steps.find((step) => step.id === target);
  const at = ready.findIndex((step) => step.id === target);
  const lang = codeLanguage(language);

  const factsAt = (id: string): Facts | undefined => {
    const index = ready.findIndex((step) => step.id === id);
    if (index !== -1) return factsOf(id, ready[index].code, index === 0 ? null : ready[index - 1].code);
    const step = steps.find((one) => one.id === id);
    return step === undefined ? undefined : factsOf(id, step.code, null);
  };

  const onMoving = useCallback(
    (on: boolean) => {
      setMoving(on);
      if (on) ownHeight.onAnimationStart();
      else {
        ownHeight.onAnimationComplete();
        setView((now) => (now.from === null ? now : { ...now, from: null }));
      }
    },
    [ownHeight],
  );

  useLayoutEffect(() => {
    if (
      root.current === null ||
      scroller.current === null ||
      plane.current === null ||
      text.current === null ||
      layer.current === null ||
      bands.current === null ||
      numbers.current === null ||
      probe.current === null
    ) {
      return;
    }
    stage.sync({
      nodes: {
        root: root.current,
        scroller: scroller.current,
        plane: plane.current,
        text: text.current,
        layer: layer.current,
        bands: bands.current,
        numbers: numbers.current,
        probe: probe.current,
      },
      shown: target,
      order: ready.map((step) => step.id),
      step: factsAt,
      pane: (id) => panes.get(id),
      still,
      onMoving,
    });
  });
  useLayoutEffect(() => () => stage.dispose(), [stage]);
  useEffect(() => {
    if (scroller.current === null || probe.current === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => stage.resize());
    observer.observe(scroller.current);
    observer.observe(probe.current);
    return () => observer.disconnect();
  }, [stage]);

  const onNode = useCallback(
    (id: string, node: HTMLElement | null) => {
      if (node === null) panes.delete(id);
      else panes.set(id, node);
    },
    [panes],
  );

  const describe = (index: number): string => {
    const step = ready[index];
    const count = ready.length;
    const place =
      step.title === undefined
        ? fill(CHAT.genui.stepAt, { step: index + 1, count })
        : fill(CHAT.genui.stepNamed, { step: index + 1, count, title: step.title });
    if (index === 0) return `${place}.`;
    const counts = factsAt(step.id)?.counts;
    return counts === undefined ? `${place}.` : `${place}. ${countsText(counts)}.`;
  };

  const show = (index: number): void => {
    const step = ready[Math.min(ready.length - 1, Math.max(0, index))];
    if (step === undefined) return;
    onPick(step.id);
    if (step.id !== target) setSaid(describe(ready.indexOf(step)));
  };
  /** What a person does: Play is over. */
  const go = (index: number): void => {
    setPlaying(false);
    show(index);
  };

  const bar = useRef<HTMLSpanElement>(null);
  const goOn = (): void => {
    if (at + 1 >= ready.length - 1) setPlaying(false);
    show(at + 1);
  };
  usePlay({ root, bar, playing, step: moving ? null : target, still, onRested: goOn });
  const play = (): void => {
    if (playing) {
      setPlaying(false);
      return;
    }
    setPlaying(true);
    if (at === ready.length - 1) show(0);
  };

  const onKeyDown = (event: KeyboardEvent): void => {
    if (ready.length < 2 || event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
    // Code wider than its place scrolls with these two; the others go from step to step.
    if (!stage.drags && (event.key === 'ArrowLeft' || event.key === 'ArrowRight')) return;
    const to =
      event.key === 'ArrowRight' || event.key === 'ArrowDown'
        ? at + 1
        : event.key === 'ArrowLeft' || event.key === 'ArrowUp'
          ? at - 1
          : event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? ready.length - 1
              : null;
    if (to === null) return;
    event.preventDefault();
    go(to);
  };

  const pan = useRef<Pan | null>(null);
  const onPointerDown = (event: PointerEvent<HTMLDivElement>): void => {
    if (event.button !== 0 || pan.current !== null || !stage.drags) return;
    if (event.pointerType === 'mouse' && onWords(event)) return;
    pan.current = { id: event.pointerId, x: event.clientX, y: event.clientY, on: false, last: [] };
  };
  const onPointerMove = (event: PointerEvent<HTMLDivElement>): void => {
    const now = pan.current;
    if (now === null || now.id !== event.pointerId) return;
    const dx = event.clientX - now.x;
    const dy = event.clientY - now.y;
    if (!now.on) {
      if (Math.abs(dy) > 10 && Math.abs(dy) > Math.abs(dx)) {
        pan.current = null;
        return;
      }
      if (Math.abs(dx) < 8) return;
      now.on = true;
      event.currentTarget.setPointerCapture(event.pointerId);
      setDragging(true);
    }
    now.last.push({ x: event.clientX, at: event.timeStamp });
    if (now.last.length > 6) now.last.shift();
    stage.drag(dx, event.currentTarget.clientWidth);
  };
  const onPointerUp = (event: PointerEvent<HTMLDivElement>): void => {
    const now = pan.current;
    if (now === null || now.id !== event.pointerId) return;
    pan.current = null;
    if (!now.on) return;
    setDragging(false);
    const first = now.last[0];
    const last = now.last[now.last.length - 1];
    const speed = (last.x - first.x) / Math.max(1, last.at - first.at);
    const to = stage.release(last.x - now.x, event.type === 'pointercancel' ? 0 : speed);
    if (to !== null) show(ready.findIndex((step) => step.id === to));
  };
  const onMouseDown = (event: MouseEvent<HTMLDivElement>): void => {
    if (event.button !== 0 || !stage.drags || onWords(event)) return;
    // A drag of the free place would select text.
    event.preventDefault();
    document.getSelection()?.empty();
    event.currentTarget.focus({ preventScroll: true });
  };

  if (shown === undefined) return null;
  const several = ready.length > 1;
  const name = shown.file ?? file ?? (lang === undefined ? (language ?? CHAT.genui.code) : CODE_LANGUAGES[lang].name);
  const counts = factsAt(target)?.counts ?? { added: 0, removed: 0 };
  const place = steps.indexOf(shown);
  const drawn = steps.filter(
    (step, index) => step.id === view.from || step.id === near || Math.abs(index - place) <= 1,
  );
  const measured = ready.length > 0 ? ready : [shown];
  const title = shown.title ?? (several ? fill(CHAT.genui.stepNumber, { step: at + 1 }) : undefined);

  return (
    <section
      ref={root}
      className={styles.root}
      style={{ '--digits': digitsOf(measured) } as CSSProperties}
      data-inset={inPanel ? '' : undefined}
      aria-label={name}
      onPointerDownCapture={(event) => {
        if (playing && !(event.target instanceof Element && event.target.closest('[data-play]') !== null)) {
          setPlaying(false);
        }
      }}
    >
      <header className={styles.header}>
        <span className={styles.file}>
          <FileCode size={16} strokeWidth={1.75} aria-hidden="true" />
          <span>{pathWithBreaks(name)}</span>
        </span>
        <span className={styles.tools}>
          {several ? (
            <span
              className={styles.counts}
              data-hidden={at <= 0 || counts.added + counts.removed === 0 ? '' : undefined}
            >
              <span className={styles.added} aria-hidden="true">
                <SwapText text={`+${String(counts.added)}`} granularity="char" />
              </span>
              <span className={styles.removed} aria-hidden="true">
                <SwapText text={`\u2212${String(counts.removed)}`} granularity="char" />
              </span>
              {at > 0 ? <span className={styles.srOnly}>{countsText(counts)}</span> : null}
            </span>
          ) : null}
          {several ? (
            <IconButton
              data-play=""
              label={playing ? CHAT.genui.pauseSteps : CHAT.genui.playSteps}
              icon={
                playing ? (
                  <Pause size={16} strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <Play size={16} strokeWidth={1.75} aria-hidden="true" />
                )
              }
              onClick={play}
            />
          ) : null}
          <CopyButton value={shown.code} label={CHAT.genui.copyCode} iconOnly variant="plain" />
        </span>
      </header>

      <div
        ref={scroller}
        className={styles.scroller}
        data-drags={several ? '' : undefined}
        data-dragging={dragging ? '' : undefined}
        role="group"
        tabIndex={several ? 0 : undefined}
        aria-label={several ? describe(at) : name}
        aria-describedby={several ? hintId : undefined}
        onKeyDown={onKeyDown}
        onMouseDown={onMouseDown}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        <div ref={plane} className={styles.plane}>
          <div ref={bands} className={styles.bands} aria-hidden="true" />
          <div ref={numbers} className={styles.numbers} aria-hidden="true" />
          <div ref={text} className={styles.text}>
            {drawn.map((step) => (
              <Pane key={step.id} id={step.id} code={step.code} language={lang} ahead={step.partial} onNode={onNode} />
            ))}
            <div ref={layer} className={styles.layer} aria-hidden="true" />
          </div>
        </div>
      </div>
      <div className={styles.probeBox} aria-hidden="true">
        <pre ref={probe} className={styles.probe}>
          {measured.map((step) => step.code).join('\n')}
        </pre>
      </div>

      {title !== undefined || shown.note !== undefined ? (
        <footer className={styles.footer}>
          <Caption id={shown.id} title={title} note={shown.note} still={still} />
          {several ? (
            <div className={styles.controls}>
              <IconButton
                label={CHAT.genui.stepBack}
                icon={<ChevronLeft size={16} strokeWidth={1.75} aria-hidden="true" />}
                disabled={at === 0}
                onClick={() => go(at - 1)}
              />
              <Dots steps={ready} at={at} still={still} onPick={go} onNear={setNear}>
                <motion.span
                  className={styles.pill}
                  style={{ width: PILL }}
                  data-playing={playing ? '' : undefined}
                  data-moving={moving ? '' : undefined}
                  initial={false}
                  animate={{ x: at * SLOT + SIDE }}
                  transition={still ? { duration: 0 } : pill}
                >
                  <span className={styles.full} />
                  <span ref={bar} className={styles.fill} />
                </motion.span>
              </Dots>
              <IconButton
                label={CHAT.genui.stepNext}
                icon={<ChevronRight size={16} strokeWidth={1.75} aria-hidden="true" />}
                disabled={at === ready.length - 1}
                onClick={() => go(at + 1)}
              />
            </div>
          ) : null}
        </footer>
      ) : null}
      {several ? (
        <span id={hintId} className={styles.srOnly}>
          {CHAT.genui.stepKeys}
        </span>
      ) : null}
      <span className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </span>
    </section>
  );
}

interface Pan {
  id: number;
  x: number;
  y: number;
  /** It is a drag, not a press. */
  on: boolean;
  last: { x: number; at: number }[];
}

/** A press on the words of the code, where a mouse selects: `code` itself is hit in the free place beside a line. */
function onWords(event: { target: EventTarget }): boolean {
  if (!(event.target instanceof Element)) return false;
  // Before its colors come the code is one text with no element for a line.
  const isOneText = event.target.closest('code')?.firstChild instanceof Text;
  return isOneText || event.target.closest('code > *') !== null;
}

function Dots(props: {
  steps: readonly CodeStep[];
  at: number;
  still: boolean;
  onPick: (index: number) => void;
  onNear: (id: string | null) => void;
  children: ReactElement;
}): ReactElement {
  const { steps, at } = props;
  const slide = props.still ? { duration: 0 } : pill;
  return (
    <motion.div
      className={styles.dots}
      role="group"
      aria-label={CHAT.genui.steps}
      initial={false}
      animate={{ width: steps.length * SLOT + WIDER }}
      transition={slide}
      onPointerLeave={() => props.onNear(null)}
    >
      {steps.map((step, index) => (
        <motion.button
          key={step.id}
          type="button"
          className={styles.dot}
          style={{ width: index === at ? SLOT + WIDER : SLOT }}
          tabIndex={-1}
          aria-label={
            step.title === undefined
              ? fill(CHAT.genui.stepNumber, { step: index + 1 })
              : fill(CHAT.genui.stepTitled, { step: index + 1, title: step.title })
          }
          aria-current={index === at ? 'step' : undefined}
          initial={{ opacity: 0, x: index * SLOT + (index > at ? WIDER : 0) }}
          animate={{ opacity: 1, x: index * SLOT + (index > at ? WIDER : 0) }}
          transition={{ x: slide, opacity: { duration: props.still ? 0 : motionTokens.duration.standard } }}
          onPointerEnter={() => props.onNear(step.id)}
          onClick={() => props.onPick(index)}
        />
      ))}
      {props.children}
    </motion.div>
  );
}

const { page } = motionX;

/** The words under the code. The old ones go as the new ones come, and their height goes with the height of the code. */
function Caption(props: { id: string; title?: string; note?: string; still: boolean }): ReactElement {
  const { id, title, note, still } = props;
  const ownHeight = useOwnHeight();
  const box = ownHeight.ref;
  const words = useRef<HTMLElement | null>(null);
  const before = useRef<{ id: string; node: HTMLElement } | null>(null);
  const hold = useCallback((node: HTMLElement | null) => {
    if (node !== null) words.current = node;
  }, []);
  useLayoutEffect(() => {
    const old = before.current;
    const node = words.current;
    if (node === null) return;
    before.current = { id, node };
    const outer = box.current;
    if (old === null || old.id === id || outer === null || still || !old.node.isConnected) return;
    const from = outer.style.height === '' ? old.node.offsetHeight : outer.offsetHeight;
    const to = node.offsetHeight;
    const settle = (): void => {
      outer.style.height = '';
      ownHeight.onAnimationComplete();
    };
    if (from === to) {
      settle();
      return;
    }
    ownHeight.onAnimationStart();
    // Now, not in the first frame of the motion: the page paints before it.
    outer.style.height = `${String(from)}px`;
    const run = animate(outer, { height: [from, to] }, glide);
    let last = true;
    void run.then(() => {
      if (last) settle();
    });
    return () => {
      last = false;
      run.stop();
    };
  }, [id, still, box, ownHeight]);
  return (
    <div ref={box} className={styles.caption}>
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.div
          key={id}
          ref={hold}
          className={styles.words}
          initial={still ? false : { opacity: 0, y: page.in.y, filter: `blur(${String(page.out.blur)}px)` }}
          animate={{ opacity: 1, y: 0, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
          exit={
            still
              ? { opacity: 0, transition: { duration: 0 } }
              : {
                  opacity: 0,
                  y: page.out.y,
                  filter: `blur(${String(page.out.blur)}px)`,
                  transition: { duration: page.out.duration, ease: page.out.ease },
                }
          }
          transition={{ duration: page.in.duration, ease: page.in.ease }}
        >
          {title !== undefined ? <span className={styles.title}>{title}</span> : null}
          {note !== undefined ? <span className={styles.note}>{note}</span> : null}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

/** While Play rests on a step its bar fills up; full, it goes on. It waits while the reader cannot see the block. */
function usePlay(options: {
  root: RefObject<HTMLElement | null>;
  bar: RefObject<HTMLElement | null>;
  playing: boolean;
  /** Null while the code moves. */
  step: string | null;
  still: boolean;
  onRested: () => void;
}): void {
  const { root, bar, playing, step, still } = options;
  const rested = useRef(options.onRested);
  useLayoutEffect(() => {
    rested.current = options.onRested;
  });
  useEffect(() => {
    const node = root.current;
    const fillNode = bar.current;
    if (!playing || step === null || node === null || fillNode === null) return;
    const from = still ? 'scaleX(1)' : 'scaleX(0)';
    const run = fillNode.animate([{ transform: from }, { transform: 'scaleX(1)' }], {
      duration: rest * 1000,
      fill: 'both',
    });
    run.onfinish = () => rested.current();
    let seen = true;
    const follow = (): void => {
      if (run.playState === 'finished') return;
      if (seen && !document.hidden) run.play();
      else run.pause();
    };
    const observer = new IntersectionObserver((entries) => {
      const last = entries.at(-1);
      seen = last === undefined || (last.isIntersecting && last.intersectionRect.height > 0);
      follow();
    });
    observer.observe(node);
    document.addEventListener('visibilitychange', follow);
    return () => {
      observer.disconnect();
      document.removeEventListener('visibilitychange', follow);
      run.onfinish = null;
      // It fades out from where it is.
      if (fillNode.getClientRects().length > 0) run.commitStyles();
      run.cancel();
    };
  }, [root, bar, playing, step, still]);
}
