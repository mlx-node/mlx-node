import { ArrowUpRight, AudioLines, Check, CircleAlert, Mic, Settings2, TriangleAlert, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import {
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useReducer,
  useRef,
  useState,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
} from 'react';

import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { RecordingBar } from '../../components/arc-x/recording-bar/recording-bar';
import { StageSwap } from '../../components/arc-x/stage-swap/stage-swap';
import { OWN_HEIGHT } from '../../components/arc-x/stage-swap/use-own-height';
import { Button } from '../../components/arc/button/button';
import { motionTokens } from '../../components/arc/motion-tokens';
import { ScrollArea } from '../../components/arc/scroll-area/scroll-area';
import SegmentedControl from '../../components/arc/segmented-control/segmented-control';
import { Select } from '../../components/arc/select/select';
import { Switch } from '../../components/arc/switch/switch';
import { Textarea } from '../../components/arc/textarea/textarea';
import { useNow } from '../../components/wait-clock';
import { DashboardApiError, getJson, mutate } from '../../lib/api';
import { CHAT, fill } from '../../lib/chat-strings';
import { hostOs } from '../../lib/platform';
import { hasNonWhitespace } from '../../lib/text-scan';
import {
  isVoiceTask,
  updateVoicePrefs,
  useVoicePrefs,
  VOICE_LANGUAGES,
  VOICE_RULES_MAX,
  VOICE_TERMS_MAX,
  voiceLanguageName,
  type VoicePrefs,
  type VoiceTask,
} from '../../lib/voice-prefs';
import { onWindowHidden } from '../../lib/window-hidden';
import { CLIP_SECONDS, MicError, recordClip, type Capture } from './dictation-audio';
import { follow, originOf, place, type DraftView, type Origin, type Placement, type Scope } from './dictation-target';
import styles from './dictation.module.css';

const copy = CHAT.voice;
const INSTANT = { duration: 0 } as const;

const TASKS: ReadonlyArray<{ value: VoiceTask; label: string }> = [
  { value: 'transcribe', label: copy.dictate },
  { value: 'translate', label: copy.translate },
  { value: 'rewrite', label: copy.rewrite },
];
const LANGUAGES = VOICE_LANGUAGES.map((value) => ({ value, label: voiceLanguageName(value) }));
const GUIDE = 'https://github.com/mlx-node/mlx-node/blob/main/packages/desktop/README.md#voice-input-in-chat-and-work';

/** A slow model that still works must not lose the recording: only Cancel, × or a real failure ends a request. */
const REQUEST_TIMEOUT_MS = 24 * 60 * 60 * 1000;
const SHORT_MS = 400;
/** One press of Escape never deletes this much speech. */
const LONG_MS = 10_000;
/** How long the next press of Escape counts as the second one. */
const AGAIN_MS = 5000;
/** The clock takes the warning tone for the last seconds of a clip. */
const ENDING_MS = (CLIP_SECONDS - 10) * 1000;

type Warning = keyof typeof copy.warnings;
type Stage = 'start' | 'recording' | 'working' | 'failed' | 'result';
type Step = 'speech' | 'text';

/** Later steps come in from the right, earlier ones from the left. */
const ORDER: Readonly<Record<Stage | 'settings', number>> = {
  settings: -1,
  start: 0,
  recording: 1,
  working: 2,
  failed: 3,
  result: 4,
};

/** What is asked for, fixed when the recording ends or a button is pressed. */
interface Job {
  task: VoiceTask;
  model: string | null;
  spoken: boolean;
  /** The words written in the draft or the instruction; '' until speech is recognized. */
  text: string;
  /** What Rewrite changes. */
  selection: string;
  scope: Scope;
  targetLanguage: string;
  /** The microphone stopped by itself, so the clip may miss words. */
  cut: boolean;
  /** Too much speech for one press of Escape. */
  long: boolean;
}

interface Note {
  tone: 'neutral' | 'danger';
  text: string;
}

interface Failure {
  text: string;
  /** The same request can end another way. */
  again: boolean;
}

interface Result {
  text: string;
  warnings: Warning[];
  scope: Scope;
}

/** What the button around the panel may ask of it. */
export interface PanelControl {
  /** The panel holds a recording or words: only Cancel, Back, × and Escape may drop them. */
  held: boolean;
  /** An instruction is written: a press or a focus outside must not close the panel. */
  typed: boolean;
  /** Ends a recording. In the other steps the panel takes the focus, which may be in the draft. */
  finish: () => void;
  /** One step back, as Cancel and Back do. False: there is none, and Escape closes the panel. */
  escape: (event: KeyboardEvent) => boolean;
  /** Lets go of the microphone and of every request. */
  stop: () => void;
}

/** The speech models of the last look, so the next recording starts at once. */
let knownModels: string[] | null = null;

function micText(error: unknown): string {
  const problem = error instanceof MicError ? error.problem : 'failed';
  return fill(copy.mic[problem], { place: copy.micAccess[hostOs()] });
}

function isWarning(code: string): code is Warning {
  return code in copy.warnings;
}

function workingText(job: Job, step: Step): string {
  if (step === 'speech') return copy.recognizing;
  if (job.task === 'translate') {
    return fill(copy.translating, { language: voiceLanguageName(job.targetLanguage) });
  }
  if (job.task === 'transcribe') return copy.cleaning;
  return job.selection === '' ? copy.writing : copy.rewriting;
}

/** The panel itself takes the focus where no control should: it must never fall to the page. */
function panelOf(node: HTMLElement | null): HTMLElement | null {
  return node?.closest<HTMLElement>('[role="dialog"]') ?? null;
}

/** The user writes in a text box outside the panel, such as the draft. */
function writesOutside(panel: HTMLElement | null): boolean {
  const at = document.activeElement;
  return at?.matches('input, textarea, [contenteditable="true"]') === true && panel?.contains(at) !== true;
}

/** A step can come in by itself while the user writes in the draft: the next letters must stay there. */
function focusOn(node: HTMLElement | null): void {
  if (!writesOutside(panelOf(node))) node?.focus({ preventScroll: true });
}

/** The second click of a double click lands on the step that came in, and must not press a button there. */
function once(press: () => void): (event: MouseEvent) => void {
  return (event) => {
    if (event.detail < 2) press();
  };
}

/** A part that opens and closes its own height. */
function Fold({ open, children }: { open: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const closed = { height: 0, opacity: 0 };
  return (
    <AnimatePresence initial={false}>
      {open ? (
        <motion.div
          key="fold"
          className={styles.fold}
          initial={still ? false : closed}
          animate={{ height: 'auto', opacity: 1 }}
          exit={{ ...closed, transition: still ? INSTANT : motionTokens.spring.smooth }}
          transition={still ? INSTANT : motionTokens.spring.smooth}
        >
          <div className={styles.folded}>{children}</div>
        </motion.div>
      ) : null}
    </AnimatePresence>
  );
}

/** Only words that scroll are a stop for Tab. */
function tabStop(node: HTMLElement | null): void {
  if (node !== null) node.tabIndex = node.scrollHeight > node.clientHeight ? 0 : -1;
}

/** Words the panel works on. A long text scrolls. */
function Excerpt({ label, text }: { label: string; text: string }): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.div
      className={styles.excerpt}
      initial={still ? false : { opacity: 0, y: motionX.reveal.rise }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] }}
    >
      <span className={styles.excerptLabel}>{label}</span>
      <ScrollArea maxHeight="7.5lh" fade={20} label={label} viewportRef={tabStop}>
        <p className={styles.excerptText} dir="auto">
          {text}
        </p>
      </ScrollArea>
    </motion.div>
  );
}

/** A danger line speaks for itself; the panel's live region says the others that matter. */
function NoteLine({ tone, children }: { tone: Note['tone'] | 'warning'; children: string }): ReactElement {
  const Icon = tone === 'danger' ? CircleAlert : TriangleAlert;
  return (
    <p className={styles.note} data-tone={tone} role={tone === 'danger' ? 'alert' : undefined}>
      {tone === 'neutral' ? null : <Icon size={14} strokeWidth={1.75} aria-hidden="true" />}
      <span>{children}</span>
    </p>
  );
}

function StartStage({
  task,
  view,
  model,
  instruction,
  onInstruction,
  asr,
  models,
  note,
  onRecord,
  onText,
}: {
  task: VoiceTask;
  view: DraftView;
  model: string | null;
  instruction: string;
  onInstruction: (text: string) => void;
  asr: string | undefined;
  models: string[] | null;
  note: Note | null;
  onRecord: () => void;
  onText: () => void;
}): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  const record = useRef<HTMLButtonElement>(null);
  const run = useRef<HTMLButtonElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);
  const selected = view.start !== view.end;
  const source = selected ? view.value.slice(view.start, view.end) : view.value;
  const written = hasNonWhitespace(source);
  const rewriting = task === 'rewrite';
  const canText = model !== null && (rewriting || written);
  const canRecord = asr !== undefined || (models === null && note === null);
  // Speech comes first for Dictate; for the other tasks the words that are here do.
  const recordFirst = canRecord && (task === 'transcribe' || !canText);
  const label = rewriting
    ? written
      ? copy.rewrite
      : copy.write
    : task === 'translate'
      ? selected
        ? copy.translateSelection
        : copy.translateDraft
      : selected
        ? copy.cleanSelection
        : copy.cleanDraft;

  const came = useRef(false);
  useEffect(() => {
    // When the step comes in, and again when its button turns on: the user is on no other control then.
    const panel = panelOf(root.current);
    if (came.current && document.activeElement !== panel) return;
    came.current = true;
    const first = recordFirst ? record.current : (box.current ?? run.current);
    focusOn(first === null || first.disabled ? panel : first);
  }, [models]);

  const textButton = canText ? (
    <Button
      key="text"
      ref={run}
      type="button"
      size="sm"
      variant={recordFirst ? 'secondary' : 'primary'}
      disabled={rewriting && !hasNonWhitespace(instruction)}
      onClick={once(onText)}
    >
      {label}
    </Button>
  ) : null;
  const recordButton = canRecord ? (
    <Button
      key="record"
      ref={record}
      type="button"
      size="sm"
      variant={recordFirst ? 'primary' : 'secondary'}
      disabled={asr === undefined}
      onClick={once(onRecord)}
    >
      <Mic size={14} aria-hidden="true" />
      {copy.record}
    </Button>
  ) : null;

  return (
    <div ref={root} className={styles.stage}>
      {note === null ? null : <NoteLine tone={note.tone}>{note.text}</NoteLine>}
      {written ? <Excerpt label={selected ? copy.source : copy.draft} text={source} /> : null}
      {rewriting && model !== null ? (
        <Textarea
          ref={box}
          className={styles.field}
          dir="auto"
          label={copy.instruction}
          value={instruction}
          rows={2}
          placeholder={written ? copy.instructionHint : copy.generateHint}
          onChange={(event) => onInstruction(event.target.value)}
        />
      ) : null}
      {models?.length === 0 ? (
        <div className={styles.guide}>
          <NoteLine tone="neutral">{copy.missing}</NoteLine>
          <ButtonLink href={GUIDE} size="sm" variant="ghost">
            {copy.missingGuide}
            <ArrowUpRight size={14} strokeWidth={1.75} aria-hidden="true" />
          </ButtonLink>
        </div>
      ) : model === null && asr !== undefined ? (
        <NoteLine tone="neutral">{copy.speechOnly}</NoteLine>
      ) : null}
      {textButton === null && recordButton === null ? null : (
        <div className={styles.actions}>{recordFirst ? [textButton, recordButton] : [recordButton, textButton]}</div>
      )}
      <p className={styles.caption}>{copy.local}</p>
    </div>
  );
}

function RecordingStage({
  capture,
  rewriting,
  again,
  onCancel,
}: {
  capture: Capture | null;
  rewriting: boolean;
  /** What a second press of Escape does, while it counts. */
  again: string | null;
  onCancel: () => void;
}): ReactElement {
  const finish = useRef<HTMLButtonElement>(null);
  const now = useNow(capture !== null);
  const elapsed = capture === null ? 0 : Math.max(0, now - capture.startedAt);
  useEffect(() => focusOn(finish.current), []);
  return (
    <div className={styles.stage}>
      <RecordingBar
        level={capture?.level ?? null}
        elapsed={elapsed}
        ending={elapsed >= ENDING_MS}
        cancelLabel={copy.cancel}
        finishLabel={copy.finish}
        finishRef={finish}
        onCancel={onCancel}
        onFinish={() => capture?.finish()}
      />
      <p
        className={styles.caption}
        data-late={capture === null ? '' : undefined}
        data-again={again === null ? undefined : ''}
      >
        {again ?? (capture === null ? copy.starting : rewriting ? copy.speakInstruction : copy.speak)}
      </p>
    </div>
  );
}

function WorkingStage({
  text,
  excerpt,
  onCancel,
}: {
  text: string;
  excerpt: { label: string; text: string } | null;
  onCancel: () => void;
}): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  // Not Cancel: the Enter that pressed Finish, still held down, would press it and drop the recording.
  useEffect(() => focusOn(panelOf(root.current)), []);
  return (
    <div ref={root} className={styles.stage}>
      {excerpt === null ? null : <Excerpt {...excerpt} />}
      <div className={styles.actions}>
        <span className={styles.status}>
          <LiveLabel active>{text}</LiveLabel>
        </span>
        <Button type="button" size="sm" variant="ghost" onClick={once(onCancel)}>
          {copy.cancel}
        </Button>
      </div>
    </div>
  );
}

function FailedStage({
  failure,
  words,
  onAgain,
  onOriginal,
  onRecord,
  onBack,
}: {
  failure: Failure;
  words: string | null;
  onAgain: () => void;
  onOriginal: () => void;
  /** Null: the words were written, not said. */
  onRecord: (() => void) | null;
  onBack: () => void;
}): ReactElement {
  const primary = useRef<HTMLButtonElement>(null);
  useEffect(() => focusOn(primary.current), []);
  return (
    <div className={styles.stage}>
      {words === null ? null : <Excerpt label={copy.said} text={words} />}
      <NoteLine tone="danger">{failure.text}</NoteLine>
      <div className={styles.actions}>
        {onRecord === null ? (
          <Button type="button" size="sm" variant="ghost" onClick={onBack}>
            {copy.back}
          </Button>
        ) : failure.again ? (
          <Button type="button" size="sm" variant="ghost" onClick={onRecord}>
            {copy.recordAgain}
          </Button>
        ) : null}
        {words === null ? null : (
          <Button type="button" size="sm" variant="secondary" onClick={onOriginal}>
            {copy.original}
          </Button>
        )}
        {failure.again || onRecord === null ? (
          <Button ref={primary} type="button" size="sm" onClick={onAgain}>
            {copy.tryAgain}
          </Button>
        ) : (
          <Button ref={primary} type="button" size="sm" onClick={onRecord}>
            <Mic size={14} aria-hidden="true" />
            {copy.recordAgain}
          </Button>
        )}
      </div>
    </div>
  );
}

function ResultStage({
  result,
  placement,
  onText,
  onBack,
  onApply,
}: {
  result: Result;
  placement: Placement;
  onText: (text: string) => void;
  onBack: () => void;
  onApply: () => void;
}): ReactElement {
  const box = useRef<HTMLTextAreaElement>(null);
  const [edited, setEdited] = useState(false);
  useEffect(() => {
    const node = box.current;
    focusOn(node);
    node?.setSelectionRange(node.value.length, node.value.length);
  }, []);
  return (
    // Once the user types, the box grows with the text and the panel follows it without a spring.
    <div className={styles.stage} {...(edited ? { [OWN_HEIGHT]: '' } : {})}>
      <Textarea
        ref={box}
        className={styles.review}
        dir="auto"
        label={copy.result}
        value={result.text}
        onChange={(event) => {
          setEdited(true);
          onText(event.target.value);
        }}
      />
      {result.warnings.map((code) => (
        <NoteLine key={code} tone="warning">
          {copy.warnings[code]}
        </NoteLine>
      ))}
      {placement.moved ? <NoteLine tone="neutral">{copy.moved}</NoteLine> : null}
      <div className={styles.actions}>
        <Button type="button" size="sm" variant="ghost" onClick={onBack}>
          {copy.back}
        </Button>
        <Button type="button" size="sm" disabled={!hasNonWhitespace(result.text)} onClick={onApply}>
          <Check size={14} aria-hidden="true" />
          {placement.scope === 'insert'
            ? copy.insert
            : placement.scope === 'selection'
              ? copy.replace
              : copy.replaceDraft}
        </Button>
      </div>
    </div>
  );
}

function SettingsStage({
  prefs,
  models,
  asr,
  onDone,
}: {
  prefs: VoicePrefs;
  models: string[];
  asr: string | undefined;
  onDone: () => void;
}): ReactElement {
  const first = useRef<HTMLButtonElement>(null);
  useEffect(() => focusOn(first.current), []);
  const { task, rules } = prefs;
  const label = TASKS.find((item) => item.value === task)?.label ?? '';
  return (
    <div className={styles.stage}>
      <Select
        ref={first}
        label={copy.mainLanguage}
        value={prefs.mainLanguage}
        options={LANGUAGES}
        onValueChange={(mainLanguage) => updateVoicePrefs({ mainLanguage })}
      />
      {models.length > 1 ? (
        <Select
          label={copy.model}
          options={models.map((value) => ({ value, label: value }))}
          value={asr}
          onValueChange={(next) => updateVoicePrefs({ asr: next })}
        />
      ) : null}
      <Textarea
        className={styles.field}
        label={copy.terms}
        placeholder={copy.termHint}
        rows={2}
        maxLength={VOICE_TERMS_MAX}
        value={prefs.terms}
        onChange={(event) => updateVoicePrefs({ terms: event.target.value })}
      />
      <Textarea
        className={styles.field}
        label={fill(copy.rules, { task: label })}
        placeholder={copy.rulesHint}
        rows={2}
        maxLength={VOICE_RULES_MAX}
        value={rules[task]}
        onChange={(event) => updateVoicePrefs({ rules: { ...rules, [task]: event.target.value } })}
      />
      {task === 'transcribe' ? (
        <Switch
          label={copy.structure}
          checked={prefs.organize}
          onCheckedChange={(organize) => updateVoicePrefs({ organize })}
        />
      ) : null}
      <div className={styles.actions}>
        <Button type="button" size="sm" onClick={onDone}>
          {copy.done}
        </Button>
      </div>
    </div>
  );
}

export interface VoicePanelProps {
  control: RefObject<PanelControl | null>;
  model: string | null;
  /** The draft and its selection now. The owner renders the panel again when the draft changes. */
  view: () => DraftView;
  onApply: (placement: Placement) => void;
  onClose: () => void;
}

/** One voice input from the press of the microphone to the text in the draft. */
export function VoicePanel({ control, model, view, onApply, onClose }: VoicePanelProps): ReactElement {
  const prefs = useVoicePrefs();
  const task = model === null ? 'transcribe' : prefs.task;
  // Tap, speak, tap: with nothing selected the recording starts by itself, unless the last task needs a text model.
  const [direct] = useState(() => {
    const { start, end } = view();
    return start === end && (model !== null || prefs.task === 'transcribe') && knownModels?.length !== 0;
  });
  const [stage, setStage] = useState<Stage>(direct ? 'recording' : 'start');
  const [settings, setSettings] = useState(false);
  /** Escape was pressed where it would delete much: the next press does it. */
  const [warned, setWarned] = useState(false);
  const [models, setModels] = useState(knownModels);
  const [note, setNote] = useState<Note | null>(null);
  const [instruction, setInstruction] = useState('');
  const [capture, setCapture] = useState<Capture | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [step, setStep] = useState<Step>('speech');
  const [words, setWords] = useState<string | null>(null);
  const [failure, setFailure] = useState<Failure | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  /** The words of the job in the draft of now. */
  const [origin, setOrigin] = useState<Origin | null>(null);
  /** What went into the draft; the panel shows it while it fades out. */
  const [applied, setApplied] = useState<Placement | null>(null);
  /** The words selected when Record was pressed. A click into the draft while the user speaks does not change them. */
  const marked = useRef<string | null>(null);
  /** The recording and its words outlive a failed step: Try again repeats only that step. */
  const clip = useRef<string | null>(null);
  const said = useRef<string | null>(null);
  const operation = useRef<AbortController | null>(null);
  const head = useRef<HTMLDivElement>(null);
  const asr = models?.includes(prefs.asr) === true ? prefs.asr : models?.[0];

  const live = useRef({ model, task, prefs, asr, view });
  useLayoutEffect(() => {
    live.current = { model, task, prefs, asr, view };
  });

  const stop = (): void => {
    operation.current?.abort();
    operation.current = null;
    clip.current = null;
    said.current = null;
  };
  /** A new operation. The one before it is over. */
  const begin = (): AbortSignal => {
    operation.current?.abort();
    operation.current = new AbortController();
    return operation.current.signal;
  };
  const toStart = (next: Note | null): void => {
    stop();
    setCapture(null);
    setNote(next);
    setStage('start');
  };

  const show = (made: Job, text: string, warnings: Warning[], scope: Scope): void => {
    setResult({ text, warnings: made.cut ? ['cut', ...warnings] : warnings, scope });
    setStage('result');
  };

  /** From the clip or the written words to the result. A step that is done is not done again. */
  const work = async (made: Job, signal: AbortSignal): Promise<void> => {
    try {
      const options = { signal, timeoutMs: REQUEST_TIMEOUT_MS, keepsCache: true };
      const { terms, mainLanguage, organize, rules } = live.current.prefs;
      if (made.spoken && said.current === null) {
        setStep('speech');
        const heard = await mutate<{ text: string }>(
          'POST',
          '/dictation/transcribe',
          { asr: live.current.asr, wav: clip.current, mainLanguage, terms },
          options,
        );
        signal.throwIfAborted();
        said.current = heard.text;
        setWords(heard.text);
      }
      const text = made.spoken ? (said.current ?? '') : made.text;
      if (made.model === null) return show(made, text, [], made.scope);
      setStep('text');
      const answer = await mutate<{ text: string; warnings: string[] }>(
        'POST',
        '/dictation',
        {
          task: made.task,
          model: made.model,
          text,
          spoken: made.spoken,
          selection: made.task === 'rewrite' ? made.selection : undefined,
          targetLanguage: made.task === 'translate' ? made.targetLanguage : undefined,
          mainLanguage,
          structure: organize,
          terms,
          rules: rules[made.task],
        },
        options,
      );
      signal.throwIfAborted();
      show(made, answer.text, answer.warnings.filter(isWarning), made.scope);
    } catch (error) {
      if (signal.aborted) return;
      const known = error instanceof DashboardApiError;
      setFailure({
        text: known ? error.message : copy.failure,
        // Another speech model may read a clip that this one could not, but not a silent one.
        again: !(known && error.reason === 'silent-clip'),
      });
      setStage('failed');
    }
  };

  const jobFor = (spoken: boolean, cut = false, long = false): Job => {
    const { model: writer, task: wanted, prefs: chosen, view: read } = live.current;
    const now = read();
    const held = spoken ? marked.current : null;
    // Speech goes in at the caret, so words selected only while the user speaks are for an instruction.
    const selected = held !== null || (now.start !== now.end && (!spoken || wanted === 'rewrite'));
    const source = held ?? (selected ? now.value.slice(now.start, now.end) : now.value);
    if (held === null) setOrigin(originOf(now));
    const over: Scope = selected ? 'selection' : hasNonWhitespace(source) ? 'draft' : 'insert';
    return {
      task: wanted,
      model: writer,
      spoken,
      text: spoken ? '' : wanted === 'rewrite' ? instruction : source,
      selection: source,
      scope: spoken && wanted !== 'rewrite' && !selected ? 'insert' : over,
      targetLanguage: chosen.targetLanguage,
      cut,
      long,
    };
  };

  const run = (made: Job, signal: AbortSignal): Promise<void> => {
    setJob(made);
    setFailure(null);
    setStage('working');
    return work(made, signal);
  };

  const record = async (): Promise<void> => {
    stop();
    const signal = begin();
    const at = live.current.view();
    marked.current = at.start === at.end ? null : at.value.slice(at.start, at.end);
    setOrigin(marked.current === null ? null : originOf(at));
    setNote(null);
    setWords(null);
    setCapture(null);
    setStage('recording');
    const ended: { job: Job | null } = { job: null };
    let startedAt = 0;
    try {
      const wav = await recordClip(signal, {
        onStart: (started) => {
          startedAt = started.startedAt;
          setCapture(started);
        },
        onEnd: (cut) => {
          const lasted = Date.now() - startedAt;
          ended.job = jobFor(true, cut, lasted >= LONG_MS);
          // A recording this short may be empty, and then the panel goes back at once.
          if (lasted < SHORT_MS) return;
          setJob(ended.job);
          setStep('speech');
          setStage('working');
        },
      });
      if (wav === null || ended.job === null) return toStart({ tone: 'neutral', text: copy.nothing });
      clip.current = wav;
      await run(ended.job, signal);
    } catch (error) {
      if (!signal.aborted) toStart({ tone: 'danger', text: micText(error) });
    }
  };

  useEffect(() => {
    // Until the speech models are known the bar waits, and Cancel must stop it from starting later.
    const waiting = direct && knownModels === null ? begin() : null;
    if (direct && waiting === null) void record();
    const controller = new AbortController();
    getJson<{ models: string[] }>('/dictation/models', { signal: controller.signal }).then(
      (data) => {
        if (controller.signal.aborted) return;
        knownModels = data.models;
        setModels(data.models);
        if (waiting === null || waiting.aborted) return;
        if (data.models.length > 0) void record();
        else toStart(null);
      },
      (error: unknown) => {
        if (controller.signal.aborted) return;
        knownModels = null;
        const lost: Note = { tone: 'danger', text: error instanceof DashboardApiError ? error.message : copy.failure };
        if (waiting !== null && !waiting.aborted) toStart(lost);
        // A recording that runs goes on: Finish says what is wrong and keeps the clip.
        else setNote(lost);
      },
    );
    return () => {
      controller.abort();
      stop();
    };
  }, []);

  // The first step shows the selected words, and the user may select others while an instruction keeps it open.
  const [, look] = useReducer((n: number) => n + 1, 0);
  const starting = stage === 'start';
  useEffect(() => {
    if (!starting) return;
    document.addEventListener('selectionchange', look);
    return () => document.removeEventListener('selectionchange', look);
  }, [starting]);

  // A speech model added while a clip waits for one is in the list then.
  useEffect(() => {
    if (!settings) return;
    const controller = new AbortController();
    getJson<{ models: string[] }>('/dictation/models', { signal: controller.signal }).then(
      (data) => {
        if (controller.signal.aborted) return;
        knownModels = data.models;
        setModels(data.models);
      },
      () => undefined,
    );
    return () => controller.abort();
  }, [settings]);

  const recording = stage === 'recording';
  const escape = (event: KeyboardEvent): boolean => {
    // A held key, a word of an input method, or a key for the box the user writes in.
    if (event.repeat || event.isComposing || event.keyCode === 229 || writesOutside(panelOf(head.current))) return true;
    if (settings) {
      setSettings(false);
      return true;
    }
    if (stage === 'start') return false;
    const much = recording
      ? capture !== null && Date.now() - capture.startedAt >= LONG_MS
      : stage === 'result' || job?.long === true;
    if (much && !warned) setWarned(true);
    else toStart(null);
    return true;
  };
  useEffect(() => {
    if (!warned) return;
    const timer = setTimeout(() => setWarned(false), AGAIN_MS);
    return () => clearTimeout(timer);
  }, [warned]);

  useLayoutEffect(() => {
    control.current = {
      held: stage !== 'start',
      typed: hasNonWhitespace(instruction),
      finish: () => (recording ? capture?.finish() : focusOn(panelOf(head.current))),
      escape,
      stop,
    };
    return () => {
      control.current = null;
    };
  });

  // Nobody sees the panel now: the microphone must not stay on.
  const onHidden = useEffectEvent(() => {
    if (!recording) return;
    if (capture === null) toStart(null);
    else capture.finish();
  });
  useEffect(() => onWindowHidden(() => onHidden()), []);

  const now = view();
  const followed = origin === null ? null : follow(origin, now);
  if (followed !== origin) setOrigin(followed);
  const placement =
    applied ?? (result === null || followed === null ? null : place(result.text, result.scope, followed, now));
  const shown = settings ? 'settings' : stage;
  // A step that comes back gets a new pane also while its old one still leaves, so it takes the focus and its height.
  const [turn, setTurn] = useState({ shown, count: 0 });
  if (turn.shown !== shown) {
    setTurn({ shown, count: turn.count + 1 });
    setWarned(false);
  }
  const choosing = !settings && model !== null && (stage === 'start' || recording);

  const again = !warned ? null : stage === 'result' ? copy.again.text : copy.again.recording;

  const status =
    again ??
    (recording && capture !== null
      ? copy.speak
      : stage === 'working' && job !== null
        ? workingText(job, step)
        : stage === 'result'
          ? copy.ready
          : stage === 'start' && note?.tone === 'neutral'
            ? note.text
            : '');

  const body = (): ReactNode => {
    if (settings) {
      return <SettingsStage prefs={prefs} models={models ?? []} asr={asr} onDone={() => setSettings(false)} />;
    }
    if (recording) {
      return (
        <RecordingStage capture={capture} rewriting={task === 'rewrite'} again={again} onCancel={() => toStart(null)} />
      );
    }
    if (stage === 'working' && job !== null) {
      const excerpt = job.spoken
        ? words === null
          ? null
          : { label: copy.said, text: words }
        : {
            label: job.task === 'rewrite' ? copy.instruction : job.scope === 'selection' ? copy.source : copy.draft,
            text: job.text,
          };
      return <WorkingStage text={workingText(job, step)} excerpt={excerpt} onCancel={() => toStart(null)} />;
    }
    if (stage === 'failed' && job !== null && failure !== null) {
      return (
        <FailedStage
          failure={failure}
          words={words}
          // The model may be the reason, and the composer may have another one by now.
          onAgain={() => void run({ ...job, model: live.current.model ?? job.model }, begin())}
          // An instruction is not the text it asks for, so it never replaces the draft.
          onOriginal={() => show(job, words ?? '', [], job.task === 'rewrite' ? 'insert' : job.scope)}
          onRecord={job.spoken ? () => void record() : null}
          onBack={() => toStart(null)}
        />
      );
    }
    if (stage === 'result' && result !== null && followed !== null && placement !== null) {
      return (
        <ResultStage
          result={result}
          placement={placement}
          onText={(text) => setResult({ ...result, text })}
          onBack={() => toStart(null)}
          onApply={() => {
            const last = place(result.text, result.scope, followed, view());
            setApplied(last);
            onApply(last);
          }}
        />
      );
    }
    return (
      <StartStage
        task={task}
        view={now}
        model={model}
        instruction={instruction}
        onInstruction={setInstruction}
        asr={asr}
        models={models}
        note={note}
        onRecord={() => void record()}
        onText={() => {
          setWords(null);
          void run(jobFor(false), begin());
        }}
      />
    );
  };

  return (
    <>
      <div ref={head} className={styles.head}>
        <AudioLines size={16} strokeWidth={1.75} aria-hidden="true" />
        <h2 className={styles.title}>{settings ? copy.settings : copy.label}</h2>
        {!settings && (stage === 'start' || stage === 'failed') ? (
          <IconButton
            label={copy.settings}
            icon={<Settings2 size={16} strokeWidth={1.75} aria-hidden="true" />}
            onClick={() => setSettings(true)}
          />
        ) : null}
        <IconButton label={copy.close} icon={<X size={16} strokeWidth={1.75} aria-hidden="true" />} onClick={onClose} />
      </div>
      <Fold open={choosing}>
        <SegmentedControl
          className={styles.tasks}
          label={copy.task}
          options={[...TASKS]}
          value={task}
          onValueChange={(next) => {
            if (isVoiceTask(next)) updateVoicePrefs({ task: next });
          }}
        />
        <Fold open={task === 'translate'}>
          <Select
            label={copy.language}
            options={LANGUAGES}
            value={prefs.targetLanguage}
            onValueChange={(targetLanguage) => updateVoicePrefs({ targetLanguage })}
          />
        </Fold>
      </Fold>
      <StageSwap stage={`${shown}:${turn.count}`} order={ORDER[shown]}>
        {body()}
      </StageSwap>
      <Fold open={again !== null && !recording}>
        <p className={styles.caption} data-again="">
          {again}
        </p>
      </Fold>
      <span role="status" className={styles.srOnly}>
        {status}
      </span>
    </>
  );
}
