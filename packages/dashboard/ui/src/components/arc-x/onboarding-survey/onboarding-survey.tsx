// Adapted from the Arc Pro component onboarding-survey (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import {
  AlignLeft,
  Bell,
  Check,
  ChevronLeft,
  CircleAlert,
  CornerDownLeft,
  Eye,
  Heart,
  ListTodo,
  Minus,
  Newspaper,
  Search,
} from 'lucide-react';
import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import {
  useEffect,
  useEffectEvent,
  useId,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
  type Ref,
} from 'react';

import { Button } from '../../arc/button/button';
import { Input } from '../../arc/input/input';
import { Select } from '../../arc/select/select';
import { Switch } from '../../arc/switch/switch';
import { TimePicker } from '../../arc/time-picker/time-picker';
import { AutoHeight } from '../agent-plan/auto-height';
import { Swap } from '../connector-list/connector-list';
import { Kbd } from '../kbd/kbd';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './onboarding-survey.module.css';

export const ONBOARDING_WANTS = ['remind', 'watch', 'brief', 'research', 'plan'] as const;
export type OnboardingWant = (typeof ONBOARDING_WANTS)[number];
export const ONBOARDING_STYLES = ['short', 'warm', 'thorough'] as const;
export type OnboardingStyle = (typeof ONBOARDING_STYLES)[number];

export const ONBOARDING_STEPS = ['name', 'wants', 'style', 'times', 'consent'] as const;
export type OnboardingStep = (typeof ONBOARDING_STEPS)[number];

export interface OnboardingAnswers {
  /** Empty: no name. */
  userName: string;
  /** A language tag; null: the computer's. */
  language: string | null;
  wants: OnboardingWant[];
  style: OnboardingStyle;
  /** 24-hour `HH:MM` in the user's zone. */
  brief: { on: boolean; time: string };
  quiet: { on: boolean; from: string; to: string };
  /** The app starts at login. Left out: nobody chose, so it stays as it is. */
  login?: boolean;
  learn: boolean;
}

/** How far the questions are. */
export interface OnboardingProgress {
  step: OnboardingStep;
  answers: OnboardingAnswers;
}

export interface OnboardingOptionWords {
  label: string;
  description: string;
}

export interface OnboardingSurveyWords {
  /** The card's name. */
  label: string;
  step: (index: number, count: number) => string;
  skip: string;
  back: string;
  next: string;
  finish: string;
  tryAgain: string;
  name: {
    title: string;
    description: string;
    label: string;
    placeholder: string;
    language: string;
    /** What the language counts for. */
    languageNote: string;
    /** The choice for null. */
    computerLanguage: string;
  };
  wants: { title: string; description: string; options: Record<OnboardingWant, OnboardingOptionWords> };
  style: { title: string; description: string; options: Record<OnboardingStyle, OnboardingOptionWords> };
  times: {
    title: string;
    description: string;
    brief: string;
    briefNote: string;
    briefAt: string;
    quiet: string;
    quietNote: string;
    from: string;
    to: string;
    login: string;
    loginNote: string;
  };
  consent: {
    title: string;
    description: string;
    /** On this question Skip is a no, whatever its switch shows. */
    skip: string;
    learn: string;
    learnNote: string;
    points: readonly string[];
    /** What does go out. */
    note: string;
    place: string;
  };
}

export const ONBOARDING_SURVEY_WORDS: OnboardingSurveyWords = {
  label: 'First questions',
  step: (index, count) => `Question ${index} of ${count}`,
  skip: 'Skip',
  back: 'Back',
  next: 'Continue',
  finish: 'Start',
  tryAgain: 'Try again',
  name: {
    title: 'What should I call you?',
    description: 'You can leave this empty.',
    label: 'Your name',
    placeholder: 'Name',
    language: 'Language of messages',
    languageNote:
      'For what I write by myself. An answer is in the language you write in. Short lines of the app are in English.',
    computerLanguage: 'Same as this computer',
  },
  wants: {
    title: 'What can I help with?',
    description: 'Pick any. This only chooses the first ideas you see.',
    options: {
      remind: { label: 'Remind', description: 'Things to do, at the right time' },
      watch: { label: 'Watch', description: 'A page, a topic or a folder that changes' },
      brief: { label: 'Brief', description: 'What matters today, once a day' },
      research: { label: 'Look up', description: 'A question, with its sources' },
      plan: { label: 'Plan', description: 'A trip, a week or a project' },
    },
  },
  style: {
    title: 'How should I write?',
    description: 'You can change this at any time.',
    options: {
      short: { label: 'Short', description: 'The answer first, few words' },
      warm: { label: 'Warm', description: 'Friendly, like a person you know' },
      thorough: { label: 'Thorough', description: 'With reasons and details' },
    },
  },
  times: {
    title: 'A brief in the morning?',
    description: 'And the hours when nothing should disturb you.',
    brief: 'Morning brief',
    briefNote: 'At most three points: what needs you and by when.',
    briefAt: 'At',
    quiet: 'Quiet hours',
    quietNote: 'Notifications wait. Reminders still come at their time.',
    from: 'From',
    to: 'to',
    login: 'Start Portato at login',
    loginNote: 'I work only while Portato runs. With this it is back after a restart.',
  },
  consent: {
    title: 'May I keep notes from what you type?',
    description: 'So you do not have to say things twice.',
    skip: 'Skip, keep no notes',
    learn: 'Keep notes from what I type',
    learnNote: 'You can turn this off at any time.',
    points: ['They stay on this computer.', 'You can read, change and delete each one.'],
    place: 'They are kept in',
    note: 'A web search sends its words to your search provider.',
  },
};

export interface OnboardingSurveyProps {
  /** Where each question starts, and what Skip goes back to. Skip on the last question never says yes to notes. */
  defaults: OnboardingAnswers;
  /** The folder of the notes, as the user knows it. */
  notesPlace: string;
  /** The questions, in order. Default: all five. One that is not asked keeps its default. */
  steps?: readonly OnboardingStep[];
  /** Adds the language of messages to the first question. */
  languages?: ReadonlyArray<{ value: string; label: string }>;
  /** Asks beside the times for the start at login, and says how it is now. Null: it cannot be set from here. */
  startsAtLogin?: boolean | null;
  /** The answers are on their way. */
  busy?: boolean;
  /** A full sentence when the answers did not arrive. */
  error?: string | null;
  /** Where it goes on: what `onProgress` told before the page went away. */
  start?: OnboardingProgress | null;
  /** Each answer and each step. */
  onProgress?: (progress: OnboardingProgress) => void;
  onFinish: (answers: OnboardingAnswers) => void;
  /** Longest name. Default 40. */
  nameLimit?: number;
  words?: Partial<OnboardingSurveyWords>;
}

const NAME_LIMIT = 40;
/** The Select has no empty value; no language tag is this word. */
const COMPUTER = 'computer';

const icon = { size: 16, strokeWidth: 1.75, 'aria-hidden': true } as const;
const WANT_ICONS: Record<OnboardingWant, ReactNode> = {
  remind: <Bell {...icon} />,
  watch: <Eye {...icon} />,
  brief: <Newspaper {...icon} />,
  research: <Search {...icon} />,
  plan: <ListTodo {...icon} />,
};
const STYLE_ICONS: Record<OnboardingStyle, ReactNode> = {
  short: <Minus {...icon} />,
  warm: <Heart {...icon} />,
  thorough: <AlignLeft {...icon} />,
};

/** One question. The old one leaves fast, the new one rises 2px; the leaving one is out of reach at once. */
function Step({
  ref,
  id,
  children,
}: {
  ref?: Ref<HTMLDivElement>;
  id: OnboardingStep;
  children: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  return (
    <motion.div
      ref={ref}
      className={styles.step}
      data-step={present ? id : undefined}
      aria-hidden={present ? undefined : true}
      inert={!present}
      initial={still ? { opacity: 0 } : { opacity: 0, y: motionX.swap.rise }}
      animate={{ opacity: 1, y: 0, transition: still ? { duration: 0 } : { ...motionX.swap.in, delay: 0.04 } }}
      exit={{ opacity: 0, transition: still ? { duration: 0 } : motionX.swap.out }}
    >
      {children}
    </motion.div>
  );
}

function Head({ id, title, description }: { id: string; title: string; description: string }): ReactElement {
  return (
    <div className={styles.head}>
      <h2 id={id} className={styles.title}>
        {title}
      </h2>
      <p className={styles.description}>{description}</p>
    </div>
  );
}

interface OptionProps {
  /** One of a set, or any of it. */
  kind: 'radio' | 'checkbox';
  index: number;
  isChecked: boolean;
  isTabStop: boolean;
  icon: ReactNode;
  words: OnboardingOptionWords;
  onPick: () => void;
}

/** An option card: its icon and number key on top, the words below. The key gives way to a check once it is picked. */
function Option({ kind, index, isChecked, isTabStop, icon: glyph, words, onPick }: OptionProps): ReactElement {
  const still = useStaticMotion();
  const key = String(index + 1);
  const pop = still ? { duration: 0 } : { ...motionX.spring.expand, opacity: { duration: motionX.swap.out.duration } };
  const small = still ? { opacity: 0 } : { opacity: 0, scale: 0.7 };
  return (
    <button
      type="button"
      role={kind}
      aria-checked={isChecked}
      aria-keyshortcuts={key}
      aria-label={words.label}
      aria-description={words.description}
      data-index={index}
      tabIndex={isTabStop ? 0 : -1}
      className={styles.option}
      onClick={onPick}
    >
      <span className={styles.optionIcon}>{glyph}</span>
      <span className={styles.optionKey} aria-hidden="true">
        <AnimatePresence initial={false}>
          {isChecked ? (
            <motion.span
              key="check"
              className={styles.layer}
              initial={small}
              animate={{ opacity: 1, scale: 1 }}
              exit={small}
              transition={pop}
            >
              <span className={styles.check}>
                <Check size={12} strokeWidth={2.5} />
              </span>
            </motion.span>
          ) : (
            <motion.span
              key="key"
              className={styles.layer}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: still ? 0 : motionX.swap.out.duration }}
            >
              <Kbd>{key}</Kbd>
            </motion.span>
          )}
        </AnimatePresence>
      </span>
      <span className={styles.optionLabel}>{words.label}</span>
      <span className={styles.optionDescription}>{words.description}</span>
    </button>
  );
}

/** A switch with its words, and what belongs to it while it is on. */
function SwitchRow({
  title,
  note,
  isOn,
  onChange,
  children,
}: {
  title: string;
  note: string;
  isOn: boolean;
  onChange: (on: boolean) => void;
  children?: ReactNode;
}): ReactElement {
  const id = useId();
  return (
    <div className={styles.switchRow}>
      <div className={styles.switchText}>
        <span id={`${id}-title`} className={styles.switchTitle}>
          {title}
        </span>
        <p id={`${id}-note`} className={styles.switchNote}>
          {note}
        </p>
      </div>
      <Switch
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-note`}
        checked={isOn}
        onCheckedChange={onChange}
      />
      {isOn && children !== undefined ? (
        <div className={styles.switchMore} role="group" aria-labelledby={`${id}-title`}>
          {children}
        </div>
      ) : null}
    </div>
  );
}

/** A time with its word beside it. */
function Time(props: { label: string; value: string; onChange: (value: string) => void }): ReactElement {
  return (
    <span className={styles.pair}>
      <span aria-hidden="true">{props.label}</span>
      <TimePicker className={styles.time} format="24h" {...props} />
    </span>
  );
}

function indexOfKey(key: string): number {
  return key.length === 1 && key >= '1' && key <= '9' ? Number(key) - 1 : -1;
}

/**
 * The first run: short questions on one card, each with an answer to start from. Number keys pick, Enter goes on,
 * Skip goes on with the answer it started from, Back goes back. The last button hands over all the answers at once.
 */
export function OnboardingSurvey({
  defaults,
  notesPlace,
  steps = ONBOARDING_STEPS,
  languages,
  startsAtLogin = null,
  busy = false,
  error = null,
  start = null,
  onProgress,
  onFinish,
  nameLimit = NAME_LIMIT,
  words: ownWords,
}: OnboardingSurveyProps): ReactElement {
  const words = { ...ONBOARDING_SURVEY_WORDS, ...ownWords };
  const still = useStaticMotion();
  const id = useId();
  const rootRef = useRef<HTMLElement>(null);
  const [index, setIndex] = useState(() => (start === null ? 0 : Math.max(0, steps.indexOf(start.step))));
  const [answers, setAnswers] = useState<OnboardingAnswers>(start?.answers ?? defaults);
  const [said, setSaid] = useState('');
  const step = steps[index]!;
  const last = index === steps.length - 1;
  const titleId = `${id}-${step}`;
  const errorId = `${id}-error`;

  const tellProgress = useEffectEvent((progress: OnboardingProgress) => onProgress?.(progress));
  useEffect(() => tellProgress({ step, answers }), [step, answers]);

  const [shownError, setShownError] = useState(error);
  if (shownError !== error) {
    setShownError(error);
    if (error !== null) setSaid(error);
  }

  // A control that leaves with its question gives its focus to the first control of the next one.
  const movesFocus = useRef(false);
  useEffect(() => {
    if (!movesFocus.current) return;
    movesFocus.current = false;
    rootRef.current
      ?.querySelector<HTMLElement>(
        `[data-step="${step}"] :is(input, [role="radio"][tabindex="0"], [role="checkbox"], [role="switch"])`,
      )
      ?.focus({ preventScroll: true });
  }, [index, step]);

  const patch = (part: Partial<OnboardingAnswers>): void => {
    if (!busy) setAnswers((before) => ({ ...before, ...part }));
  };

  const goTo = (target: number): void => {
    const active = document.activeElement;
    movesFocus.current =
      active !== null &&
      rootRef.current?.contains(active) === true &&
      (active.closest('[data-step]') !== null || (target === 0 && active.closest('[data-back]') !== null));
    setIndex(target);
    setSaid(`${words.step(target + 1, steps.length)}: ${words[steps[target]!].title}`);
  };

  const finish = (final: OnboardingAnswers): void => {
    onFinish({ ...final, userName: final.userName.trim() });
  };

  const next = (): void => {
    if (busy) return;
    if (last) finish(answers);
    else goTo(index + 1);
  };

  const skip = (): void => {
    if (busy) return;
    const kept: OnboardingAnswers =
      step === 'name'
        ? { ...answers, userName: defaults.userName, language: defaults.language }
        : step === 'wants'
          ? { ...answers, wants: defaults.wants }
          : step === 'style'
            ? { ...answers, style: defaults.style }
            : step === 'times'
              ? { ...answers, brief: defaults.brief, quiet: defaults.quiet, login: defaults.login }
              : { ...answers, learn: false };
    setAnswers(kept);
    if (last) finish(kept);
    else goTo(index + 1);
  };

  const toggleWant = (want: OnboardingWant): void => {
    const isIn = answers.wants.includes(want);
    patch({ wants: ONBOARDING_WANTS.filter((item) => (item === want ? !isIn : answers.wants.includes(item))) });
  };

  const focusOption = (at: number): void => {
    rootRef.current?.querySelector<HTMLElement>(`[data-step="${step}"] [data-index="${at}"]`)?.focus();
  };

  const pickAt = (at: number): boolean => {
    if (step === 'wants' && at < ONBOARDING_WANTS.length) toggleWant(ONBOARDING_WANTS[at]!);
    else if (step === 'style' && at < ONBOARDING_STYLES.length) patch({ style: ONBOARDING_STYLES[at]! });
    else return false;
    return true;
  };

  const onKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    if (event.metaKey || event.ctrlKey || event.altKey || event.nativeEvent.isComposing) return;
    // A key in a menu that React hangs on the page comes here too.
    if (!(event.target instanceof Element) || !event.currentTarget.contains(event.target)) return;
    const option = event.target.closest<HTMLElement>('[data-index]');
    const isField = event.target instanceof HTMLInputElement;
    const picked = isField ? -1 : indexOfKey(event.key);
    if (picked >= 0 && pickAt(picked)) {
      event.preventDefault();
      if (option !== null) focusOption(picked);
      return;
    }
    if (event.key === 'Enter') {
      if (event.repeat || (event.target.closest('button') !== null && option === null)) return;
      event.preventDefault();
      next();
      return;
    }
    if (option === null) return;
    const move =
      event.key === 'ArrowRight' || event.key === 'ArrowDown'
        ? 1
        : event.key === 'ArrowLeft' || event.key === 'ArrowUp'
          ? -1
          : 0;
    if (move === 0) return;
    event.preventDefault();
    const count = step === 'wants' ? ONBOARDING_WANTS.length : ONBOARDING_STYLES.length;
    const at = (Number(option.dataset.index) + move + count) % count;
    if (step === 'style') pickAt(at);
    focusOption(at);
  };

  const body: Record<OnboardingStep, () => ReactNode> = {
    name: () => (
      <>
        <Head id={titleId} {...words.name} />
        <Input
          label={words.name.label}
          placeholder={words.name.placeholder}
          value={answers.userName}
          maxLength={nameLimit}
          autoComplete="given-name"
          readOnly={busy}
          onChange={(event) => patch({ userName: event.target.value })}
        />
        {languages === undefined ? null : (
          <div className={styles.language}>
            <Select
              label={words.name.language}
              description={words.name.languageNote}
              value={answers.language ?? COMPUTER}
              options={[{ value: COMPUTER, label: words.name.computerLanguage }, ...languages]}
              onValueChange={(next) => patch({ language: next === COMPUTER ? null : next })}
            />
          </div>
        )}
      </>
    ),
    wants: () => (
      <>
        <Head id={titleId} {...words.wants} />
        <div className={styles.options} role="group" aria-labelledby={titleId}>
          {ONBOARDING_WANTS.map((want, at) => (
            <Option
              key={want}
              kind="checkbox"
              index={at}
              isChecked={answers.wants.includes(want)}
              isTabStop
              icon={WANT_ICONS[want]}
              words={words.wants.options[want]}
              onPick={() => toggleWant(want)}
            />
          ))}
        </div>
      </>
    ),
    style: () => (
      <>
        <Head id={titleId} {...words.style} />
        <div className={styles.options} role="radiogroup" aria-labelledby={titleId} data-columns="3">
          {ONBOARDING_STYLES.map((style, at) => (
            <Option
              key={style}
              kind="radio"
              index={at}
              isChecked={answers.style === style}
              isTabStop={answers.style === style}
              icon={STYLE_ICONS[style]}
              words={words.style.options[style]}
              onPick={() => patch({ style })}
            />
          ))}
        </div>
      </>
    ),
    times: () => (
      <>
        <Head id={titleId} {...words.times} />
        <div className={styles.switches}>
          <SwitchRow
            title={words.times.brief}
            note={words.times.briefNote}
            isOn={answers.brief.on}
            onChange={(on) => patch({ brief: { ...answers.brief, on } })}
          >
            <Time
              label={words.times.briefAt}
              value={answers.brief.time}
              onChange={(time) => patch({ brief: { ...answers.brief, time } })}
            />
          </SwitchRow>
          <SwitchRow
            title={words.times.quiet}
            note={words.times.quietNote}
            isOn={answers.quiet.on}
            onChange={(on) => patch({ quiet: { ...answers.quiet, on } })}
          >
            <Time
              label={words.times.from}
              value={answers.quiet.from}
              onChange={(from) => patch({ quiet: { ...answers.quiet, from } })}
            />
            <Time
              label={words.times.to}
              value={answers.quiet.to}
              onChange={(to) => patch({ quiet: { ...answers.quiet, to } })}
            />
          </SwitchRow>
          {startsAtLogin === null ? null : (
            <SwitchRow
              title={words.times.login}
              note={words.times.loginNote}
              isOn={answers.login ?? startsAtLogin}
              onChange={(login) => patch({ login })}
            />
          )}
        </div>
      </>
    ),
    consent: () => (
      <>
        <Head id={titleId} {...words.consent} />
        <div className={styles.switches}>
          <SwitchRow
            title={words.consent.learn}
            note={words.consent.learnNote}
            isOn={answers.learn}
            onChange={(learn) => patch({ learn })}
          />
        </div>
        <ul className={styles.points}>
          {words.consent.points.map((point) => (
            <li key={point} className={styles.point}>
              <Check size={16} strokeWidth={1.75} aria-hidden="true" />
              <span>{point}</span>
            </li>
          ))}
        </ul>
        <p className={styles.place}>
          {words.consent.place} <span className={styles.path}>{notesPlace}</span>
        </p>
        <p className={styles.place}>{words.consent.note}</p>
      </>
    ),
  };

  const progress = busy ? 1 : (index + 1) / (steps.length + 1);
  const count = words.step(index + 1, steps.length);

  return (
    <section
      ref={rootRef}
      className={styles.root}
      aria-label={words.label}
      aria-busy={busy || undefined}
      onKeyDown={onKeyDown}
    >
      <div
        className={styles.progress}
        role="progressbar"
        aria-label={words.label}
        aria-valuemin={0}
        aria-valuemax={steps.length}
        aria-valuenow={index + 1}
        aria-valuetext={count}
      >
        <motion.div
          className={styles.progressFill}
          initial={false}
          animate={{ scaleX: progress }}
          transition={still ? { duration: 0 } : motionX.spring.reshape}
        />
      </div>

      <div className={styles.meta}>
        <Swap swapKey={step} className={styles.metaText}>
          {count}
        </Swap>
        <button type="button" className={styles.skip} disabled={busy} onClick={skip}>
          {step === 'consent' ? words.consent.skip : words.skip}
        </button>
      </div>

      <AutoHeight className={styles.stageClip}>
        <div className={styles.stage}>
          <AnimatePresence initial={false} mode="popLayout">
            <Step key={step} id={step}>
              {body[step]()}
            </Step>
          </AnimatePresence>
        </div>
      </AutoHeight>

      {error === null ? null : (
        <p id={errorId} className={styles.error}>
          <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
          <span>{error}</span>
        </p>
      )}

      <div className={styles.footer}>
        <Button
          type="button"
          variant="ghost"
          className={styles.back}
          data-back={index === 0 ? 'none' : 'shown'}
          disabled={index === 0 || busy}
          onClick={() => goTo(index - 1)}
        >
          <ChevronLeft size={16} strokeWidth={1.75} aria-hidden="true" />
          {words.back}
        </Button>
        <Button type="button" loading={busy} aria-describedby={error === null ? undefined : errorId} onClick={next}>
          {last ? (error === null ? words.finish : words.tryAgain) : words.next}
          <CornerDownLeft className={styles.enter} size={14} strokeWidth={1.75} aria-hidden="true" />
        </Button>
      </div>

      <p className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </p>
    </section>
  );
}
