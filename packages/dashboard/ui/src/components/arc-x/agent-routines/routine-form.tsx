// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { CalendarClock, CircleAlert } from 'lucide-react';
import {
  Fragment,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { dayWords, momentWords } from '../../../lib/personal/moment-words';
import { Button } from '../../arc/button/button';
import { Input } from '../../arc/input/input';
import { NumberField } from '../../arc/number-field/number-field';
import SegmentedControl from '../../arc/segmented-control/segmented-control';
import { Textarea } from '../../arc/textarea/textarea';
import { ToggleGroup } from '../../arc/toggle-group/toggle-group';
import { CompactField } from '../compact-field/compact-field';
import { Chip, Choices, ChoiceChip, ConditionChip, TimeChip } from './routine-chips';
import styles from './routine-form.module.css';
import { Fade } from './routine-parts';
import {
  atOf,
  changeKind,
  dateValue,
  dayOfValue,
  DAYS,
  type DraftField,
  DRAFT_LIMITS,
  fitsOften,
  intervals,
  isThisWeek,
  leastMinutes,
  missingField,
  type Often,
  oftenChoices,
  oftenOf,
  pickDays,
  planFor,
  readsChoices,
  retarget,
  tidyDraft,
  timeOf,
} from './routine-plan';
import {
  AT_ONCE,
  type RoutineDelivery,
  type RoutineDraft,
  type RoutineKind,
  type RoutinePlan,
  type RoutineSources,
  type RoutineTarget,
} from './routine-types';
import {
  capital,
  DAY_NAMES,
  dayStart,
  intervalText,
  MONTHS,
  placeOf,
  ROUTINE_FORM as FORM,
  ROUTINES,
  whenText,
} from './routine-words';

export { AT_ONCE, type RoutineDraft } from './routine-types';
export { changeKind, type DraftField, emptyRoutineDraft, missingField, tidyDraft } from './routine-plan';
export { ROUTINE_FORM } from './routine-words';

const TARGETS = ['page', 'search', 'feed', 'folder'] as const;
const DELIVERIES = ['message', 'brief', 'log'] as const;
const NO_SOURCES: RoutineSources = { mail: false, messages: false, github: false };

export interface NextTimesProps {
  /** The next times, soonest first. */
  times: readonly number[];
  now: number;
  /** A new monitor: its first look comes before these times. */
  looksAtOnce?: boolean;
  /** The times are those of an earlier plan; the new ones are on their way. */
  isOld?: boolean;
}

/** "Next: today at 17:00 · tomorrow at 17:00 · Thursday at 17:00", for the form's `preview`. */
export function NextTimes({ times, now, looksAtOnce = false, isOld = false }: NextTimesProps): ReactElement | null {
  if (times.length === 0) return null;
  const next = `${FORM.next} ${times.map((at) => momentWords(at, now)).join(' · ')}`;
  return (
    <p className={styles.next} data-old={isOld ? '' : undefined}>
      <CalendarClock size={14} strokeWidth={1.75} aria-hidden="true" />
      <span className={styles.nextSlot}>
        <Fade swapKey={times.join()} className={styles.nextTimes}>
          {looksAtOnce ? `${FORM.looksAtOnce} ${next}` : next}
        </Fade>
      </span>
    </p>
  );
}

function choiceLabel(kind: RoutineKind, often: Often): string {
  if (kind === 'task' && often === 'once') return FORM.laterChoice;
  return kind === 'monitor' && often === 'every' ? FORM.oftenLooks : FORM.oftenChoice[often];
}

/** Under a text that is nearly full: the field takes no more than `max`. */
function lengthNote({ length }: string, max: number): string | undefined {
  return length > max * 0.9 ? FORM.length(length, max) : undefined;
}

interface PlanChipsProps {
  kind: RoutineKind;
  plan: RoutinePlan;
  now: number;
  least: number;
  /** The first chip starts its sentence. */
  capitalize: boolean;
  onChange: (plan: RoutinePlan) => void;
}

/** "every week on Mon, Wed at 08:00": how often, and the parts that way of repeating has. */
function PlanChips(props: PlanChipsProps): ReactElement {
  const { kind, plan, now, onChange } = props;
  // Kept, so a pick of days that happens to be Monday to Friday does not turn into "every weekday" under the pointer.
  const [chosen, setChosen] = useState<Often>(() => oftenOf(plan));
  const often = fitsOften(chosen, plan) ? chosen : oftenOf(plan);
  const isLater = kind === 'task' && often === 'once';
  const word = isLater ? FORM.later : FORM.oftenValue[often];

  const time = plan.type === 'every' ? null : plan.type === 'once' ? timeOf(plan.at) : plan.time;
  const setTime = (next: string): void => {
    if (plan.type === 'once') onChange({ type: 'once', at: atOf(plan.at, next) });
    else if (plan.type !== 'every') onChange({ ...plan, time: next });
  };

  return (
    <>
      <ChoiceChip
        label={FORM.often}
        value={often}
        text={props.capitalize ? capital(word) : word}
        options={oftenChoices(kind, plan).map((value) => ({
          value,
          label: choiceLabel(kind, value),
        }))}
        onChange={(next) => {
          setChosen(next);
          onChange(planFor(next, plan, now));
        }}
      />
      {plan.type === 'every' ? (
        <>
          {' '}
          <ChoiceChip
            label={FORM.interval}
            value={plan.minutes}
            text={intervalText(plan.minutes)}
            options={intervals(plan.minutes, props.least).map((value) => ({
              value,
              label: capital(intervalText(value)),
            }))}
            onChange={(minutes) => onChange({ type: 'every', minutes })}
          />
        </>
      ) : null}
      {often === 'once' && plan.type === 'once' ? (
        <>
          {isLater ? ', ' : ' '}
          <DateChip at={plan.at} now={now} onChange={(at) => onChange({ type: 'once', at })} />
        </>
      ) : null}
      {plan.type === 'week' && (often === 'days' || often === 'weeks') ? (
        <>
          {' on '}
          <Chip label={FORM.days} value={plan.days.map((day) => DAY_NAMES[day].short).join(', ')}>
            {() => (
              <ToggleGroup
                type="multiple"
                size="sm"
                label={FORM.days}
                value={plan.days}
                className={styles.days}
                onValueChange={(days) => onChange({ ...plan, days: pickDays(plan.days, days) })}
              >
                {DAYS.map((day) => (
                  <ToggleGroup.Item key={day} value={day} label={DAY_NAMES[day].long}>
                    {DAY_NAMES[day].short}
                  </ToggleGroup.Item>
                ))}
              </ToggleGroup>
            )}
          </Chip>
        </>
      ) : null}
      {plan.type === 'week' && often === 'weeks' ? (
        <>
          {', from '}
          <ChoiceChip
            label={FORM.firstWeek}
            value={isThisWeek(plan.from, now) ? 'this' : 'next'}
            text={isThisWeek(plan.from, now) ? FORM.thisWeek : FORM.nextWeek}
            options={[
              { value: 'this', label: capital(FORM.thisWeek) },
              { value: 'next', label: capital(FORM.nextWeek) },
            ]}
            onChange={(week) => onChange({ ...plan, from: dateValue(dayStart(now, week === 'this' ? 0 : 7)) })}
          />
          {','}
        </>
      ) : null}
      {plan.type === 'year' ? (
        <>
          {' on '}
          <ChoiceChip
            label={FORM.month}
            value={plan.month}
            text={MONTHS[plan.month - 1] ?? MONTHS[0]}
            options={MONTHS.map((label, index) => ({ value: index + 1, label }))}
            onChange={(month) => onChange({ ...plan, month })}
          />
        </>
      ) : null}
      {plan.type === 'month' || plan.type === 'year' ? (
        <>
          {plan.type === 'month' ? ' on day ' : ' '}
          <Chip label={FORM.monthDay} value={String(plan.day)}>
            {() => (
              <NumberField
                label={FORM.monthDay}
                value={plan.day}
                min={1}
                max={31}
                size="sm"
                // Only a month can be too short: a year has the month too, and the page says when it has no such day.
                description={plan.type === 'month' ? FORM.monthDayNote : undefined}
                onValueChange={(day) => onChange({ ...plan, day })}
              />
            )}
          </Chip>
        </>
      ) : null}
      {time !== null && often !== 'now' ? (
        <>
          {' at '}
          <TimeChip label={FORM.time} value={time} onChange={setTime} />
        </>
      ) : null}
    </>
  );
}

function DateChip(props: { at: number; now: number; onChange: (at: number) => void }): ReactElement {
  const { at, now } = props;
  const time = timeOf(at);
  return (
    <Chip label={FORM.date} value={dayWords(at, now)}>
      {(close) => (
        <>
          <Choices
            label={FORM.date}
            value={dayStart(at)}
            options={[0, 1, 2, 3, 4, 5, 6].map((days) => {
              const day = dayStart(now, days);
              return { value: day, label: capital(dayWords(day, now)) };
            })}
            onPick={(day) => {
              close();
              props.onChange(atOf(day, time));
            }}
          />
          <div className={styles.own}>
            <Input
              type="date"
              label={FORM.otherDate}
              min={dateValue(now)}
              value={dateValue(at)}
              onChange={(event) => {
                const day = dayOfValue(event.target.value);
                if (day !== null) props.onChange(atOf(day, time));
              }}
            />
          </div>
        </>
      )}
    </Chip>
  );
}

function targetValue(target: RoutineTarget): string {
  if (target.type === 'search') return target.query;
  return target.type === 'folder' ? target.path : target.url;
}

function withTarget(target: RoutineTarget, text: string): RoutineTarget {
  if (target.type === 'search') return { ...target, query: text };
  return target.type === 'folder' ? { ...target, path: text } : { ...target, url: text };
}

export interface RoutineFormProps {
  /** The page owns the draft: `emptyRoutineDraft(kind, now)` for a new one, the job itself for a change. */
  value: RoutineDraft;
  onChange: (value: RoutineDraft) => void;
  /** The page's clock, ms. */
  now: number;
  /** More than one: the form also picks the kind. */
  kinds?: readonly RoutineKind[];
  /** Under the sentence while there is no `problem`: {@link NextTimes} with the server's next three times. */
  preview?: ReactNode;
  /** The accounts that a routine or a task can read now. */
  sources?: RoutineSources;
  /** A full sentence when the draft cannot work as it is. */
  problem?: string | null;
  /** The folder dialog, for a folder to watch. Without it the path is typed. */
  onPickFolder?: () => Promise<string | null>;
  /** The whole draft, with no space around a text. A `once` plan `at` {@link AT_ONCE} means now. */
  onSubmit: (value: RoutineDraft) => void;
  onCancel: () => void;
  /** Default: "Add routine", "Set reminder" and so on. */
  submitLabel?: string;
  /** It is being saved. */
  busy?: boolean;
  /** The brief is switched off, so what goes there comes as a message without a notification. */
  isBriefOff?: boolean;
  /** The task of a template, with a gap at its end: while it is still that text, `asks` stands under the field. */
  gap?: { task: string; asks: string };
  /** The draft holds texts from an earlier look at this form: Escape does not close it. */
  isTyped?: boolean;
  /** Focus the first text on mount, or the one it names, with the cursor at its end. Default true. */
  autoFocus?: boolean | DraftField;
}

/**
 * One new or changed job as a sentence: words that open to change them, and a field for each text. Everything the user sets goes
 * out through `onChange`; the page answers with the next times or a problem.
 */
export function RoutineForm(props: RoutineFormProps): ReactElement {
  const {
    value,
    onChange,
    now,
    kinds = [],
    problem = null,
    busy = false,
    isBriefOff = false,
    autoFocus = true,
    sources = NO_SOURCES,
  } = props;
  const { kind, plan, target } = value;
  const form = useRef<HTMLFormElement>(null);
  const titleField = useRef<HTMLInputElement>(null);
  const taskField = useRef<HTMLTextAreaElement>(null);
  const targetField = useRef<HTMLInputElement>(null);
  const [isAsked, setAsked] = useState(false);
  const [first] = useState(value);
  const latest = useRef({ value, onChange });
  latest.current = { value, onChange };

  const set = (part: Partial<RoutineDraft>): void => onChange({ ...value, ...part });
  const { gap } = props;
  const isGap = gap !== undefined && (kind === 'routine' || kind === 'task') && value.task.trim() === gap.task.trim();
  const missing = missingField(value) ?? (isGap ? 'task' : null);
  const isMonitor = kind === 'monitor';
  const isReminder = kind === 'reminder';
  const isTask = kind === 'task';

  const [focusOnMount] = useState(autoFocus);
  useEffect(() => {
    if (focusOnMount === false) return;
    const fields = { title: titleField, task: taskField, target: targetField };
    const field = fields[focusOnMount === true ? 'title' : focusOnMount].current;
    field?.focus({ preventScroll: true });
    field?.setSelectionRange(field.value.length, field.value.length);
  }, [focusOnMount]);

  const submit = (event?: FormEvent): void => {
    event?.preventDefault();
    if (busy) return;
    if (missing === null) return props.onSubmit(tidyDraft(value));
    setAsked(true);
    const fields = { title: titleField, task: taskField, target: targetField };
    fields[missing].current?.focus();
  };

  // Keys of a chip's panel come here too: it renders elsewhere, but React sends its events through this form.
  const onKeyDown = (event: KeyboardEvent<HTMLFormElement>): void => {
    if (event.defaultPrevented || form.current?.contains(event.target as Node) !== true) return;
    if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
      event.preventDefault();
      submit();
    } else if (event.key === 'Escape' && value === first && props.isTyped !== true) {
      event.preventDefault();
      props.onCancel();
    }
  };

  const errorOf = (field: 'title' | 'task' | 'target'): string | undefined => {
    if (!isAsked || missing !== field) return undefined;
    if (field === 'target') return FORM.missing[target?.type ?? 'page'];
    if (field === 'task' && isGap) return gap.asks;
    return field === 'title' && isReminder ? FORM.missing.reminder : FORM.missing[field];
  };

  const planChips = (capitalize: boolean): ReactElement => (
    <PlanChips
      key={kind}
      kind={kind}
      plan={plan}
      now={now}
      least={leastMinutes(value)}
      capitalize={capitalize}
      onChange={(next) => set({ plan: next })}
    />
  );

  const readsOf = isMonitor ? FORM.readsMonitor : FORM.readsValue;
  const readsNotes = isMonitor ? FORM.readsMonitorNote : FORM.readsNote;
  const readsChip = (
    <ChoiceChip
      label={FORM.reads}
      value={value.reads}
      text={readsOf[value.reads]}
      options={readsChoices(kind, value.reads, sources).map((reads) => ({
        value: reads,
        label: capital(readsOf[reads]),
        note: readsNotes[reads],
      }))}
      onChange={(reads) => set({ reads })}
    />
  );
  const usualTell = isMonitor ? FORM.tellChange : FORM.tellAlways;
  const tellChip = (
    <ConditionChip
      label={FORM.tell}
      value={value.tellWhen}
      text={value.tellWhen.trim() === '' ? usualTell : whenText(value.tellWhen)}
      usualChoice={capital(usualTell)}
      ownChoice={FORM.tellChoice}
      fieldLabel={FORM.tellField}
      placeholder={FORM.tellPlaceholder}
      onChange={(tellWhen) => set({ tellWhen })}
    />
  );
  const goesChip = (
    <ChoiceChip
      label={FORM.goes}
      value={value.delivery}
      text={FORM.goesValue[placeOf(value, isBriefOff)]}
      options={DELIVERIES.map((delivery) => ({
        value: delivery as RoutineDelivery,
        label: FORM.goesChoice[delivery],
        note: FORM.goesNote[placeOf({ kind, delivery }, isBriefOff)],
      }))}
      onChange={(delivery) => set({ delivery, atNight: delivery === 'message' && value.atNight })}
    />
  );
  const nightChip = (
    <ChoiceChip
      label={FORM.night}
      value={value.atNight ? 'also' : 'wait'}
      text={FORM.nightValue[value.atNight ? 'also' : 'wait']}
      options={(['wait', 'also'] as const).map((night) => ({
        value: night,
        label: capital(FORM.nightValue[night]),
        note: FORM.nightNote[night],
      }))}
      onChange={(night) => set({ atNight: night === 'also' })}
    />
  );
  const stopChip = (
    <ConditionChip
      label={FORM.stops}
      value={value.stopWhen}
      text={value.stopWhen.trim() === '' ? FORM.stopNever : whenText(value.stopWhen)}
      usualChoice={capital(FORM.stopNever)}
      ownChoice={FORM.stopChoice}
      fieldLabel={FORM.stopField}
      placeholder={FORM.stopPlaceholder}
      onChange={(stopWhen) => set({ stopWhen })}
    />
  );

  const rules = (
    <div className={styles.sentence}>
      {isMonitor && value.reads === 'nothing' && target?.type === 'folder' ? null : (
        <>
          {`${FORM.itReads} `}
          {readsChip}
          {isMonitor ? '. ' : ' '}
        </>
      )}
      {`${isMonitor ? FORM.itTells : FORM.andTells} `}
      {isTask ? (
        FORM.tellDone
      ) : (
        <>
          {goesChip}
          {value.delivery === 'message' ? (
            <>
              {', '}
              {nightChip}
            </>
          ) : null}
          {', '}
          {tellChip}
        </>
      )}
      {'.'}
      {plan.type === 'once' ? null : (
        <>
          {` ${FORM.itStops} `}
          {stopChip}
          {'.'}
        </>
      )}
    </div>
  );

  const title = (
    <Input
      ref={titleField}
      label={isReminder ? FORM.reminder : FORM.title}
      value={value.title}
      placeholder={isReminder ? FORM.reminderPlaceholder : FORM.titlePlaceholder[kind]}
      maxLength={DRAFT_LIMITS.title}
      autoComplete="off"
      description={lengthNote(value.title, DRAFT_LIMITS.title)}
      error={errorOf('title')}
      onChange={(event) => set({ title: event.target.value })}
    />
  );

  const pickFolder = async (): Promise<void> => {
    const path = await props.onPickFolder?.();
    const now_ = latest.current;
    if (path == null || now_.value.target?.type !== 'folder') return;
    now_.onChange({ ...now_.value, target: { type: 'folder', path } });
  };

  const isNow = plan.type === 'once' && plan.at === AT_ONCE;
  const note =
    problem !== null ? (
      <p className={styles.problem}>
        <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
        <span>{problem}</span>
      </p>
    ) : isNow ? (
      <p className={styles.next}>{FORM.atOnce}</p>
    ) : (
      props.preview
    );
  const submitLabel = props.submitLabel ?? (isTask && !isNow ? FORM.submit.taskLater : FORM.submit[kind]);

  return (
    <form
      ref={form}
      className={styles.form}
      aria-label={ROUTINES.one[kind]}
      aria-busy={busy ? true : undefined}
      noValidate
      onSubmit={submit}
      onKeyDown={onKeyDown}
    >
      {kinds.length > 1 ? (
        <SegmentedControl
          label={FORM.kind}
          className={styles.kinds}
          options={kinds.map((it) => ({ value: it, label: ROUTINES.one[it] }))}
          value={kind}
          onValueChange={(next) => {
            setAsked(false);
            onChange(changeKind(value, next as RoutineKind, now));
          }}
        />
      ) : null}

      {isReminder ? (
        <>
          <div className={styles.sentence}>
            {`${FORM.remind} `}
            {planChips(false)}
            {` ${FORM.remindTo}`}
          </div>
          <CompactField>{title}</CompactField>
        </>
      ) : (
        title
      )}

      {target !== null ? (
        <Fragment>
          <div className={styles.sentence}>
            {`${FORM.watch} `}
            <ChoiceChip
              label={FORM.watchKind}
              value={target.type}
              text={FORM.watchValue[target.type]}
              options={TARGETS.map((type) => ({
                value: type as RoutineTarget['type'],
                label: capital(FORM.watchValue[type]),
                note: FORM.watchNote[type],
              }))}
              onChange={(type) => onChange(retarget(value, type))}
            />{' '}
            {planChips(false)}
            {'.'}
            {target.type === 'page' ? (
              <>
                {` ${FORM.compare} `}
                <ConditionChip
                  label={FORM.compareLabel}
                  value={target.lookFor ?? ''}
                  text={(target.lookFor ?? '').trim() === '' ? FORM.wholePage : FORM.lookFor(target.lookFor!.trim())}
                  usualChoice={capital(FORM.wholePage)}
                  ownChoice={FORM.lookForChoice}
                  fieldLabel={FORM.lookForField}
                  placeholder={FORM.lookForPlaceholder}
                  onChange={(words) => set({ target: { ...target, lookFor: words === '' ? null : words } })}
                />
                {'.'}
              </>
            ) : null}
          </div>
          <div className={styles.target}>
            <Input
              ref={targetField}
              label={FORM.watchField[target.type]}
              value={targetValue(target)}
              placeholder={FORM.watchPlaceholder[target.type]}
              inputMode={target.type === 'page' || target.type === 'feed' ? 'url' : undefined}
              autoComplete="off"
              spellCheck={target.type === 'search'}
              error={errorOf('target')}
              onChange={(event) => set({ target: withTarget(target, event.target.value) })}
            />
            {target.type === 'folder' && props.onPickFolder !== undefined ? (
              <Button type="button" variant="secondary" onClick={() => void pickFolder()}>
                {FORM.pickFolder}
              </Button>
            ) : null}
          </div>
        </Fragment>
      ) : null}

      {kind === 'routine' ? (
        <div className={styles.sentence}>
          {planChips(true)}
          {`, ${FORM.doThis}`}
        </div>
      ) : null}
      {isTask ? (
        <div className={styles.sentence}>
          {`${FORM.start} `}
          {planChips(false)}
          {`${isNow ? ' ' : ', '}${FORM.andDo}`}
        </div>
      ) : null}

      {isReminder ? null : isMonitor ? (
        <Textarea
          ref={taskField}
          className={styles.task}
          label={FORM.onChange}
          value={value.task}
          rows={2}
          maxLength={DRAFT_LIMITS.task}
          placeholder={FORM.onChangePlaceholder}
          description={lengthNote(value.task, DRAFT_LIMITS.task)}
          onChange={(event) => set({ task: event.target.value })}
        />
      ) : (
        <CompactField>
          <Textarea
            ref={taskField}
            className={styles.task}
            label={FORM.task}
            value={value.task}
            rows={3}
            maxLength={DRAFT_LIMITS.task}
            placeholder={FORM.taskPlaceholder[kind]}
            description={lengthNote(value.task, DRAFT_LIMITS.task)}
            error={errorOf('task')}
            onChange={(event) => set({ task: event.target.value })}
          />
        </CompactField>
      )}

      {isReminder ? null : rules}

      <div className={styles.foot}>
        <div className={styles.note} role="status">
          {note}
        </div>
        <div className={styles.actions}>
          <Button type="button" size="sm" variant="ghost" onClick={props.onCancel}>
            {FORM.cancel}
          </Button>
          <Button type="submit" size="sm" loading={busy}>
            {submitLabel}
          </Button>
        </div>
      </div>
    </form>
  );
}
