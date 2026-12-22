// Adapted from the Arc Pro component notification-preferences (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, CircleAlert } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import { useEffect, useId, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { Button } from '../../arc/button/button';
import { Select } from '../../arc/select/select';
import { Switch } from '../../arc/switch/switch';
import { TimePicker } from '../../arc/time-picker/time-picker';
import { CompactField } from '../compact-field/compact-field';
import { Swap } from '../connector-list/connector-list';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './notification-preferences.module.css';

export interface NotificationPreferencesValue {
  /** 24-hour `HH:MM` in the user's zone. */
  quiet: { on: boolean; from: string; to: string };
  /** Notifications a day; 0: no limit. */
  perDay: number;
  /** A notification shows the words of its message. Off: fixed words. Left out: no row for it. */
  showWords?: boolean;
}

export interface NotificationPreferencesPreview {
  /** The app's name on the notification. */
  app: string;
  /** A 32px mark. */
  mark: ReactNode;
  title: string;
  /** The body with the message's own words. */
  text: string;
  /** The fixed body: "A reminder is due". */
  fixed: string;
}

export interface NotificationPreferencesWords {
  /** The group's name. */
  label: string;
  quiet: string;
  quietNote: string;
  from: string;
  to: string;
  perDay: string;
  perDayNote: string;
  noLimit: string;
  showWords: string;
  showWordsNote: string;
  /** Over the sample notification. */
  preview: string;
  now: string;
  saved: string;
  failed: string;
  tryAgain: string;
}

export const NOTIFICATION_PREFERENCES_WORDS: NotificationPreferencesWords = {
  label: 'Notifications',
  quiet: 'Quiet hours',
  quietNote: 'Notifications wait until they end. Reminders still come at their time.',
  from: 'From',
  to: 'to',
  perDay: 'Notifications a day',
  perDayNote: 'Past this number a message comes without a notification.',
  noLimit: 'No limit',
  showWords: 'Show the message in a notification',
  showWordsNote: 'Off: only fixed words, so nobody reads it on your lock screen.',
  preview: 'It looks like this',
  now: 'now',
  saved: 'Saved',
  failed: "Couldn't save. Your last change is not kept.",
  tryAgain: 'Try again',
};

/** idle: nothing to say. saved: the last change is kept, once per change. */
export type NotificationPreferencesSave = 'idle' | 'saving' | 'saved' | 'failed';

export interface NotificationPreferencesProps {
  /** Null while it is not known: the switches are off and nothing can be changed. */
  value: NotificationPreferencesValue | null;
  /** One changed field, whole: `{ quiet: { on, from, to } }`, `{ perDay }` or `{ showWords }`. */
  onChange: (patch: Partial<NotificationPreferencesValue>) => void;
  save?: NotificationPreferencesSave;
  onRetry?: () => void;
  /** The choices of "Notifications a day"; 0 is "No limit". A value that is not among them is added. */
  limits?: readonly number[];
  preview?: NotificationPreferencesPreview;
  words?: Partial<NotificationPreferencesWords>;
}

type Field = keyof NotificationPreferencesValue;

const LIMITS: readonly number[] = [1, 3, 5, 8, 12, 20, 0];
/** ms the tick stays beside a saved row. Equals --duration-ping. */
const TICK_MS = 1600;

/** Opens to the height of its content. It clips only while it moves: a time list hangs out of it. */
function Unfold({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const present = useIsPresent();
  const box = useRef<HTMLDivElement>(null);
  const clip = (on: boolean): void => {
    box.current?.toggleAttribute('data-moving', on);
  };
  return (
    <motion.div
      ref={box}
      className={styles.unfold}
      inert={!present}
      initial={{ height: 0, opacity: 0 }}
      animate={{ height: 'auto', opacity: 1 }}
      exit={{ height: 0, opacity: 0 }}
      transition={
        still ? { duration: 0 } : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } }
      }
      onAnimationStart={() => clip(!still)}
      onAnimationComplete={() => clip(false)}
    >
      {children}
    </motion.div>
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

/** The limits in order, "No limit" last. */
function limitChoices(limits: readonly number[], value: number): number[] {
  const all = limits.includes(value) ? [...limits] : [...limits, value];
  const rank = (limit: number): number => (limit === 0 ? Infinity : limit);
  return all.sort((a, b) => (rank(a) === rank(b) ? 0 : rank(a) - rank(b)));
}

function Row({
  title,
  titleId,
  note,
  noteId,
  isSaved,
  control,
  children,
}: {
  title: string;
  titleId: string;
  note: string;
  noteId: string;
  isSaved: boolean;
  control: ReactNode;
  children?: ReactNode;
}): ReactElement {
  return (
    <div className={styles.row}>
      <div className={styles.text}>
        <span className={styles.titleLine}>
          <span id={titleId} className={styles.title}>
            {title}
          </span>
          {isSaved ? (
            <span className={styles.tick} aria-hidden="true">
              <Check size={9} strokeWidth={3} />
            </span>
          ) : null}
        </span>
        <p id={noteId} className={styles.note}>
          {note}
        </p>
      </div>
      <div className={styles.control}>{control}</div>
      {children}
    </div>
  );
}

/**
 * The rows for what may interrupt the user: quiet hours, a limit for a day, and whether a notification shows the
 * message. A sample notification follows the last switch, and a tick rises beside the row that was saved.
 */
export function NotificationPreferences({
  value,
  onChange,
  save = 'idle',
  onRetry,
  limits = LIMITS,
  preview,
  words: ownWords,
}: NotificationPreferencesProps): ReactElement {
  const words = { ...NOTIFICATION_PREFERENCES_WORDS, ...ownWords };
  const id = useId();
  const [changed, setChanged] = useState<Field | null>(null);
  const [shownSave, setShownSave] = useState(save);
  const [ticked, setTicked] = useState<Field | null>(null);
  const [said, setSaid] = useState('');
  if (shownSave !== save) {
    setShownSave(save);
    setTicked(save === 'saved' ? changed : null);
    setSaid(save === 'saved' ? words.saved : save === 'failed' ? words.failed : '');
  }

  useEffect(() => {
    if (ticked === null) return;
    const timer = window.setTimeout(() => setTicked(null), TICK_MS);
    return () => window.clearTimeout(timer);
  }, [ticked]);

  const change = (field: Field, patch: Partial<NotificationPreferencesValue>): void => {
    setChanged(field);
    onChange(patch);
  };
  const ids = (field: Field): { titleId: string; noteId: string } => ({
    titleId: `${id}-${field}`,
    noteId: `${id}-${field}-note`,
  });
  const off = value === null;
  const hasWordsRow = value === null ? preview !== undefined : value.showWords !== undefined;
  const quiet = value?.quiet;

  return (
    <div className={styles.root} role="group" aria-label={words.label}>
      <Row
        title={words.quiet}
        note={words.quietNote}
        {...ids('quiet')}
        isSaved={ticked === 'quiet'}
        control={
          <Switch
            aria-labelledby={ids('quiet').titleId}
            aria-describedby={ids('quiet').noteId}
            checked={quiet?.on ?? false}
            disabled={off}
            onCheckedChange={(on) => {
              if (quiet !== undefined) change('quiet', { quiet: { ...quiet, on } });
            }}
          />
        }
      >
        <AnimatePresence initial={false}>
          {quiet?.on === true ? (
            <Unfold key="times">
              <div className={styles.times} role="group" aria-labelledby={ids('quiet').titleId}>
                <Time
                  label={words.from}
                  value={quiet.from}
                  onChange={(from) => change('quiet', { quiet: { ...quiet, from } })}
                />
                <Time
                  label={words.to}
                  value={quiet.to}
                  onChange={(to) => change('quiet', { quiet: { ...quiet, to } })}
                />
              </div>
            </Unfold>
          ) : null}
        </AnimatePresence>
      </Row>

      <Row
        title={words.perDay}
        note={words.perDayNote}
        {...ids('perDay')}
        isSaved={ticked === 'perDay'}
        control={
          <CompactField className={styles.limit}>
            <Select
              label={words.perDay}
              value={value === null ? '' : String(value.perDay)}
              placeholder=""
              disabled={off}
              options={limitChoices(limits, value?.perDay ?? 0).map((limit) => ({
                value: String(limit),
                label: limit === 0 ? words.noLimit : String(limit),
              }))}
              onValueChange={(next) => change('perDay', { perDay: Number(next) })}
            />
          </CompactField>
        }
      />

      {!hasWordsRow ? null : (
        <Row
          title={words.showWords}
          note={words.showWordsNote}
          {...ids('showWords')}
          isSaved={ticked === 'showWords'}
          control={
            <Switch
              aria-labelledby={ids('showWords').titleId}
              aria-describedby={ids('showWords').noteId}
              checked={value?.showWords ?? false}
              disabled={off}
              onCheckedChange={(showWords) => change('showWords', { showWords })}
            />
          }
        >
          {preview === undefined ? null : (
            <figure className={styles.preview}>
              <figcaption className={styles.previewLabel}>{words.preview}</figcaption>
              <div className={styles.push}>
                <span className={styles.mark} aria-hidden="true">
                  {preview.mark}
                </span>
                <div className={styles.pushCopy}>
                  <div className={styles.pushTop}>
                    <span>{preview.app}</span>
                    <span className={styles.now}>{words.now}</span>
                  </div>
                  <span className={styles.pushTitle}>{preview.title}</span>
                  <Swap swapKey={value?.showWords === true ? 'text' : 'fixed'} className={styles.pushBody}>
                    {value?.showWords === true ? preview.text : preview.fixed}
                  </Swap>
                </div>
              </div>
            </figure>
          )}
        </Row>
      )}

      <AnimatePresence initial={false}>
        {save === 'failed' ? (
          <Unfold key="failed">
            <div className={styles.failed}>
              <span className={styles.error}>
                <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
                <span>{words.failed}</span>
              </span>
              {onRetry === undefined ? null : (
                <Button type="button" variant="secondary" size="sm" onClick={onRetry}>
                  {words.tryAgain}
                </Button>
              )}
            </div>
          </Unfold>
        ) : null}
      </AnimatePresence>
      <span className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </span>
    </div>
  );
}
