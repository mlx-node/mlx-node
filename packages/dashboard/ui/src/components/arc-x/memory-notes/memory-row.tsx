// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { CircleAlert, MessageCircle, PenLine, Pin, Trash2 } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent, type Variants } from 'motion/react';
import {
  Fragment,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';
import { Link } from 'react-router-dom';

import { dayWords, momentWords } from '../../../lib/personal/moment-words';
import { splitWhitespace } from '../../../lib/text-scan';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { Select } from '../../arc/select/select';
import { Tooltip } from '../../arc/tooltip/tooltip';
import { CompactField } from '../compact-field/compact-field';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './memory-notes.module.css';
import { AutoHeight, Facts, failureText, Matched, presence } from './memory-parts';
import { MEMORY, type MemoryAuthor, type MemoryKind } from './memory-words';

export interface MemoryNote<K extends string = string> {
  id: string;
  kind: K;
  text: string;
  /** The person's own words it comes from; null when it was typed on this page. */
  quote: string | null;
  /** The address of the place that has the words of the quote. Absent: the quote is plain text. */
  quoteTo?: string | null;
  /** Who changed it last. */
  by: MemoryAuthor;
  createdAt: number;
  updatedAt: number;
  /** The end of the last day a plan matters. */
  expiresAt: number | null;
  pinned: boolean;
  /** In the prompt of the current conversation. */
  inPrompt: boolean;
}

export interface MemoryEdit<K extends string = string> {
  text: string;
  kind: K;
}

/** Whose notes these are, and where its days begin. */
export interface MemoryOwner {
  /** The name of the agent that uses the notes. Default "The agent". */
  agent?: string;
  /** Default the zone of this window. */
  zone?: string;
}

export interface MemoryRowProps<K extends string = string> extends MemoryOwner {
  note: MemoryNote<K>;
  kinds: readonly MemoryKind<K>[];
  /** Words to mark in the text and the quote. */
  words?: readonly string[];
  editing: boolean;
  /** Its copy is still flying in: the row keeps its place and hides its text. */
  landing?: boolean;
  /** A new number shows the soft highlight once more. */
  flash?: number;
  /** It comes with many others, so without motion. */
  calm?: boolean;
  /** Takes the place of what the row shows. */
  instead?: ReactNode;
  /** Characters a note may have. Default 400. */
  maxLength?: number;
  onEditingChange: (editing: boolean) => void;
  /** What the editor starts with, when its note was open before: words that were typed and not saved. */
  draftOf?: () => MemoryEdit<K> | null;
  /** Each change in the editor. */
  onDraft?: (draft: MemoryEdit<K>) => void;
  /** A rejection shows its message in place and keeps the editor open. */
  onSave: (edit: MemoryEdit<K>) => Promise<void>;
  /** Omit to show no pin. */
  onPin?: (pinned: boolean) => void;
  onDelete: () => void;
}

export const NOTE_MAX = 400;

const easeOut = [...motionTokens.ease.standard] as [number, number, number, number];

/** What a row shows crossfades with opacity only: out fast, in a little slower. */
const face: Variants = {
  hidden: { opacity: 0 },
  shown: (still: boolean) => ({
    opacity: 1,
    transition: { duration: still ? 0 : motionTokens.duration.fast, ease: easeOut },
  }),
  gone: (still: boolean) => ({
    opacity: 0,
    transition: { duration: still ? 0 : motionTokens.duration.instant, ease: easeOut },
  }),
};

/** One note: its text, the words it comes from, who wrote it and when; it turns into its editor in place. */
export function MemoryRow<K extends string>(props: MemoryRowProps<K>): ReactElement {
  const { note, editing, instead = null } = props;
  const still = useStaticMotion();
  const present = useIsPresent();
  const root = useRef<HTMLLIElement>(null);
  const shows = instead !== null ? 'instead' : editing ? 'field' : 'edit';
  const showed = useRef(shows);
  const focusNext = useRef<typeof shows | null>(null);
  /** An editor opened again while the last one still fades starts from the note, not from the dropped words. */
  const [session, setSession] = useState({ editing, n: 0 });
  if (session.editing !== editing) setSession({ editing, n: session.n + (editing ? 1 : 0) });

  // The focus follows the row: into the field, back to Edit when it closes, and to what took its place.
  useLayoutEffect(() => {
    if (showed.current === shows) return;
    showed.current = shows;
    const active = document.activeElement;
    if (root.current?.contains(active) === true || active === document.body) focusNext.current = shows;
  }, [shows]);
  useEffect(() => {
    const target = focusNext.current;
    if (target === null) return;
    const nodes =
      root.current?.querySelectorAll<HTMLElement>(
        target === 'instead' ? '[data-instead] button' : `[data-control="${target}"]`,
      ) ?? [];
    const node = [...nodes].find((each) => each.closest('[inert]') === null);
    if (node === undefined) return;
    focusNext.current = null;
    node.focus({ preventScroll: true });
    if (node instanceof HTMLTextAreaElement) node.setSelectionRange(node.value.length, node.value.length);
  });

  return (
    <motion.li
      ref={root}
      className={styles.rowItem}
      data-note={note.id}
      inert={!present}
      custom={still}
      variants={presence}
      initial={props.calm === true ? false : 'hidden'}
      animate="shown"
      exit="gone"
    >
      <AutoHeight>
        <div className={styles.stack}>
          <AnimatePresence initial={false} custom={still}>
            {instead !== null ? (
              <Face key="instead" still={still}>
                <div className={styles.instead} data-instead="">
                  {instead}
                </div>
              </Face>
            ) : editing ? (
              <Face key={`edit:${session.n}`} still={still}>
                <Editor {...props} />
              </Face>
            ) : (
              // Keyed by the text, so a saved change crossfades the old sentence into the new one.
              <Face key={`view:${note.text}`} still={still}>
                <View {...props} />
              </Face>
            )}
          </AnimatePresence>
        </div>
      </AutoHeight>
    </motion.li>
  );
}

function Face({ still, children }: { still: boolean; children: ReactNode }): ReactElement {
  const present = useIsPresent();
  return (
    <motion.div inert={!present} custom={still} variants={face} initial="hidden" animate="shown" exit="gone">
      {children}
    </motion.div>
  );
}

function View<K extends string>(props: MemoryRowProps<K>): ReactElement {
  const { note, onPin, agent = MEMORY.agent } = props;
  const pins = onPin !== undefined && props.kinds.find((kind) => kind.id === note.kind)?.pin !== false;
  return (
    <div className={styles.row} data-landing={props.landing === true ? '' : undefined}>
      {props.flash === undefined ? null : <span key={props.flash} className={styles.flash} aria-hidden="true" />}
      <MemoryFace note={note} words={props.words} agent={agent} zone={props.zone} />
      <div className={styles.rowActions}>
        <Tooltip content={MEMORY.editTip}>
          <button
            type="button"
            className={styles.iconButton}
            data-control="edit"
            aria-label={MEMORY.edit(note.text)}
            onClick={() => props.onEditingChange(true)}
          >
            <PenLine size={15} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </Tooltip>
        <Tooltip content={MEMORY.removeTip}>
          <button
            type="button"
            className={styles.iconButton}
            data-control="delete"
            aria-label={MEMORY.remove(note.text)}
            onClick={props.onDelete}
          >
            <Trash2 size={15} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </Tooltip>
        {pins ? (
          <Tooltip content={note.pinned ? MEMORY.pinnedTip(agent) : MEMORY.pinTip}>
            <button
              type="button"
              className={styles.iconButton}
              data-control="pin"
              aria-label={MEMORY.pin(note.text)}
              aria-pressed={note.pinned}
              onClick={() => onPin(!note.pinned)}
            >
              <Pin size={15} strokeWidth={1.75} fill={note.pinned ? 'currentColor' : 'none'} aria-hidden="true" />
            </button>
          </Tooltip>
        ) : null}
      </div>
    </div>
  );
}

function authorWords({ by, createdAt, updatedAt }: MemoryNote): string {
  return by === 'person' && updatedAt > createdAt ? MEMORY.changedByPerson : MEMORY.by[by];
}

const END_MARKS = new Set(['.', '!', '?', '…', ',', ';', ':', '。', '！', '？', '，', '；', '：']);

/** The text without its case, its spaces and its end marks. */
function plainWords(text: string): string {
  const words = splitWhitespace(text.toLowerCase()).join('');
  let end = words.length;
  while (end > 0 && END_MARKS.has(words[end - 1]!)) end -= 1;
  return words.slice(0, end);
}

/** The words of a note. The copy that flies in draws the same face, so it lands exactly on the row. */
export function MemoryFace<K extends string>({
  note,
  words = [],
  agent = MEMORY.agent,
  zone,
}: MemoryOwner & {
  note: MemoryNote<K>;
  words?: readonly string[];
}): ReactElement {
  const now = Date.now();
  // The words of the user as the note has them already: the line would say them twice, so the source has their link.
  const isSaidTwice = note.quote !== null && plainWords(note.quote) === plainWords(note.text);
  const quote = isSaidTwice ? null : note.quote;
  const facts: ReactNode[] = [
    isSaidTwice && note.quoteTo !== undefined && note.quoteTo !== null ? (
      <Link key="author" className={styles.quoteLink} to={note.quoteTo} title={MEMORY.quoteTip}>
        {authorWords(note)}
        <span className={styles.srOnly}>{`. ${MEMORY.quoteTip}`}</span>
      </Link>
    ) : (
      authorWords(note)
    ),
    <time key="day" dateTime={new Date(note.updatedAt).toISOString()} title={momentWords(note.updatedAt, now, zone)}>
      {dayWords(note.updatedAt, now, zone)}
    </time>,
  ];
  if (note.expiresAt !== null) facts.push(MEMORY.until(dayWords(note.expiresAt, now, zone)));
  // One with the last fact, so it never stands alone on a line.
  if (note.inPrompt)
    facts.push(
      <Fragment key="last">
        {facts.pop()}
        <span className={styles.inPrompt} title={MEMORY.inPrompt(agent)}>
          <MessageCircle size={12} strokeWidth={2} aria-hidden="true" />
          <span className={styles.srOnly}>, {MEMORY.inPrompt(agent)}</span>
        </span>
      </Fragment>,
    );
  return (
    <div className={styles.rowBody}>
      <p className={styles.rowText}>
        <Matched text={note.text} words={words} />
      </p>
      {quote === null || quote === '' ? null : (
        <p className={styles.rowQuote}>
          {note.quoteTo === undefined || note.quoteTo === null ? (
            <q>
              <Matched text={quote} words={words} />
            </q>
          ) : (
            <Link className={styles.quoteLink} to={note.quoteTo} title={MEMORY.quoteTip}>
              <q>
                <Matched text={quote} words={words} />
              </q>
              <span className={styles.srOnly}>{`. ${MEMORY.quoteTip}`}</span>
            </Link>
          )}
        </p>
      )}
      <p className={styles.rowMeta}>
        <Facts facts={facts} />
      </p>
    </div>
  );
}

function Editor<K extends string>({
  note,
  kinds,
  maxLength = NOTE_MAX,
  onSave,
  onEditingChange,
  draftOf,
  onDraft,
}: MemoryRowProps<K>): ReactElement {
  const [start] = useState<MemoryEdit<K>>(() => draftOf?.() ?? note);
  const [draft, setDraft] = useState(start.text);
  const [kind, setKind] = useState<K>(start.kind);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState('');
  const field = useRef<HTMLTextAreaElement>(null);
  const fieldId = useId();
  const hintId = useId();
  const text = splitWhitespace(draft).join(' ');
  const long = text.length > maxLength;

  useLayoutEffect(() => {
    const node = field.current;
    if (node === null) return;
    node.style.height = 'auto';
    node.style.height = `${node.scrollHeight}px`;
  }, [draft]);

  const submit = (event?: FormEvent): void => {
    event?.preventDefault();
    if (saving) return;
    if (text === '' || long) {
      if (text === '') setError(MEMORY.editEmpty);
      field.current?.focus();
      return;
    }
    if (text === note.text && kind === note.kind) {
      onEditingChange(false);
      return;
    }
    setSaving(true);
    setError('');
    onSave({ text, kind }).then(
      () => onEditingChange(false),
      (reason: unknown) => {
        setSaving(false);
        setError(failureText(reason, MEMORY.saveFailed));
      },
    );
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  const problem = error !== '' ? error : long ? MEMORY.tooLong(text.length, maxLength) : '';
  return (
    <form
      className={styles.editor}
      onSubmit={submit}
      onKeyDown={(event) => {
        // Keys of the open kind menu reach this form through the React tree, not the DOM tree.
        if (event.key !== 'Escape' || saving || !event.currentTarget.contains(event.target as Node)) return;
        event.preventDefault();
        event.stopPropagation();
        onEditingChange(false);
      }}
    >
      <label className={styles.srOnly} htmlFor={fieldId}>
        {MEMORY.note}
      </label>
      <textarea
        id={fieldId}
        ref={field}
        data-control="field"
        className={styles.editorField}
        rows={1}
        value={draft}
        readOnly={saving}
        aria-invalid={problem === '' ? undefined : true}
        aria-describedby={hintId}
        onChange={(event) => {
          setDraft(event.target.value);
          setError('');
          onDraft?.({ text: event.target.value, kind });
        }}
        onKeyDown={onKeyDown}
      />
      <div className={styles.editorFooter}>
        <CompactField className={styles.kindPick}>
          <Select
            label={MEMORY.kind}
            options={kinds.map((option) => ({ value: option.id, label: option.one }))}
            value={kind}
            disabled={saving}
            menuWidth="content"
            onValueChange={(next) => {
              setKind(next as K);
              onDraft?.({ text: draft, kind: next as K });
            }}
          />
        </CompactField>
        <p id={hintId} className={styles.editorHint} data-error={problem === '' ? undefined : ''} aria-live="polite">
          {problem === '' ? null : <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />}
          {problem === '' ? MEMORY.editHint : problem}
        </p>
        <div className={styles.editorActions}>
          <Button type="button" variant="ghost" size="sm" disabled={saving} onClick={() => onEditingChange(false)}>
            {MEMORY.cancel}
          </Button>
          <Button type="submit" variant="primary" size="sm" loading={saving}>
            {MEMORY.save}
          </Button>
        </div>
      </div>
    </form>
  );
}
