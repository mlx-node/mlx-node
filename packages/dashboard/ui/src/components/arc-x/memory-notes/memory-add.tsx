// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, CircleAlert, Plus } from 'lucide-react';
import { useEffect, useId, useRef, useState, type FormEvent, type ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import { splitWhitespace } from '../../../lib/text-scan';
import { Button } from '../../arc/button/button';
import { Select } from '../../arc/select/select';
import { CompactField } from '../compact-field/compact-field';
import type { MemoryArrival } from './memory-groups';
import styles from './memory-notes.module.css';
import { AutoHeight, failureText } from './memory-parts';
import { NOTE_MAX, type MemoryEdit } from './memory-row';
import { MEMORY, type MemoryKind } from './memory-words';

/** A note that is not added yet. `kind` null: the user picked none. */
export interface NoteDraft<K extends string = string> {
  text: string;
  kind: K | null;
}

export interface MemoryAddRowProps<K extends string = string> {
  kinds: readonly MemoryKind<K>[];
  /** The kind until the user picks one, and the kind of a filter that changes over an empty field. Default the first. */
  defaultKind?: K;
  /** What the field starts with: words that were typed and not added when it was last here. */
  draft?: NoteDraft<K> | null;
  /** Each change of the field and the kind. */
  onDraft?: (draft: NoteDraft<K>) => void;
  /** Characters a note may have. Default 400. */
  maxLength?: number;
  /** Resolves with the id of the new note. A rejection shows its message under the field and keeps the text. */
  onAdd: (note: MemoryEdit<K>) => Promise<string>;
  /** Pass it on as the `arrival` of `MemoryGroups`: the text glides from the field to its row. */
  onArrive?: (arrival: MemoryArrival) => void;
}

const ADDED_MS = 2_200;
/** From the row's corner to the middle of its first line; the copy starts with its text over the field's. */
const ROW_TEXT = { x: 12, y: 18 };

/** One line to write a note, its kind, and Add. */
export function MemoryAddRow<K extends string>({
  kinds,
  defaultKind,
  draft: start = null,
  onDraft,
  maxLength = NOTE_MAX,
  onAdd,
  onArrive,
}: MemoryAddRowProps<K>): ReactElement {
  const offered = defaultKind ?? kinds[0]?.id;
  const [{ text: draft, kind: picked }, setNote] = useState<NoteDraft<K>>(start ?? { text: '', kind: null });
  const [lastOffered, setLastOffered] = useState(offered);
  if (lastOffered !== offered) {
    setLastOffered(offered);
    // Words that are there keep the kind they were begun with.
    setNote({ text: draft, kind: draft === '' ? null : (picked ?? lastOffered ?? null) });
  }
  const kind = picked ?? offered;
  const change = (next: NoteDraft<K>): void => {
    setNote(next);
    // Words have a kind from the start: the filter can be another one when they come back.
    onDraft?.(next.text === '' ? next : { text: next.text, kind: next.kind ?? offered ?? null });
  };
  const [saving, setSaving] = useState(false);
  const [added, setAdded] = useState('');
  const [error, setError] = useState('');
  const field = useRef<HTMLInputElement>(null);
  const fieldId = useId();
  const problemId = useId();
  const text = splitWhitespace(draft).join(' ');
  const long = text.length > maxLength;

  useEffect(() => {
    if (added === '') return;
    const timer = window.setTimeout(() => setAdded(''), ADDED_MS);
    return () => window.clearTimeout(timer);
  }, [added]);

  const submit = (event: FormEvent): void => {
    event.preventDefault();
    if (saving || text === '' || long || kind === undefined) return;
    setSaving(true);
    setAdded('');
    setError('');
    onAdd({ text, kind }).then(
      (id) => {
        setSaving(false);
        const box = field.current?.getBoundingClientRect();
        if (box !== undefined)
          onArrive?.({ id, from: { x: box.left - ROW_TEXT.x, y: box.top + box.height / 2 - ROW_TEXT.y } });
        change({ text: '', kind: picked });
        setAdded(MEMORY.addedTo(kinds.find((option) => option.id === kind)?.label ?? kind));
      },
      (reason: unknown) => {
        setSaving(false);
        setError(failureText(reason, MEMORY.saveFailed));
      },
    );
  };

  const problem = error !== '' ? error : long ? MEMORY.tooLong(text.length, maxLength) : '';
  return (
    <form className={cn(styles.part, styles.add)} onSubmit={submit}>
      <div className={styles.addMain}>
        <Plus className={styles.addIcon} size={16} strokeWidth={1.75} aria-hidden="true" />
        <label className={styles.srOnly} htmlFor={fieldId}>
          {MEMORY.addField}
        </label>
        <input
          id={fieldId}
          ref={field}
          className={styles.addField}
          placeholder={MEMORY.addField}
          value={draft}
          readOnly={saving}
          autoComplete="off"
          aria-invalid={problem === '' ? undefined : true}
          aria-describedby={problemId}
          onChange={(event) => {
            change({ text: event.target.value, kind: picked });
            setError('');
          }}
        />
        <div className={styles.addEnd}>
          <CompactField className={styles.kindPick}>
            <Select
              label={MEMORY.kind}
              options={kinds.map((option) => ({ value: option.id, label: option.one }))}
              value={kind}
              disabled={saving}
              menuWidth="content"
              onValueChange={(next) => change({ text: draft, kind: next as K })}
            />
          </CompactField>
          <Button
            type="submit"
            variant={text === '' || long ? 'secondary' : 'primary'}
            size="sm"
            loading={saving}
            aria-disabled={(text === '' && added === '') || long || undefined}
          >
            {added !== '' && text === '' ? (
              <>
                <Check className={styles.ok} size={14} strokeWidth={2} aria-hidden="true" />
                {MEMORY.added}
              </>
            ) : (
              MEMORY.add
            )}
          </Button>
        </div>
      </div>
      <AutoHeight>
        <p id={problemId} className={styles.addProblem} aria-live="polite">
          {problem === '' ? null : (
            <span>
              <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
              {problem}
            </span>
          )}
        </p>
      </AutoHeight>
      <span className={styles.srOnly} role="status">
        {added}
      </span>
    </form>
  );
}
