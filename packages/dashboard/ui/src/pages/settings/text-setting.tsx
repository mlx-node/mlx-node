import { type KeyboardEvent, type ReactElement, useCallback, useEffect, useRef, useState } from 'react';

import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { Button } from '../../components/arc/button/button';
import { Input } from '../../components/arc/input/input';
import { Textarea } from '../../components/arc/textarea/textarea';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration } from '../../lib/connection';
import { SETTINGS_PERSONAL } from '../../lib/personal/personal-settings-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { splitWhitespace } from '../../lib/text-scan';
import { toast } from '../../lib/toast';
import styles from './personal.module.css';

const SETTLE_MS = 800;

export interface TextSettingProps {
  label: string;
  /** What is saved. */
  value: string;
  limit: number;
  placeholder?: string;
  /** Several lines. */
  isLong?: boolean;
  /** An empty text is no answer: the saved one comes back. */
  isRequired?: boolean;
  onSave: (text: string) => Promise<unknown>;
}

/**
 * A text that is saved when the typing rests, with Enter, and when the field or the page is left; Escape brings the
 * saved one back before that. A text that was not saved stays in the field with the reason. Mount it with a key per
 * connection.
 */
export function TextSetting(props: TextSettingProps): ReactElement {
  const { label, value, limit, placeholder, isLong = false } = props;
  /** What the field shows while it is not the saved text. */
  const [draft, setDraft] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [isSaving, setSaving] = useState(false);
  const [connection] = useState(getConnectionGeneration);
  const unsent = useRef<string | null>(null);
  const timer = useRef<number | null>(null);
  const lastSave = useRef(0);
  const hasFocus = useRef(false);
  const isGone = useRef(false);
  const latest = useRef(props);
  useEffect(() => {
    latest.current = props;
  });

  /** False when there is nothing to save. */
  const save = useCallback((): boolean => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    const typed = unsent.current;
    unsent.current = null;
    // The device changed under the page: this text is not for the new one.
    if (typed === null || connection !== getConnectionGeneration()) return false;
    const now = latest.current;
    const text = now.isLong === true ? typed.trim() : splitWhitespace(typed).join(' ');
    if (text === now.value || (text === '' && now.isRequired === true)) return false;
    lastSave.current += 1;
    const id = lastSave.current;
    setSaving(true);
    now.onSave(text).then(
      () => {
        if (id !== lastSave.current) return;
        setSaving(false);
        setProblem(null);
        // While the caret is in it, the text stays as it was typed.
        if (!hasFocus.current && unsent.current === null) setDraft(null);
      },
      (error: unknown) => {
        // A later text is on its way: what becomes of that one counts.
        if (id !== lastSave.current) return;
        if (isGone.current) {
          toast.error(SETTINGS_PERSONAL.saveFailed, { description: `${now.label}: ${typed}` });
          return;
        }
        setSaving(false);
        setProblem(problemWords(error));
        setDraft((current) => current ?? typed);
      },
    );
    return true;
  }, [connection]);
  useEffect(() => {
    isGone.current = false;
    return () => {
      isGone.current = true;
      save();
    };
  }, [save]);

  /** Escape gives up a text that is not on its way yet. */
  const onEscape = (event: KeyboardEvent): void => {
    if (event.key !== 'Escape' || event.nativeEvent.isComposing || unsent.current === null) return;
    event.preventDefault();
    event.stopPropagation();
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    unsent.current = null;
    setDraft(null);
  };

  const field = {
    label,
    placeholder,
    maxLength: limit,
    value: draft ?? value,
    error: problem === null ? undefined : fill(SETTINGS_PERSONAL.notSaved, { reason: problem }),
    onChange: ({ target }: { target: { value: string } }): void => {
      setDraft(target.value);
      setProblem(null);
      unsent.current = target.value;
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = window.setTimeout(save, SETTLE_MS);
    },
    onFocus: (): void => {
      hasFocus.current = true;
    },
    onBlur: (): void => {
      hasFocus.current = false;
      if (!save() && !isSaving && problem === null) setDraft(null);
    },
  };
  return (
    <div className={styles.field}>
      <CompactField className={styles.text}>
        {isLong ? (
          <Textarea {...field} rows={3} onKeyDown={onEscape} />
        ) : (
          <Input
            {...field}
            autoComplete="off"
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.nativeEvent.isComposing) save();
              onEscape(event);
            }}
          />
        )}
      </CompactField>
      {problem === null ? null : (
        <Button
          size="sm"
          variant="secondary"
          loading={isSaving}
          onClick={() => {
            unsent.current = draft;
            if (save()) return;
            setProblem(null);
            setDraft(null);
          }}
        >
          {SETTINGS_PERSONAL.again}
        </Button>
      )}
    </div>
  );
}
