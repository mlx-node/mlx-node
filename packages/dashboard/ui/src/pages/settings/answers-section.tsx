import { type ReactElement, useCallback, useEffect, useId, useRef, useState } from 'react';

import {
  ANSWER_THINKING_TOKENS,
  ANSWER_TOKENS_MAX,
  ANSWER_TOKENS_MIN,
  ANSWER_TOKENS_STEP,
} from '../../../../src/chat/answer-tokens.js';
import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { NumberField } from '../../components/arc/number-field/number-field';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration } from '../../lib/connection';
import { formatNumber } from '../../lib/format';
import { SETTINGS } from '../../lib/settings-strings';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import styles from './settings.module.css';

const TEXT = SETTINGS.answers;
const PATH = '/chat/work/settings';
/** Each accepted save stops the idle agents, so a number still being typed or held must not be sent. */
const SETTLE_MS = 800;

interface AnswerSettings {
  maxAnswerTokens: number;
}

/** Settings, Coding: how long one reply may be, in Chat and Work. Mount it with a key per connection. */
export function AnswersSection(): ReactElement {
  const titleId = useId();
  const noteId = useId();
  const { data, error, patch, reload } = useJson<AnswerSettings>(PATH);
  const [draft, setDraft] = useState<number | null>(null);
  const [connection] = useState(getConnectionGeneration);
  const unsent = useRef<number | null>(null);
  const timer = useRef<number | null>(null);
  const busy = useRef(false);

  const save = useCallback((): void => {
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    if (busy.current || unsent.current === null) return;
    const maxAnswerTokens = unsent.current;
    unsent.current = null;
    // The device changed under the page: this number is not for the new one.
    if (connection !== getConnectionGeneration()) return;
    busy.current = true;
    mutate<AnswerSettings>('PUT', PATH, { maxAnswerTokens })
      .then(
        (saved) => patch((current) => ({ ...current, maxAnswerTokens: saved.maxAnswerTokens })),
        () => {
          // A newer number waits: its own save says how that went.
          if (unsent.current !== null) return;
          toast.error(TEXT.saveFailed);
          reload();
        },
      )
      .finally(() => {
        busy.current = false;
        if (unsent.current === null) setDraft(null);
        else if (timer.current === null) save();
      });
  }, [connection, patch, reload]);

  useEffect(() => save, [save]);

  const change = (next: number): void => {
    setDraft(next);
    unsent.current = next;
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(save, SETTLE_MS);
  };

  const shown = draft ?? data?.maxAnswerTokens ?? null;
  // A paired computer with an older Portato answers without the number.
  const missing = shown === null && (error !== undefined || data !== undefined);

  return (
    <PageSection title={TEXT.title}>
      <div className={styles.group}>
        {missing ? (
          <p className={styles.status}>{TEXT.unavailable}</p>
        ) : (
          <div className={styles.toggleRow}>
            <div className={styles.toggleText}>
              <span id={titleId} className={styles.toggleTitle}>
                {TEXT.maxTokens}
              </span>
              <p id={noteId} className={styles.groupDescription}>
                {fill(TEXT.maxTokensNote, { thinking: formatNumber(ANSWER_THINKING_TOKENS) })}
              </p>
            </div>
            <div
              role="group"
              className={styles.rowNumber}
              aria-labelledby={titleId}
              aria-describedby={noteId}
              onBlur={(event) => {
                if (!event.currentTarget.contains(event.relatedTarget)) save();
              }}
            >
              {shown === null ? (
                <Placeholder width="100%" height={32} />
              ) : (
                <CompactField className={styles.size}>
                  <NumberField
                    label={TEXT.maxTokens}
                    size="sm"
                    min={ANSWER_TOKENS_MIN}
                    max={ANSWER_TOKENS_MAX}
                    step={ANSWER_TOKENS_STEP}
                    largeStep={ANSWER_TOKENS_STEP * 8}
                    limitHint={false}
                    description={fill(TEXT.range, {
                      min: formatNumber(ANSWER_TOKENS_MIN),
                      max: formatNumber(ANSWER_TOKENS_MAX),
                    })}
                    value={shown}
                    onValueChange={change}
                  />
                </CompactField>
              )}
            </div>
          </div>
        )}
      </div>
    </PageSection>
  );
}
