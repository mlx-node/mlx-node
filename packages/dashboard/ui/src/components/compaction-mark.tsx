import { FoldVertical } from 'lucide-react';
import type { ReactElement } from 'react';

import { CHAT } from '../lib/chat-strings';
import { compactionText } from '../lib/chat-turns';
import { formatClock } from '../lib/format';
import type { TranscriptEntry } from '../lib/types';
import { RuleLabel } from './arc-x/event-row/event-row';
import { Tooltip } from './arc/tooltip/tooltip';
import styles from './compaction-mark.module.css';

/** Tooltip copy for a compaction marker: distinguishes completed summaries from failed/stopped attempts. */
export function compactionMarkTip(entry: Extract<TranscriptEntry, { kind: 'compaction' }>): string | null {
  if (entry.reason !== 'model-switch') return null;
  return entry.outcome === 'done' ? CHAT.compactingModelSwitchHelp : CHAT.compactedModelSwitchAttemptHelp;
}

/** Where the agent compacted the conversation: a quiet rule with the counts and the time. */
export function CompactionMark({ entry }: { entry: Extract<TranscriptEntry, { kind: 'compaction' }> }): ReactElement {
  const text = entry.ts > 0 ? `${compactionText(entry)} · ${formatClock(entry.ts)}` : compactionText(entry);
  const tip = compactionMarkTip(entry);
  const mark =
    tip !== null ? (
      <Tooltip content={tip}>
        <span data-compaction-mark={entry.outcome} className={styles.tip} tabIndex={0}>
          {text}
        </span>
      </Tooltip>
    ) : (
      <span data-compaction-mark={entry.outcome}>{text}</span>
    );
  return (
    <RuleLabel tone={entry.outcome === 'failed' ? 'danger' : 'neutral'}>
      <FoldVertical size={12} strokeWidth={1.75} aria-hidden="true" />
      {mark}
    </RuleLabel>
  );
}
