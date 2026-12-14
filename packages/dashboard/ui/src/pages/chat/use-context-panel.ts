/**
 * The Context panel of the conversation the page shows: open or not, and the agent's parts, read when it opens and
 * again after each answer's end, each compaction's end and each load or unload by the agent while it stays open.
 */

import { useEffect, useRef, useState } from 'react';

import type { CompactionReason, ContextParts, PermissionMark } from '../../lib/chat-types';
import type { TranscriptEntry } from '../../lib/types';
import { historyActions, onShowContext } from './history-actions';

export interface ContextPanelState {
  open: boolean;
  setOpen: (open: boolean) => void;
  /** The use the last read gave, for a page that has none of its own. */
  used: number | null;
  /**
   * The newest parts any read of this conversation gave: a later cold or failed read keeps them. Undefined while the
   * first read runs; null when no read gave parts.
   */
  parts: ContextParts | null | undefined;
  /** The newest read failed (no answer), as against an answer with no parts. */
  failed: boolean;
  /** The newest read said the use is the agent's count at an answer's end in this load; false until it answers. */
  measured: boolean;
}

interface Read {
  id: string;
  used: number | null;
  parts: ContextParts | null;
  failed: boolean;
  measured: boolean;
}

export interface ContextFacts {
  /**
   * The newest answer ended `end_turn` (a stopped or failed one can keep a bytes / 4 tool-result estimate), and no
   * finished compaction or conversation rewind came after it. The thread cannot tell a stored count from the agent's
   * count at that end: the host's `measured` does.
   */
  counted: boolean;
  /** The newest finished compaction; its counts and its summary's size are the agent's estimates. */
  last: { ts: number; before?: number; after?: number; summary?: number; reason?: CompactionReason } | null;
}

/** What the thread tells of the panel's numbers while no answer and no compaction runs. */
export function contextFacts(entries: readonly TranscriptEntry[], marks: readonly PermissionMark[]): ContextFacts {
  let end: Extract<TranscriptEntry, { kind: 'turn-end' }> | null = null;
  let done: Extract<TranscriptEntry, { kind: 'compaction' }> | null = null;
  for (let i = entries.length - 1; i >= 0 && (end === null || done === null); i -= 1) {
    const entry = entries[i]!;
    if (entry.kind === 'turn-end') end ??= entry;
    else if (entry.kind === 'compaction' && entry.outcome === 'done') done ??= entry;
  }
  const last =
    done === null
      ? null
      : {
          ts: done.ts,
          before: done.tokensBefore,
          after: done.tokensAfter,
          summary: done.summaryTokens,
          ...(done.reason === undefined ? {} : { reason: done.reason }),
        };
  if (end === null || end.stopReason !== 'end_turn' || (done !== null && done.ts > end.ts)) {
    return { counted: false, last };
  }
  const endTs = end.ts;
  const rewound = marks.some(
    (mark) => mark.kind === 'rewind' && (mark.mode === 'conversation' || mark.mode === 'all') && mark.at > endTs,
  );
  return { counted: !rewound, last };
}

/**
 * `conversationId` null: no panel (a new conversation has no ring). `turns` and `compactionEnd` change at each answer's
 * end and each manual compaction's end, `hot` when the agent loads or unloads the conversation, `model` when a model
 * change starts or ends (the host then drops `measured`); an open panel reads the parts again then.
 */
export function useContextPanel(
  conversationId: string | null,
  turns: number,
  compactionEnd: object | null,
  hot: boolean,
  model: string | null,
): ContextPanelState {
  const [open, setOpen] = useState(false);
  const [read, setRead] = useState<Read | null>(null);
  const asked = useRef(0);

  useEffect(() => {
    setOpen(false);
    setRead(null);
  }, [conversationId]);

  useEffect(
    () =>
      onShowContext((id) => {
        if (id === conversationId) setOpen(true);
      }),
    [conversationId],
  );

  useEffect(() => {
    if (!open || conversationId === null) return;
    const ask = ++asked.current;
    void historyActions.context(conversationId).then((answer) => {
      if (asked.current !== ask) return;
      setRead((before) => ({
        id: conversationId,
        used: answer?.used ?? null,
        parts: answer?.parts ?? (before !== null && before.id === conversationId ? before.parts : null),
        failed: answer === null,
        measured: answer?.measured === true,
      }));
    });
  }, [open, conversationId, turns, compactionEnd, hot, model]);

  useEffect(() => {
    if (!open) asked.current += 1;
  }, [open]);

  const current = read !== null && read.id === conversationId ? read : null;
  return {
    open,
    setOpen,
    used: current?.used ?? null,
    parts: current === null ? undefined : current.parts,
    failed: current?.failed ?? false,
    measured: current?.measured ?? false,
  };
}
