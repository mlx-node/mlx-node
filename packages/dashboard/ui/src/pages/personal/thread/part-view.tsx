import { memo, type ReactElement, type ReactNode, useMemo } from 'react';

import { attachmentView } from '../../../../../src/chat/attachment-rule.js';
import { NoticeLine } from '../../../components/arc-x/notice-line/notice-line';
import { ChatThread, type ChatThreadProps } from '../../../components/chat-thread';
import { subjectWords } from '../../../components/personal/subject';
import { THREAD } from '../../../components/personal/thread-strings';
import type { ConversationState } from '../../../lib/chat-store';
import type { TurnState } from '../../../lib/chat-types';
import type { TranscriptEntry } from '../../../lib/types';
import { ThreadLines } from './lines';
import type { ShownPart } from './parts';
import { type PartRows, sentAt } from './rows';
import type { Sending } from './sending';

/** What only the part with the live conversation has. */
export interface LiveFacts {
  conv: ConversationState | null;
  asOfMs: number | undefined;
  /** The message that the stream does not have yet. */
  isSending: boolean;
  host: ChatThreadProps['host'];
  modelSize: ChatThreadProps['modelSize'];
  onStatus: (sentence: string) => void;
  onTurnAction: ChatThreadProps['onTurnAction'];
  /** Why no message can go now. */
  blocked: string | undefined;
  /** The message whose files are still here. */
  keptFor: string | null;
}

const STARTING: TurnState = { turnId: '', phase: 'starting', startedAt: 0, wait: null };

/** The user's bubble until the stream carries the message. */
export function sentEntry({ text, inputs, ts }: Sending): TranscriptEntry {
  const entry: TranscriptEntry = { kind: 'user', ts, text, promptIndex: null };
  if (inputs.length > 0) entry.attachments = inputs.map(attachmentView);
  return entry;
}

/** The part as it stands with the message that is on its way. The stream can have it before the box knows. */
export function withSent(part: ShownPart, sending: Sending): ShownPart {
  const { id, entries, about } = part;
  const at = sentAt(id, entries, sending);
  const isIn = at !== -1;
  if (isIn && sending.about === null) return part;
  return {
    ...part,
    entries: isIn ? entries : [...entries, sentEntry(sending)],
    about: sending.about === null ? about : new Map(about).set(isIn ? at : entries.length, subjectWords(sending.about)),
  };
}

/** One session of the thread, its lines and cards between the turns. */
export const PartView = memo(function PartView({
  part,
  rows,
  name,
  live,
  end,
}: {
  part: ShownPart;
  rows: PartRows;
  name: string;
  /** Null for a part that ended. */
  live: LiveFacts | null;
  /** Under the newest turn, before the cards that came after it. */
  end?: ReactNode;
}): ReactElement {
  const { id, entries, turns, about, transcriptError } = part;
  const inserts = useMemo(
    () =>
      new Map([...rows.before].map(([index, lines]) => [index, <ThreadLines key={index} lines={lines} name={name} />])),
    [rows, name],
  );
  const conv = live?.conv ?? null;
  const turn = conv?.turn ?? null;
  const isStarting = live?.isSending === true && turn === null;
  return (
    <section data-part={id} className="min-w-0">
      <ChatThread
        conversationId={id}
        mode="personal"
        entries={entries}
        turns={turns}
        turn={live?.isSending === true ? (turn ?? STARTING) : turn}
        lastEnd={isStarting ? null : (conv?.lastEnd ?? null)}
        creating={isStarting}
        host={live?.host}
        modelSize={live?.modelSize}
        asOfMs={live?.asOfMs}
        model={conv?.conversation.modelId ?? null}
        compaction={conv?.compaction ?? null}
        retry={conv?.retry ?? null}
        live={conv?.live}
        onStatus={live?.onStatus}
        onTurnAction={live?.onTurnAction}
        actionDisabledReason={live?.blocked}
        keptFor={live?.keptFor}
        agentLive={conv?.conversation.hot === true}
        inserts={inserts}
        about={about}
        top={transcriptError === null ? undefined : <NoticeLine tone="warning" text={THREAD.partHurt} wrap />}
        after={
          <>
            {end}
            <ThreadLines lines={rows.after} name={name} />
          </>
        }
        isWhole
      />
    </section>
  );
});
