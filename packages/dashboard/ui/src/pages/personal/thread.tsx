import type { ReactElement } from 'react';

import { Panel } from '../../components/arc-x/panel/panel';
import { useThreadPart, useThreadParts } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { placeCards } from '../../lib/personal/place-cards';
import { usePersonalValue } from '../../lib/personal/state';
import { type TimeWords, useTimes } from '../../lib/personal/times';
import { personalCallOf, personalCallWords } from '../../lib/personal/tools';
import type { PersonalMessage, ThreadPart } from '../../lib/personal/types';
import type { TranscriptEntry } from '../../lib/types';
import { Page } from '../../shell/page';
import { LiveList, ShowMore } from './live-list';

function Line({ who, text }: { who: string; text: string }): ReactElement {
  return (
    <li className="grid gap-0.5">
      <span className="text-caption text-secondary">{who}</span>
      <span className="text-body whitespace-pre-wrap">{text}</span>
    </li>
  );
}

function EntryRow({ entry, name, times }: { entry: TranscriptEntry; name: string; times: TimeWords }) {
  if (entry.kind === 'user') return <Line who={PERSONAL.thread.you} text={entry.text} />;
  if (entry.kind === 'assistant') return <Line who={name} text={entry.text} />;
  if (entry.kind !== 'tool') return null;
  const call = personalCallOf(entry);
  return (
    <li className="text-caption text-secondary">
      {call === null ? entry.title : personalCallWords(call, times.local)}
    </li>
  );
}

function CardRow({ message, times }: { message: PersonalMessage; times: TimeWords }): ReactElement {
  const from = `${PERSONAL.kinds[message.kind]} · ${message.title} · ${times.clock(message.at)}`;
  return <Line who={from} text={message.question === null ? message.text : `${message.text} ${message.question}`} />;
}

function Part({ part, name, times }: { part: ThreadPart; name: string; times: TimeWords }): ReactElement {
  const body = useThreadPart(part.sessionId);
  return (
    <Panel title={times.dayLine(part.startedAt)}>
      <LiveList
        live={body}
        isEmpty={({ entries, messages }) => entries.length + messages.length === 0}
        empty={PERSONAL.thread.empty}
      >
        {({ entries, messages }) => (
          <ol className="grid gap-4">
            {placeCards(entries, messages).map((row) =>
              row.type === 'card' ? (
                <CardRow key={row.message.id} message={row.message} times={times} />
              ) : (
                <EntryRow key={row.index} entry={entries[row.index]!} name={name} times={times} />
              ),
            )}
          </ol>
        )}
      </LiveList>
    </Panel>
  );
}

/** The one conversation with Personal, its messages in their places. */
export default function Thread(): ReactElement {
  const parts = useThreadParts();
  const times = useTimes();
  const name = usePersonalValue((state) => state?.agentName ?? PERSONAL.title);
  return (
    <Page width="reading">
      <ShowMore live={parts} label={PERSONAL.thread.earlier} />
      <LiveList live={parts} isEmpty={({ rows }) => rows.length === 0} empty={PERSONAL.thread.empty}>
        {({ rows }) =>
          [...rows].reverse().map((part) => <Part key={part.sessionId} part={part} name={name} times={times} />)
        }
      </LiveList>
    </Page>
  );
}
