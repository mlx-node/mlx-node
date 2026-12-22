import type { ReactElement } from 'react';

import { Panel } from '../../components/arc-x/panel/panel';
import { useNotes } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { useTimes } from '../../lib/personal/times';
import { NOTE_KINDS } from '../../lib/personal/types';
import { Page } from '../../shell/page';
import { LiveList, ShowMore } from './live-list';

/** What Personal knows about the user, by kind. */
export default function Memory(): ReactElement {
  const notes = useNotes();
  const times = useTimes();
  return (
    <Page>
      <LiveList live={notes} isEmpty={({ rows }) => rows.length === 0} empty={PERSONAL.notes.empty}>
        {({ rows }) =>
          NOTE_KINDS.map((kind) => ({ kind, list: rows.filter((note) => note.kind === kind) }))
            .filter(({ list }) => list.length > 0)
            .map(({ kind, list }) => (
              <Panel key={kind} title={PERSONAL.noteKinds[kind]}>
                <ul className="grid gap-3">
                  {list.map((note) => (
                    <li key={note.id} className="grid gap-0.5">
                      <span className="text-body">{note.text}</span>
                      <span className="text-caption text-secondary">
                        {PERSONAL.noteAuthors[note.by]} · {times.day(note.updatedAt)}
                      </span>
                    </li>
                  ))}
                </ul>
              </Panel>
            ))
        }
      </LiveList>
      <ShowMore live={notes} />
    </Page>
  );
}
