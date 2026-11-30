import { ChatThread } from '@dashboard/components/chat-thread';
import type { TranscriptEntry } from '@dashboard/lib/types';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { askCalls, editMarks, work } from './work-parts';

/**
 * The sheet's smallest good width: the card's header, its "Allowed by auto" line and every diff row hold on one line
 * with no ellipsis down to 412 px in Chromium, Firefox and WebKit (at 408 the file name takes an ellipsis), so 12 px
 * are spare.
 */
const MIN = 424;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

/** The edit call's entry: one entry of the recorded transcript, unchanged. */
function editEntry(): TranscriptEntry {
  const found = work.entries.find((entry) => entry.kind === 'tool' && entry.id === work.editCallId);
  if (found === undefined) throw new Error('portato: the Work transcript has no edit entry');
  return found;
}

/** Bento, work: the Edited card of the recorded Work run, its diff open. */
export function WorkEdit() {
  return (
    <Fit min={MIN} max={MAX}>
      <PortatoScope sheet>
        <ChatThread
          mode="work"
          entries={[editEntry()]}
          turns={[]}
          turn={null}
          lastEnd={null}
          folder={work.folder}
          marks={editMarks()}
          askCalls={askCalls}
        />
      </PortatoScope>
    </Fit>
  );
}
