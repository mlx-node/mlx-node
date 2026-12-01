import { workModel } from '@/data/portato-run';
import { ChatThread } from '@dashboard/components/chat-thread';
import type { ReactNode } from 'react';

import { composer } from './chat-parts';
import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { Stage } from './Stage';
import { askCalls, openMarks, permissionChip, work } from './work-parts';

/**
 * The sheet's smallest good width. The row's header (its command takes an ellipsis, "Allowed by bypass · 258 ms"
 * does not) holds on one line down to 360 px in Chromium (Firefox and WebKit not measured). 424 is kept from the
 * earlier picture, so the output reads at the same size as before.
 */
const MIN = 424;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

/**
 * Bento, work: the recorded Work run's call that shows its change (`git diff`), open on its output, over the Work
 * message box with the run's model and mode. The box sits at the bottom of the cell, as in the app's window.
 *
 * The play: the call as the app draws it while the command runs (no output yet), for the call's recorded time, then
 * the call as recorded.
 */
export function WorkEdit() {
  const call = work.open;
  if (call.endTs === undefined) throw new Error('portato: the open call has no end time');
  const { output: _output, endTs: _endTs, ...started } = call;
  const pane = (thread: ReactNode) => (
    <Fit min={MIN} max={MAX} fill>
      <PortatoScope sheet fill>
        {thread}
        {composer(work.contextUsed, true, permissionChip('composer'), workModel)}
      </PortatoScope>
    </Fit>
  );
  return (
    <Stage
      name="work"
      fill
      config={{ runMs: call.endTs - call.ts }}
      frames={{
        running: pane(
          <ChatThread
            mode="work"
            entries={[{ ...started, status: 'in_progress' }]}
            turns={[]}
            turn={{ turnId: 'work', phase: 'running', startedAt: call.ts, wait: null }}
            asOfMs={call.ts}
            lastEnd={null}
            folder={work.folder}
            marks={openMarks}
            askCalls={askCalls}
          />,
        ),
      }}
    >
      {pane(
        <ChatThread
          mode="work"
          entries={[call]}
          turns={[]}
          turn={null}
          lastEnd={null}
          folder={work.folder}
          marks={openMarks}
          askCalls={askCalls}
        />,
      )}
    </Stage>
  );
}
