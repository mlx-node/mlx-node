import { ChatThread } from '@dashboard/components/chat-thread';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { askCalls, openMarks, work } from './work-parts';

/**
 * The sheet's smallest good width. The row's header (its command takes an ellipsis, "Allowed by bypass · 258 ms"
 * does not) holds on one line down to 360 px in Chromium (Firefox and WebKit not measured). 424 is kept from the
 * earlier picture, so the output reads at the same size as before.
 */
const MIN = 424;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

/** Bento, work: the recorded Work run's call that shows its change (`git diff`), open on its output. */
export function WorkEdit() {
  return (
    <Fit min={MIN} max={MAX}>
      <PortatoScope sheet>
        <ChatThread
          mode="work"
          entries={[work.open]}
          turns={[]}
          turn={null}
          lastEnd={null}
          folder={work.folder}
          marks={openMarks}
          askCalls={askCalls}
        />
      </PortatoScope>
    </Fit>
  );
}
