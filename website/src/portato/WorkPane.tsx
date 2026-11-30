import { run } from '@/data/portato-run';
import frameStyles from '@dashboard/components/arc-x/chat-frame/chat-frame.module.css';
import { ChatThread } from '@dashboard/components/chat-thread';

import { composer } from './chat-parts';
import { PortatoScope } from './PortatoScope';
import { askCalls, editMarks, permissionChip, work } from './work-parts';

/**
 * The Work window's pane alone, for a narrow page: the tail of the recorded run (from the answer that starts "Found a
 * bug." to the end, the part the recorder keeps) and the message box, in the app's own message column.
 */
export function WorkPane() {
  return (
    <PortatoScope path="/chat">
      <section className={frameStyles.column} aria-label="Messages">
        <ChatThread
          mode="work"
          entries={work.entries}
          turns={work.turns}
          turn={null}
          lastEnd={null}
          model={run.model.checkpoint}
          folder={work.folder}
          marks={editMarks()}
          askCalls={askCalls}
        />
      </section>
      <div className={frameStyles.dockColumn}>{composer(work.contextUsed, true, permissionChip('composer'))}</div>
    </PortatoScope>
  );
}
