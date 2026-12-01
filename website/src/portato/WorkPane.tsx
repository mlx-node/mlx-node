import { workModel } from '@/data/portato-run';
import frameStyles from '@dashboard/components/arc-x/chat-frame/chat-frame.module.css';
import { ChatThread } from '@dashboard/components/chat-thread';

import { composer } from './chat-parts';
import { PortatoScope } from './PortatoScope';
import { askCalls, permissionChip, sliceMarks, work } from './work-parts';

/**
 * The Work window's pane alone, for a narrow page: the slice of the recorded run the recorder keeps (the end of its
 * first turn) and the message box, in the app's own message column.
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
          model={work.model}
          folder={work.folder}
          marks={sliceMarks}
          askCalls={askCalls}
        />
      </section>
      <div className={frameStyles.dockColumn}>
        {composer(work.contextUsed, true, permissionChip('composer'), workModel)}
      </div>
    </PortatoScope>
  );
}
