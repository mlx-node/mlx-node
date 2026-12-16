import { workModel } from '@/data/portato-run';
import { ChatFrame } from '@dashboard/components/arc-x/chat-frame/chat-frame';
import { ChatThread } from '@dashboard/components/chat-thread';
import { CHAT } from '@dashboard/lib/chat-strings';
import { ActivityToggle, ModeSwitch, NewButton, ThreadBar } from '@dashboard/pages/chat/thread-bar';
import { OpenFolderChip } from '@dashboard/pages/chat/work/folder-chip';

import { AppWindow } from './AppWindow';
import { composer, listPane, REMOVE, threadMenu } from './chat-parts';
import { noop } from './still';
import { askCalls, permissionChip, sliceMarks, work, workGroups } from './work-parts';

/**
 * Portato's whole Work window: the folder and mode chips and the Activity toggle in the bar, the folder group in the
 * list, the mode chip in the message box. The thread is the slice of the recorded run the recorder keeps (the end of
 * its first turn, from the answer that starts "Verified:"), so the window needs no scrolling. The whole run shown at
 * its end would need a scroll position, and WebKit does not start a reversed scroller at its end reliably (it lands 0
 * to 109 px off, depending on when the fonts arrive), so the bar would cut a row there.
 */
export function WorkWindow({ height, rail }: { height: number; rail?: boolean }) {
  return (
    <AppWindow title={work.title} height={height} rail={rail}>
      <ChatFrame
        barStart={
          <>
            <ModeSwitch mode="work" active={[]} onChange={noop} />
            <NewButton mode="work" onNew={noop} />
          </>
        }
        barEnd={
          <ThreadBar
            title={work.title}
            open={{ id: work.id, running: false, deleteOff: null, remove: REMOVE }}
            onRename={noop}
            folder={<OpenFolderChip folder={work.folder} />}
            permission={permissionChip('header')}
            activity={<ActivityToggle open={false} running={0} needs={0} onToggle={noop} />}
            menu={threadMenu()}
          />
        }
        list={listPane(workGroups(), work.id, work.now)}
        listLabel={CHAT.conversations}
        listOpen
        onListOpenChange={noop}
        dock={composer(work.contextUsed, true, permissionChip('composer'), workModel)}
      >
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
      </ChatFrame>
    </AppWindow>
  );
}
