import { workModel } from '@/data/portato-run';
import { ChatFrame } from '@dashboard/components/arc-x/chat-frame/chat-frame';
import { InteractionPresence } from '@dashboard/components/arc-x/interaction-card/interaction-card';
import { ChatThread } from '@dashboard/components/chat-thread';
import { CHAT } from '@dashboard/lib/chat-strings';
import { ActivityToggle, ModeSwitch, NewButton, ThreadBar } from '@dashboard/pages/chat/thread-bar';
import { OpenFolderChip } from '@dashboard/pages/chat/work/folder-chip';
import { PermissionCard } from '@dashboard/pages/chat/work/permission';

import { AppWindow } from './AppWindow';
import { composer, listPane, REMOVE, threadMenu } from './chat-parts';
import { never, noop } from './still';
import { mergeAsk, permissionChip, waitingEntries, work, workGroups } from './work-parts';

/**
 * Portato's whole Work window in Ask: the folder and mode chips and the Activity toggle in the bar, the folder group in
 * the list, the mode chip in the message box. The thread is the last turn of the recorded run, whole ('done') or up to
 * the merge command that waits for an answer ('waiting'), so the window needs no scrolling. The run itself was in
 * Bypass; the rows of a call the person allowed carry no mark, so the same rows are what Ask shows.
 */
export function WorkWindow({ height, rail, state }: { height: number; rail?: boolean; state: 'waiting' | 'done' }) {
  const waiting = state === 'waiting';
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
            open={{ id: work.id, running: waiting, deleteOff: null, remove: REMOVE }}
            onRename={noop}
            folder={<OpenFolderChip folder={work.folder} />}
            permission={permissionChip('header', 'ask')}
            activity={<ActivityToggle open={false} running={0} needs={waiting ? 1 : 0} onToggle={noop} />}
            menu={threadMenu()}
          />
        }
        list={listPane(workGroups(waiting ? 'waiting' : 'idle', 'ask'), work.id, work.updatedAt)}
        listLabel={CHAT.conversations}
        listOpen
        onListOpenChange={noop}
        dock={composer(work.contextUsed, true, permissionChip('composer', 'ask'), workModel, waiting)}
      >
        {waiting ? (
          <ChatThread
            mode="work"
            entries={waitingEntries}
            turns={[]}
            turn={{ turnId: 'merge', phase: 'running', startedAt: work.entries[0]?.ts ?? 0, wait: null }}
            asOfMs={mergeAsk.openedAt + 1200}
            lastEnd={null}
            model={work.model}
            folder={work.folder}
            asking
            card={
              <InteractionPresence>
                <PermissionCard
                  key={mergeAsk.id}
                  interaction={mergeAsk}
                  permissionMode="ask"
                  folder={work.folder}
                  temp={null}
                  position={{ index: 1, count: 1 }}
                  composerRef={{ current: null }}
                  onAnswer={never}
                />
              </InteractionPresence>
            }
          />
        ) : (
          <ChatThread
            mode="work"
            entries={work.entries}
            turns={work.turns}
            turn={null}
            lastEnd={null}
            model={work.model}
            folder={work.folder}
          />
        )}
      </ChatFrame>
    </AppWindow>
  );
}
