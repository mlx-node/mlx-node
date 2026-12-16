import { conversations, pdfModel } from '@/data/portato-run';
import { ChatFrame } from '@dashboard/components/arc-x/chat-frame/chat-frame';
import type { ConversationGroup } from '@dashboard/components/arc-x/conversation-list/conversation-list';
import { ChatThread } from '@dashboard/components/chat-thread';
import { CHAT } from '@dashboard/lib/chat-strings';
import { ModeSwitch, NewButton, ThreadBar } from '@dashboard/pages/chat/thread-bar';

import { AppWindow } from './AppWindow';
import { composer, listPane, REMOVE, threadMenu } from './chat-parts';
import { noop } from './still';

/** The list column: the conversation on screen, the one row of its capture's list a picture keeps. */
function groups(): ConversationGroup[] {
  const row = conversations.pdf;
  return [
    {
      key: 'today',
      label: 'Today',
      items: [{ id: row.id, title: row.title, mode: 'chat', updatedAt: row.updatedAt, state: 'idle' }],
    },
  ];
}

/**
 * Portato's whole Chat window, built from the app's own parts the way pages/chat.tsx puts them together: the chat
 * frame with its list, the recorded thread and the message box, in the app's window (AppWindow). Its design width is
 * 1120: there the thread column holds the PDF answer's table without a wrapped cell.
 */
export function ChatWindow({ height, rail }: { height: number; rail?: boolean }) {
  const shown = conversations.pdf;
  return (
    <AppWindow title={shown.title} height={height} rail={rail}>
      <ChatFrame
        barStart={
          <>
            <ModeSwitch mode="chat" active={[]} onChange={noop} />
            <NewButton mode="chat" onNew={noop} />
          </>
        }
        barEnd={
          <ThreadBar
            title={shown.title}
            open={{ id: shown.id, running: false, deleteOff: null, remove: REMOVE }}
            onRename={noop}
            menu={threadMenu()}
          />
        }
        list={listPane(groups(), shown.id, shown.now)}
        listLabel={CHAT.conversations}
        listOpen
        onListOpenChange={noop}
        dock={composer(shown.contextUsed, false, undefined, pdfModel)}
      >
        <ChatThread
          mode="chat"
          entries={shown.entries}
          turns={shown.turns}
          turn={null}
          lastEnd={null}
          model={pdfModel.checkpoint}
        />
      </ChatFrame>
    </AppWindow>
  );
}
