import { conversations, run, type RecordedConversation } from '@/data/portato-run';
import { ChatFrame } from '@dashboard/components/arc-x/chat-frame/chat-frame';
import type { ConversationGroup } from '@dashboard/components/arc-x/conversation-list/conversation-list';
import { ChatThread } from '@dashboard/components/chat-thread';
import { CHAT } from '@dashboard/lib/chat-strings';
import { ModeSwitch, NewButton, ThreadBar } from '@dashboard/pages/chat/thread-bar';

import { AppWindow } from './AppWindow';
import { composer, listPane, REMOVE, threadMenu } from './chat-parts';
import { noop } from './still';

export type ChatConversation = 'typescript' | 'python';

/** The list column as the capture showed it: the conversation on screen, and for Python the TypeScript one too. */
function groups(conversation: ChatConversation): ConversationGroup[] {
  const shown: RecordedConversation[] =
    conversation === 'python' ? [conversations.python, conversations.typescript] : [conversations.typescript];
  return [
    {
      key: 'today',
      label: 'Today',
      items: shown.map((row) => ({
        id: row.id,
        title: row.title,
        mode: 'chat' as const,
        updatedAt: row.updatedAt,
        state: 'idle' as const,
      })),
    },
  ];
}

/**
 * Portato's whole Chat window, built from the app's own parts the way pages/chat.tsx puts them together: the chat
 * frame with its list, the recorded thread and the message box, in the app's window (AppWindow). Its design width is
 * 1120: there the thread column holds every code row.
 */
export function ChatWindow({ conversation, height }: { conversation: ChatConversation; height: number }) {
  const shown = conversations[conversation];
  return (
    <AppWindow title={shown.title} height={height}>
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
        list={listPane(groups(conversation), shown.id, shown.now)}
        listLabel={CHAT.conversations}
        listOpen
        onListOpenChange={noop}
        dock={composer(shown.contextUsed, false)}
      >
        <ChatThread
          mode="chat"
          entries={shown.entries}
          turns={shown.turns}
          turn={null}
          lastEnd={null}
          model={run.model.checkpoint}
        />
      </ChatFrame>
    </AppWindow>
  );
}
