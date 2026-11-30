import { conversations, run } from '@/data/portato-run';
import frameStyles from '@dashboard/components/arc-x/chat-frame/chat-frame.module.css';
import { ChatThread } from '@dashboard/components/chat-thread';

import { composer } from './chat-parts';
import type { ChatConversation } from './ChatWindow';
import { PortatoScope } from './PortatoScope';

/**
 * The Chat window's pane alone, for a narrow page: the recorded thread and the message box in the app's own message
 * column. No window around it and no sticky dock (a sticky dock would stick to the site's viewport, not to the pane).
 */
export function ChatPane({ conversation }: { conversation: ChatConversation }) {
  const shown = conversations[conversation];
  return (
    <PortatoScope path="/chat">
      <section className={frameStyles.column} aria-label="Messages">
        <ChatThread
          mode="chat"
          entries={shown.entries}
          turns={shown.turns}
          turn={null}
          lastEnd={null}
          model={run.model.checkpoint}
        />
      </section>
      <div className={frameStyles.dockColumn}>{composer(shown.contextUsed, false)}</div>
    </PortatoScope>
  );
}
