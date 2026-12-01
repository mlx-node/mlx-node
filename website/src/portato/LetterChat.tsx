import { conversations, run } from '@/data/portato-run';
import { ChatThread } from '@dashboard/components/chat-thread';
import type { ReactNode } from 'react';

import { composer } from './chat-parts';
import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { Stage } from './Stage';

/**
 * The sheet's smallest good width: the table's row labels break as they do at the widest down to 372 px in Chromium
 * (368 breaks "What it is"; Firefox and WebKit not measured), so 28 px are spare.
 */
const MIN = 400;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

/**
 * Bento, chat: the recorded reply to the photo of a letter (the /portato hero's turn) as the app's thread draws it,
 * over the app's message box. The box sits at the bottom of the cell, as it sits at the bottom of the app's window.
 *
 * The play: the thread while the model thinks (the app's live Thought row), then the answer arriving at the turn's
 * recorded decode speed, then the stats line. The waits are cut short: the 8.7 s before the first token is not
 * played, and the 15.2 s of thinking pass on the row's own clock in `thinkSeconds`. The answer's share of the turn's
 * tokens is not recorded, so it is the turn's tokens less the thinking time at the decode speed.
 */
export function LetterChat() {
  const shown = conversations.letter;
  const [user, thought] = shown.entries;
  const turn = shown.turns[0];
  if (user?.kind !== 'user' || thought?.kind !== 'thinking' || thought.endTs === undefined || turn === undefined)
    throw new Error('portato: the letter turn is not a prompt, a timed thought and an answer');
  const tps = turn.decodeTps;
  if (tps === null || tps === undefined) throw new Error('portato: the letter turn has no decode speed');
  const thinkMs = thought.endTs - thought.ts;
  const answerTokens = Math.max(1, Math.round(turn.outputTokens - (thinkMs / 1000) * tps));
  const pane = (thread: ReactNode) => (
    <Fit min={MIN} max={MAX} fill>
      <PortatoScope sheet fill>
        {thread}
        {composer(shown.contextUsed, false)}
      </PortatoScope>
    </Fit>
  );
  return (
    <Stage
      name="chat"
      fill
      config={{ thinkMs, thinkSeconds: 1.6, answerSeconds: answerTokens / tps }}
      frames={{
        thinking: pane(
          <ChatThread
            mode="chat"
            entries={[user, { kind: 'thinking', ts: thought.ts, text: '', timed: true }]}
            turns={[]}
            turn={{ turnId: 'letter', phase: 'running', startedAt: user.ts, wait: null }}
            asOfMs={thought.ts}
            lastEnd={null}
            model={run.model.checkpoint}
          />,
        ),
      }}
    >
      {pane(
        <ChatThread
          mode="chat"
          entries={shown.entries}
          turns={shown.turns}
          turn={null}
          lastEnd={null}
          model={run.model.checkpoint}
        />,
      )}
    </Stage>
  );
}
