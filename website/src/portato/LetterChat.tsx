import { conversations, run } from '@/data/portato-run';
import { ChatThread } from '@dashboard/components/chat-thread';
import type { TranscriptEntry } from '@dashboard/lib/types';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';

/**
 * The sheet's smallest good width: the table's row labels break as they do at the widest down to 372 px in Chromium
 * (368 breaks "What it is"; Firefox and WebKit not measured), so 28 px are spare.
 */
const MIN = 400;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

/** The answer's Markdown up to the end of its first table. */
function throughTable(text: string): string {
  const lines = text.split('\n');
  let at = lines.findIndex((line) => line.startsWith('|'));
  if (at === -1) throw new Error('portato: the letter answer has no table');
  while (at < lines.length && lines[at]!.startsWith('|')) at += 1;
  return lines.slice(0, at).join('\n');
}

/**
 * The turn with its answer cut after the table: the answer's last two paragraphs would make the row taller than every
 * other row of the bento. The turn end stays, so the thread draws the turn's stats line (without it the app reads the
 * turn as one that did not finish).
 */
function leadingPart(): TranscriptEntry[] {
  const entries = conversations.letter.entries;
  if (entries.filter((entry) => entry.kind === 'assistant').length !== 1)
    throw new Error('portato: the letter turn has not one answer');
  return entries.map((entry) => (entry.kind === 'assistant' ? { ...entry, text: throughTable(entry.text) } : entry));
}

/** Bento, chat: the recorded reply to the photo of a letter (the /portato hero's turn), as the app's thread draws it. */
export function LetterChat() {
  return (
    <Fit min={MIN} max={MAX}>
      <PortatoScope sheet>
        <ChatThread
          mode="chat"
          entries={leadingPart()}
          turns={conversations.letter.turns}
          turn={null}
          lastEnd={null}
          model={run.model.checkpoint}
        />
      </PortatoScope>
    </Fit>
  );
}
