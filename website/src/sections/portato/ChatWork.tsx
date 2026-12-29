import { ModeExamples } from '@/portato/ModeExamples';
import { MODES, modeName, modeNote } from '@/portato/permission-modes';
import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';
import { SectionHeader } from '@/ui/SectionHeader';
import { TermList } from '@/ui/TermList';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import { BothModes } from './BothModes';
import styles from './portato.module.css';

const CELLS: JoinedCell[] = [
  {
    title: 'Chat',
    text: 'Attach text files, pictures and PDFs. Chat can search the web through a provider you pick, and open pages in Peek while you watch. It has no shell.',
  },
  {
    id: 'work',
    title: 'Work',
    text: 'Each file edit is a diff and each command shows its output. The agent can open your dev server in Peek to check its changes while you watch.',
  },
];

/**
 * Both modes in one picture (`modes` is the island that switches it), then as a joined pair, then the permission modes
 * with the app's own control (`picker`) beside one edit as each mode meets it. Without JavaScript the picture shows
 * Chat, the modes are a list and the edit shows Ask.
 */
export default function ChatWork({ modes, picker }: { modes: ReactNode; picker: ReactNode }) {
  return (
    <section id="chat-work" className={l.section} aria-labelledby="chat-work-title">
      <div className={l.inner}>
        <SectionHeader
          id="chat-work-title"
          title="Chat, or hand over a folder"
          lead="Chat talks to a local model. Work gives the same agent a folder you choose, with a shell, your files and your MCP servers."
        />
        <div className={styles.stack}>
          <BothModes control={modes} />
          <JoinedCells cells={CELLS} />
          <div className={styles.modes}>
            <div className={styles.block}>
              <h3 className={l.subheading}>Pick how much Work may do on its own</h3>
              <p className={styles.prose}>
                Reading and searching files never asks. A new conversation starts in Ask, unless you pick another
                default in Settings › Coding.
              </p>
              {picker}
              <div data-nojs-only="">
                <TermList items={MODES.map((mode) => ({ term: modeName(mode), detail: modeNote(mode) }))} />
              </div>
              <p className={l.note}>
                In Ask, each shell command gets a card when Portato&apos;s hook runs; file edits and MCP tool calls do
                too, unless a saved grant or an allow rule covers them.{' '}
                <a className={l.link} href="/docs/portato#what-ask-does-not-cover">
                  What Ask does not cover
                </a>
              </p>
            </div>
            <ModeExamples />
          </div>
        </div>
      </div>
    </section>
  );
}
