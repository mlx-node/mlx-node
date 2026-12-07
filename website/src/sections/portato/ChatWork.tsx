import { MockFigure } from '@/portato/MockFigure';
import { ModeExamples } from '@/portato/ModeExamples';
import { MODES, modeName, modeNote } from '@/portato/permission-modes';
import { WorkPane } from '@/portato/WorkPane';
import { WorkWindow } from '@/portato/WorkWindow';
import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';
import { SectionHeader } from '@/ui/SectionHeader';
import { TermList } from '@/ui/TermList';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import styles from './portato.module.css';

const CELLS: JoinedCell[] = [
  {
    title: 'Chat',
    text: 'Attach text files, pictures and PDFs of up to 20 pages (pictures and PDFs need a vision model). Code in an answer is colored by language. Chat can search the web through a provider you pick, with your own key. It has no shell.',
  },
  {
    id: 'work',
    title: 'Work',
    text: 'A file edit is shown as a diff, and each command shows its output.',
  },
];

/**
 * The Work window's height. Its thread (turn 6 of the recorded session, whole) needs a window of 1,007 px in Chromium
 * (Firefox and WebKit not measured); 1,024 holds it with room to spare, so the window never scrolls.
 */
const WORK_HEIGHT = 1024;

/**
 * The Work pane's smallest good width. Every row (the Ran rows' commands take an ellipsis) holds on one line down to
 * 360 px in Chromium (Firefox and WebKit not measured). 456 is kept from the earlier picture, so the text reads at
 * the same size as before.
 */
const PANE_MIN = 456;

/**
 * The two modes as a joined pair, the permission modes with the app's own control (`picker`, an island the page
 * passes in) beside one edit as each mode meets it, then Portato's Work window drawn with its own components. Without
 * JavaScript the modes are a list and the edit shows Ask.
 */
export default function ChatWork({ picker }: { picker: ReactNode }) {
  return (
    <section id="chat-work" className={l.section} aria-labelledby="chat-work-title">
      <div className={l.inner}>
        <SectionHeader
          id="chat-work-title"
          title="Chat, or hand over a folder"
          lead="Chat talks to a local model. Work gives the same agent a folder you choose, with a shell, your files and your MCP servers."
        />
        <div className={styles.stack}>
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
          <div className={styles.outdent}>
            <MockFigure
              max={1120}
              label="Portato's Work window in Bypass mode, in the woff-build repository. The agent shows its change to the Yarn settings as a diff, commits and pushes it to pull request 91, waits for the CI run and reports what it found and did."
              caption="Work mode in Bypass, fixing the CI of a dependency upgrade pull request. Portato's own interface, showing a recorded session. Speeds and times are scaled to the current engine (PR #456); the steps and tokens are as recorded."
              wide={<WorkWindow height={WORK_HEIGHT} />}
              narrow={<WorkPane />}
              paneMin={PANE_MIN}
            />
          </div>
        </div>
      </div>
    </section>
  );
}
