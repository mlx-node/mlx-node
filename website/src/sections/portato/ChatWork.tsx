import { MockFigure } from '@/portato/MockFigure';
import { WorkPane } from '@/portato/WorkPane';
import { WorkWindow } from '@/portato/WorkWindow';
import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';

import l from '../landing.module.css';
import styles from './portato.module.css';

const CELLS: JoinedCell[] = [
  {
    title: 'Chat',
    text: 'Talk to a local model. Attach text files, pictures and PDFs of up to 20 pages (pictures and PDFs need a vision model). Code in an answer is colored by language. Chat can search the web through a provider you pick, with your own key. It has no shell.',
  },
  {
    id: 'work',
    title: 'Work',
    text: (
      <>
        The same agent, in a folder you choose, with a shell, your files and your MCP servers. A file edit is shown as a
        diff, and each command shows its output. Three permission modes: Ask (each shell command gets a card when
        Portato&apos;s hook runs; file edits and MCP tool calls do too, unless a saved grant or an allow rule covers
        them), Auto (plain commands and edits inside the folder or /tmp are answered for you) and Bypass (every request
        is answered for you). Reading and searching files never asks. A new conversation starts in Ask.{' '}
        <a className={l.link} href="/docs/portato#permission-modes">
          What Ask does not cover
        </a>
      </>
    ),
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

/** C'2. The two modes as a joined pair, then Portato's Work window drawn with its own components. */
export default function ChatWork() {
  return (
    <section className={l.section} aria-labelledby="chat-work-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="chat-work-title" className={l.heading}>
            Chat, or hand over a folder
          </h2>
        </header>
        <div className={styles.stack}>
          <JoinedCells cells={CELLS} />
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
