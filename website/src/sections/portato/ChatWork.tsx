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
        The same agent, in a folder you choose, with a shell, your files and your MCP servers. Each edit is shown as a
        diff. Three permission modes: Ask (each shell command gets a card when Portato&apos;s hook runs; file edits and
        MCP tool calls do too, unless a saved grant or an allow rule covers them), Auto (plain commands and edits inside
        the folder or /tmp are answered for you) and Bypass (every request is answered for you). Reading and searching
        files never asks. A new conversation starts in Ask.{' '}
        <a className={l.link} href="/docs/portato#permission-modes">
          What Ask does not cover
        </a>
      </>
    ),
  },
];

/**
 * The Work window's height. Its thread (the tail of the run) needs 956 to 959 px in Chromium, Firefox and WebKit at the
 * page widths that show the window; 980 holds it with room to spare, so the window never scrolls.
 */
const WORK_HEIGHT = 980;

/**
 * The Work pane's smallest good width: the Ran row's command holds without an ellipsis and every row on one line down
 * to 448 px in Chromium, Firefox and WebKit, so 8 px are spare.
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
              label="Portato's Work window in Auto mode. The agent finds a bug in a small sample project, edits one file, shows the change as a diff, runs the tests and reports that they pass."
              caption="Work mode in Auto, fixing a failing test in a small sample project. Portato's own interface, showing a recorded run."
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
