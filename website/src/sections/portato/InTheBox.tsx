import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';
import { SectionHeader } from '@/ui/SectionHeader';
import { TermList, type Term } from '@/ui/TermList';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import styles from './portato.module.css';

const CELLS: JoinedCell[] = [
  { title: 'The engine', text: 'The same native engine as the npm packages, with its native kernels.' },
  { title: 'A local server', text: 'It listens on 127.0.0.1 on a port picked at start and needs a token.' },
  {
    title: 'The mlx command',
    text: (
      <>
        At launch the app creates <span className={l.nowrap}>~/.mlx-node/bin/mlx</span>. It does not overwrite another
        command and does not edit your shell files.
      </>
    ),
  },
  {
    title: 'The agent',
    text: 'The coding agent behind Chat and Work. It updates on its own schedule from the menu.',
  },
];

const PLACES: Term[] = [
  {
    term: 'Models',
    detail: (
      <>
        <code>~/.mlx-node/models</code>, shared with the CLI. <code>MLX_MODELS_DIR</code> changes it.
      </>
    ),
  },
  {
    term: 'The mlx command',
    detail: (
      <>
        <code>~/.mlx-node/bin/mlx</code>, created at launch.
      </>
    ),
  },
  {
    term: 'Sessions',
    detail: (
      <>
        Read from <code>~/.mlx-agent</code> and <code>~/.mlx-node/chat/chat-agent</code>.
      </>
    ),
  },
  {
    term: 'Traces, metrics and the cache',
    detail: (
      <>
        Under <code>~/.mlx-node</code>.
      </>
    ),
  },
];

/**
 * What the one download holds, as four joined cells, then the menu bar and the folders the app uses side by side.
 * `command` is the island the page passes in: the menu bar's Claude Code command with its Copy button. The two h3 ids
 * are the old /portato page's sections of the same content: /portato redirects here with its hash.
 */
export default function InTheBox({ command }: { command: ReactNode }) {
  return (
    <section id="in-the-box" className={l.section} aria-labelledby="in-the-box-title">
      <div className={l.inner}>
        <SectionHeader
          id="in-the-box-title"
          title="One download, the whole stack"
          lead="Portato bundles the engine, the mlx command and the coding agent."
        />
        <div className={styles.stack}>
          <JoinedCells cells={CELLS} row />
          <div className={styles.pair}>
            <div className={styles.block}>
              <h3 id="menu-bar-title" className={l.subheading}>
                It lives in the menu bar
              </h3>
              <p className={styles.prose}>
                The menu shows the engine state. Open Control Panel brings up the window, where the Engine page starts
                and stops the engine. Two items, Copy Claude Code Command and Copy Codex Command, put a ready command on
                the clipboard that points those tools at the local engine.
              </p>
              {command}
              <p className={l.note}>
                The app fills in the port and the token. They change each time the engine starts.
              </p>
            </div>
            <div className={styles.block}>
              <h3 id="places-title" className={l.subheading}>
                Where things live
              </h3>
              <TermList items={PLACES} />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
