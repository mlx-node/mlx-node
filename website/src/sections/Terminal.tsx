import { TypewriterTerminal } from '@/components/arc/typewriter-terminal/typewriter-terminal';
import { quickstartCommands, quickstartSession } from '@/data/terminal-session';
import type { CSSProperties } from 'react';

import styles from './EngineIntro.module.css';

/**
 * The terminal reads the app's code palette through its five color variables (E8), set on its root through the
 * documented style prop, so the landing page shows one set of syntax colors and no Pro file is edited.
 */
const PALETTE = {
  // The app paints a shell flag as a constant.
  '--tt-flag': 'var(--syn-constant)',
  '--tt-string': 'var(--syn-string)',
  '--tt-number': 'var(--syn-number)',
  '--tt-path': 'var(--syn-function)',
  '--tt-env': 'var(--syn-property)',
} as CSSProperties;

/**
 * The recorded quickstart session (C4). Sixteen rows hold the whole session at rest (three commands, their output with
 * one wrapped line, and the last prompt), so the npm install line stays in view after the replay. Its lines are typed
 * by script, so the window is empty in the server HTML: without JavaScript the <noscript> rule hides the terminal and
 * the three commands show as plain text instead.
 */
export function Terminal() {
  return (
    <div className={styles.terminal}>
      <div data-js-only="">
        <TypewriterTerminal
          title="Terminal"
          cwd="~"
          symbol="$"
          speed={1}
          loop={false}
          rows={16}
          copyable
          label="Quickstart terminal session"
          caption="A replay of a recorded quickstart run. Output is shortened and the home folder is written as ~."
          steps={quickstartSession}
          style={PALETTE}
        />
      </div>
      <noscript>
        <pre className={styles.plainCommands}>{quickstartCommands.join('\n')}</pre>
      </noscript>
    </div>
  );
}
