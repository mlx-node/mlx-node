import { CodeBlock } from '@/components/arc/code-block/code-block';

import l from '../landing.module.css';
import styles from './portato.module.css';

/** The shape of claudeConnectCommand in packages/desktop/src/main/tray-view.ts; the port and token are placeholders. */
const CLAUDE_COMMAND =
  "env -u ANTHROPIC_API_KEY ANTHROPIC_BASE_URL='http://127.0.0.1:<port>' ANTHROPIC_AUTH_TOKEN='<token>' claude";

/** C'5. The tray menu, described in words: the capture method reaches the window, not the system menu. */
export default function MenuBar() {
  return (
    <section className={l.section} aria-labelledby="menu-bar-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="menu-bar-title" className={l.heading}>
            It lives in the menu bar
          </h2>
          <p className={l.lead}>
            The menu shows the engine state. Open Control Panel brings up the window, where the Engine page starts and
            stops the engine. Two items, Copy Claude Code Command and Copy Codex Command, put a ready command on the
            clipboard that points those tools at the local engine.
          </p>
        </header>
        <div className={styles.block}>
          <div className={styles.command}>
            <CodeBlock code={CLAUDE_COMMAND} filename="Copied for Claude Code" language="bash" />
          </div>
          <p className={l.note}>The app fills in the port and the token. They change each time the engine starts.</p>
        </div>
      </div>
    </section>
  );
}
