import { CodeBlock } from '@/components/arc/code-block/code-block';
import { IslandIds } from '@/ui/IslandIds';

import styles from './portato.module.css';

/** The shape of claudeConnectCommand in packages/desktop/src/main/tray-view.ts; the port and token are placeholders. */
const CLAUDE_COMMAND =
  "env -u ANTHROPIC_API_KEY ANTHROPIC_BASE_URL='http://127.0.0.1:<port>' ANTHROPIC_AUTH_TOKEN='<token>' claude";

/** The command the status icon's menu copies for Claude Code. An island only for its Copy button. */
export default function EngineCommand() {
  return (
    <IslandIds name="engine-command">
      <div className={styles.command}>
        <CodeBlock code={CLAUDE_COMMAND} filename="Copied for Claude Code" language="bash" />
      </div>
    </IslandIds>
  );
}
