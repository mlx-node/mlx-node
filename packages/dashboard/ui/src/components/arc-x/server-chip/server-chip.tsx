import { Server } from 'lucide-react';
import type { ReactElement } from 'react';

import { fill } from '../../../lib/chat-strings';
import type { LocalServer } from '../../../lib/web-address';
import { WEB } from '../../../lib/web-strings';
import { openLocalServer } from '../../../lib/web-view';
import styles from './server-chip.module.css';

/**
 * The servers on this machine a command printed, as chips on its row: one per origin, `host:port` in the code font. A
 * click opens the server in a Peek tab, or brings up its tab; it never opens or closes the row.
 */
export function ServerChips({ servers }: { servers: readonly LocalServer[] }): ReactElement {
  return (
    <span className={styles.root}>
      {servers.map((server) => (
        <button
          key={server.url}
          type="button"
          className={styles.chip}
          aria-label={fill(WEB.local.open, { host: server.label })}
          title={server.url}
          onClick={() => openLocalServer(server.url)}
        >
          <Server size={12} strokeWidth={1.75} aria-hidden="true" />
          <span className={styles.host}>{server.label}</span>
        </button>
      ))}
    </span>
  );
}
