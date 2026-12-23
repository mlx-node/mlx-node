import { Server } from 'lucide-react';
import type { ReactElement, ReactNode } from 'react';

import { fill } from '../../../lib/chat-strings';
import type { LocalServer } from '../../../lib/web-address';
import { WEB } from '../../../lib/web-strings';
import { openLocalServer } from '../../../lib/web-view';
import styles from './server-chip.module.css';

export interface PeekChipProps {
  /** 12 px, before the label. */
  icon: ReactNode;
  /** A host, in the code font. */
  label: string;
  /** The button's name: what a click opens. */
  name: string;
  title?: string;
  onClick: () => void;
}

/** One chip on a row that brings a page up in Peek; its click never opens or closes the row. */
export function PeekChip({ icon, label, name, title, onClick }: PeekChipProps): ReactElement {
  return (
    <button type="button" className={styles.chip} data-peek-chip="" aria-label={name} title={title} onClick={onClick}>
      {icon}
      <span className={styles.host}>{label}</span>
    </button>
  );
}

/**
 * The servers on this machine a command printed, as chips on its row: one per origin, `host:port` in the code font. A
 * click opens the server in a Peek tab, or brings up its tab; it never opens or closes the row.
 */
export function ServerChips({ servers }: { servers: readonly LocalServer[] }): ReactElement {
  return (
    <span className={styles.root}>
      {servers.map((server) => (
        <PeekChip
          key={server.url}
          icon={<Server size={12} strokeWidth={1.75} aria-hidden="true" />}
          label={server.label}
          name={fill(WEB.local.open, { host: server.label })}
          title={server.url}
          onClick={() => openLocalServer(server.url)}
        />
      ))}
    </span>
  );
}
