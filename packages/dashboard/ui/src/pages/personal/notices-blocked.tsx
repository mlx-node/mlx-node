import { type ReactNode, useSyncExternalStore } from 'react';

import { NoticeLine } from '../../components/arc-x/notice-line/notice-line';
import { Button } from '../../components/arc/button/button';
import { openNoticeSettings, useNoticesBlocked, useNotificationSettings } from '../../lib/notification-settings';
import { isMacPlatform } from '../../lib/platform';
import { isRemoteControlSession } from '../../lib/remote';
import { SETTINGS } from '../../lib/settings-strings';
import styles from './notices-blocked.module.css';

const { mac, windows, dismiss } = SETTINGS.notifications.blocked;

/** Closed by the user, until the app starts again. */
let isClosed = false;
const listeners = new Set<() => void>();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/** The strip is there: only for the Personal of this computer, and only while its messages should come as notifications. */
export function useNoticesStrip(): boolean {
  const isBlocked = useNoticesBlocked();
  const tells = useNotificationSettings()?.tells;
  const isOpen = !useSyncExternalStore(subscribe, () => isClosed);
  return isBlocked && isOpen && tells !== undefined && tells !== 'off' && !isRemoteControlSession();
}

/** The system keeps the reminders of Personal silent. */
export function NoticesBlocked(): ReactNode {
  if (!useNoticesStrip()) return null;
  const { title, open } = isMacPlatform() ? mac : windows;
  return (
    <div className={styles.strip}>
      <NoticeLine
        tone="warning"
        text={title}
        action={
          <Button type="button" size="sm" variant="ghost" onClick={openNoticeSettings}>
            {open}
          </Button>
        }
        onClose={{
          label: dismiss,
          run: () => {
            isClosed = true;
            for (const listener of listeners) listener();
          },
        }}
      />
    </div>
  );
}
