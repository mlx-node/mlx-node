import { type ReactElement, useId } from 'react';

import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Button } from '../../components/arc/button/button';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Switch } from '../../components/arc/switch/switch';
import {
  isNoticeSound,
  isTellWords,
  openNoticeSettings,
  setNotificationSettings,
  useNoticesBlocked,
  useNotificationSettings,
} from '../../lib/notification-settings';
import { isMacPlatform } from '../../lib/platform';
import { SETTINGS } from '../../lib/settings-strings';
import { webViewAvailable } from '../../lib/web-view';
import { PageSection } from '../../shell/page';
import { Row } from './fonts-section';
import styles from './settings.module.css';

const NOTIFICATIONS = SETTINGS.notifications;

const SOUND_OPTIONS: Segment[] = [
  { value: 'needs', label: NOTIFICATIONS.sounds.needs },
  { value: 'all', label: NOTIFICATIONS.sounds.all },
  { value: 'off', label: NOTIFICATIONS.sounds.off },
];

const TELL_OPTIONS: Segment[] = [
  { value: 'words', label: NOTIFICATIONS.tellWords.words },
  { value: 'fixed', label: NOTIFICATIONS.tellWords.fixed },
  { value: 'off', label: NOTIFICATIONS.tellWords.off },
];

function NoticeSwitch(props: {
  title: string;
  note: string;
  /** Null while MAIN has not answered. */
  checked: boolean | null;
  onChange: (next: boolean) => void;
}): ReactElement {
  const titleId = useId();
  const noteId = useId();
  return (
    <div className={styles.toggleRow}>
      <div className={styles.toggleText}>
        <span id={titleId} className={styles.toggleTitle}>
          {props.title}
        </span>
        <p id={noteId} className={styles.groupDescription}>
          {props.note}
        </p>
      </div>
      <Switch
        aria-labelledby={titleId}
        aria-describedby={noteId}
        checked={props.checked ?? false}
        disabled={props.checked === null}
        onCheckedChange={props.onChange}
      />
    </div>
  );
}

/** The switches under it count only once the system allows the notifications. */
function BlockedRow(): ReactElement {
  const { mac, windows, note } = NOTIFICATIONS.blocked;
  const { title, open } = isMacPlatform() ? mac : windows;
  return (
    <div className={styles.toggleRow}>
      <div className={styles.toggleText}>
        <span className={styles.toggleTitle}>{title}</span>
        <p className={styles.groupDescription}>{note}</p>
      </div>
      <Button type="button" size="sm" variant="secondary" onClick={openNoticeSettings}>
        {open}
      </Button>
    </div>
  );
}

/** Settings, Notifications: what this computer tells the person, and where a phone's own switches are. */
export function NotificationsTab(): ReactElement {
  const shown = useNotificationSettings();
  const isBlocked = useNoticesBlocked();
  if (!webViewAvailable()) {
    return (
      <div className={styles.body}>
        <div className={styles.group}>
          <p className={styles.status}>{NOTIFICATIONS.appOnly}</p>
        </div>
      </div>
    );
  }
  return (
    <div className={styles.body}>
      <PageSection title={isMacPlatform() ? NOTIFICATIONS.here.mac : NOTIFICATIONS.here.other}>
        <div className={styles.group}>
          {isBlocked ? <BlockedRow /> : null}
          <NoticeSwitch
            title={NOTIFICATIONS.needs}
            note={NOTIFICATIONS.needsNote}
            checked={shown?.needs ?? null}
            onChange={(needs) => setNotificationSettings({ needs })}
          />
          <NoticeSwitch
            title={NOTIFICATIONS.finished}
            note={NOTIFICATIONS.finishedNote}
            checked={shown?.finished ?? null}
            onChange={(finished) => setNotificationSettings({ finished })}
          />
          <Row kind="control" label={NOTIFICATIONS.tells}>
            {shown === null ? (
              <Placeholder width={260} height={32} />
            ) : (
              <SegmentedControl
                label={NOTIFICATIONS.tells}
                options={TELL_OPTIONS}
                value={shown.tells}
                onValueChange={(tells) => {
                  if (isTellWords(tells)) setNotificationSettings({ tells });
                }}
              />
            )}
          </Row>
          {shown === null ? null : (
            <p className={styles.rowNote} role="status">
              {NOTIFICATIONS.tellsNote[shown.tells]}
            </p>
          )}
          <Row kind="control" label={NOTIFICATIONS.sound}>
            {shown === null ? (
              <Placeholder width={200} height={32} />
            ) : (
              <SegmentedControl
                label={NOTIFICATIONS.sound}
                options={SOUND_OPTIONS}
                value={shown.sound}
                onValueChange={(sound) => {
                  if (isNoticeSound(sound)) setNotificationSettings({ sound });
                }}
              />
            )}
          </Row>
        </div>
      </PageSection>
      <PageSection title={NOTIFICATIONS.phone}>
        <div className={styles.group}>
          <div className={styles.toggleRow}>
            <p className={styles.groupDescription}>{NOTIFICATIONS.phoneNote}</p>
            <ButtonLink to="/settings?section=remote" size="sm">
              {NOTIFICATIONS.openRemote}
            </ButtonLink>
          </div>
        </div>
      </PageSection>
    </div>
  );
}
