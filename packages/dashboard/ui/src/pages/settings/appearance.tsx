import { type ReactElement, useId, useState } from 'react';

import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Button } from '../../components/arc/button/button';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Switch } from '../../components/arc/switch/switch';
import { useBrowserInfo } from '../../lib/browser-info';
import { fill } from '../../lib/chat-strings';
import { isLinkTarget, setLinkTarget, useLinkTarget } from '../../lib/link-target';
import { resetModelColors } from '../../lib/model-colors';
import { isMacPlatform } from '../../lib/platform';
import { SETTINGS } from '../../lib/settings-strings';
import { setStatusIcon, useStatusIcon } from '../../lib/status-icon';
import { webViewAvailable } from '../../lib/web-view';
import { PageSection } from '../../shell/page';
import { type ThemePreference, useTheme } from '../../theme/theme';
import { FontsSection, Row } from './fonts-section';
import styles from './settings.module.css';

const COLORS = SETTINGS.colors;
const LINKS = SETTINGS.links;
const STATUS_ICON = SETTINGS.statusIcon;

const THEME_OPTIONS: Segment[] = [
  { value: 'system', label: COLORS.themes.system },
  { value: 'light', label: COLORS.themes.light },
  { value: 'dark', label: COLORS.themes.dark },
];

function isThemePreference(value: string): value is ThemePreference {
  return value === 'system' || value === 'light' || value === 'dark';
}

function ColorsSection(): ReactElement {
  const theme = useTheme();
  const [colorsReset, setColorsReset] = useState(false);
  return (
    <PageSection title={COLORS.title}>
      <div className={styles.group}>
        <Row kind="control" label={COLORS.theme}>
          <SegmentedControl
            label={COLORS.theme}
            options={THEME_OPTIONS}
            value={theme.preference}
            onValueChange={(value) => {
              if (isThemePreference(value)) theme.setPreference(value);
            }}
          />
        </Row>
        <Row kind="control" label={COLORS.modelColors}>
          <div className={styles.controlLine}>
            <p className={styles.controlNote} role="status" aria-live="polite">
              {colorsReset ? COLORS.resetDone : COLORS.modelColorsNote}
            </p>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                resetModelColors();
                setColorsReset(true);
              }}
            >
              {COLORS.reset}
            </Button>
          </div>
        </Row>
      </div>
    </PageSection>
  );
}

/** What a plain click on a link opens in the desktop app; the modifier keys never change. */
function LinksSection(): ReactElement | null {
  const target = useLinkTarget();
  const browser = useBrowserInfo();
  if (!webViewAvailable()) return null;
  const options: Segment[] = [
    { value: 'peek', label: LINKS.peek },
    { value: 'browser', label: browser.name },
  ];
  const note = fill(isMacPlatform() ? LINKS.note.mac : LINKS.note.other, { browser: browser.name });
  return (
    <PageSection title={LINKS.title}>
      <div className={styles.group}>
        <Row kind="control" label={LINKS.openIn}>
          <SegmentedControl
            label={LINKS.openIn}
            options={options}
            value={target}
            onValueChange={(value) => {
              if (isLinkTarget(value)) setLinkTarget(value);
            }}
          />
        </Row>
        <p className={styles.rowNote}>{note}</p>
      </div>
    </PageSection>
  );
}

/** Whether Portato shows its menu bar (macOS) or system tray icon in the desktop app. */
function StatusIconSection(): ReactElement | null {
  const titleId = useId();
  const noteId = useId();
  const shown = useStatusIcon();
  if (!webViewAvailable()) return null;
  const mac = isMacPlatform();
  const label = mac ? STATUS_ICON.label.mac : STATUS_ICON.label.other;
  const note =
    shown === null
      ? null
      : shown
        ? mac
          ? STATUS_ICON.on.mac
          : STATUS_ICON.on.other
        : mac
          ? STATUS_ICON.off.mac
          : STATUS_ICON.off.other;
  return (
    <PageSection title={STATUS_ICON.title}>
      <div className={styles.group}>
        <div className={styles.toggleRow}>
          <div className={styles.toggleText}>
            <span id={titleId} className={styles.toggleTitle}>
              {label}
            </span>
            <p id={noteId} className={styles.groupDescription}>
              {note === null ? <Placeholder width="70%" inline /> : note}
            </p>
          </div>
          <Switch
            aria-labelledby={titleId}
            aria-describedby={noteId}
            checked={shown ?? false}
            disabled={shown === null}
            onCheckedChange={setStatusIcon}
          />
        </div>
      </div>
    </PageSection>
  );
}

/** Settings, Appearance: the theme and model colors, links and status icon (desktop app only), then the fonts. */
export function AppearanceTab(): ReactElement {
  return (
    <div className={styles.body}>
      <ColorsSection />
      <LinksSection />
      <StatusIconSection />
      <FontsSection />
    </div>
  );
}
