import { type ReactElement, useState } from 'react';

import { Button } from '../../components/arc/button/button';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { useBrowserInfo } from '../../lib/browser-info';
import { fill } from '../../lib/chat-strings';
import { isLinkTarget, setLinkTarget, useLinkTarget } from '../../lib/link-target';
import { resetModelColors } from '../../lib/model-colors';
import { isMacPlatform } from '../../lib/platform';
import { SETTINGS } from '../../lib/settings-strings';
import { webViewAvailable } from '../../lib/web-view';
import { PageSection } from '../../shell/page';
import { type ThemePreference, useTheme } from '../../theme/theme';
import { FontsSection, Row } from './fonts-section';
import styles from './settings.module.css';

const COLORS = SETTINGS.colors;
const LINKS = SETTINGS.links;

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

/** Settings, Appearance: the theme and model colors, the links (desktop app only), then the fonts. */
export function AppearanceTab(): ReactElement {
  return (
    <div className={styles.body}>
      <ColorsSection />
      <LinksSection />
      <FontsSection />
    </div>
  );
}
