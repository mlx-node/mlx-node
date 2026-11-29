import { type ReactElement, useState } from 'react';

import { Button } from '../../components/arc/button/button';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { resetModelColors } from '../../lib/model-colors';
import { SETTINGS } from '../../lib/settings-strings';
import { PageSection } from '../../shell/page';
import { type ThemePreference, useTheme } from '../../theme/theme';
import { FontsSection, Row } from './fonts-section';
import styles from './settings.module.css';

const COLORS = SETTINGS.colors;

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

/** Settings, Appearance: the theme and model colors, then the fonts. */
export function AppearanceTab(): ReactElement {
  return (
    <div className={styles.body}>
      <ColorsSection />
      <FontsSection />
    </div>
  );
}
