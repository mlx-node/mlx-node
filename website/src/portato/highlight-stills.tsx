import { render } from 'virtual:island-html';

import { withoutPreloads } from '../ui/IslandIds';
import { SITE_CHANGELOG, type SiteDemoKey } from './changelog';
import { Fit } from './Fit';
import { HIGHLIGHT_SLOT, HIGHLIGHT_STAGE } from './highlight-marks';
import styles from './HighlightDemo.module.css';
import { PortatoScope } from './PortatoScope';
import { demoFrame, posterTime } from './whats-new';

/** The stage's smallest good width: the demo's 420 px and 16 px of stage on each side. Below it, Fit scales it. */
const STAGE_MIN = 452;

/**
 * The HTML of each released highlight's demo on its stage, at its poster frame, made at build time. The changelog
 * island gets it as data, so the picture's scope (and its mock marker) never ships in a script.
 */
export function highlightStills(): Record<string, string> {
  if (render === null) throw new Error('portato: highlight stills are made on the server');
  const stills: Record<string, string> = {};
  for (const entry of SITE_CHANGELOG) {
    if (entry.date === null) continue;
    for (const { demo } of entry.highlights) {
      if (demo === undefined) continue;
      stills[demo] = withoutPreloads(render(<Still demo={demo} />));
    }
  }
  return stills;
}

function Still({ demo }: { demo: SiteDemoKey }) {
  return (
    <Fit min={STAGE_MIN}>
      <PortatoScope>
        <div className={styles.stage} {...{ [HIGHLIGHT_STAGE]: '' }}>
          <div className={styles.slot} {...{ [HIGHLIGHT_SLOT]: '' }}>
            {demoFrame(demo, posterTime(demo))}
          </div>
        </div>
      </PortatoScope>
    </Fit>
  );
}
