import { speculation } from '@/data/portato-run';
import { DraftSweep } from '@dashboard/components/arc-x/draft-sweep/draft-sweep';
import { StatGroup, StatTile } from '@dashboard/components/arc-x/stat-tile/stat-tile';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';

const MIN = 300;

/** Bento, speculation in a narrow cell: the Speculation tab's own tile, with the seven rates as a sweep. */
export function DraftTile() {
  return (
    <Fit min={MIN}>
      <PortatoScope sheet path="/metrics">
        <StatGroup label="Drafts">
          <StatTile
            label="Drafts accepted per cycle"
            value={speculation.draftsPerCycle.value}
            hint={speculation.draftsPerCycle.hint}
            footer={
              <DraftSweep
                label="Share of drafts kept at each position"
                rates={speculation.acceptance.map((rate) => rate / 100)}
                color="var(--model-1)"
              />
            }
          />
        </StatGroup>
      </PortatoScope>
    </Fit>
  );
}
