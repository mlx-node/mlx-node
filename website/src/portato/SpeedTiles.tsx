import { speedTiles } from '@/data/portato-run';
import { StatGroup, StatTile } from '@dashboard/components/arc-x/stat-tile/stat-tile';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';

const MIN = 240;

/** Bento, metrics: the two speed tiles of the Metrics page. */
export function SpeedTiles() {
  return (
    <Fit min={MIN}>
      <PortatoScope sheet path="/metrics">
        <StatGroup label="Speed">
          {speedTiles.map((tile) => (
            <StatTile key={tile.label} label={tile.label} value={tile.value} unit={tile.unit} hint={tile.hint} />
          ))}
        </StatGroup>
      </PortatoScope>
    </Fit>
  );
}
