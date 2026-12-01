import { memory } from '@/data/portato-run';
import { KeyValue } from '@dashboard/components/arc-x/key-value/key-value';
import { Panel } from '@dashboard/components/arc-x/panel/panel';
import { SplitBar } from '@dashboard/components/arc-x/split-bar/split-bar';
import { ENGINE } from '@dashboard/lib/engine-strings';
import { formatBytes } from '@dashboard/lib/format';
import { SERIES_A, SERIES_B } from '@dashboard/lib/series';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';
import { Stage } from './Stage';

/** The sheet's smallest good width: the pool row's hint holds on its line (385 px in Chromium and Firefox, 386 in
 * WebKit, measured; 2 px spare). */
const MIN = 388;
/** The widest: the width of the bento's one-column cells, so the card fills its panel there as the other pictures do. */
const MAX = 704;

/** Bento, local: the Engine page's Memory card, with the props pages/engine/now-section.tsx gives it. */
export function MemoryCard() {
  return (
    <Stage name="local">
      <Fit min={MIN} max={MAX}>
        <PortatoScope sheet path="/engine">
          <Panel title="Memory" headingLevel={3}>
            <div className="grid gap-3">
              <SplitBar
                size="tall"
                label="MLX memory"
                total={memory.wiredLimit}
                unknownLabel="limit unknown"
                formatValue={formatBytes}
                segments={[
                  { key: 'active', label: 'MLX active', value: memory.active, color: SERIES_A },
                  { key: 'cache', label: 'MLX cache (reusable)', value: memory.cache, color: SERIES_B },
                ]}
                threshold={{ value: memory.peak, label: 'Peak' }}
              />
              <KeyValue
                layout="rows"
                ariaLabel="Memory"
                items={[
                  {
                    key: 'peak',
                    label: 'Peak',
                    value: formatBytes(memory.peak),
                    hint: 'highest since start',
                    numeric: true,
                  },
                  { key: 'limit', label: 'Wired limit', value: formatBytes(memory.wiredLimit), numeric: true },
                  {
                    key: 'rss',
                    label: 'Process RSS',
                    labelTip:
                      'Memory the engine process holds outside Metal: its own heap and mapped files. Most MLX memory is in Metal and is not counted here.',
                    value: formatBytes(memory.rss),
                    numeric: true,
                  },
                  { key: 'ram', label: 'Physical RAM', value: formatBytes(memory.totalMemBytes), numeric: true },
                  { key: 'chip', label: 'Chip', value: memory.chip },
                  {
                    key: 'pools',
                    label: ENGINE.memory.pools,
                    value: formatBytes(memory.poolBytes),
                    hint: ENGINE.memory.poolsHintOne,
                    numeric: true,
                  },
                ]}
              />
            </div>
          </Panel>
        </PortatoScope>
      </Fit>
    </Stage>
  );
}
