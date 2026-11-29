import { useEffect, useMemo, useState, type ReactElement } from 'react';

import {
  ActivityTerrain,
  TerrainReadout,
  type TerrainCamera,
  type TerrainWords,
} from '../../components/arc-x/activity-terrain/activity-terrain';
import type { TerrainCell, TerrainLayer } from '../../components/arc-x/activity-terrain/terrain-grid';
import { Panel } from '../../components/arc-x/panel/panel';
import { StatGroup, StatTile } from '../../components/arc-x/stat-tile/stat-tile';
import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { useHeld } from '../../lib/held';
import {
  buildTokenModel,
  cellOfDay,
  colPillText,
  dayNumber,
  dayTextOf,
  describeCell,
  footnoteOf,
  GRID_ROWS,
  readoutOf,
  summaryOf,
  tableOf,
  TOKEN_VIEWS,
  tokenTiles,
  type TokenTable,
  type TokenTileKey,
  type TokenView,
} from '../../lib/token-activity';
import { TOKEN_ACTIVITY as S } from '../../lib/token-activity-strings';
import type { TokenActivity as TokenActivityResponse } from '../../lib/types';
import { useJson, type JsonOptions } from '../../lib/use-api';
import { RefreshAlert } from '../metrics/shared';

const VIEW_OPTIONS: Segment[] = TOKEN_VIEWS.map((value) => ({ value, label: S.views[value] }));
const CAMERA_OPTIONS: Segment[] = [
  { value: 'top', label: S.cameras.top },
  { value: 'perspective', label: S.cameras.perspective },
];
const TILE_ORDER: readonly TokenTileKey[] = ['lifetime', 'peak', 'longest', 'longestStreak', 'currentStreak'];
const WORDS: TerrainWords = {
  reset: S.reset,
  retry: S.retry,
  pointer: S.pointer,
  keys: S.keys,
  pinned: S.live.pinned,
  focused: S.live.focused,
  returned: S.live.returned,
};
/** The query reads all history on the DB worker and only today's cell moves, so it refetches at most every 30 s. */
const LIVE: JsonOptions = { live: { minIntervalMs: 30_000 } };
/** The grid's shape before the first answer: the stage box keeps the Top height meanwhile. */
const GRID_WEEKS = 53;
const NO_LAYER: TerrainLayer = { key: '', height: [], tint: [], unit: 'cell' };
const NO_CELL: TerrainCell = { row: 0, col: 0 };
/** The reload at local midnight waits this long past it, so the worker's day has turned too. */
const MIDNIGHT_SLACK_MS = 2_000;
/** Timers do not count sleep, and the clock or time zone can move, so the date is read again at least this often. */
const DAY_CHECK_MS = 10 * 60_000;
/** While the answer's `today` is behind the local date, it is asked again this often. */
const ROLLOVER_RETRY_MS = 60_000;

function msToMidnight(): number {
  const now = new Date();
  return new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1).getTime() - now.getTime() + MIDNIGHT_SLACK_MS;
}

/** The local date as the day number `dayNumber` gives a `YYYY-MM-DD` text. */
function localDayNumber(): number {
  const now = new Date();
  return Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()) / 86_400_000;
}

function isView(value: string): value is TokenView {
  return value === 'daily' || value === 'weekly' || value === 'cumulative';
}

function isCamera(value: string): value is TerrainCamera {
  return value === 'top' || value === 'perspective';
}

/** The terrain's hidden table: one row per week. */
function WeekTable({ table }: { table: TokenTable }): ReactElement {
  return (
    <table>
      <caption>{table.caption}</caption>
      <thead>
        <tr>
          {table.columns.map((column) => (
            <th key={column} scope="col">
              {column}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {table.rows.map((row) => (
          <tr key={row.key}>
            <th scope="row">{row.head}</th>
            {row.cells.map((cell, index) => (
              <td key={table.columns[index + 1] ?? index}>{cell}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** The Overview's token activity: five totals over all history, then the last 53 weeks as a terrain. */
export function TokenActivity(): ReactElement {
  const state = useJson<TokenActivityResponse>('/metrics/token-activity', LIVE);
  const held = useHeld(state);
  const data = held.data;
  const { reload } = state;
  const [view, setView] = useState<TokenView>('daily');
  const [camera, setCamera] = useState<TerrainCamera>('top');
  /** The selected day; `tile` names the tile that chose it, null for the grid. */
  const [selection, setSelection] = useState<{ day: string; tile: TokenTileKey | null } | null>(null);
  const [notice, setNotice] = useState('');

  // "Today" moves at midnight even when no turn runs. The next midnight is armed whether or not this one's answer
  // arrives: a failed reload keeps the old `data`, so nothing else would re-run this.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let day = localDayNumber();
    const arm = (): void => {
      timer = setTimeout(
        () => {
          const now = localDayNumber();
          if (now !== day) {
            day = now;
            reload();
          }
          arm();
        },
        Math.min(msToMidnight(), DAY_CHECK_MS),
      );
    };
    arm();
    return () => clearTimeout(timer);
  }, [reload]);

  // A failed rollover, or one the worker answered before its own day turned, leaves `today` behind until it catches up.
  const behind = data !== undefined && (dayNumber(data.today) ?? Number.POSITIVE_INFINITY) < localDayNumber();
  useEffect(() => {
    if (!behind) return undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const arm = (): void => {
      timer = setTimeout(() => {
        reload();
        arm();
      }, ROLLOVER_RETRY_MS);
    };
    arm();
    return () => clearTimeout(timer);
  }, [behind, reload]);

  const model = useMemo(() => (data === undefined ? null : buildTokenModel(data)), [data]);
  const tiles = useMemo(() => (model === null || data === undefined ? null : tokenTiles(model, data)), [model, data]);
  const selected = useMemo(
    () => (model === null || selection === null ? null : cellOfDay(model, selection.day)),
    [model, selection],
  );
  const table = useMemo(() => (model === null ? null : <WeekTable table={tableOf(model, view)} />), [model, view]);

  const failed = data === undefined && state.error !== undefined;
  const loading = data === undefined && !failed;
  const tileState = failed ? { loading: false, error: S.loadError } : { loading, held: held.held };
  // A day both tiles name is underlined once: on the tile that chose it, or on the first one when the grid did.
  const owner =
    selection === null
      ? null
      : (selection.tile ?? tiles?.find((tile) => tile.day !== null && tile.day === selection.day)?.key ?? null);

  const changeView = (value: string): void => {
    if (!isView(value) || value === view) return;
    setView(value);
    setNotice(S.live.views[value]);
  };
  const changeCamera = (value: string): void => {
    if (!isCamera(value) || value === camera) return;
    setCamera(value);
    setNotice(S.live.cameras[value]);
  };
  const cameraSwitch = (
    <SegmentedControl label={S.cameraLabel} options={CAMERA_OPTIONS} value={camera} onValueChange={changeCamera} />
  );

  return (
    <div className="col-span-12 grid gap-3">
      <RefreshAlert queries={[{ state, data, held: held.held, range: undefined }]} />
      <StatGroup label={S.groupLabel}>
        {TILE_ORDER.map((key) => {
          const tile = tiles?.find((item) => item.key === key);
          const day = tile?.day ?? null;
          const on = day !== null && selection?.day === day && owner === key;
          return (
            <StatTile
              key={key}
              label={S.tiles[key]}
              value={tile?.value ?? null}
              unit={tile?.unit}
              hint={tile?.hint ?? ''}
              onSelect={day === null ? undefined : () => setSelection(on ? null : { day, tile: key })}
              selected={on}
              {...tileState}
            />
          );
        })}
      </StatGroup>
      <Panel
        title={S.title}
        description={S.description[view]}
        busy={loading}
        actions={
          <div className="flex items-center gap-2">
            {/* The header holds both switches only while the title still fits beside them. */}
            <div className="@max-sm/page:hidden">{cameraSwitch}</div>
            <SegmentedControl label={S.viewLabel} options={VIEW_OPTIONS} value={view} onValueChange={changeView} />
          </div>
        }
      >
        <ActivityTerrain
          label={S.plotLabel}
          summary={model === null ? '' : summaryOf(model, view, camera)}
          state={failed ? 'error' : loading ? 'loading' : held.held ? 'held' : 'ready'}
          error={failed ? { message: state.error?.message ?? S.loadError, retry: reload } : undefined}
          cols={model?.cols ?? GRID_WEEKS}
          rows={model?.rows ?? GRID_ROWS}
          kinds={model?.kinds ?? []}
          layer={model?.layers[view] ?? NO_LAYER}
          camera={camera}
          rowLabels={S.weekdays}
          colTicks={model?.colTicks ?? []}
          colPill={(cell) => (model === null ? '' : colPillText(model, view, cell))}
          marked={model?.todayCell ?? null}
          start={model?.todayCell ?? NO_CELL}
          selected={selected}
          onSelectedChange={(cell) =>
            setSelection(cell === null || model === null ? null : { day: dayTextOf(model, cell), tile: null })
          }
          renderReadout={(cell) => (model === null ? null : <TerrainReadout {...readoutOf(model, view, cell)} />)}
          describe={(cell) => (model === null ? '' : describeCell(model, view, cell))}
          table={table}
          legend={S.legend}
          words={WORDS}
          footnote={model === null ? undefined : <SwapText text={footnoteOf(model, view)} />}
          trailing={<div className="hidden @max-sm/page:flex">{cameraSwitch}</div>}
        />
      </Panel>
      <p className="sr-only" aria-live="polite">
        {notice}
      </p>
    </div>
  );
}
