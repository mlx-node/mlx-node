import { homedir } from 'node:os';
import { join } from 'node:path';

/** Absolute path to `$HOME/.mlx-node`. */
export function mlxNodeHome(): string {
  return join(homedir(), '.mlx-node');
}

/** Directory holding per-process `MetricsTrace` JSONL files. */
export function metricsTraceDir(): string {
  return join(mlxNodeHome(), 'metrics', 'traces');
}

/** The server's per-session prompt size files, `<agent session>.json` (`packages/server/src/context-sizes.ts`). */
export function metricsContextDir(): string {
  return join(mlxNodeHome(), 'metrics', 'context');
}

/** The disposable SQLite index rebuilt from JSONL on demand. */
export function dashboardDbPath(): string {
  return join(mlxNodeHome(), 'dashboard.db');
}

/** Directory holding the inference runtime series `<date>-<pid>.jsonl` and the `live-<pid>.json` heartbeats. */
export function metricsRuntimeDir(): string {
  return join(mlxNodeHome(), 'metrics', 'runtime');
}

/** The desktop supervisor state file written by the Electron main process. */
export function desktopSupervisorStatePath(): string {
  return join(mlxNodeHome(), 'desktop', 'supervisor.json');
}

/** Persisted System One run history for the desktop Control Panel. */
export function systemOneHistoryPath(): string {
  return join(mlxNodeHome(), 'desktop', 'systemone-history.json');
}

/** The pictures the Images page made, in one folder per day. */
export function imagesDir(): string {
  return join(mlxNodeHome(), 'images');
}
