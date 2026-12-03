/**
 * The desktop app's own update, as MAIN tells it: the Control Panel keeps the last state MAIN posted, answers
 * `GET /api/app/update` with it, and pushes each new one on the live channel. The window's actions go back to MAIN
 * through the runtime's `appUpdate.control`. Kept equal to `AppUpdateState` in `packages/desktop/src/main/update-notice.ts`.
 */

export type AppUpdateStatus =
  | 'disabled'
  | 'idle'
  | 'checking'
  | 'downloading'
  | 'current'
  | 'available'
  | 'ready'
  | 'installing'
  | 'error';

/**
 * `install`: the app downloads and installs (macOS). `notify`: it only says a version is out (Linux). `store`: the
 * Microsoft Store updates it. `none`: no updates.
 */
export type AppUpdateMode = 'install' | 'notify' | 'store' | 'none';

export interface AppUpdateState {
  status: AppUpdateStatus;
  /** The newer version the last check found. */
  version: string | null;
  /** Download percent, 0 to 100, while `downloading`. */
  percent: number | null;
  mode: AppUpdateMode;
  /** The version the window shows a toast for once; null when MAIN chose a system notification or it was seen. */
  announce: string | null;
  /** When the last check finished. */
  checkedAt: number | null;
}

/** What the window asks of MAIN's updater. `seen`: the window showed the toast of `announce`. */
export type AppUpdateAction = 'restart' | 'check' | 'download' | 'seen';

const STATUSES: readonly AppUpdateStatus[] = [
  'disabled',
  'idle',
  'checking',
  'downloading',
  'current',
  'available',
  'ready',
  'installing',
  'error',
];
const MODES: readonly AppUpdateMode[] = ['install', 'notify', 'store', 'none'];
const ACTIONS: readonly AppUpdateAction[] = ['restart', 'check', 'download', 'seen'];
const STATE_KEYS = ['status', 'version', 'percent', 'mode', 'announce', 'checkedAt'];
const VERSION_MAX = 32;

/** 1 to 32 characters of letters, digits, `.`, `-` and `+`. */
function isVersion(value: unknown): value is string {
  if (typeof value !== 'string' || value.length === 0 || value.length > VERSION_MAX) return false;
  for (const ch of value) {
    const digit = ch >= '0' && ch <= '9';
    const letter = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
    if (!digit && !letter && ch !== '.' && ch !== '-' && ch !== '+') return false;
  }
  return true;
}

function versionOrNull(value: unknown): string | null | undefined {
  if (value === null) return null;
  return isVersion(value) ? value : undefined;
}

/** A state with exactly the six keys and valid values, else null. */
export function readAppUpdateState(value: unknown): AppUpdateState | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const v = value as Record<string, unknown>;
  const keys = Object.keys(v);
  if (keys.length !== STATE_KEYS.length || !STATE_KEYS.every((key) => keys.includes(key))) return null;
  const status = STATUSES.find((s) => s === v.status);
  const mode = MODES.find((m) => m === v.mode);
  const version = versionOrNull(v.version);
  const announce = versionOrNull(v.announce);
  const percent =
    v.percent === null
      ? null
      : typeof v.percent === 'number' && Number.isInteger(v.percent) && v.percent >= 0 && v.percent <= 100
        ? v.percent
        : undefined;
  const checkedAt =
    v.checkedAt === null
      ? null
      : typeof v.checkedAt === 'number' && Number.isFinite(v.checkedAt) && v.checkedAt >= 0
        ? v.checkedAt
        : undefined;
  if (status === undefined || mode === undefined) return null;
  if (version === undefined || announce === undefined || percent === undefined || checkedAt === undefined) return null;
  return { status, version, percent, mode, announce, checkedAt };
}

/** `{action}` with exactly that key and a known action, else null. */
export function readAppUpdateAction(body: unknown): AppUpdateAction | null {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) return null;
  const v = body as Record<string, unknown>;
  if (Object.keys(v).length !== 1) return null;
  return ACTIONS.find((a) => a === v.action) ?? null;
}

/**
 * What the window may send: an action, or `restart-anyway`, a restart the user confirmed while answers run. A plain
 * `restart` is refused while answers run, so no window path stops them without asking.
 */
export type AppUpdateRequest = AppUpdateAction | 'restart-anyway';

const REQUESTS: readonly AppUpdateRequest[] = [...ACTIONS, 'restart-anyway'];

/** `{action}` with exactly that key and a known request, else null. */
export function readAppUpdateRequest(body: unknown): AppUpdateRequest | null {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) return null;
  const v = body as Record<string, unknown>;
  if (Object.keys(v).length !== 1) return null;
  return REQUESTS.find((r) => r === v.action) ?? null;
}

/** The last state MAIN posted, and its listeners. */
export class AppUpdateFeed {
  #state: AppUpdateState | null = null;
  readonly #listeners = new Set<(state: AppUpdateState) => void>();

  get(): AppUpdateState | null {
    return this.#state;
  }

  set(state: AppUpdateState): void {
    this.#state = state;
    for (const listener of Array.from(this.#listeners)) {
      try {
        listener(state);
      } catch {
        // A listener fault must not stop delivery to the others.
      }
    }
  }

  subscribe(listener: (state: AppUpdateState) => void): () => void {
    this.#listeners.add(listener);
    return () => {
      this.#listeners.delete(listener);
    };
  }
}
