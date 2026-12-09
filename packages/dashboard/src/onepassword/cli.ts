/**
 * The accounts 1Password CLI lists, offered as picks under the account name field. `op account list --format json`
 * asks for no approval. `op` runs as `gh` does (`github/env.ts`): no shell, stdin closed, its own process group, a
 * deadline, and an environment built from nothing, so no `OP_SERVICE_ACCOUNT_TOKEN` or `OP_CONNECT_*` reaches it.
 * Only each account's sign-in address and account UUID are kept; the email and user UUID are dropped at the parse
 * and never logged.
 */

import { mergePath } from '../chat/agent/login-path.js';
import { readPathEnv } from '../chat/skills/cli-check.js';
import { isSignInAddress } from './accounts.js';
import type { OnePasswordCliAccount } from './types.js';

export const ACCOUNT_LIST_ARGS: readonly string[] = ['account', 'list', '--format', 'json'];

/** Where 1Password CLI's installers put `op` on a Mac, looked at after the `PATH`. */
export const MAC_OP_PATHS: readonly string[] = ['/opt/homebrew/bin/op', '/usr/local/bin/op'];

/** Copied from the app's own environment when set: where `op` keeps its config, and how it finds its temp folder. */
const PASSED = ['USER', 'LOGNAME', 'TMPDIR', 'XDG_CONFIG_HOME', 'OP_CONFIG_DIR'];
const PASSED_WIN32 = ['USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'SystemRoot', 'HOMEDRIVE', 'HOMEPATH', 'TEMP', 'TMP'];

export function opEnv(
  base: NodeJS.ProcessEnv,
  home: string,
  loginPath: string | null,
  platform: NodeJS.Platform,
): Record<string, string> {
  const path = platform === 'win32' ? (readPathEnv(base) ?? '') : mergePath(loginPath ?? '', readPathEnv(base));
  const env: Record<string, string> = {
    HOME: base.HOME !== undefined && base.HOME !== '' ? base.HOME : home,
    PATH: path,
    LC_ALL: 'C',
    NO_COLOR: '1',
  };
  for (const name of platform === 'win32' ? [...PASSED, ...PASSED_WIN32] : PASSED) {
    const value = base[name];
    if (value !== undefined && value !== '') env[name] = value;
  }
  return env;
}

/** A UUID as 1Password prints one: 1 to 64 letters and digits. */
function isAccountUuid(value: unknown): value is string {
  if (typeof value !== 'string' || value === '' || value.length > 64) return false;
  for (const ch of value) {
    const lower = ch.toLowerCase();
    if (!((lower >= 'a' && lower <= 'z') || (ch >= '0' && ch <= '9'))) return false;
  }
  return true;
}

/** The accounts in `op account list --format json` output; null when it is not that list. */
export function parseAccountList(stdout: string): OnePasswordCliAccount[] | null {
  let raw: unknown;
  try {
    raw = JSON.parse(stdout);
  } catch {
    return null;
  }
  if (!Array.isArray(raw)) return null;
  const out: OnePasswordCliAccount[] = [];
  for (const entry of raw) {
    if (typeof entry !== 'object' || entry === null) continue;
    const e = entry as Record<string, unknown>;
    if (!isSignInAddress(e.url) || !isAccountUuid(e.account_uuid)) continue;
    if (out.some((kept) => kept.accountUuid === e.account_uuid)) continue;
    out.push({ url: e.url, accountUuid: e.account_uuid });
  }
  return out;
}

/** The `op` to run: the first on `path`, else one of {@link MAC_OP_PATHS} on a Mac. */
export async function findOp(
  path: string | undefined,
  platform: NodeJS.Platform,
  find: (name: string, path: string | undefined, options: { platform: NodeJS.Platform }) => Promise<string | null>,
): Promise<string | null> {
  const onPath = await find('op', path, { platform });
  if (onPath !== null || platform !== 'darwin') return onPath;
  for (const candidate of MAC_OP_PATHS) {
    const dir = candidate.slice(0, candidate.length - '/op'.length);
    const found = await find('op', dir, { platform });
    if (found !== null) return found;
  }
  return null;
}
