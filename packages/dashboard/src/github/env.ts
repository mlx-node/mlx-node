/**
 * The environment `gh` gets, built from nothing as for git (`chat/work-git.ts` `gitEnv`): no token variable, no
 * provider key and no `GH_HOST` / `GH_REPO` reach it, so `gh` reads only the sign-in `gh auth login` saved.
 */

import { join } from 'node:path';

import { mergePath } from '../chat/agent/login-path.js';
import { readPathEnv } from '../chat/skills/cli-check.js';

/** Copied from the app's own environment when set: where `gh` keeps its config, and how it reaches the network. */
const PASSED = [
  'USER',
  'LOGNAME',
  'TMPDIR',
  'XDG_CONFIG_HOME',
  'GH_CONFIG_DIR',
  'HTTPS_PROXY',
  'HTTP_PROXY',
  'NO_PROXY',
  'ALL_PROXY',
  'https_proxy',
  'http_proxy',
  'no_proxy',
  'all_proxy',
  'SSL_CERT_FILE',
  'SSL_CERT_DIR',
];

const PASSED_WIN32 = ['USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'SystemRoot', 'HOMEDRIVE', 'HOMEPATH'];

export function ghEnv(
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
    GH_PROMPT_DISABLED: '1',
    GH_NO_UPDATE_NOTIFIER: '1',
    GH_NO_EXTENSION_UPDATE_NOTIFIER: '1',
    GH_TELEMETRY: 'false',
  };
  for (const name of platform === 'win32' ? [...PASSED, ...PASSED_WIN32] : PASSED) {
    const value = base[name];
    if (value !== undefined && value !== '') env[name] = value;
  }
  return env;
}

/**
 * gh's `hosts.yml` (its accounts and the active one) under the env `gh` gets, found as gh finds its config folder:
 * `GH_CONFIG_DIR`, else `XDG_CONFIG_HOME/gh`, else `%AppData%/GitHub CLI` on Windows, else `~/.config/gh`.
 */
export function hostsFile(env: Readonly<Record<string, string>>, platform: NodeJS.Platform): string {
  const config = env.GH_CONFIG_DIR;
  if (config !== undefined && config !== '') return join(config, 'hosts.yml');
  const xdg = env.XDG_CONFIG_HOME;
  if (xdg !== undefined && xdg !== '') return join(xdg, 'gh', 'hosts.yml');
  const appData = env.APPDATA;
  if (platform === 'win32' && appData !== undefined && appData !== '') return join(appData, 'GitHub CLI', 'hosts.yml');
  const home =
    platform === 'win32' && env.USERPROFILE !== undefined && env.USERPROFILE !== '' ? env.USERPROFILE : env.HOME;
  return join(home ?? '', '.config', 'gh', 'hosts.yml');
}
