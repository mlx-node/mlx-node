/**
 * Whether 1Password runs and whether its "Integrate with 1Password SDKs" switch is on, read from launchd with no
 * prompt, no SDK and no helper. `launchctl print gui/<uid>` lists the running app among its services and, only while
 * the switch is on, the endpoint 1Password publishes for the SDK among its externally-hosted endpoints. A closed
 * 1Password publishes no endpoint either way, so closed says nothing of the switch. The output names other apps: it is
 * parsed here, then dropped; it is never logged, kept or sent. Electron-free.
 */

import { execFile } from 'node:child_process';

import type { HelperSwitch } from '../onepassword/protocol.js';

export const LAUNCHCTL = '/bin/launchctl';
/** launchctl answers in under 10 ms; past this it is killed and the read is `unknown`. */
export const SWITCH_PROBE_MS = 2_000;
/** The output is about 150 KB on a busy Mac; a larger one is not read. */
export const SWITCH_PROBE_MAX_BYTES = 4 * 1024 * 1024;
/** The Mach endpoint the SDK looks up; 1Password publishes it only while the switch is on. */
export const SDK_ENDPOINT = '1PASSWORD_SDK_INTEGRATIONS_PORT';
/** The running app's service label is this and two numbers: `application.com.1password.1password.<n>.<n>`. */
const APP_LABEL = 'application.com.1password.1password.';
const SERVICES = 'services';
const ENDPOINTS = 'externally-hosted endpoints';
/** A section opens with `<name> = {` on its own line and closes with `}`. */
const OPENS = ' = {';

export const SWITCH_UNKNOWN: HelperSwitch = { app: 'unknown', sdk: 'unknown' };

function words(line: string): string[] {
  const found: string[] = [];
  let start = -1;
  for (let i = 0; i <= line.length; i += 1) {
    const ch = line[i];
    const blank = ch === undefined || ch === ' ' || ch === '\t';
    if (blank && start !== -1) {
      found.push(line.slice(start, i));
      start = -1;
    } else if (!blank && start === -1) start = i;
  }
  return found;
}

function isDigits(text: string): boolean {
  if (text === '') return false;
  for (const ch of text) if (ch < '0' || ch > '9') return false;
  return true;
}

function isAppLabel(label: string): boolean {
  if (!label.startsWith(APP_LABEL)) return false;
  const rest = label.slice(APP_LABEL.length);
  const dot = rest.indexOf('.');
  return dot > 0 && isDigits(rest.slice(0, dot)) && isDigits(rest.slice(dot + 1));
}

/** A running service's pid: a positive integer. A service that does not run shows 0 or `-` there. */
function isPid(text: string): boolean {
  return isDigits(text) && Number(text) > 0;
}

/**
 * What `launchctl print gui/<uid>` says of 1Password. `on`: the SDK endpoint is listed active. `off`: the app runs and
 * the endpoint is not listed. Anything else is `unknown`: 1Password closed, an endpoint listed but not active, or text
 * that does not have both sections or does not close every section it opens.
 */
export function readLaunchctl(text: string): HelperSwitch {
  const open: string[] = [];
  let sawServices = false;
  let sawEndpoints = false;
  let running = false;
  let endpoint: 'active' | 'inactive' | null = null;
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (line.endsWith(OPENS)) {
      open.push(line.slice(0, -OPENS.length));
      if (open.length === 2 && open[1] === SERVICES) sawServices = true;
      if (open.length === 2 && open[1] === ENDPOINTS) sawEndpoints = true;
      continue;
    }
    if (line === '}') {
      if (open.pop() === undefined) return SWITCH_UNKNOWN;
      continue;
    }
    if (open.length !== 2) continue;
    const row = words(line);
    if (open[1] === SERVICES) {
      if (row.length === 3 && isPid(row[0]) && isAppLabel(row[2])) running = true;
    } else if (open[1] === ENDPOINTS && row.length >= 4 && row[3] === SDK_ENDPOINT) {
      if (row[2] === 'A') endpoint = 'active';
      else endpoint ??= 'inactive';
    }
  }
  if (open.length !== 0 || !sawServices || !sawEndpoints) return SWITCH_UNKNOWN;
  if (endpoint === 'active') return { app: 'running', sdk: 'on' };
  if (!running) return { app: 'closed', sdk: 'unknown' };
  return { app: 'running', sdk: endpoint === null ? 'off' : 'unknown' };
}

export interface SwitchProbeDeps {
  platform: NodeJS.Platform;
  /** `process.getuid`; absent where the platform has none. */
  uid: (() => number) | undefined;
  /** Runs `file` with `args` and resolves its stdout; rejects on any failure. */
  run: (file: string, args: readonly string[]) => Promise<string>;
}

async function probe(deps: SwitchProbeDeps): Promise<HelperSwitch> {
  if (deps.platform !== 'darwin' || deps.uid === undefined) return SWITCH_UNKNOWN;
  try {
    const uid = deps.uid();
    if (!Number.isSafeInteger(uid) || uid < 0) return SWITCH_UNKNOWN;
    return readLaunchctl(await deps.run(LAUNCHCTL, ['print', `gui/${uid}`]));
  } catch {
    return SWITCH_UNKNOWN;
  }
}

/** The read MAIN answers `switch` with. Never rejects; calls that come while one runs share it. */
export function createSwitchProbe(deps: SwitchProbeDeps): () => Promise<HelperSwitch> {
  let flight: Promise<HelperSwitch> | null = null;
  return () => {
    flight ??= probe(deps).finally(() => {
      flight = null;
    });
    return flight;
  };
}

/** {@link SwitchProbeDeps.run} for the app: no shell, a bounded output, killed after {@link SWITCH_PROBE_MS}. */
export function runLaunchctl(file: string, args: readonly string[]): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(
      file,
      [...args],
      {
        encoding: 'utf8',
        env: { LC_ALL: 'C' },
        timeout: SWITCH_PROBE_MS,
        killSignal: 'SIGKILL',
        maxBuffer: SWITCH_PROBE_MAX_BYTES,
        windowsHide: true,
      },
      (error, stdout) => {
        // The error carries the output; only that it failed leaves here.
        if (error === null) resolve(stdout);
        else reject(new Error('launchctl failed'));
      },
    );
  });
}
