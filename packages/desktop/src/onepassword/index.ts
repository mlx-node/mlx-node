/**
 * The 1PASSWORD HELPER: the one process that talks to the 1Password app, through `@1password/sdk` and `DesktopAuth`.
 *
 * MAIN starts it with `utilityProcess.fork(…, { allowLoadingUnsignedLibraries: true })`, so on macOS it runs from
 * `Portato Helper (Plugin).app`, the one bundle signed with `com.apple.security.cs.disable-library-validation`
 * (`build/entitlements.plugin.mac.plist`): the SDK `dlopen`s the 1Password app's own library, signed by another
 * team, which library validation refuses everywhere else in the app. It stays up while Portato runs, since
 * 1Password's approval holds per process and account.
 *
 * It answers MAIN with metadata or a code, never a value, and writes no log line. Every rule is in `helper.ts`.
 */

import { writeSync } from 'node:fs';

import type { DesktopAuth } from '@1password/sdk';

import { createOnePasswordHelper, helperPort, type HelperSdk } from './helper.js';
import { INTEGRATION_VERSION_ENV } from './protocol.js';

interface ParentPort {
  on(event: 'message', listener: (event: { data: unknown }) => void): void;
  postMessage(message: unknown): void;
}

const parentPort = (process as unknown as { parentPort?: ParentPort }).parentPort;
if (parentPort === undefined) {
  writeSync(2, '[mlx] dist/onepassword/index.js must be forked as an Electron utilityProcess\n');
  process.exit(78);
}
const toMain: ParentPort = parentPort;

async function loadSdk(): Promise<HelperSdk<DesktopAuth>> {
  const { default: sdk } = await import('@1password/sdk');
  return sdk;
}

const helper = createOnePasswordHelper({
  loadSdk,
  integrationVersion: process.env[INTEGRATION_VERSION_ENV] ?? '0.0.0',
  now: Date.now,
});

const port = helperPort(helper, (answer) => {
  try {
    toMain.postMessage(answer);
  } catch {
    // MAIN is gone; so is this process, soon.
  }
});

toMain.on('message', (event) => port(event.data));
