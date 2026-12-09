/**
 * Finds the 1Password app and the SDK library it ships, with no prompt: only file existence and, on macOS, the app's
 * Info.plist. The library list and its order are the SDK's own (`find1PasswordLibPath` in
 * `@1password/sdk/dist/shared_lib_core.js` 0.6.0), so the library found here is the one the SDK loads.
 */

import { execFile } from 'node:child_process';
import { access } from 'node:fs/promises';
import { posix, win32 } from 'node:path';

import type { OnePasswordApp } from './types.js';

const MAC_LIBRARY = 'Contents/Frameworks/libop_sdk_ipc_client.dylib';

/** One place the SDK looks for its library, and the app folder that holds it. */
export interface LibraryCandidate {
  app: string;
  library: string;
}

/** Where the SDK looks for its library, in its order. */
export function libraryCandidates(platform: NodeJS.Platform, home: string): LibraryCandidate[] {
  switch (platform) {
    case 'darwin': {
      const apps = ['/Applications/1Password.app', posix.join(home, 'Applications/1Password.app')];
      return apps.map((app) => ({ app, library: posix.join(app, MAC_LIBRARY) }));
    }
    case 'linux':
      return [
        { app: '/usr/bin/1password', library: '/usr/bin/1password/libop_sdk_ipc_client.so' },
        { app: '/opt/1Password', library: '/opt/1Password/libop_sdk_ipc_client.so' },
        { app: '/snap/bin/1password', library: '/snap/bin/1password/libop_sdk_ipc_client.so' },
      ];
    case 'win32': {
      const local = win32.join(home, 'AppData/Local/1Password');
      return [
        { app: local, library: win32.join(local, 'op_sdk_ipc_client.dll') },
        { app: 'C:/Program Files/1Password', library: 'C:/Program Files/1Password/app/8/op_sdk_ipc_client.dll' },
        {
          app: 'C:/Program Files (x86)/1Password',
          library: 'C:/Program Files (x86)/1Password/app/8/op_sdk_ipc_client.dll',
        },
        { app: local, library: win32.join(local, 'app/8/op_sdk_ipc_client.dll') },
      ];
    }
    default:
      return [];
  }
}

/** Files whose presence says the 1Password app is installed, library or not. */
export function appMarkers(platform: NodeJS.Platform, home: string): string[] {
  switch (platform) {
    case 'darwin':
      return ['/Applications/1Password.app', posix.join(home, 'Applications/1Password.app')];
    case 'linux':
      return ['/opt/1Password/1password', '/usr/bin/1password', '/snap/bin/1password'];
    case 'win32':
      return [
        win32.join(home, 'AppData/Local/1Password/app/8/1Password.exe'),
        'C:/Program Files/1Password/app/8/1Password.exe',
        'C:/Program Files (x86)/1Password/app/8/1Password.exe',
      ];
    default:
      return [];
  }
}

/** The macOS Info.plist read: `plutil` prints the one key, and handles XML and binary plists alike. */
export const PLUTIL = '/usr/bin/plutil';

export function plutilArgs(app: string): string[] {
  return ['-extract', 'CFBundleShortVersionString', 'raw', '-o', '-', posix.join(app, 'Contents/Info.plist')];
}

/** A version as an app may print it: digits and dots, at most 32 characters; anything else reads as unknown. */
export function cleanVersion(text: string): string | null {
  const version = text.trim();
  if (version === '' || version.length > 32) return null;
  for (const ch of version) {
    if (ch !== '.' && (ch < '0' || ch > '9')) return null;
  }
  return version;
}

export interface DetectDeps {
  platform: NodeJS.Platform;
  home: string;
  /** Whether a path exists, as the SDK's `fs.existsSync` asks. */
  exists: (path: string) => Promise<boolean>;
  /** The version of the app at `app`; null when unknown. */
  readVersion: (app: string) => Promise<string | null>;
}

async function pathExists(path: string): Promise<boolean> {
  try {
    await access(path);
    return true;
  } catch {
    return false;
  }
}

function readMacVersion(app: string): Promise<string | null> {
  return new Promise((resolve) => {
    execFile(PLUTIL, plutilArgs(app), { timeout: 3_000, windowsHide: true, maxBuffer: 4096 }, (error, stdout) => {
      resolve(error === null ? cleanVersion(String(stdout)) : null);
    });
  });
}

export function defaultDetectDeps(platform: NodeJS.Platform, home: string): DetectDeps {
  return {
    platform,
    home,
    exists: pathExists,
    readVersion: platform === 'darwin' ? readMacVersion : () => Promise.resolve(null),
  };
}

/**
 * The library at the first path of the SDK's list that exists: `ready`. No library but the app is there: `too-old`.
 * Neither: `not-found`.
 */
export async function detectOnePassword(deps: DetectDeps): Promise<OnePasswordApp> {
  for (const candidate of libraryCandidates(deps.platform, deps.home)) {
    if (await deps.exists(candidate.library)) {
      return { state: 'ready', version: await deps.readVersion(candidate.app) };
    }
  }
  for (const marker of appMarkers(deps.platform, deps.home)) {
    if (await deps.exists(marker)) return { state: 'too-old', version: await deps.readVersion(marker) };
  }
  return { state: 'not-found', version: null };
}
