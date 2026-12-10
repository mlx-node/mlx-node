/**
 * Finding the 1Password app with no prompt (`src/onepassword/detect.ts`): the SDK's own library list in its order,
 * the app markers, and the three states. Fake file checks; nothing on this machine is read.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  appMarkers,
  cleanVersion,
  detectOnePassword,
  libraryCandidates,
  PLUTIL,
  plutilArgs,
  type DetectDeps,
} from '../src/onepassword/detect.js';

function deps(
  platform: NodeJS.Platform,
  present: string[],
  versions: Record<string, string> = {},
): DetectDeps & {
  asked: string[];
} {
  const asked: string[] = [];
  return {
    platform,
    home: platform === 'win32' ? 'C:\\Users\\me' : '/Users/me',
    asked,
    exists: (path) => {
      asked.push(path);
      return Promise.resolve(present.includes(path));
    },
    readVersion: (app) => Promise.resolve(versions[app] ?? null),
  };
}

describe('libraryCandidates', () => {
  it('lists the SDK 0.6.0 paths in its order on each platform', () => {
    expect(libraryCandidates('darwin', '/Users/me').map((c) => c.library)).toEqual([
      '/Applications/1Password.app/Contents/Frameworks/libop_sdk_ipc_client.dylib',
      '/Users/me/Applications/1Password.app/Contents/Frameworks/libop_sdk_ipc_client.dylib',
    ]);
    expect(libraryCandidates('linux', '/home/me').map((c) => c.library)).toEqual([
      '/usr/bin/1password/libop_sdk_ipc_client.so',
      '/opt/1Password/libop_sdk_ipc_client.so',
      '/snap/bin/1password/libop_sdk_ipc_client.so',
    ]);
    expect(libraryCandidates('win32', 'C:\\Users\\me').map((c) => c.library)).toEqual([
      'C:\\Users\\me\\AppData\\Local\\1Password\\op_sdk_ipc_client.dll',
      'C:/Program Files/1Password/app/8/op_sdk_ipc_client.dll',
      'C:/Program Files (x86)/1Password/app/8/op_sdk_ipc_client.dll',
      'C:\\Users\\me\\AppData\\Local\\1Password\\app\\8\\op_sdk_ipc_client.dll',
    ]);
    expect(libraryCandidates('freebsd', '/home/me')).toEqual([]);
  });

  it('names the app folder that holds each library', () => {
    expect(libraryCandidates('darwin', '/Users/me').map((c) => c.app)).toEqual([
      '/Applications/1Password.app',
      '/Users/me/Applications/1Password.app',
    ]);
  });
});

describe('detectOnePassword', () => {
  it('is ready at the first library found, with that app version', async () => {
    const d = deps('darwin', ['/Users/me/Applications/1Password.app/Contents/Frameworks/libop_sdk_ipc_client.dylib'], {
      '/Users/me/Applications/1Password.app': '8.11.4',
    });
    expect(await detectOnePassword(d)).toEqual({ state: 'ready', version: '8.11.4' });
  });

  it('prefers /Applications when both hold a library, as the SDK does', async () => {
    const d = deps(
      'darwin',
      [
        '/Applications/1Password.app/Contents/Frameworks/libop_sdk_ipc_client.dylib',
        '/Users/me/Applications/1Password.app/Contents/Frameworks/libop_sdk_ipc_client.dylib',
      ],
      { '/Applications/1Password.app': '8.12.0', '/Users/me/Applications/1Password.app': '8.10.0' },
    );
    expect(await detectOnePassword(d)).toEqual({ state: 'ready', version: '8.12.0' });
    expect(d.asked).toEqual(['/Applications/1Password.app/Contents/Frameworks/libop_sdk_ipc_client.dylib']);
  });

  it('is too old when the app is there without the library', async () => {
    const d = deps('darwin', ['/Applications/1Password.app'], { '/Applications/1Password.app': '7.9.0' });
    expect(await detectOnePassword(d)).toEqual({ state: 'too-old', version: '7.9.0' });
  });

  it('is not found with neither, and reads no version', async () => {
    for (const platform of ['darwin', 'linux', 'win32'] as const) {
      const d = deps(platform, []);
      expect(await detectOnePassword(d)).toEqual({ state: 'not-found', version: null });
      expect(d.asked).toEqual([
        ...libraryCandidates(platform, d.home).map((c) => c.library),
        ...appMarkers(platform, d.home),
      ]);
    }
  });

  it('finds the Linux app by its binary when the library is missing', async () => {
    expect(await detectOnePassword(deps('linux', ['/opt/1Password/1password']))).toEqual({
      state: 'too-old',
      version: null,
    });
    expect(await detectOnePassword(deps('linux', ['/opt/1Password/libop_sdk_ipc_client.so']))).toEqual({
      state: 'ready',
      version: null,
    });
  });
});

describe('the version read', () => {
  it('asks plutil for one key of the app Info.plist', () => {
    expect(PLUTIL).toBe('/usr/bin/plutil');
    expect(plutilArgs('/Applications/1Password.app')).toEqual([
      '-extract',
      'CFBundleShortVersionString',
      'raw',
      '-o',
      '-',
      '/Applications/1Password.app/Contents/Info.plist',
    ]);
  });

  it('keeps digits and dots only', () => {
    expect(cleanVersion('8.11.4\n')).toBe('8.11.4');
    expect(cleanVersion('')).toBeNull();
    expect(cleanVersion('8.11.4-beta')).toBeNull();
    expect(cleanVersion('1'.repeat(33))).toBeNull();
  });
});
