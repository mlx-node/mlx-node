/**
 * macOS TCC permission probes and prompts for Full Disk Access, Automation (Messages.app), and Contacts.
 *
 * All system calls (`osascript`, `open`) accept an injectable `ExecFileFn` so tests run cleanly on macOS and Linux.
 * Zero regular expressions; zero string interpolation into JXA scripts.
 */

import { execFile } from 'node:child_process';
import { closeSync, constants, openSync } from 'node:fs';

import type { IMessagePermissionPane, IMessagePermissions, IMessagePermissionStatus } from './types.js';

export interface ExecFileOptions {
  input?: string;
  timeout?: number;
  maxBuffer?: number;
  /** Kills the child once aborted. */
  signal?: AbortSignal;
}

export interface ExecFileResult {
  stdout: string;
  stderr: string;
}

export type ExecFileFn = (file: string, args: readonly string[], options?: ExecFileOptions) => Promise<ExecFileResult>;

export interface ExecFileError extends Error {
  code?: number | string | null;
  killed?: boolean;
  signal?: NodeJS.Signals | null;
  stdout?: string;
  stderr?: string;
}

const DEFAULT_MAX_BUFFER = 8 * 1024 * 1024;

/** Default async `execFile` wrapper supporting optional stdin `input`, `timeout`, `maxBuffer`, and `signal`. */
export function defaultExecFile(
  file: string,
  args: readonly string[],
  options: ExecFileOptions = {},
): Promise<ExecFileResult> {
  return new Promise((resolve, reject) => {
    const child = execFile(
      file,
      [...args],
      {
        encoding: 'utf8',
        timeout: options.timeout,
        maxBuffer: options.maxBuffer ?? DEFAULT_MAX_BUFFER,
        signal: options.signal,
      },
      (error, stdout, stderr) => {
        if (error !== null) {
          const execErr = error as ExecFileError;
          execErr.stdout = typeof stdout === 'string' ? stdout : '';
          execErr.stderr = typeof stderr === 'string' ? stderr : '';
          reject(execErr);
          return;
        }
        resolve({
          stdout: typeof stdout === 'string' ? stdout : '',
          stderr: typeof stderr === 'string' ? stderr : '',
        });
      },
    );
    if (options.input !== undefined && child.stdin !== null) {
      child.stdin.on('error', () => {
        // Ignore EPIPE when the child exits before reading all stdin.
      });
      child.stdin.end(options.input);
    }
  });
}

export const PRIVACY_URLS: Readonly<Record<IMessagePermissionPane, string>> = {
  'full-disk-access': 'x-apple.systempreferences:com.apple.preference.security?Privacy_AllFiles',
  automation: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Automation',
  contacts: 'x-apple.systempreferences:com.apple.preference.security?Privacy_Contacts',
};

const AUTOMATION_PROBE_JXA = [
  "ObjC.import('Foundation');",
  "ObjC.import('CoreServices');",
  "ObjC.bindFunction('AEDeterminePermissionToAutomateTarget', ['int', ['pointer', 'uint32', 'uint32', 'bool']]);",
  'function run() {',
  "  var desc = $.NSAppleEventDescriptor.descriptorWithBundleIdentifier('com.apple.MobileSMS');",
  '  var code = $.AEDeterminePermissionToAutomateTarget(desc.aeDesc, 0x2a2a2a2a, 0x2a2a2a2a, false);',
  '  return String(Number(code));',
  '}',
].join('\n');

const AUTOMATION_PROMPT_JXA = [
  "ObjC.import('Foundation');",
  "ObjC.import('CoreServices');",
  "ObjC.bindFunction('AEDeterminePermissionToAutomateTarget', ['int', ['pointer', 'uint32', 'uint32', 'bool']]);",
  'function run() {',
  "  var desc = $.NSAppleEventDescriptor.descriptorWithBundleIdentifier('com.apple.MobileSMS');",
  '  var code = $.AEDeterminePermissionToAutomateTarget(desc.aeDesc, 0x2a2a2a2a, 0x2a2a2a2a, true);',
  '  return String(Number(code));',
  '}',
].join('\n');

const CONTACTS_PROBE_JXA = [
  "ObjC.import('Contacts');",
  'function run() {',
  '  return String(Number($.CNContactStore.authorizationStatusForEntityType(0)));',
  '}',
].join('\n');

const CONTACTS_PROMPT_JXA = [
  "ObjC.import('Contacts');",
  "ObjC.import('Foundation');",
  "ObjC.bindFunction('dispatch_semaphore_create', ['pointer', ['long']]);",
  "ObjC.bindFunction('dispatch_semaphore_signal', ['long', ['pointer']]);",
  "ObjC.bindFunction('dispatch_semaphore_wait', ['long', ['pointer', 'uint64']]);",
  "ObjC.bindFunction('dispatch_time', ['uint64', ['uint64', 'int64']]);",
  'function run() {',
  '  var current = Number($.CNContactStore.authorizationStatusForEntityType(0));',
  '  if (current !== 0) return String(current);',
  '  var store = $.CNContactStore.alloc.init;',
  '  var sem = $.dispatch_semaphore_create(0);',
  '  store.requestAccessForEntityTypeCompletionHandler(0, function () {',
  '    $.dispatch_semaphore_signal(sem);',
  '  });',
  '  var deadline = $.dispatch_time(0, 15000000000);',
  '  $.dispatch_semaphore_wait(sem, deadline);',
  '  return String(Number($.CNContactStore.authorizationStatusForEntityType(0)));',
  '}',
].join('\n');

function parseSignedInt(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === '' || trimmed.length > 12) return null;
  let start = 0;
  if (trimmed[0] === '-') {
    if (trimmed.length === 1) return null;
    start = 1;
  }
  for (let i = start; i < trimmed.length; i++) {
    const code = trimmed.charCodeAt(i);
    if (code < 48 || code > 57) return null;
  }
  const n = Number(trimmed);
  return Number.isSafeInteger(n) ? n : null;
}

function mapAutomationCode(code: number | null): { status: IMessagePermissionStatus; messagesAppRunning: boolean } {
  if (code === 0) return { status: 'granted', messagesAppRunning: true };
  if (code === -1743) return { status: 'denied', messagesAppRunning: true };
  if (code === -1744) return { status: 'not-determined', messagesAppRunning: true };
  if (code === -600) return { status: 'not-determined', messagesAppRunning: false };
  return { status: 'unavailable', messagesAppRunning: false };
}

function mapContactsCode(code: number | null): IMessagePermissionStatus {
  if (code === 3) return 'granted';
  if (code === 1 || code === 2) return 'denied';
  if (code === 0) return 'not-determined';
  return 'unavailable';
}

function shouldSkipNonDarwin(platform: NodeJS.Platform | undefined, execFileFn: ExecFileFn | undefined): boolean {
  if (platform !== undefined) return platform !== 'darwin';
  if (execFileFn !== undefined) return false;
  return process.platform !== 'darwin';
}

/**
 * Probes Full Disk Access by attempting a read-only open of `chat.db`.
 * Never reads or holds the file open.
 */
export function probeFullDiskAccess(chatDbPath: string): IMessagePermissionStatus {
  let fd: number | null = null;
  try {
    fd = openSync(chatDbPath, constants.O_RDONLY);
    return 'granted';
  } catch (error) {
    const code = (error as NodeJS.ErrnoException).code;
    if (code === 'EPERM' || code === 'EACCES') return 'denied';
    if (code === 'ENOENT' || code === 'ENOTDIR') return 'unavailable';
    return 'unavailable';
  } finally {
    if (fd !== null) {
      try {
        closeSync(fd);
      } catch {
        // Ignore close errors.
      }
    }
  }
}

/**
 * Probes Automation TCC permission for `com.apple.MobileSMS` without showing a user prompt (`askUserIfNeeded = 0`).
 */
export async function probeAutomationPermission(
  execFileFn?: ExecFileFn,
  platform?: NodeJS.Platform,
): Promise<{ status: IMessagePermissionStatus; messagesAppRunning: boolean }> {
  if (shouldSkipNonDarwin(platform, execFileFn)) {
    return { status: 'unavailable', messagesAppRunning: false };
  }
  const exec = execFileFn ?? defaultExecFile;
  try {
    const { stdout } = await exec('/usr/bin/osascript', ['-l', 'JavaScript', '-'], {
      input: AUTOMATION_PROBE_JXA,
      timeout: 10_000,
    });
    return mapAutomationCode(parseSignedInt(stdout));
  } catch {
    return { status: 'unavailable', messagesAppRunning: false };
  }
}

/**
 * Launches Messages.app in the background if it is not running (`-600`), then triggers the macOS Automation prompt
 * (`askUserIfNeeded = 1`).
 */
export async function promptAutomationPermission(
  execFileFn?: ExecFileFn,
  platform?: NodeJS.Platform,
): Promise<{ status: IMessagePermissionStatus; messagesAppRunning: boolean }> {
  if (shouldSkipNonDarwin(platform, execFileFn)) {
    return { status: 'unavailable', messagesAppRunning: false };
  }
  const exec = execFileFn ?? defaultExecFile;
  const initial = await probeAutomationPermission(exec, platform);
  if (initial.status === 'granted') return initial;

  if (!initial.messagesAppRunning) {
    try {
      await exec('/usr/bin/open', ['-g', '-b', 'com.apple.MobileSMS'], { timeout: 5_000 });
    } catch {
      return { status: 'unavailable', messagesAppRunning: false };
    }
  }

  try {
    const { stdout } = await exec('/usr/bin/osascript', ['-l', 'JavaScript', '-'], {
      input: AUTOMATION_PROMPT_JXA,
      timeout: 30_000,
    });
    return mapAutomationCode(parseSignedInt(stdout));
  } catch {
    return { status: 'unavailable', messagesAppRunning: false };
  }
}

/** Probes Contacts TCC status via `CNContactStore.authorizationStatusForEntityType(0)` without prompting. */
export async function probeContactsPermission(
  execFileFn?: ExecFileFn,
  platform?: NodeJS.Platform,
): Promise<IMessagePermissionStatus> {
  if (shouldSkipNonDarwin(platform, execFileFn)) return 'unavailable';
  const exec = execFileFn ?? defaultExecFile;
  try {
    const { stdout } = await exec('/usr/bin/osascript', ['-l', 'JavaScript', '-'], {
      input: CONTACTS_PROBE_JXA,
      timeout: 10_000,
    });
    return mapContactsCode(parseSignedInt(stdout));
  } catch {
    return 'unavailable';
  }
}

/** Requests Contacts TCC access via `CNContactStore` with a 15-second semaphore timeout and returns the updated status. */
export async function promptContactsPermission(
  execFileFn?: ExecFileFn,
  platform?: NodeJS.Platform,
): Promise<IMessagePermissionStatus> {
  if (shouldSkipNonDarwin(platform, execFileFn)) return 'unavailable';
  const exec = execFileFn ?? defaultExecFile;
  try {
    const { stdout } = await exec('/usr/bin/osascript', ['-l', 'JavaScript', '-'], {
      input: CONTACTS_PROMPT_JXA,
      timeout: 20_000,
    });
    return mapContactsCode(parseSignedInt(stdout));
  } catch {
    return 'unavailable';
  }
}

/** Opens the corresponding macOS System Settings privacy pane. */
export async function openPrivacyPane(
  pane: IMessagePermissionPane,
  execFileFn?: ExecFileFn,
  platform?: NodeJS.Platform,
): Promise<boolean> {
  if (shouldSkipNonDarwin(platform, execFileFn)) return false;
  const exec = execFileFn ?? defaultExecFile;
  try {
    await exec('/usr/bin/open', [PRIVACY_URLS[pane]], { timeout: 5_000 });
    return true;
  } catch {
    return false;
  }
}

export interface ProbeAllPermissionsOptions {
  chatDbPath: string;
  platform?: NodeJS.Platform;
  execFileFn?: ExecFileFn;
  contactsViaAddressBook?: boolean;
  now?: number;
}

/** Probes Full Disk Access, Automation, and Contacts permissions and returns a complete `IMessagePermissions` snapshot. */
export async function probeAllPermissions(options: ProbeAllPermissionsOptions): Promise<IMessagePermissions> {
  const checkedAt = options.now ?? Date.now();
  const effectivePlatform = options.platform ?? process.platform;
  if (effectivePlatform !== 'darwin') {
    return {
      fullDiskAccess: 'unavailable',
      automation: 'unavailable',
      contacts: 'unavailable',
      messagesAppRunning: false,
      contactsViaAddressBook: false,
      checkedAt,
    };
  }

  const fullDiskAccess = probeFullDiskAccess(options.chatDbPath);
  const [automation, contacts] = await Promise.all([
    probeAutomationPermission(options.execFileFn, effectivePlatform),
    probeContactsPermission(options.execFileFn, effectivePlatform),
  ]);

  return {
    fullDiskAccess,
    automation: automation.status,
    contacts,
    messagesAppRunning: automation.messagesAppRunning,
    contactsViaAddressBook: Boolean(options.contactsViaAddressBook),
    checkedAt,
  };
}
