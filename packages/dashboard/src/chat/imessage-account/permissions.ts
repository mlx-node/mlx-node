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

function mapAutomationCode(code: number | null): AutomationAnswer {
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

export interface AutomationAnswer {
  status: IMessagePermissionStatus;
  messagesAppRunning: boolean;
}

export interface AutomationPermissionOptions {
  execFileFn?: ExecFileFn;
  platform?: NodeJS.Platform;
  /** Ends an open question, and allows no other one. */
  signal?: AbortSignal;
  probeWaitMs?: number;
  promptWaitMs?: number;
}

const NO_ANSWER: AutomationAnswer = { status: 'unavailable', messagesAppRunning: false };

/**
 * Asks macOS whether Portato may control Messages, one question at a time.
 *
 * Messages itself answers, and it can leave a question without an answer for ever. Each such question holds one of its
 * threads, also after the asker is killed, and at 90 of them Messages freezes. So a question that gets no answer in
 * time stays open, and no other one goes out until it ends: when Messages answers, or when it quits.
 */
export class AutomationPermission {
  private readonly exec: ExecFileFn;
  private readonly skip: boolean;
  private readonly signal: AbortSignal | undefined;
  private readonly probeWaitMs: number;
  private readonly promptWaitMs: number;
  /** `join`: a probe still in time, so another caller can wait for the same answer. */
  private open: { answer: Promise<AutomationAnswer>; join: boolean } | null = null;
  private last: AutomationAnswer = NO_ANSWER;

  constructor(options: AutomationPermissionOptions = {}) {
    this.exec = options.execFileFn ?? defaultExecFile;
    this.skip = shouldSkipNonDarwin(options.platform, options.execFileFn);
    this.signal = options.signal;
    this.probeWaitMs = options.probeWaitMs ?? 10_000;
    this.promptWaitMs = options.promptWaitMs ?? 30_000;
  }

  /** Reads the permission without a prompt (`askUserIfNeeded = 0`). */
  async probe(): Promise<AutomationAnswer> {
    if (this.open === null) return this.ask(AUTOMATION_PROBE_JXA, this.probeWaitMs, true);
    return this.open.join ? this.open.answer : this.last;
  }

  /**
   * Launches Messages in the background if it is not running (`-600`), then shows the macOS Automation prompt
   * (`askUserIfNeeded = 1`).
   */
  async prompt(): Promise<AutomationAnswer> {
    const initial = await this.probe();
    if (initial.status === 'granted' || this.ended()) return initial;
    if (!initial.messagesAppRunning) {
      try {
        await this.exec('/usr/bin/open', ['-g', '-b', 'com.apple.MobileSMS'], { timeout: 5_000, signal: this.signal });
      } catch {
        return NO_ANSWER;
      }
      if (this.open?.join === true) await this.open.answer;
      if (this.ended()) return this.last;
    }
    return this.ask(AUTOMATION_PROMPT_JXA, this.promptWaitMs, false);
  }

  private ended(): boolean {
    return this.skip || this.open !== null || this.signal?.aborted === true;
  }

  private ask(script: string, waitMs: number, join: boolean): Promise<AutomationAnswer> {
    if (this.ended()) return Promise.resolve(NO_ANSWER);
    const answer = new Promise<AutomationAnswer>((resolve) => {
      const late = setTimeout(() => {
        if (this.open !== null) this.open.join = false;
        this.last = NO_ANSWER;
        resolve(NO_ANSWER);
      }, waitMs);
      const end = (got: AutomationAnswer): void => {
        clearTimeout(late);
        this.open = null;
        this.last = got;
        resolve(got);
      };
      // No `timeout`: a killed question still holds its thread in Messages.
      this.exec('/usr/bin/osascript', ['-l', 'JavaScript', '-'], { input: script, signal: this.signal }).then(
        ({ stdout }) => end(mapAutomationCode(parseSignedInt(stdout))),
        () => end(NO_ANSWER),
      );
    });
    this.open = { answer, join };
    return answer;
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
  automation: AutomationPermission;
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
  if (fullDiskAccess === 'unavailable') {
    // No Messages database: iMessage cannot run here, so nothing asks the Messages app.
    return {
      fullDiskAccess,
      automation: 'not-determined',
      contacts: 'not-determined',
      messagesAppRunning: false,
      contactsViaAddressBook: false,
      checkedAt: 0,
    };
  }
  const [automation, contacts] = await Promise.all([
    options.automation.probe(),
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
