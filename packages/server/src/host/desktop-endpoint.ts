/** Native-free discovery of the desktop's existing inference host. */
import { execFile, spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { chmod, lstat, mkdir, open, readFile, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import { promisify } from 'node:util';

import { resolveMlxNodeHome } from './paths.js';

const execFileAsync = promisify(execFile);

const WINDOWS_SYSTEM_SID = 'S-1-5-18';
const WINDOWS_ADMINS_SID = 'S-1-5-32-544';
const WINDOWS_ACL_TIMEOUT_MS = 20_000;
const WINDOWS_ACL_WORKER_IDLE_MS = 60_000;
const WINDOWS_ACL_MAX_WORKER_ATTEMPTS = 2;
const NUMERIC_SID_RE = /^S-1-\d+(?:-\d+)*$/;
const DOMAIN_SID_PREFIX_RE = /^(S-1-5-21-\d+-\d+-\d+)-\d+$/;

function unrefStream(stream: unknown): void {
  if (typeof stream === 'object' && stream !== null && 'unref' in stream && typeof stream.unref === 'function') {
    stream.unref();
  }
}

/** Standard well-known SDDL 2-letter trustee aliases (`[MS-DTYP] 2.5.1.1`) mapped to numeric SIDs. */
const SDDL_TRUSTEE_ALIASES: Readonly<Record<string, string>> = {
  WD: 'S-1-1-0',
  CO: 'S-1-3-0',
  CG: 'S-1-3-1',
  OW: 'S-1-3-4',
  NU: 'S-1-5-2',
  IU: 'S-1-5-4',
  SU: 'S-1-5-6',
  AN: 'S-1-5-7',
  ED: 'S-1-5-9',
  PS: 'S-1-5-10',
  AU: 'S-1-5-11',
  RC: 'S-1-5-12',
  SY: WINDOWS_SYSTEM_SID,
  LS: 'S-1-5-19',
  NS: 'S-1-5-20',
  WR: 'S-1-5-33',
  BA: WINDOWS_ADMINS_SID,
  BU: 'S-1-5-32-545',
  BG: 'S-1-5-32-546',
  PU: 'S-1-5-32-547',
  AO: 'S-1-5-32-548',
  SO: 'S-1-5-32-549',
  PO: 'S-1-5-32-550',
  BO: 'S-1-5-32-551',
  RE: 'S-1-5-32-552',
  RU: 'S-1-5-32-554',
  RD: 'S-1-5-32-555',
  NO: 'S-1-5-32-556',
  MU: 'S-1-5-32-558',
  LU: 'S-1-5-32-559',
  IS: 'S-1-5-32-568',
  CY: 'S-1-5-32-569',
  ER: 'S-1-5-32-573',
  CD: 'S-1-5-32-574',
  RA: 'S-1-5-32-575',
  ES: 'S-1-5-32-576',
  MS: 'S-1-5-32-577',
  HA: 'S-1-5-32-578',
  AA: 'S-1-5-32-579',
  RM: 'S-1-5-32-580',
  UD: 'S-1-5-84-0-0-0-0-0',
  AC: 'S-1-15-2-1',
  LW: 'S-1-16-4096',
  ME: 'S-1-16-8192',
  MP: 'S-1-16-8448',
  HI: 'S-1-16-12288',
  SI: 'S-1-16-16384',
};

/** Domain-relative SDDL 2-letter aliases (`[MS-DTYP] 2.5.1.1`) mapped to their RID. */
const SDDL_DOMAIN_RELATIVE_RIDS: Readonly<Record<string, number>> = {
  RO: 498,
  LA: 500,
  LG: 501,
  DA: 512,
  DU: 513,
  DG: 514,
  DC: 515,
  DD: 516,
  CA: 517,
  SA: 518,
  EA: 519,
  PA: 520,
  CN: 522,
  RS: 553,
};

/** Result of validating a Windows SDDL security descriptor for per-user privacy. */
export interface WindowsSddlCheck {
  ok: boolean;
  /** True when the DACL has the SDDL Protected (`P`) flag blocking parent inheritance. */
  protectedDacl: boolean;
}

function normalizeWindowsSid(sid: string, domainPrefix?: string): string {
  const upper = sid.trim().toUpperCase();
  const wellKnown = SDDL_TRUSTEE_ALIASES[upper];
  if (wellKnown !== undefined) return wellKnown;
  if (domainPrefix !== undefined) {
    const rid = SDDL_DOMAIN_RELATIVE_RIDS[upper];
    if (rid !== undefined) return `${domainPrefix}-${rid}`;
  }
  return upper;
}

function windowsDomainPrefix(sid: string): string | undefined {
  return DOMAIN_SID_PREFIX_RE.exec(sid.trim().toUpperCase())?.[1];
}

function parseDaclFlags(raw: string): { valid: boolean; protectedDacl: boolean } {
  let i = 0;
  let protectedDacl = false;
  while (i < raw.length) {
    if (raw.startsWith('AI', i) || raw.startsWith('AR', i)) {
      i += 2;
    } else if (raw[i] === 'P') {
      protectedDacl = true;
      i += 1;
    } else {
      return { valid: false, protectedDacl: false };
    }
  }
  return { valid: true, protectedDacl };
}

interface ParsedWindowsSddlOwner {
  owner: string;
  explicitTrustees: string[];
}

function parseWindowsSddlOwnerAndExplicitTrustees(sddl: string, userSid: string): ParsedWindowsSddlOwner | null {
  const text = sddl.trim();
  if (!text.startsWith('O:')) return null;
  const domainPrefix = windowsDomainPrefix(userSid);

  let i = 2;
  const ownerStart = i;
  while (i < text.length && !(text[i + 1] === ':' && (text[i] === 'G' || text[i] === 'D' || text[i] === 'S'))) {
    if (text[i] === '(' || text[i] === ')') return null;
    i += 1;
  }
  const owner = normalizeWindowsSid(text.slice(ownerStart, i), domainPrefix);
  if (!owner) return null;

  if (text.startsWith('G:', i)) {
    i += 2;
    while (i < text.length && !(text[i + 1] === ':' && (text[i] === 'D' || text[i] === 'S'))) {
      if (text[i] === '(' || text[i] === ')') return null;
      i += 1;
    }
  }

  const explicitTrustees = new Set<string>();
  if (text.startsWith('D:', i)) {
    i += 2;
    while (i < text.length && text[i] !== '(' && !(text[i] === 'S' && text[i + 1] === ':')) {
      i += 1;
    }
    while (i < text.length && text[i] === '(') {
      i += 1;
      const aceStart = i;
      let depth = 1;
      while (i < text.length && depth > 0) {
        if (text[i] === '(') depth += 1;
        else if (text[i] === ')') depth -= 1;
        if (depth > 0) i += 1;
      }
      if (depth !== 0) return null;
      const ace = text.slice(aceStart, i);
      i += 1;

      const parts = ace.split(';');
      if (parts.length >= 6) {
        const flags = parts[1] ?? '';
        const rawTrustee = parts[5] ?? '';
        // Only explicit (non-inherited) ACEs need `/remove`; `/inheritance:r` drops inherited ACEs.
        if (!flags.includes('ID')) {
          const resolved = normalizeWindowsSid(rawTrustee, domainPrefix);
          if (NUMERIC_SID_RE.test(resolved)) {
            explicitTrustees.add(resolved);
          }
        }
      }
    }
  }

  return { owner, explicitTrustees: [...explicitTrustees] };
}

/**
 * Pure SDDL validator for per-user Windows credential files and directories.
 *
 * Requires:
 * - An `O:` owner in `{ currentUserSid, SYSTEM (SY), Administrators (BA) }` (unprivileged local accounts cannot
 *   create objects owned by `SY` or `BA`, and accepting `BA`/`SY` ensures an elevated launch followed by a normal
 *   unelevated launch or reader does not lock out the same user).
 * - A non-empty `D:` DACL with no unknown flags or ACE types.
 * - Every Allow (`A`) ACE restricted strictly to `{ currentUserSid, SYSTEM (SY), Administrators (BA) }`.
 *
 * Fails closed on null/empty DACLs, unknown ACE types (including conditional/object ACEs), malformed syntax, or any
 * grant to another local account or group (`WD`, `AU`, `BU`, `CodexSandboxUsers`, etc.).
 */
export function isPrivateWindowsSddl(sddl: string, currentUserSid: string): WindowsSddlCheck {
  const text = sddl.trim();
  const userSid = normalizeWindowsSid(currentUserSid);
  const domainPrefix = windowsDomainPrefix(userSid);
  if (!userSid || !text.startsWith('O:')) {
    return { ok: false, protectedDacl: false };
  }

  let i = 2;
  const ownerStart = i;
  while (i < text.length && !(text[i + 1] === ':' && (text[i] === 'G' || text[i] === 'D' || text[i] === 'S'))) {
    if (text[i] === '(' || text[i] === ')') return { ok: false, protectedDacl: false };
    i += 1;
  }
  const actualOwner = normalizeWindowsSid(text.slice(ownerStart, i), domainPrefix);
  const allowedTrustees = new Set([userSid, WINDOWS_SYSTEM_SID, WINDOWS_ADMINS_SID]);
  if (!actualOwner || !allowedTrustees.has(actualOwner)) {
    return { ok: false, protectedDacl: false };
  }

  if (text.startsWith('G:', i)) {
    i += 2;
    while (i < text.length && !(text[i + 1] === ':' && (text[i] === 'D' || text[i] === 'S'))) {
      if (text[i] === '(' || text[i] === ')') return { ok: false, protectedDacl: false };
      i += 1;
    }
  }

  if (!text.startsWith('D:', i)) {
    return { ok: false, protectedDacl: false };
  }
  i += 2;

  const flagsStart = i;
  while (i < text.length && text[i] !== '(' && !(text[i] === 'S' && text[i + 1] === ':')) {
    i += 1;
  }
  const flagStr = text.slice(flagsStart, i);
  const { valid: flagsValid, protectedDacl } = parseDaclFlags(flagStr);
  if (!flagsValid) return { ok: false, protectedDacl: false };

  let hasAllowedAce = false;

  while (i < text.length && text[i] === '(') {
    i += 1;
    const aceStart = i;
    while (i < text.length && text[i] !== ')') {
      // Reject nested parentheses (e.g. conditional ACEs).
      if (text[i] === '(') return { ok: false, protectedDacl: false };
      i += 1;
    }
    if (i >= text.length || text[i] !== ')') return { ok: false, protectedDacl: false };
    const ace = text.slice(aceStart, i);
    i += 1;

    const parts = ace.split(';');
    if (parts.length !== 6) return { ok: false, protectedDacl: false };
    const [type, , , , , rawTrustee] = parts as [string, string, string, string, string, string];
    const trustee = normalizeWindowsSid(rawTrustee, domainPrefix);
    if (!trustee) return { ok: false, protectedDacl: false };

    if (type === 'A') {
      if (!allowedTrustees.has(trustee)) return { ok: false, protectedDacl: false };
      hasAllowedAce = true;
    } else if (type === 'D') {
      // Explicit deny ACEs only restrict access.
    } else {
      return { ok: false, protectedDacl: false };
    }
  }

  if (!hasAllowedAce) return { ok: false, protectedDacl: false };
  if (i < text.length && !text.startsWith('S:', i)) {
    return { ok: false, protectedDacl: false };
  }

  return { ok: true, protectedDacl };
}

function windowsSystemRoot(): string {
  for (const [key, value] of Object.entries(process.env)) {
    if (key.toUpperCase() === 'SYSTEMROOT' && value) return value;
  }
  return 'C:\\Windows';
}

function windowsSystem32Exe(name: string): string {
  return join(windowsSystemRoot(), 'System32', name);
}

function windowsPowerShellPath(): string {
  return join(windowsSystemRoot(), 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
}

function buildWindowsToolEnv(extraEnv?: Record<string, string>): NodeJS.ProcessEnv {
  if (!extraEnv) return process.env;
  const env: NodeJS.ProcessEnv = { ...process.env };
  for (const [key, value] of Object.entries(extraEnv)) {
    const upper = key.toUpperCase();
    for (const existing of Object.keys(env)) {
      if (existing !== key && existing.toUpperCase() === upper) {
        delete env[existing];
      }
    }
    env[key] = value;
  }
  return env;
}

async function execWindowsTool(exe: string, args: string[], extraEnv?: Record<string, string>): Promise<string> {
  const { stdout } = await execFileAsync(exe, args, {
    env: buildWindowsToolEnv(extraEnv),
    windowsHide: true,
    timeout: WINDOWS_ACL_TIMEOUT_MS,
    maxBuffer: 1024 * 1024,
  });
  return stdout;
}

async function runWindowsPowerShell(script: string, extraEnv: Record<string, string>): Promise<string> {
  const encoded = Buffer.from(script, 'utf16le').toString('base64');
  // Pin PSModulePath strictly to Windows PowerShell 5.1's built-in system modules so an inherited PowerShell 7
  // (`pwsh`) PSModulePath cannot break `Get-Acl` with `FormatXmlUpdateException` (`CouldNotAutoloadMatchingModule`),
  // and no user or OneDrive module directory can shadow built-in cmdlets.
  const systemModules = join(windowsSystemRoot(), 'System32', 'WindowsPowerShell', 'v1.0', 'Modules');
  return execWindowsTool(windowsPowerShellPath(), ['-NoProfile', '-NonInteractive', '-EncodedCommand', encoded], {
    ...extraEnv,
    PSModulePath: systemModules,
  });
}

let cachedWindowsUserSid: Promise<string> | null = null;

/**
 * Resolve the current Windows process user SID via native `whoami.exe`
 * (zero PowerShell / `.NET` dependency, pure ASCII SID extraction). Cached per process.
 */
function getWindowsUserSid(): Promise<string> {
  if (cachedWindowsUserSid !== null) return cachedWindowsUserSid;
  const pending = (async (): Promise<string> => {
    const userOut = await execWindowsTool(windowsSystem32Exe('whoami.exe'), ['/user', '/fo', 'csv', '/nh']);
    const userSidMatch = /(?:^|,)"(S-1-\d+(?:-\d+)*)"\s*$/m.exec(userOut.trim());
    const userSid = userSidMatch?.[1]?.toUpperCase();
    if (!userSid) {
      throw new Error('Failed to resolve current Windows user SID.');
    }
    return userSid;
  })().catch((error: unknown) => {
    cachedWindowsUserSid = null;
    throw error;
  });
  cachedWindowsUserSid = pending;
  return pending;
}

/**
 * Constrained-Language-safe Windows PowerShell inspection scripts.
 *
 * Uses only built-in signed cmdlets (`Get-Item`, `Get-Acl`, `Write-Output`) and property reads
 * (zero `.NET` method invocations or `New-Object` calls) so ACL inspection works under WDAC / AppLocker
 * PowerShell Constrained Language mode as well as Full Language mode.
 *
 * @internal Exported so Windows tests can verify execution directly under `ConstrainedLanguage`.
 */
export const WINDOWS_ACL_INSPECT_SCRIPTS = Object.freeze({
  path: `
$ErrorActionPreference = 'Stop'
$target = $env:MLX_ENDPOINT_ACL_PATH
$item = Get-Item -LiteralPath $target -Force
if ($item.LinkType -or ($item.Attributes -like '*ReparsePoint*')) {
  throw 'Target is a reparse point.'
}
$acl = Get-Acl -LiteralPath $target
Write-Output $acl.Sddl
`.trim(),
  pair: `
$ErrorActionPreference = 'Stop'
$filePath = $env:MLX_ENDPOINT_ACL_FILE
$dirPath = $env:MLX_ENDPOINT_ACL_DIR
$fileItem = Get-Item -LiteralPath $filePath -Force
$dirItem = Get-Item -LiteralPath $dirPath -Force
if ($fileItem.LinkType -or ($fileItem.Attributes -like '*ReparsePoint*')) {
  throw 'Endpoint file is a reparse point.'
}
if ($dirItem.LinkType -or ($dirItem.Attributes -like '*ReparsePoint*')) {
  throw 'Endpoint directory is a reparse point.'
}
$fileAcl = Get-Acl -LiteralPath $filePath
$dirAcl = Get-Acl -LiteralPath $dirPath
Write-Output $fileAcl.Sddl
Write-Output $dirAcl.Sddl
`.trim(),
  pairWorker: `
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$input | ForEach-Object {
  $line = $_
  if ($null -eq $line -or $line -eq '') { return }
  $id = ''
  try {
    $req = ConvertFrom-Json -InputObject $line
    $id = "$($req.id)"
    $f = Get-Item -LiteralPath $req.f -Force
    $d = Get-Item -LiteralPath $req.d -Force
    if ($f.LinkType -or ($f.Attributes -like '*ReparsePoint*') -or $d.LinkType -or ($d.Attributes -like '*ReparsePoint*')) {
      Write-Output ($id + "\`tERR")
    } else {
      $fa = Get-Acl -LiteralPath $req.f
      $da = Get-Acl -LiteralPath $req.d
      Write-Output ($id + "\`tOK\`t" + $fa.Sddl + "\`t" + $da.Sddl)
    }
  } catch {
    if ($id -ne '') { Write-Output ($id + "\`tERR") }
    else { Write-Output 'ERR' }
  }
}
`.trim(),
});

interface WindowsAclPairResult {
  fileSddl: string;
  dirSddl: string;
}

interface WindowsAclQueueItem {
  resolvedFile: string;
  resolvedDir: string;
  attempts: number;
  deadlineMs: number;
  waitTimer: ReturnType<typeof setTimeout> | null;
  resolve: (result: WindowsAclPairResult | null) => void;
  reject: (error: Error) => void;
}

interface ActiveWindowsAclCall {
  id: number;
  onDone: (result: WindowsAclPairResult | null) => void;
  onFail: (error: Error, retryable: boolean) => void;
}

const windowsAclQueue: WindowsAclQueueItem[] = [];
let windowsAclWorker: WindowsAclWorker | null = null;
let windowsAclWorkerNextRequestId = 0;
let windowsAclWorkerSpawnCount = 0;
let windowsAclExitHookRegistered = false;
let windowsAclTimeoutMs = WINDOWS_ACL_TIMEOUT_MS;

/** @internal Count of persistent Windows ACL worker spawns, for regression tests. */
export function getWindowsAclWorkerSpawnCount(): number {
  return windowsAclWorkerSpawnCount;
}

/** @internal Override the Windows ACL inspection deadline in tests; pass `undefined` to restore the default. */
export function setWindowsAclTimeoutForTest(ms?: number): void {
  windowsAclTimeoutMs = ms ?? WINDOWS_ACL_TIMEOUT_MS;
}

function clearQueueWaitTimer(item: WindowsAclQueueItem): void {
  if (item.waitTimer !== null) {
    clearTimeout(item.waitTimer);
    item.waitTimer = null;
  }
}

function armQueueWaitTimer(item: WindowsAclQueueItem): void {
  clearQueueWaitTimer(item);
  const remainingMs = Math.max(0, item.deadlineMs - Date.now());
  item.waitTimer = setTimeout(() => {
    item.waitTimer = null;
    const idx = windowsAclQueue.indexOf(item);
    if (idx !== -1) {
      windowsAclQueue.splice(idx, 1);
      item.reject(new Error('Windows ACL inspection timed out while queued.'));
    }
  }, remainingMs);
}

/** @internal Close any live persistent Windows ACL worker and clear queued requests, for regression tests. */
export function resetWindowsAclWorkerForTest(): void {
  const err = new Error('Windows ACL inspection worker reset.');
  const queued = windowsAclQueue.splice(0);
  windowsAclWorker?.close();
  for (const item of queued) {
    clearQueueWaitTimer(item);
    item.reject(err);
  }
}

/** @internal Simulate a failure of the active Windows ACL worker, for regression tests. */
export function failActiveWindowsAclWorkerForTest(retryable = false): void {
  windowsAclWorker?.simulateFailureForTest(retryable);
}

/**
 * Lazy, idle-expiring persistent Windows PowerShell 5.1 ACL inspection worker.
 *
 * Keeps every endpoint read 100% live (no timestamp/stat ACL caching) while avoiding the ~1.2 s
 * cold-start overhead of spawning a new `powershell.exe` + CLR per check under CPU load.
 * Queuing is managed outside the worker so a worker timeout or crash never aborts undispatched requests.
 */
class WindowsAclWorker {
  private readonly child: ChildProcessWithoutNullStreams;
  private active: ActiveWindowsAclCall | null = null;
  private activeTimer: ReturnType<typeof setTimeout> | null = null;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private stdoutBuffer = '';
  private closed = false;
  private readonly onDispose: () => void;

  constructor(onDispose: () => void) {
    this.onDispose = onDispose;
    const encoded = Buffer.from(WINDOWS_ACL_INSPECT_SCRIPTS.pairWorker, 'utf16le').toString('base64');
    const systemModules = join(windowsSystemRoot(), 'System32', 'WindowsPowerShell', 'v1.0', 'Modules');
    this.child = spawn(
      windowsPowerShellPath(),
      ['-NoProfile', '-NonInteractive', '-InputFormat', 'Text', '-EncodedCommand', encoded],
      {
        env: buildWindowsToolEnv({ PSModulePath: systemModules }),
        windowsHide: true,
        stdio: ['pipe', 'pipe', 'pipe'],
      },
    );
    this.child.unref();
    unrefStream(this.child.stdin);
    unrefStream(this.child.stdout);
    unrefStream(this.child.stderr);

    this.child.stdout.setEncoding('utf8');
    this.child.stdout.on('data', (chunk: string) => {
      this.onStdout(chunk);
    });
    // Drain stderr so a filled pipe buffer can never block the worker.
    this.child.stderr.resume();
    this.child.stdin.on('error', (error: Error) => {
      this.failAndClose(error, true);
    });
    this.child.on('error', (error: Error) => {
      this.failAndClose(error, true);
    });
    this.child.on('exit', () => {
      this.failAndClose(new Error('Windows ACL inspection worker exited unexpectedly.'), true);
    });
  }

  get busy(): boolean {
    return this.active !== null;
  }

  dispatch(
    id: number,
    resolvedFile: string,
    resolvedDir: string,
    timeoutMs: number,
    onDone: (result: WindowsAclPairResult | null) => void,
    onFail: (error: Error, retryable: boolean) => void,
  ): void {
    if (this.closed) {
      onFail(new Error('Windows ACL inspection worker is closed.'), true);
      return;
    }
    this.clearIdleTimer();
    this.active = { id, onDone, onFail };
    this.activeTimer = setTimeout(
      () => {
        this.failAndClose(new Error('Windows ACL inspection timed out.'), false);
      },
      Math.max(1, timeoutMs),
    );
    const payload =
      JSON.stringify({ id: String(id), f: resolvedFile, d: resolvedDir }).replace(
        /[^\x20-\x7e]/g,
        (ch) => `\\u${ch.charCodeAt(0).toString(16).padStart(4, '0')}`,
      ) + '\n';
    try {
      this.child.stdin.write(payload, 'ascii', (error) => {
        if (error) this.failAndClose(error, true);
      });
    } catch (error) {
      this.failAndClose(error instanceof Error ? error : new Error(String(error)), true);
    }
  }

  close(): void {
    this.failAndClose(new Error('Windows ACL inspection worker closed.'), false);
  }

  simulateFailureForTest(retryable: boolean): void {
    this.failAndClose(new Error(retryable ? 'Simulated worker crash.' : 'Simulated worker timeout.'), retryable);
  }

  armIdleTimer(): void {
    this.clearIdleTimer();
    if (this.closed || this.active !== null) return;
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      if (this.active === null && windowsAclQueue.length === 0) {
        this.close();
      }
    }, WINDOWS_ACL_WORKER_IDLE_MS);
    this.idleTimer.unref();
  }

  private onStdout(chunk: string): void {
    if (this.closed) return;
    this.stdoutBuffer += chunk;
    if (this.stdoutBuffer.length > 1024 * 1024) {
      this.failAndClose(new Error('Windows ACL inspection worker output exceeded limit.'), false);
      return;
    }
    let newlineIndex: number;
    while ((newlineIndex = this.stdoutBuffer.indexOf('\n')) !== -1) {
      const line = this.stdoutBuffer.slice(0, newlineIndex).replace(/\r$/, '');
      this.stdoutBuffer = this.stdoutBuffer.slice(newlineIndex + 1);
      if (line === '') continue;
      const current = this.active;
      if (current === null) {
        this.failAndClose(new Error('Unexpected output from Windows ACL inspection worker.'), false);
        return;
      }
      const parts = line.split('\t');
      if (parts[0] !== String(current.id)) {
        this.failAndClose(new Error('Windows ACL inspection worker response ID mismatch.'), false);
        return;
      }
      if (parts[1] === 'OK' && parts.length === 4 && parts[2] && parts[3]) {
        this.clearActiveTimer();
        this.active = null;
        current.onDone({ fileSddl: parts[2], dirSddl: parts[3] });
      } else if (parts[1] === 'ERR') {
        this.clearActiveTimer();
        this.active = null;
        current.onDone(null);
      } else {
        this.failAndClose(new Error('Malformed response from Windows ACL inspection worker.'), false);
        return;
      }
      if (this.closed) return;
    }
  }

  private clearActiveTimer(): void {
    if (this.activeTimer !== null) {
      clearTimeout(this.activeTimer);
      this.activeTimer = null;
    }
  }

  private clearIdleTimer(): void {
    if (this.idleTimer !== null) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
  }

  private failAndClose(error: Error, retryable: boolean): void {
    if (this.closed) return;
    this.closed = true;
    this.clearActiveTimer();
    this.clearIdleTimer();
    this.onDispose();
    const active = this.active;
    this.active = null;
    try {
      this.child.stdin.end();
    } catch {
      // Ignore write/end errors on an already closed pipe.
    }
    try {
      this.child.kill();
    } catch {
      // Ignore kill errors if process already exited.
    }
    active?.onFail(error, retryable);
  }
}

function getOrCreateWindowsAclWorker(): WindowsAclWorker {
  if (windowsAclWorker !== null) return windowsAclWorker;
  if (!windowsAclExitHookRegistered) {
    windowsAclExitHookRegistered = true;
    process.once('exit', () => {
      windowsAclWorker?.close();
    });
  }
  windowsAclWorkerSpawnCount += 1;
  const worker = new WindowsAclWorker(() => {
    if (windowsAclWorker === worker) {
      windowsAclWorker = null;
    }
  });
  windowsAclWorker = worker;
  return worker;
}

function pumpWindowsAclQueue(): void {
  if (windowsAclWorker !== null && windowsAclWorker.busy) return;
  while (windowsAclQueue.length > 0) {
    const next = windowsAclQueue.shift()!;
    clearQueueWaitTimer(next);
    const remainingMs = next.deadlineMs - Date.now();
    if (remainingMs <= 0) {
      next.reject(new Error('Windows ACL inspection timed out.'));
      continue;
    }
    let worker: WindowsAclWorker;
    try {
      worker = getOrCreateWindowsAclWorker();
    } catch (error) {
      next.reject(error instanceof Error ? error : new Error(String(error)));
      if (windowsAclQueue.length > 0) queueMicrotask(pumpWindowsAclQueue);
      return;
    }
    next.attempts += 1;
    const id = ++windowsAclWorkerNextRequestId;
    worker.dispatch(
      id,
      next.resolvedFile,
      next.resolvedDir,
      remainingMs,
      (result) => {
        next.resolve(result);
        pumpWindowsAclQueue();
      },
      (error, retryable) => {
        if (retryable && next.attempts < WINDOWS_ACL_MAX_WORKER_ATTEMPTS && next.deadlineMs - Date.now() > 0) {
          armQueueWaitTimer(next);
          windowsAclQueue.unshift(next);
        } else {
          next.reject(error);
        }
        pumpWindowsAclQueue();
      },
    );
    return;
  }
  windowsAclWorker?.armIdleTimer();
}

function inspectWindowsPairQueued(resolvedFile: string, resolvedDir: string): Promise<WindowsAclPairResult | null> {
  return new Promise((resolve, reject) => {
    const item: WindowsAclQueueItem = {
      resolvedFile,
      resolvedDir,
      attempts: 0,
      deadlineMs: Date.now() + windowsAclTimeoutMs,
      waitTimer: null,
      resolve,
      reject,
    };
    armQueueWaitTimer(item);
    windowsAclQueue.push(item);
    pumpWindowsAclQueue();
  });
}

async function inspectWindowsPathSddl(resolvedPath: string): Promise<string> {
  const stdout = await runWindowsPowerShell(WINDOWS_ACL_INSPECT_SCRIPTS.path, {
    MLX_ENDPOINT_ACL_PATH: resolvedPath,
  });
  const sddl = stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find(Boolean);
  if (!sddl) {
    throw new Error('Failed to read Windows SDDL for desktop endpoint path.');
  }
  return sddl;
}

async function hardenWindowsPath(targetPath: string, kind: 'dir' | 'file', verifyAfter = true): Promise<void> {
  const resolvedPath = resolve(targetPath);
  const [userSid, beforeSddl] = await Promise.all([getWindowsUserSid(), inspectWindowsPathSddl(resolvedPath)]);
  const parsed = parseWindowsSddlOwnerAndExplicitTrustees(beforeSddl, userSid);
  if (
    parsed === null ||
    (parsed.owner !== userSid && parsed.owner !== WINDOWS_SYSTEM_SID && parsed.owner !== WINDOWS_ADMINS_SID)
  ) {
    throw new Error(`Desktop endpoint ${kind} is not owned by the current user.`);
  }

  const allowedSids = [WINDOWS_SYSTEM_SID, WINDOWS_ADMINS_SID];
  if (userSid !== WINDOWS_SYSTEM_SID && userSid !== WINDOWS_ADMINS_SID) {
    allowedSids.push(userSid);
  }
  const grantPerm = kind === 'dir' ? '(OI)(CI)(F)' : '(F)';
  // Mutate the DACL via native `icacls.exe /L` (does not follow symlinks/junctions, works for non-admin
  // accounts and under PowerShell Constrained Language policy). Removing explicit trustees before `/grant:r`
  // wipes any pre-existing Allow or Deny ACEs for other accounts/groups as well as stale Deny ACEs.
  const args = [resolvedPath, '/L', '/inheritance:r'];
  for (const sid of parsed.explicitTrustees) {
    args.push('/remove', `*${sid}`);
  }
  for (const sid of allowedSids) {
    args.push('/grant:r', `*${sid}:${grantPerm}`);
  }
  args.push('/q');
  await execWindowsTool(windowsSystem32Exe('icacls.exe'), args);

  if (verifyAfter) {
    const afterSddl = await inspectWindowsPathSddl(resolvedPath);
    const check = isPrivateWindowsSddl(afterSddl, userSid);
    if (!check.ok || !check.protectedDacl) {
      throw new Error(`Hardened Windows ACL verification failed on ${kind}.`);
    }
  }
}

async function inspectWindowsPrivatePair(
  resolvedFile: string,
  resolvedDir: string,
): Promise<{ fileCheck: WindowsSddlCheck; dirCheck: WindowsSddlCheck } | null> {
  const [userSid, pair] = await Promise.all([getWindowsUserSid(), inspectWindowsPairQueued(resolvedFile, resolvedDir)]);
  if (pair === null) return null;
  return {
    fileCheck: isPrivateWindowsSddl(pair.fileSddl, userSid),
    dirCheck: isPrivateWindowsSddl(pair.dirSddl, userSid),
  };
}

async function verifyWindowsProtectedPair(filePath: string, dirPath: string): Promise<boolean> {
  try {
    const result = await inspectWindowsPrivatePair(resolve(filePath), resolve(dirPath));
    return (
      result !== null &&
      result.fileCheck.ok &&
      result.fileCheck.protectedDacl &&
      result.dirCheck.ok &&
      result.dirCheck.protectedDacl
    );
  } catch {
    return false;
  }
}

async function verifyWindowsEndpointAcl(filePath: string, dirPath: string): Promise<boolean> {
  try {
    const result = await inspectWindowsPrivatePair(resolve(filePath), resolve(dirPath));
    return result !== null && result.fileCheck.ok && result.dirCheck.ok;
  } catch {
    return false;
  }
}

/**
 * What another program of this user needs to call the engine: the file has the token, so only this user can read it.
 * Every reader ignores a field that it does not know, so a new optional field needs no new version.
 */
export interface DesktopEndpoint {
  version: 1;
  pid: number;
  url: string;
  token: string;
  models: DesktopEndpointModel[];
  /** Local models directory the desktop inference host discovered models from. */
  modelsDir?: string;
  /** Portato uses the engine of this other device: every request to `url` goes there. */
  remote?: { name: string };
  /** The model a new chat starts on while no model is loaded. By itself the engine takes the first of its list. */
  startModel?: string;
}

/** One checkpoint reasoning-effort entry carried in the desktop endpoint file. */
export interface DesktopEndpointReasoningEffort {
  value: string;
  label?: string;
  default?: true;
}

/** A served model: its id, its path, and the base and build the app's model picker groups by. */
export interface DesktopEndpointModel {
  name: string;
  path: string;
  base: string;
  variant: string;
  format: 'gguf' | 'mlx';
  modelType?: string;
  kind?: 'chat' | 'decision';
  /** Discovery's image support: before a load, the best guess the app has. */
  images?: boolean;
  /** Discovery's checkpoint-specific reasoning efforts, when resolved. */
  reasoningEfforts?: DesktopEndpointReasoningEffort[];
}

function validReasoningEffort(entry: unknown): boolean {
  if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) return false;
  const { value, label, default: isDefault } = entry as Record<string, unknown>;
  return (
    typeof value === 'string' &&
    value !== '' &&
    (label === undefined || (typeof label === 'string' && label !== '')) &&
    (isDefault === undefined || isDefault === true)
  );
}

function validModel(model: unknown): boolean {
  if (typeof model !== 'object' || model === null) return false;
  const { name, path, base, variant, format, modelType, kind, images, reasoningEfforts } = model as Record<
    string,
    unknown
  >;
  return (
    typeof name === 'string' &&
    typeof path === 'string' &&
    isAbsolute(path) &&
    typeof base === 'string' &&
    base !== '' &&
    typeof variant === 'string' &&
    variant !== '' &&
    (format === 'gguf' || format === 'mlx') &&
    (modelType === undefined || (typeof modelType === 'string' && modelType !== '')) &&
    (kind === undefined || kind === 'chat' || kind === 'decision') &&
    (images === undefined || typeof images === 'boolean') &&
    (reasoningEfforts === undefined ||
      (Array.isArray(reasoningEfforts) && reasoningEfforts.every(validReasoningEffort)))
  );
}

/** `remote`, or nothing: a name is what the field is for. */
export function remoteField(name: string): Pick<DesktopEndpoint, 'remote'> {
  const trimmed = name.trim();
  return trimmed === '' ? {} : { remote: { name: trimmed } };
}

/**
 * `startModel`: the chat model of the last message that the app sent, when `models` still has it. The Control Panel
 * keeps it in `chat/last-model.json` (`packages/dashboard/src/chat/last-model.ts`) and starts a new chat on it while no
 * model is loaded. Nothing when there is none.
 */
export async function startModelField(
  models: readonly DesktopEndpointModel[],
  path = join(resolveMlxNodeHome(), 'chat', 'last-model.json'),
): Promise<Pick<DesktopEndpoint, 'startModel'>> {
  try {
    const saved = JSON.parse(await readFile(path, 'utf8')) as { version?: unknown; modelId?: unknown } | null;
    const model = models.find(({ name, kind }) => name === saved?.modelId && kind !== 'decision');
    return saved?.version === 1 && model !== undefined ? { startModel: model.name } : {};
  } catch {
    return {};
  }
}

function isOptionalText(value: unknown): boolean {
  return value === undefined || (typeof value === 'string' && value !== '');
}

function validRemote(remote: unknown): boolean {
  if (remote === undefined) return true;
  if (typeof remote !== 'object' || remote === null) return false;
  const { name } = remote as { name?: unknown };
  return name !== undefined && isOptionalText(name);
}

export function desktopEndpointPath(): string {
  return join(resolveMlxNodeHome(), 'desktop', 'inference.json');
}

function validate(value: DesktopEndpoint): void {
  const url = new URL(value.url);
  if (
    value.version !== 1 ||
    !Number.isSafeInteger(value.pid) ||
    value.pid < 1 ||
    !Array.isArray(value.models) ||
    !value.models.every(validModel) ||
    (value.modelsDir !== undefined && (typeof value.modelsDir !== 'string' || !isAbsolute(value.modelsDir))) ||
    value.url !== url.origin ||
    typeof value.token !== 'string' ||
    !value.token ||
    !validRemote(value.remote) ||
    !isOptionalText(value.startModel) ||
    url.protocol !== 'http:' ||
    url.hostname !== '127.0.0.1' ||
    !url.port ||
    url.username ||
    url.password ||
    url.pathname !== '/' ||
    url.search ||
    url.hash
  )
    throw new Error('Invalid desktop inference endpoint. Restart Portato.');
}

/** Atomic publication; an older generation must never remove a newer one's credentials. */
export async function publishDesktopEndpoint(
  endpoint: DesktopEndpoint,
  path = desktopEndpointPath(),
): Promise<() => Promise<void>> {
  validate(endpoint);
  const dir = dirname(path);
  await mkdir(dir, { recursive: true, mode: 0o700 });
  let dirBefore: { dev: bigint; ino: bigint } | undefined;
  if (process.platform === 'win32') {
    const dirInfo = await lstat(dir, { bigint: true });
    if (!dirInfo.isDirectory()) {
      throw new Error('Desktop inference endpoint directory is not a regular directory.');
    }
    await hardenWindowsPath(dir, 'dir');
    const hardenedDir = await lstat(dir, { bigint: true });
    if (!hardenedDir.isDirectory() || hardenedDir.dev !== dirInfo.dev || hardenedDir.ino !== dirInfo.ino) {
      throw new Error('Desktop inference endpoint directory changed during hardening.');
    }
    dirBefore = hardenedDir;
  } else {
    await chmod(dir, 0o700);
  }
  const temp = `${path}.${randomUUID()}.tmp`;
  try {
    if (process.platform === 'win32') {
      // Hold an open handle to the newly created empty temp file across ACL hardening and verification.
      // On Windows NTFS, an open handle pins the directory and every ancestor against rename/delete while
      // we harden `temp`, verify both `temp` and `dir` have Protected private DACLs, and confirm the path
      // still resolves to this exact handle before writing the bearer token directly to that handle.
      const handle = await open(temp, 'wx+', 0o600);
      try {
        const created = await handle.stat({ bigint: true });
        await hardenWindowsPath(temp, 'file', false);
        const [tempAfter, dirAfter] = await Promise.all([lstat(temp, { bigint: true }), lstat(dir, { bigint: true })]);
        if (
          !tempAfter.isFile() ||
          tempAfter.dev !== created.dev ||
          tempAfter.ino !== created.ino ||
          !dirAfter.isDirectory() ||
          dirBefore === undefined ||
          dirAfter.dev !== dirBefore.dev ||
          dirAfter.ino !== dirBefore.ino
        ) {
          throw new Error('Desktop inference endpoint path changed before write.');
        }
        if (!(await verifyWindowsProtectedPair(temp, dir))) {
          throw new Error('Hardened Windows ACL verification failed on desktop endpoint.');
        }
        const [tempFinal, dirFinal, handleFinal] = await Promise.all([
          lstat(temp, { bigint: true }),
          lstat(dir, { bigint: true }),
          handle.stat({ bigint: true }),
        ]);
        if (
          !tempFinal.isFile() ||
          tempFinal.dev !== created.dev ||
          tempFinal.ino !== created.ino ||
          tempFinal.ctimeNs !== tempAfter.ctimeNs ||
          // Note: do not require `dirFinal.ctimeNs === dirAfter.ctimeNs` because sibling files in the same
          // `desktop/` directory (such as `supervisor.json`) legitimately advance the directory's `ctimeNs`.
          !dirFinal.isDirectory() ||
          dirFinal.dev !== dirBefore.dev ||
          dirFinal.ino !== dirBefore.ino ||
          handleFinal.dev !== created.dev ||
          handleFinal.ino !== created.ino ||
          handleFinal.ctimeNs !== tempFinal.ctimeNs ||
          handleFinal.size !== 0n
        ) {
          throw new Error('Desktop inference endpoint temp file changed before write.');
        }
        await handle.writeFile(JSON.stringify(endpoint), 'utf8');
      } finally {
        await handle.close();
      }
    } else {
      await writeFile(temp, JSON.stringify(endpoint), { mode: 0o600, flag: 'wx' });
    }
    await rename(temp, path);
  } finally {
    await unlink(temp).catch(() => {});
  }
  return async () => {
    try {
      const current = JSON.parse(await readFile(path, 'utf8')) as DesktopEndpoint;
      if (current.token === endpoint.token && current.pid === endpoint.pid) await unlink(path);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
    }
  };
}

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM';
  }
}

async function readDesktopEndpointWindows(resolvedPath: string): Promise<string | null> {
  const resolvedDir = dirname(resolvedPath);
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const [fileBefore, dirBefore] = await Promise.all([
      lstat(resolvedPath, { bigint: true }),
      lstat(resolvedDir, { bigint: true }),
    ]);
    if (!fileBefore.isFile() || !dirBefore.isDirectory()) return null;
    let handle;
    try {
      handle = await open(resolvedPath, 'r');
    } catch (error) {
      const code = (error as NodeJS.ErrnoException).code;
      if (attempt === 0 && (code === 'ENOENT' || code === 'EPERM' || code === 'EACCES' || code === 'EBUSY')) {
        continue;
      }
      throw error;
    }
    try {
      const [opened, dirPinned] = await Promise.all([
        handle.stat({ bigint: true }),
        lstat(resolvedDir, { bigint: true }),
      ]);
      if (!dirPinned.isDirectory()) return null;
      if (
        opened.dev !== fileBefore.dev ||
        opened.ino !== fileBefore.ino ||
        opened.ctimeNs !== fileBefore.ctimeNs ||
        opened.mtimeNs !== fileBefore.mtimeNs ||
        opened.size !== fileBefore.size ||
        dirPinned.dev !== dirBefore.dev ||
        dirPinned.ino !== dirBefore.ino
      ) {
        continue;
      }
      if (!(await verifyWindowsEndpointAcl(resolvedPath, resolvedDir))) return null;
      const [fileAfter, dirAfter, handleAfter] = await Promise.all([
        lstat(resolvedPath, { bigint: true }),
        lstat(resolvedDir, { bigint: true }),
        handle.stat({ bigint: true }),
      ]);
      if (!fileAfter.isFile() || !dirAfter.isDirectory()) return null;
      if (
        fileAfter.dev !== opened.dev ||
        fileAfter.ino !== opened.ino ||
        fileAfter.ctimeNs !== opened.ctimeNs ||
        fileAfter.mtimeNs !== opened.mtimeNs ||
        fileAfter.size !== opened.size ||
        dirAfter.dev !== dirPinned.dev ||
        dirAfter.ino !== dirPinned.ino ||
        handleAfter.dev !== opened.dev ||
        handleAfter.ino !== opened.ino ||
        handleAfter.ctimeNs !== opened.ctimeNs ||
        handleAfter.mtimeNs !== opened.mtimeNs ||
        handleAfter.size !== opened.size
      ) {
        continue;
      }
      return await handle.readFile('utf8');
    } finally {
      await handle.close();
    }
  }
  return null;
}

/**
 * The published endpoint, or null unless the file is a regular file owned by this user with private permissions
 * (POSIX `0o600` on Unix; verified per-user NTFS owner + DACL on file and containing directory on Windows), holds a
 * valid endpoint, and names a live process. Never throws.
 */
export async function readDesktopEndpoint(path = desktopEndpointPath()): Promise<DesktopEndpoint | null> {
  try {
    const resolvedPath = resolve(path);
    let raw: string | null;
    if (process.platform === 'win32') {
      raw = await readDesktopEndpointWindows(resolvedPath);
      if (raw === null) return null;
    } else {
      const info = await lstat(resolvedPath);
      if (!info.isFile() || (info.mode & 0o077) !== 0) return null;
      if (typeof process.getuid === 'function' && info.uid !== process.getuid()) return null;
      raw = await readFile(resolvedPath, 'utf8');
    }
    const value = JSON.parse(raw) as DesktopEndpoint;
    if (typeof value !== 'object' || value === null) return null;
    validate(value);
    return pidAlive(value.pid) ? value : null;
  } catch {
    return null;
  }
}
