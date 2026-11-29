/**
 * `~/.mlx-node/desktop/supervisor.json`: the supervisor state the Control
 * Panel cannot learn from the inference heartbeat alone (`stopped` vs
 * `restarting` vs `failed` vs `lying`). MAIN writes it; it never sends
 * anything over the port.
 *
 * Metadata only: exit reasons, stderr, native error detail and the sidecar
 * URL are never written. The one text is `failureReason`: the message of the
 * child's start-failure line, written before any request could run, so it
 * names the environment (a missing models folder) and never a prompt.
 */

import { mkdir, rename, unlink, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';

import { resolveMlxNodeHome } from '@mlx-node/server/host/paths';

import { MAX_NATIVE_ERRORS } from './supervisor/index.js';
import type { SupervisorSnapshot, SupervisorState } from './supervisor/types.js';

export type SupervisorHealthStatus = 'ok' | 'loading' | 'degraded' | 'error';

export interface SupervisorStateFile {
  version: 1;
  writtenAt: number;
  /** MAIN's pid. A reader ignores the file when this pid is dead. */
  mainPid: number;
  state: SupervisorState;
  /** Sidecar pid. */
  pid: number | null;
  generation: number;
  /** `snapshot.streak`: restarts in a row since a child served a full probation. */
  streak: number;
  /** `snapshot.shortLivedFailures`: failures in a row within probation; the supervisor stops restarting at its cap. */
  shortLivedFailures: number;
  lastExit: { verdict: 'clean' | 'crash'; code: number | null; signal: string | null; atMs: number } | null;
  healthStatus: SupervisorHealthStatus | null;
  /** `snapshot.nativeErrors.length`. The supervisor keeps at most {@link MAX_NATIVE_ERRORS}. */
  nativeErrorCount: number;
  /** True when the count sits at that cap; the real number may be higher. */
  nativeErrorsCapped: boolean;
  /** Shim name only (`array_eval`, …): 1–32 chars of a-z, 0-9, `_`; else null. */
  lastNativeErrorContext: string | null;
  lastNativeErrorAt: number | null;
  /**
   * Why the last start failed, in the child's words: one line of at most
   * {@link MAX_FAILURE_REASON_CHARS}, control characters turned into spaces.
   * Set only while the state is `restarting` or `failed`, so a good start, a
   * stop and a new start all clear it.
   */
  failureReason: string | null;
}

export const MAX_FAILURE_REASON_CHARS = 300;

const STATES: readonly SupervisorState[] = ['stopped', 'starting', 'running', 'restarting', 'failed', 'lying'];
const HEALTH: readonly SupervisorHealthStatus[] = ['ok', 'loading', 'degraded', 'error'];

export function supervisorStateFilePath(): string {
  return join(resolveMlxNodeHome(), 'desktop', 'supervisor.json');
}

function member<T extends string>(value: unknown, allowed: readonly T[]): T | null {
  for (const candidate of allowed) if (candidate === value) return candidate;
  return null;
}

/** 1–32 chars of `a-z`, `0-9`, `_`. */
function safeShimName(value: unknown): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > 32) return null;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!(c >= 97 && c <= 122) && !(c >= 48 && c <= 57) && c !== 95) return null;
  }
  return value;
}

/** A signal name such as `SIGKILL`: 1–16 chars of `A-Z`, `0-9`. */
function safeSignal(value: unknown): string | null {
  if (typeof value !== 'string' || value.length === 0 || value.length > 16) return null;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!(c >= 65 && c <= 90) && !(c >= 48 && c <= 57)) return null;
  }
  return value;
}

/** `text` on one line: control characters and line separators become spaces; trimmed, capped with `…`; null when empty. */
export function oneLineReason(text: string): string | null {
  let out = '';
  for (const ch of text) {
    const c = ch.codePointAt(0)!;
    out += c < 0x20 || (c >= 0x7f && c <= 0x9f) || c === 0x2028 || c === 0x2029 ? ' ' : ch;
  }
  out = out.trim();
  if (out.length === 0) return null;
  if (out.length <= MAX_FAILURE_REASON_CHARS) return out;
  let cut = out.slice(0, MAX_FAILURE_REASON_CHARS - 1);
  const last = cut.charCodeAt(cut.length - 1);
  if (last >= 0xd800 && last <= 0xdbff) cut = cut.slice(0, -1);
  return `${cut.trimEnd()}…`;
}

function finiteOrNull(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function projectSupervisorState(
  snapshot: SupervisorSnapshot,
  mainPid: number,
  now: number,
): SupervisorStateFile {
  const errors = snapshot.nativeErrors;
  const last = errors.length > 0 ? errors[errors.length - 1] : undefined;
  const exit = snapshot.lastExit;
  return {
    version: 1,
    writtenAt: now,
    mainPid,
    state: member(snapshot.state, STATES) ?? 'stopped',
    pid: finiteOrNull(snapshot.pid),
    generation: finiteOrNull(snapshot.generation) ?? 0,
    streak: finiteOrNull(snapshot.streak) ?? 0,
    shortLivedFailures: finiteOrNull(snapshot.shortLivedFailures) ?? 0,
    lastExit:
      exit === null
        ? null
        : {
            verdict: exit.verdict === 'clean' ? 'clean' : 'crash',
            code: finiteOrNull(exit.code),
            signal: safeSignal(exit.signal),
            atMs: finiteOrNull(exit.atMs) ?? 0,
          },
    healthStatus: member(snapshot.health?.status, HEALTH),
    nativeErrorCount: errors.length,
    nativeErrorsCapped: errors.length >= MAX_NATIVE_ERRORS,
    lastNativeErrorContext: last === undefined ? null : safeShimName(last.context),
    lastNativeErrorAt: last === undefined ? null : finiteOrNull(last.observedAtMs),
    failureReason:
      (snapshot.state === 'restarting' || snapshot.state === 'failed') &&
      exit !== null &&
      exit.verdict === 'crash' &&
      typeof exit.startFailure === 'string'
        ? oneLineReason(exit.startFailure)
        : null,
  };
}

export interface SupervisorStateWriterIo {
  mkdir: (path: string, opts: { recursive: true; mode: number }) => Promise<unknown>;
  writeFile: (path: string, data: string) => Promise<void>;
  rename: (from: string, to: string) => Promise<void>;
  unlink: (path: string) => Promise<void>;
}

const DEFAULT_IO: SupervisorStateWriterIo = { mkdir, writeFile, rename, unlink };

const WIN_RENAME_RETRY_DELAYS_MS = [2, 4, 8, 12, 20] as const;

function isTransientWinRenameError(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException | null)?.code;
  return code === 'EPERM' || code === 'EACCES' || code === 'EBUSY';
}

async function renameWithWinRetry(
  from: string,
  to: string,
  renameFn: (src: string, dst: string) => Promise<void>,
  platform: NodeJS.Platform,
): Promise<void> {
  if (platform !== 'win32') {
    await renameFn(from, to);
    return;
  }
  for (let attempt = 0; ; attempt += 1) {
    try {
      await renameFn(from, to);
      return;
    } catch (error) {
      const delayMs = WIN_RENAME_RETRY_DELAYS_MS[attempt];
      if (delayMs === undefined || !isTransientWinRenameError(error)) throw error;
      await sleep(delayMs);
    }
  }
}

/** Latest-wins writer: one async tmp + rename in flight; a newer state replaces any queued one. */
export function createSupervisorStateWriter(
  path: string,
  io: SupervisorStateWriterIo = DEFAULT_IO,
  platform: NodeJS.Platform = process.platform,
): { write(state: SupervisorStateFile): void; dispose(): Promise<void> } {
  const tmp = `${path}.tmp`;
  let next: SupervisorStateFile | null = null;
  let inFlight: Promise<void> | null = null;
  let disposed = false;

  async function flush(): Promise<void> {
    try {
      while (next !== null && !disposed) {
        const state = next;
        next = null;
        try {
          await io.mkdir(dirname(path), { recursive: true, mode: 0o700 });
          await io.writeFile(tmp, JSON.stringify(state));
          await renameWithWinRetry(tmp, path, io.rename, platform);
        } catch {
          // Best effort: the next state retries; clean up any orphaned temp file.
          await io.unlink(tmp).catch(() => undefined);
        }
      }
    } finally {
      inFlight = null;
    }
  }

  return {
    write(state) {
      if (disposed) return;
      next = state;
      inFlight ??= flush();
    },
    async dispose() {
      disposed = true;
      next = null;
      if (inFlight !== null) await inFlight;
      await io.unlink(path).catch(() => undefined);
      await io.unlink(tmp).catch(() => undefined);
    },
  };
}
