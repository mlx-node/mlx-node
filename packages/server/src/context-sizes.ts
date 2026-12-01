/**
 * The per-message prompt sizes of an agent session's newest main turn call, one file per session at
 * `$HOME/.mlx-node/metrics/context/<clientSession>.json`. The Control Panel lays the sizes over the agent's own
 * history to label the parts the engine cannot tell apart (skills, MCP, rules). Numbers, role codes and ids only;
 * overwritten by each `turn` call, never appended.
 */

import { mkdirSync, readdirSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import type { PromptParts } from '@mlx-node/core';

import { resolveMlxNodeHome } from './host/paths.js';
import { clientSessionId, nonNegInt } from './metrics-trace.js';

/** Directory of the per-session size files. */
export function contextSizesDir(): string {
  return join(resolveMlxNodeHome(), 'metrics', 'context');
}

/** `s` system, `u` user, `a` assistant, `t` tool. */
export type ContextRole = 's' | 'u' | 'a' | 't';

export interface ContextMessageSize {
  r: ContextRole;
  /** Every token of the message, its markup included. */
  n: number;
  /** Thinking tokens inside `n`. */
  th?: number;
  /** Tool call tokens inside `n`. */
  tc?: number;
  /** Picture tokens inside `n`. */
  im?: number;
}

/** `tools + open + Σ messages[].n = promptTokens`. */
export interface ContextSizesFile {
  v: 1;
  traceId: string;
  ts: number;
  promptTokens: number;
  outputTokens: number;
  /** The tool definitions block. */
  tools: number;
  /** Template tokens after the last message that open the answer. */
  open: number;
  messages: ContextMessageSize[];
}

export interface ContextSizesInput {
  traceId: string;
  ts: number;
  promptTokens: number;
  outputTokens: number;
  parts: PromptParts;
}

function roleCode(role: unknown): ContextRole | undefined {
  switch (role) {
    case 'system':
      return 's';
    case 'user':
      return 'u';
    case 'assistant':
      return 'a';
    case 'tool':
      return 't';
    default:
      return undefined;
  }
}

/** The file's body, or undefined when any number is off or the sizes do not sum to the prompt. */
export function contextSizesOf(input: ContextSizesInput): ContextSizesFile | undefined {
  if (typeof input.parts !== 'object' || input.parts === null) return undefined;
  const promptTokens = nonNegInt(input.promptTokens);
  const outputTokens = nonNegInt(input.outputTokens);
  const tools = nonNegInt(input.parts.tools);
  const open = nonNegInt(input.parts.opener);
  const ts = nonNegInt(input.ts);
  const list = input.parts.messages;
  if (
    promptTokens === undefined ||
    outputTokens === undefined ||
    tools === undefined ||
    open === undefined ||
    ts === undefined ||
    !Array.isArray(list) ||
    typeof input.traceId !== 'string' ||
    clientSessionId(input.traceId) === undefined
  ) {
    return undefined;
  }
  let sum = tools + open;
  const messages: ContextMessageSize[] = [];
  for (const entry of list as unknown[]) {
    if (typeof entry !== 'object' || entry === null) return undefined;
    const raw = entry as Record<string, unknown>;
    const r = roleCode(raw.role);
    const n = nonNegInt(raw.tokens);
    const th = nonNegInt(raw.thinking);
    const tc = nonNegInt(raw.toolCalls);
    const im = nonNegInt(raw.images);
    if (r === undefined || n === undefined || th === undefined || tc === undefined || im === undefined) {
      return undefined;
    }
    if (th + tc + im > n) return undefined;
    const size: ContextMessageSize = { r, n };
    if (th > 0) size.th = th;
    if (tc > 0) size.tc = tc;
    if (im > 0) size.im = im;
    messages.push(size);
    sum += n;
  }
  if (sum !== promptTokens) return undefined;
  return { v: 1, traceId: input.traceId, ts, promptTokens, outputTokens, tools, open, messages };
}

/** Size files kept; clients other than the app never delete theirs. */
export const CONTEXT_SIZES_MAX = 1000;
const PRUNE_EVERY = 100;
const STALE_TMP_MS = 60_000;
let writes = 0;

/** Removes the oldest size files past `max` and temp files left by a crash. Never throws. */
export function pruneContextSizes(dir: string, max = CONTEXT_SIZES_MAX): void {
  try {
    const now = Date.now();
    const files: { path: string; at: number }[] = [];
    for (const name of readdirSync(dir)) {
      const path = join(dir, name);
      const at = statSync(path).mtimeMs;
      if (name.startsWith('.') && name.endsWith('.tmp')) {
        if (now - at > STALE_TMP_MS) rmSync(path, { force: true });
      } else if (name.endsWith('.json')) files.push({ path, at });
    }
    if (files.length <= max) return;
    files.sort((a, b) => a.at - b.at);
    for (const file of files.slice(0, files.length - max)) rmSync(file.path, { force: true });
  } catch {
    // Best effort: a file left behind holds numbers only.
  }
}

/**
 * Replace the session's size file. Only an id-shaped session names a file; anything else, and any fs error, writes
 * nothing. Never throws.
 */
export function writeContextSizes(dir: string, clientSession: string, input: ContextSizesInput): void {
  const id = clientSessionId(clientSession);
  if (id === undefined) return;
  const body = contextSizesOf(input);
  if (body === undefined) return;
  const file = join(dir, `${id}.json`);
  const tmp = join(dir, `.${id}.${process.pid}.tmp`);
  try {
    mkdirSync(dir, { recursive: true, mode: 0o700 });
    writeFileSync(tmp, JSON.stringify(body), { mode: 0o600 });
    renameSync(tmp, file);
    if (writes++ % PRUNE_EVERY === 0) pruneContextSizes(dir);
  } catch {
    try {
      rmSync(tmp, { force: true });
    } catch {
      // Best effort: a leftover temp file holds numbers only.
    }
  }
}
