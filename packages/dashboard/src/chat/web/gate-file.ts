/**
 * Work's per-session `mlx_web` consent gate as one file (`MLX_WEB_GATE`, `work-<uuid>.gate`): the host writes either
 * `{ mode: 'open' }` or `{ mode: 'ask', grants: [...] }` synchronously, and `mlx_web` reads it at every `web_search`
 * and `web_fetch`. Anything missing, unreadable, or of another shape reads as null, which fails closed and blocks
 * every web call.
 */

import { readFileSync } from 'node:fs';

export type WebGateTool = 'web_search' | 'web_fetch';

export interface WebGateGrant {
  id: string;
  tool: WebGateTool;
  /** 64-character lowercase hex SHA-256 digest of the canonical tool arguments. */
  sig: string;
}

export type WebGateState = { mode: 'open' } | { mode: 'ask'; grants: readonly WebGateGrant[] };

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

const SHA256_HEX = /^[0-9a-f]{64}$/;

export function webGateFileText(state: WebGateState): string {
  if (state.mode === 'open') return JSON.stringify({ mode: 'open' });
  return JSON.stringify({
    mode: 'ask',
    grants: state.grants.map(({ id, tool, sig }) => ({ id, tool, sig })),
  });
}

/** Strict parser: any unknown mode, extra key, or malformed grant returns null (fail closed). */
export function parseGateFile(text: string): WebGateState | null {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return null;
  }
  if (!isPlainObject(raw)) return null;
  const keys = Object.keys(raw);
  if (raw.mode === 'open') {
    return keys.length === 1 ? { mode: 'open' } : null;
  }
  if (raw.mode === 'ask') {
    if (keys.length !== 2 || !Object.hasOwn(raw, 'grants') || !Array.isArray(raw.grants)) return null;
    const grants: WebGateGrant[] = [];
    for (const item of raw.grants as unknown[]) {
      if (!isPlainObject(item)) return null;
      const gKeys = Object.keys(item);
      if (
        gKeys.length !== 3 ||
        !Object.hasOwn(item, 'id') ||
        !Object.hasOwn(item, 'tool') ||
        !Object.hasOwn(item, 'sig')
      ) {
        return null;
      }
      if (typeof item.id !== 'string' || item.id === '') return null;
      if (item.tool !== 'web_search' && item.tool !== 'web_fetch') return null;
      if (typeof item.sig !== 'string' || !SHA256_HEX.test(item.sig)) return null;
      grants.push({ id: item.id, tool: item.tool, sig: item.sig });
    }
    return { mode: 'ask', grants };
  }
  return null;
}

export function readGateFile(path: string): WebGateState | null {
  if (path === '') return null;
  try {
    return parseGateFile(readFileSync(path, 'utf8'));
  } catch {
    return null;
  }
}
