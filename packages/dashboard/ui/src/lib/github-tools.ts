/**
 * The app's GitHub calls as the thread reads them. A call reaches `mlx_github` in two shapes (through `use_tool`, or by
 * its own name); both are read here. Result text is read only through `parseGithubResultText`.
 */

import { type GithubResult, parseGithubResultText } from './github-result-text';
import type { TranscriptEntry } from './types';

export const GITHUB_TOOL_NAMES = {
  inbox: 'mlx_github__github_inbox',
  search: 'mlx_github__github_search',
  read: 'mlx_github__github_read',
  checks: 'mlx_github__github_checks',
} as const;

const TOOLS: readonly string[] = Object.values(GITHUB_TOOL_NAMES);

export type GithubCall =
  | { kind: 'inbox' }
  | { kind: 'search'; query: string; repo: string | null }
  | { kind: 'read'; ref: string }
  | { kind: 'checks'; target: string };

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseJson(text: string | undefined): unknown {
  if (text === undefined) return undefined;
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

function filled(value: unknown): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value.trim() : null;
}

function callOf(tool: string, raw: unknown): GithubCall | null {
  const input = isRecord(raw) ? raw : typeof raw === 'string' ? parseJson(raw) : raw;
  if (tool === GITHUB_TOOL_NAMES.inbox) return { kind: 'inbox' };
  if (!isRecord(input)) return null;
  if (tool === GITHUB_TOOL_NAMES.search) {
    const query = filled(input.query);
    return query === null ? null : { kind: 'search', query, repo: filled(input.repo) };
  }
  if (tool === GITHUB_TOOL_NAMES.read) {
    const ref = filled(input.ref);
    return ref === null ? null : { kind: 'read', ref };
  }
  const target = filled(input.target);
  return target === null ? null : { kind: 'checks', target };
}

/** A GitHub call of either shape, or null (another tool, or an input that does not fit). */
export function parseGithubCall(name: string, input: string | undefined): GithubCall | null {
  const raw = parseJson(input);
  if (name === 'use_tool') {
    if (!isRecord(raw) || (raw.variant !== undefined && raw.variant !== 'UseTool')) return null;
    const tool = raw.tool_name;
    return typeof tool === 'string' && TOOLS.includes(tool) ? callOf(tool, raw.tool_input) : null;
  }
  if (!TOOLS.includes(name)) return null;
  if (isRecord(raw) && (raw.variant !== undefined || raw.tool_name !== undefined || raw.tool_input !== undefined)) {
    if (raw.variant !== undefined && raw.variant !== 'MCPTool') return null;
    return raw.tool_name === name ? callOf(name, raw.tool_input) : null;
  }
  return callOf(name, raw);
}

/** A result that belongs to the call; an error answers any. */
function fits(call: GithubCall, result: GithubResult): boolean {
  if (result.kind === 'error') return true;
  if (call.kind === 'search') return result.kind === 'list';
  if (call.kind === 'read') return result.kind === 'item';
  return result.kind === call.kind;
}

export interface GithubEntry {
  call: GithubCall;
  /** Null while there is no output, or when the output does not read as this call's result. */
  result: GithubResult | null;
}

const cache = new WeakMap<ToolEntry, GithubEntry | null>();

/** Cheap first look, so the turn loop does not parse every tool input on each stream event. */
function maybeGithub(entry: ToolEntry): boolean {
  if (TOOLS.includes(entry.name)) return true;
  return entry.name === 'use_tool' && entry.input !== undefined && entry.input.includes('mlx_github__github_');
}

/** The call and its result for a tool entry, or null when it is not a GitHub call. Entries are immutable, so cached. */
export function githubCallOf(entry: ToolEntry): GithubEntry | null {
  if (!maybeGithub(entry)) return null;
  const known = cache.get(entry);
  if (known !== undefined) return known;
  const call = parseGithubCall(entry.name, entry.input);
  let value: GithubEntry | null = null;
  if (call !== null) {
    const parsed = entry.output === undefined ? null : parseGithubResultText(entry.output);
    value = { call, result: parsed !== null && fits(call, parsed) ? parsed : null };
  }
  cache.set(entry, value);
  return value;
}
