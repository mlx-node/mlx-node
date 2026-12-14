/**
 * What Rewind took out of a session, so the export leaves it out too. The agent never deletes from `updates.jsonl`: it
 * appends a rewind marker, and readers drop the prompts it names (`filterRewindLines`, the reader's own rule). It
 * rewrites `chat_history.jsonl` at the rewind, so that file needs nothing. `events.jsonl` and `rewind_points.jsonl` are
 * append-only and carry a time, so their lines from the rewound span go; a command log named by a rewound tool call
 * goes; a subagent started in a rewound span, or named in one, goes with its own subagents.
 */

import { filterRewindLines } from '../agent-sessions/transcript.js';

export interface RewindCut {
  /** `updates.jsonl` without the rewound lines. */
  updates: string;
  /** The rewound spans, in ms since the epoch, both ends included. */
  spans: Array<[number, number]>;
  /** Tool call ids of the rewound lines. */
  calls: Set<string>;
  /** Every rewound line's text, to find a subagent id named there. */
  text: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function timeOf(value: unknown): number | null {
  if (typeof value !== 'string') return null;
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? ms : null;
}

/** The times one update line names: its `timestamp` (s), `_meta.agentTimestampMs`, and a marker's `created_at`. */
function lineTimes(parsed: unknown): number[] {
  if (!isRecord(parsed)) return [];
  const out: number[] = [];
  if (typeof parsed.timestamp === 'number' && Number.isFinite(parsed.timestamp)) out.push(parsed.timestamp * 1000);
  const params = isRecord(parsed.params) ? parsed.params : parsed;
  const metas = [params._meta, isRecord(params.update) ? params.update._meta : undefined];
  for (const meta of metas) {
    if (isRecord(meta) && typeof meta.agentTimestampMs === 'number' && Number.isFinite(meta.agentTimestampMs)) {
      out.push(meta.agentTimestampMs);
    }
  }
  if (isRecord(params.update)) {
    const at = timeOf(params.update.created_at);
    if (at !== null) out.push(at);
  }
  return out;
}

function callOf(parsed: unknown): string | null {
  if (!isRecord(parsed)) return null;
  const params = isRecord(parsed.params) ? parsed.params : parsed;
  if (!isRecord(params.update)) return null;
  const id = params.update.toolCallId;
  return typeof id === 'string' && id.length > 0 ? id : null;
}

function parse(line: string): unknown {
  try {
    return JSON.parse(line);
  } catch {
    return null;
  }
}

/** The rewound lines of `updates.jsonl` and what they name; null when the session has no rewind. */
export function rewindCut(raw: string): RewindCut | null {
  const lines = raw.split('\n');
  const kept = filterRewindLines(lines);
  if (kept.length === lines.length) return null;
  const spans: Array<[number, number]> = [];
  const calls = new Set<string>();
  const dropped: string[] = [];
  let span: [number, number] | null = null;
  let k = 0;
  for (const line of lines) {
    if (k < kept.length && kept[k] === line) {
      k++;
      if (span !== null) spans.push(span);
      span = null;
      continue;
    }
    dropped.push(line);
    const parsed = parse(line);
    const call = callOf(parsed);
    if (call !== null) calls.add(call);
    for (const at of lineTimes(parsed)) {
      span = span === null ? [at, at] : [Math.min(span[0], at), Math.max(span[1], at)];
    }
  }
  if (span !== null) spans.push(span);
  return { updates: kept.join('\n'), spans, calls, text: dropped.join('\n') };
}

export function inSpans(at: number | null, spans: ReadonlyArray<[number, number]>): boolean {
  if (at === null) return false;
  return spans.some(([from, to]) => at >= from && at <= to);
}

/** Whether a trace ending at `ts` (lasting `durationMs`) falls in a rewound span of its session. */
export function isRewoundTrace(ts: number, durationMs: number | null, cut: RewindCut | null): boolean {
  if (cut === null || cut.spans.length === 0) return false;
  if (inSpans(ts, cut.spans)) return true;
  if (durationMs !== null && durationMs > 0) {
    const startTs = ts - Math.trunc(durationMs);
    if (inSpans(startTs, cut.spans)) return true;
  }
  return false;
}

/** An append-only JSON lines file without its lines whose `field` time falls in a rewound span. */
export function dropRewoundLines(raw: string, field: string, spans: ReadonlyArray<[number, number]>): string {
  if (spans.length === 0) return raw;
  return raw
    .split('\n')
    .filter((line) => {
      const parsed = parse(line);
      return !(isRecord(parsed) && inSpans(timeOf(parsed[field]), spans));
    })
    .join('\n');
}

export { timeOf as rewindTime };
