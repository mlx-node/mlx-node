/**
 * The MCP surface of the `mlx_personal` server, hand-written: `initialize`, `notifications/initialized`, `tools/list`,
 * `tools/call`, `notifications/cancelled` and `ping`. Anything else with an id is answered `-32601`. Frames are
 * newline-delimited JSON; a frame over 1 MiB or one that is not JSON is dropped and reported with one fixed stderr
 * line. The agent saves the server's stderr to a file in its home, and Node would print an uncaught error with its
 * message, so nothing but the fixed lines of {@link STDERR_LINES} is ever written there.
 */

import { writeSync } from 'node:fs';

export const MAX_FRAME_BYTES = 1024 * 1024;
export const SERVER_NAME = 'mlx_personal';
const DEFAULT_PROTOCOL_VERSION = '2025-06-18';

export const STDERR_LINES = {
  fatal: 'mlx_personal: fatal\n',
  badFrame: 'mlx_personal: bad frame\n',
  frameTooLarge: 'mlx_personal: frame too large\n',
} as const;

export type StderrLine = keyof typeof STDERR_LINES;

/** Writes one fixed line to stderr; a closed stderr is ignored. */
export function writeStderrLine(line: StderrLine): void {
  try {
    writeSync(2, STDERR_LINES[line]);
  } catch {
    // stderr is gone; there is nobody left to tell.
  }
}

export interface McpToolHost {
  definitions(): readonly unknown[];
  /** `signal` aborts when the agent cancels the call. */
  call(name: string, args: unknown, signal: AbortSignal): Promise<string>;
}

type JsonRpcId = string | number;

function isId(value: unknown): value is JsonRpcId {
  return typeof value === 'string' || (typeof value === 'number' && Number.isFinite(value));
}

/** The `tools/call` requests still running, by id: the agent's `notifications/cancelled` aborts one. */
export class RunningCalls {
  private readonly calls = new Map<string, AbortController>();

  start(id: JsonRpcId): AbortController {
    const abort = new AbortController();
    this.calls.set(RunningCalls.key(id), abort);
    return abort;
  }

  end(id: JsonRpcId, abort: AbortController): void {
    const key = RunningCalls.key(id);
    if (this.calls.get(key) === abort) this.calls.delete(key);
  }

  cancel(id: unknown): void {
    if (isId(id)) this.calls.get(RunningCalls.key(id))?.abort();
  }

  private static key(id: JsonRpcId): string {
    return `${typeof id}:${id}`;
  }
}

function result(id: JsonRpcId, value: unknown): Record<string, unknown> {
  return { jsonrpc: '2.0', id, result: value };
}

function error(id: JsonRpcId | null, code: number, message: string): Record<string, unknown> {
  return { jsonrpc: '2.0', id, error: { code, message } };
}

/**
 * The reply to one parsed frame, or null when none is due (a notification, a reply to nothing, a call the agent
 * cancelled).
 */
export async function answerFrame(
  frame: unknown,
  tools: McpToolHost,
  running: RunningCalls = new RunningCalls(),
): Promise<Record<string, unknown> | null> {
  if (typeof frame !== 'object' || frame === null || Array.isArray(frame))
    return error(null, -32600, 'Invalid request');
  const message = frame as { id?: unknown; method?: unknown; params?: unknown };
  if (typeof message.method !== 'string') return null;
  const params =
    typeof message.params === 'object' && message.params !== null ? (message.params as Record<string, unknown>) : {};
  if (message.id === undefined) {
    // The agent stopped waiting for a call (a Stop, its own timeout): the host's call ends with it.
    if (message.method === 'notifications/cancelled') running.cancel(params.requestId);
    return null;
  }
  if (!isId(message.id)) return error(null, -32600, 'Invalid request');
  const id = message.id;
  switch (message.method) {
    case 'initialize':
      return result(id, {
        protocolVersion: typeof params.protocolVersion === 'string' ? params.protocolVersion : DEFAULT_PROTOCOL_VERSION,
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: SERVER_NAME, version: '1' },
      });
    case 'ping':
      return result(id, {});
    case 'tools/list':
      return result(id, { tools: tools.definitions() });
    case 'tools/call': {
      const name = typeof params.name === 'string' ? params.name : '';
      const abort = running.start(id);
      let text: string;
      try {
        text = await tools.call(name, params.arguments, abort.signal);
      } finally {
        running.end(id, abort);
      }
      return abort.signal.aborted ? null : result(id, { content: [{ type: 'text', text }], isError: false });
    }
    default:
      return error(id, -32601, 'Method not found');
  }
}

export interface FrameSink {
  frame(text: string): void;
  tooLarge(): void;
}

/** Bytes → newline-terminated frames. A frame over the cap is skipped up to its newline and reported once. */
export class FrameReader {
  private parts: Buffer[] = [];
  private size = 0;
  private skipping = false;
  private readonly sink: FrameSink;
  private readonly maxBytes: number;

  constructor(sink: FrameSink, maxBytes = MAX_FRAME_BYTES) {
    this.sink = sink;
    this.maxBytes = maxBytes;
  }

  push(chunk: Buffer): void {
    let at = 0;
    while (at < chunk.length) {
      const nl = chunk.indexOf(0x0a, at);
      const end = nl === -1 ? chunk.length : nl;
      if (!this.skipping) {
        const piece = chunk.subarray(at, end);
        if (this.size + piece.length > this.maxBytes) {
          this.parts = [];
          this.size = 0;
          this.skipping = true;
          this.sink.tooLarge();
        } else {
          this.parts.push(piece);
          this.size += piece.length;
        }
      }
      if (nl === -1) return;
      if (!this.skipping) {
        const text = Buffer.concat(this.parts, this.size).toString('utf8');
        this.parts = [];
        this.size = 0;
        if (text.trim() !== '') this.sink.frame(text);
      }
      this.skipping = false;
      at = nl + 1;
    }
  }
}
