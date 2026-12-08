/**
 * `mlx_browser`: the stdio MCP server the agent starts once per Chat or Work session of the desktop app. It imports
 * only Node built-ins and its own folder; it drives no tab itself: each call is asked of the Portato host over its
 * local socket (`MLX_BROWSER_ENDPOINT`) with the session's key (`MLX_BROWSER_KEY`), both read once and scrubbed from
 * the env. Tool calls run one at a time in the order their frames arrive (one tab, and each step reads the page the
 * last one left). `notifications/cancelled` drops a waiting call (in its turn it tells the host to drop that call's
 * grant), and closes a running call's connection: the host then ends it, also while it waits for Hand back. It reads
 * no file, never spawns a process, writes no file and opens no listening socket; it writes only the fixed lines of
 * `errors.ts` to stderr, because the agent saves stderr to disk.
 */

import { writeStderrLine } from './errors.js';
import { answerFrame, CallQueue, cancelledId, FrameReader, isToolCall } from './mcp.js';
import { BrowserTools, readBrowserConfig, scrubEnv } from './tools.js';

function fatal(): void {
  writeStderrLine('fatal');
  process.exit(1);
}

process.on('uncaughtException', fatal);
process.on('unhandledRejection', fatal);
process.removeAllListeners('warning');

const config = readBrowserConfig(process.env);
scrubEnv(process.env);
const tools = new BrowserTools(config);
const calls = new CallQueue();

function reply(message: Record<string, unknown>): void {
  process.stdout.write(`${JSON.stringify(message)}\n`);
}

function answer(frame: unknown, signal?: AbortSignal): Promise<void> {
  return answerFrame(frame, tools, signal).then(
    (out) => {
      if (out !== null && signal?.aborted !== true) reply(out);
    },
    () => writeStderrLine('fatal'),
  );
}

const reader = new FrameReader({
  frame(text) {
    let frame: unknown;
    try {
      frame = JSON.parse(text);
    } catch {
      writeStderrLine('badFrame');
      return;
    }
    const cancelled = cancelledId(frame);
    if (cancelled !== null) calls.cancel(cancelled);
    else if (isToolCall(frame)) calls.push(frame.id, (signal) => answer(frame, signal));
    else void answer(frame);
  },
  tooLarge() {
    writeStderrLine('frameTooLarge');
  },
});

process.stdin.on('data', (chunk: Buffer | string) => {
  reader.push(typeof chunk === 'string' ? Buffer.from(chunk) : chunk);
});
// On stdin end nothing holds the loop open: the process exits once the last reply is flushed.
process.stdin.on('end', () => process.stdin.destroy());
