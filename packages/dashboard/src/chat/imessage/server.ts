/**
 * `mlx_imessage`: the stdio MCP server the agent starts once per Chat or Work session while iMessage is on. It imports
 * only Node built-ins and its own folder; it holds no secrets, touches no database, runs no AppleScript and makes no
 * network call: each tool call is asked of the Portato host over its local socket (`MLX_IMESSAGE_ENDPOINT`) with the
 * session's key (`MLX_IMESSAGE_KEY`), both read once and scrubbed from the env. It reads no file, never spawns a
 * process, writes no file and opens no listening socket; it writes only the fixed lines of `errors.ts` to stderr,
 * because the agent saves stderr to disk.
 */

import { writeStderrLine } from './errors.js';
import { answerFrame, FrameReader } from './mcp.js';
import { IMessageTools, readIMessageConfig, scrubEnv } from './tools.js';

function fatal(): void {
  writeStderrLine('fatal');
  process.exit(1);
}

process.on('uncaughtException', fatal);
process.on('unhandledRejection', fatal);
process.removeAllListeners('warning');

const config = readIMessageConfig(process.env);
scrubEnv(process.env);
const tools = new IMessageTools(config);

function reply(message: Record<string, unknown>): void {
  process.stdout.write(`${JSON.stringify(message)}\n`);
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
    void answerFrame(frame, tools).then(
      (answer) => {
        if (answer !== null) reply(answer);
      },
      () => writeStderrLine('fatal'),
    );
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
