/**
 * `mlx_github`: the stdio MCP server the agent starts once per session of Personal, for the user's thread and for each
 * background run that reads GitHub. It imports only Node built-ins and its own folder, holds no token and makes no
 * network call: each call is asked of the Portato host over its local socket (`MLX_GITHUB_ENDPOINT`) with the session's
 * key (`MLX_GITHUB_KEY`), both read once and scrubbed from the env. It reads no file, never spawns a process, writes no
 * file and opens no listening socket; it writes only the fixed stderr lines of `errors.ts`, because the agent saves
 * stderr to disk.
 */

import { writeStderrLine } from './errors.js';
import { answerFrame, FrameReader, RunningCalls } from './mcp.js';
import { GithubServerTools, readGithubConfig, scrubEnv } from './tools.js';

function fatal(): void {
  writeStderrLine('fatal');
  process.exit(1);
}

process.on('uncaughtException', fatal);
process.on('unhandledRejection', fatal);
process.removeAllListeners('warning');

const config = readGithubConfig(process.env);
scrubEnv(process.env);
const tools = new GithubServerTools(config);
const running = new RunningCalls();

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
    void answerFrame(frame, tools, running).then(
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
