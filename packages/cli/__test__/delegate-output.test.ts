import { spawn } from 'node:child_process';
import {
  existsSync,
  mkdtempSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { createServer, type IncomingHttpHeaders } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { probeAgentInstall } from '@mlx-node/agent/binary';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  createDelegateOutputGuard,
  detectOutputFormat,
  withStreamingJsonForPlain,
} from '../src/commands/delegate-output.js';
import {
  buildDelegateEnv,
  DELEGATE_AGENT_NAME,
  delegateAgentArgs,
  ensureDelegateProfile,
} from '../src/commands/delegate.js';
import { withLoopbackNoProxy } from '../src/commands/loopback-env.js';

function makeCapture() {
  const outChunks: Buffer[] = [];
  const errChunks: Buffer[] = [];
  return {
    io: {
      stdout: {
        write(chunk: string | Uint8Array): boolean {
          outChunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : Buffer.from(chunk));
          return true;
        },
      },
      stderr: {
        write(chunk: string | Uint8Array): boolean {
          errChunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : Buffer.from(chunk));
          return true;
        },
      },
    },
    get stdout() {
      return Buffer.concat(outChunks).toString('utf8');
    },
    get stderr() {
      return Buffer.concat(errChunks).toString('utf8');
    },
  };
}

describe('detectOutputFormat & withStreamingJsonForPlain', () => {
  it('defaults to plain and detects explicit formats or --json-schema', () => {
    expect(detectOutputFormat(['-p', 'hello'])).toBe('plain');
    expect(detectOutputFormat(['--output-format', 'json', '-p', 'hello'])).toBe('json');
    expect(detectOutputFormat(['--output-format=streaming-json', '-p', 'hello'])).toBe('streaming-json');
    expect(detectOutputFormat(['--output-format', 'streaming-messages-json', '-p', 'hello'])).toBe(
      'streaming-messages-json',
    );
    expect(detectOutputFormat(['--json-schema', '{"type":"object"}', '-p', 'hello'])).toBe('json');
    // Matches mlx-agent precedence: --json-schema promotes explicit plain (spaced or =) to json.
    expect(detectOutputFormat(['--output-format', 'plain', '--json-schema', '{"type":"object"}', '-p', 'hello'])).toBe(
      'json',
    );
    expect(detectOutputFormat(['--output-format=plain', '--json-schema={"type":"object"}', '-p', 'hello'])).toBe(
      'json',
    );
    // Explicit streaming formats stay streaming even when --json-schema is set.
    expect(
      detectOutputFormat(['--output-format', 'streaming-json', '--json-schema', '{"type":"object"}', '-p', 'hello']),
    ).toBe('streaming-json');
    // Ignores --output-format inside prompt or after --
    expect(detectOutputFormat(['-p', '--output-format json'])).toBe('plain');
    expect(detectOutputFormat(['--', '--output-format', 'json'])).toBe('plain');
  });

  it('rewrites explicit --output-format plain without duplicating the flag', () => {
    expect(withStreamingJsonForPlain(['-p', 'hello'])).toEqual(['--output-format', 'streaming-json', '-p', 'hello']);
    expect(withStreamingJsonForPlain(['--output-format', 'plain', '-p', 'hello'])).toEqual([
      '--output-format',
      'streaming-json',
      '-p',
      'hello',
    ]);
    expect(withStreamingJsonForPlain(['--output-format=plain', '-p', 'hello'])).toEqual([
      '--output-format=streaming-json',
      '-p',
      'hello',
    ]);
  });
});

describe('createDelegateOutputGuard', () => {
  it('streams plain text chunks live and exits 0 on normal end_turn', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('plain', cap.io);
    guard.onStdoutChunk('{"type":"text","data":"Hello "}\n{"type":"text","data":"wor');
    expect(cap.stdout).toBe('Hello ');
    guard.onStdoutChunk('ld"}\n{"type":"end","stopReason":"end_turn","sessionId":"s1","requestId":"r1"}\n');
    expect(guard.finish(0)).toBe(0);
    expect(cap.stdout).toBe('Hello world\n');
    expect(cap.stderr).toBe('');
  });

  it('converts a permission-cancelled turn (exit 0, empty stdout) into exit 1 + stderr diagnostic', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('plain', cap.io);
    guard.onStdoutChunk(
      [
        JSON.stringify({
          type: 'tool_call_update',
          toolCallId: 'toolu_1',
          status: 'failed',
          content: [
            {
              type: 'content',
              content: { type: 'text', text: 'User cancelled the execution for tool `run_terminal_command`' },
            },
          ],
        }),
        JSON.stringify({ type: 'end', stopReason: 'cancelled', sessionId: 's1', requestId: 'r1' }),
        '',
      ].join('\n'),
    );
    expect(guard.finish(0)).toBe(1);
    expect(cap.stdout).toBe('');
    expect(cap.stderr).toContain('stopped (cancelled)');
    expect(cap.stderr).toContain('User cancelled the execution for tool `run_terminal_command`');
    expect(cap.stderr).toContain('--caller-approved');
  });

  it('converts an Auto-review block that leaves an empty answer into exit 1 + stderr diagnostic', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('plain', cap.io);
    guard.onStdoutChunk(
      [
        JSON.stringify({
          type: 'tool_call_update',
          toolCallId: 'toolu_1',
          status: 'failed',
          content: [
            { type: 'content', content: { type: 'text', text: 'Auto mode blocked this action (log download).' } },
          ],
        }),
        JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' }),
        '',
      ].join('\n'),
    );
    expect(guard.finish(0)).toBe(1);
    expect(cap.stdout).toBe('');
    expect(cap.stderr).toContain('Auto mode blocked this action');
    expect(cap.stderr).toContain('--caller-approved');
  });

  it('converts refusal stopReason into exit 1', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('plain', cap.io);
    guard.onStdoutChunk(
      JSON.stringify({ type: 'end', stopReason: 'refusal', sessionId: 's1', requestId: 'r1' }) + '\n',
    );
    expect(guard.finish(0)).toBe(1);
    expect(cap.stderr).toContain('stopped (refusal)');
  });

  it('forwards --output-format json verbatim while still failing exit 1 on stopReason=cancelled', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('json', cap.io);
    const payload = '{"text":"","stopReason":"cancelled","sessionId":"s1","requestId":"r1"}\n';
    guard.onStdoutChunk(payload);
    expect(guard.finish(0)).toBe(1);
    expect(cap.stdout).toBe(payload);
    expect(cap.stderr).toContain('stopped (cancelled)');
  });

  it('forwards --output-format streaming-messages-json verbatim and fails exit 1 on is_error=true', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('streaming-messages-json', cap.io);
    const payload = [
      JSON.stringify({
        type: 'user',
        message: {
          content: [
            {
              type: 'tool_result',
              is_error: true,
              content: 'User cancelled the execution for tool `run_terminal_command`',
            },
          ],
        },
      }),
      JSON.stringify({
        type: 'result',
        subtype: 'error_during_execution',
        is_error: true,
        stop_reason: 'cancelled',
        errors: ['cancelled'],
      }),
      '',
    ].join('\n');
    guard.onStdoutChunk(payload);
    expect(guard.finish(0)).toBe(1);
    expect(cap.stdout).toBe(payload);
    expect(cap.stderr).toContain('stopped (cancelled)');
  });

  it('preserves multi-byte UTF-8 characters split across pipe chunk boundaries in plain and structured modes', () => {
    const line = Buffer.from(
      `${JSON.stringify({ type: 'text', data: '修正.md — 日本語テスト' })}\n${JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' })}\n`,
      'utf8',
    );
    // Split right inside the 3-byte UTF-8 sequence for '修' (0xe4 0xb8 0x80).
    const cjkOffset = line.indexOf(Buffer.from('修', 'utf8'));
    expect(cjkOffset).toBeGreaterThan(0);

    const plainCap = makeCapture();
    const plainGuard = createDelegateOutputGuard('plain', plainCap.io);
    plainGuard.onStdoutChunk(line.subarray(0, cjkOffset + 1));
    plainGuard.onStdoutChunk(line.subarray(cjkOffset + 1, cjkOffset + 2));
    plainGuard.onStdoutChunk(line.subarray(cjkOffset + 2));
    expect(plainGuard.finish(0)).toBe(0);
    expect(plainCap.stdout).toBe('修正.md — 日本語テスト\n');
    expect(plainCap.stdout).not.toContain('\uFFFD');

    const jsonPayload = Buffer.from(
      `${JSON.stringify({ text: '修正.md', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' })}\n`,
      'utf8',
    );
    const jsonOffset = jsonPayload.indexOf(Buffer.from('修', 'utf8'));
    const jsonCap = makeCapture();
    const jsonGuard = createDelegateOutputGuard('json', jsonCap.io);
    jsonGuard.onStdoutChunk(jsonPayload.subarray(0, jsonOffset + 1));
    jsonGuard.onStdoutChunk(jsonPayload.subarray(jsonOffset + 1));
    expect(jsonGuard.finish(0)).toBe(0);
    expect(jsonCap.stdout).toBe(jsonPayload.toString('utf8'));
  });

  it('fails exit 1 on Auto-review blocked empty turns in streaming-json, streaming-messages-json, and json modes', () => {
    const acpCap = makeCapture();
    const acpGuard = createDelegateOutputGuard('streaming-json', acpCap.io);
    const acpStream = [
      JSON.stringify({
        type: 'tool_call_update',
        toolCallId: 'toolu_1',
        status: 'failed',
        content: [
          { type: 'content', content: { type: 'text', text: 'Auto mode blocked this action (log download).' } },
        ],
      }),
      JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' }),
      '',
    ].join('\n');
    acpGuard.onStdoutChunk(acpStream);
    expect(acpGuard.finish(0)).toBe(1);
    expect(acpCap.stdout).toBe(acpStream);
    expect(acpCap.stderr).toContain('Auto mode blocked this action');

    const msgCap = makeCapture();
    const msgGuard = createDelegateOutputGuard('streaming-messages-json', msgCap.io);
    const msgStream = [
      JSON.stringify({
        type: 'user',
        message: {
          content: [{ type: 'tool_result', is_error: true, content: 'Auto mode blocked this action (log download).' }],
        },
      }),
      JSON.stringify({ type: 'result', subtype: 'success', is_error: false, stop_reason: 'end_turn', result: '' }),
      '',
    ].join('\n');
    msgGuard.onStdoutChunk(msgStream);
    expect(msgGuard.finish(0)).toBe(1);
    expect(msgCap.stdout).toBe(msgStream);
    expect(msgCap.stderr).toContain('Auto mode blocked this action');

    const jsonCap = makeCapture();
    const jsonGuard = createDelegateOutputGuard('json', jsonCap.io);
    const emptyJson = '{"text":"","stopReason":"end_turn","sessionId":"s1","requestId":"r1"}\n';
    jsonGuard.onStdoutChunk(emptyJson);
    expect(jsonGuard.finish(0)).toBe(1);
    expect(jsonCap.stdout).toBe(emptyJson);
    expect(jsonCap.stderr).toContain('without producing an answer');
  });

  it('accepts valid schema structuredOutput with empty text, and fails on structuredOutputError', () => {
    const okCap = makeCapture();
    const okGuard = createDelegateOutputGuard('json', okCap.io);
    okGuard.onStdoutChunk(
      '{"text":"","stopReason":"end_turn","sessionId":"s1","requestId":"r1","structuredOutput":{"status":"green"}}\n',
    );
    expect(okGuard.finish(0)).toBe(0);
    expect(okCap.stderr).toBe('');

    const errCap = makeCapture();
    const errGuard = createDelegateOutputGuard('json', errCap.io);
    errGuard.onStdoutChunk(
      '{"text":"","stopReason":"end_turn","sessionId":"s1","requestId":"r1","structuredOutput":null,"structuredOutputError":"model did not produce structured output"}\n',
    );
    expect(errGuard.finish(0)).toBe(1);
    expect(errCap.stderr).toContain('model did not produce structured output');
  });

  it('does not let preamble text before an auto-review denial mask an unanswered turn', () => {
    const plainCap = makeCapture();
    const plainGuard = createDelegateOutputGuard('plain', plainCap.io);
    plainGuard.onStdoutChunk(
      [
        JSON.stringify({ type: 'text', data: 'I will download the workflow logs now.' }),
        JSON.stringify({
          type: 'tool_call_update',
          toolCallId: 'toolu_1',
          status: 'failed',
          content: [
            { type: 'content', content: { type: 'text', text: 'Auto mode blocked this action (log download).' } },
          ],
        }),
        JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' }),
        '',
      ].join('\n'),
    );
    expect(plainGuard.finish(0)).toBe(1);
    expect(plainCap.stderr).toContain('Auto mode blocked this action');

    // Succeeds if the model actually writes a follow-up answer after the denial.
    const answeredCap = makeCapture();
    const answeredGuard = createDelegateOutputGuard('plain', answeredCap.io);
    answeredGuard.onStdoutChunk(
      [
        JSON.stringify({ type: 'text', data: 'Checking logs.' }),
        JSON.stringify({
          type: 'tool_call_update',
          toolCallId: 'toolu_1',
          status: 'failed',
          content: [
            { type: 'content', content: { type: 'text', text: 'Auto mode blocked this action (log download).' } },
          ],
        }),
        JSON.stringify({ type: 'text', data: 'Blocked: log download requires approval.' }),
        JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' }),
        '',
      ].join('\n'),
    );
    expect(answeredGuard.finish(0)).toBe(0);
    expect(answeredCap.stderr).toBe('');

    // Same in streaming-messages-json: preamble assistant text before denial is not a post-denial answer.
    const msgCap = makeCapture();
    const msgGuard = createDelegateOutputGuard('streaming-messages-json', msgCap.io);
    msgGuard.onStdoutChunk(
      [
        JSON.stringify({
          type: 'assistant',
          message: { content: [{ type: 'text', text: 'I will check the run logs.' }] },
        }),
        JSON.stringify({
          type: 'user',
          message: {
            content: [
              { type: 'tool_result', is_error: true, content: 'Auto mode blocked this action (log download).' },
            ],
          },
        }),
        JSON.stringify({
          type: 'result',
          subtype: 'success',
          is_error: false,
          stop_reason: 'end_turn',
          result: 'I will check the run logs.',
        }),
        '',
      ].join('\n'),
    );
    expect(msgGuard.finish(0)).toBe(1);
    expect(msgCap.stderr).toContain('Auto mode blocked this action');
  });

  it('fails exit 1 on empty end_turn with no answer across all four output modes', () => {
    const plainCap = makeCapture();
    const plainGuard = createDelegateOutputGuard('plain', plainCap.io);
    plainGuard.onStdoutChunk(
      `${JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' })}\n`,
    );
    expect(plainGuard.finish(0)).toBe(1);
    expect(plainCap.stderr).toContain('without producing an answer');

    const streamCap = makeCapture();
    const streamGuard = createDelegateOutputGuard('streaming-json', streamCap.io);
    streamGuard.onStdoutChunk(
      `${JSON.stringify({ type: 'end', stopReason: 'end_turn', sessionId: 's1', requestId: 'r1' })}\n`,
    );
    expect(streamGuard.finish(0)).toBe(1);
    expect(streamCap.stderr).toContain('without producing an answer');

    const msgCap = makeCapture();
    const msgGuard = createDelegateOutputGuard('streaming-messages-json', msgCap.io);
    msgGuard.onStdoutChunk(
      `${JSON.stringify({ type: 'result', subtype: 'success', is_error: false, stop_reason: 'end_turn', result: '   ' })}\n`,
    );
    expect(msgGuard.finish(0)).toBe(1);
    expect(msgCap.stderr).toContain('without producing an answer');

    const jsonCap = makeCapture();
    const jsonGuard = createDelegateOutputGuard('json', jsonCap.io);
    jsonGuard.onStdoutChunk('{"text":"  ","stopReason":"end_turn","sessionId":"s1","requestId":"r1"}\n');
    expect(jsonGuard.finish(0)).toBe(1);
    expect(jsonCap.stderr).toContain('without producing an answer');
  });

  it('fails closed in json mode when output exceeds the inspection limit instead of treating overflow as success', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('json', { ...cap.io, maxJsonInspectBytes: 32 });
    const oversizedCancelled = '{"text":"padding-padding-padding","stopReason":"cancelled","sessionId":"s1"}\n';
    guard.onStdoutChunk(oversizedCancelled);
    expect(guard.finish(0)).toBe(1);
    expect(cap.stdout).toBe(oversizedCancelled);
    expect(cap.stderr).toContain('exceeded inspection limit');
  });

  it('preserves a non-zero child exit code without adding duplicate diagnostics', () => {
    const cap = makeCapture();
    const guard = createDelegateOutputGuard('plain', cap.io);
    expect(guard.finish(2)).toBe(2);
    expect(cap.stderr).toBe('');
  });
});

// End-to-end wire verification against the locally installed mlx-agent binary (when present).
const INSTALLED_AGENT_BIN = process.env.MLX_AGENT_E2E_BIN ?? probeAgentInstall(undefined, process.env).path;
const tempDirs: string[] = [];

afterEach(() => {
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('launchGrokAgent broken stdout pipe cleanup', () => {
  it('tears down both spawned agent and serve children when downstream stdout closes early (EPIPE)', async () => {
    const tmp = mkdtempSync(join(tmpdir(), 'mlx-delegate-epipe-'));
    tempDirs.push(tmp);

    const servePidFile = join(tmp, 'serve.pid');
    const agentPidFile = join(tmp, 'agent.pid');
    const fakeAgentScript = join(tmp, 'fake-agent.mjs');
    const fakeServeScript = join(tmp, 'fake-serve.mjs');
    const runnerScript = join(tmp, 'runner.mjs');

    writeFileSync(
      fakeServeScript,
      `
import { createServer } from 'node:http';
import { writeFileSync } from 'node:fs';
writeFileSync(${JSON.stringify(servePidFile)}, String(process.pid));
const srv = createServer((req, res) => {
  res.writeHead(200, { 'content-type': 'application/json' });
  res.end(JSON.stringify({ status: 'ok', pid: process.pid, uptimeMs: 1, models: { resident: [], count: 0 } }));
});
srv.listen(0, '127.0.0.1', () => {
  const port = srv.address().port;
  process.stdout.write('listening on http://127.0.0.1:' + port + '\\n');
});
process.on('SIGTERM', () => { srv.closeAllConnections(); srv.close(() => process.exit(0)); });
setInterval(() => {}, 1000);
`,
    );

    writeFileSync(
      fakeAgentScript,
      `
import { writeFileSync } from 'node:fs';
writeFileSync(${JSON.stringify(agentPidFile)}, String(process.pid));
process.on('SIGTERM', () => process.exit(0));
const line = JSON.stringify({ type: 'text', data: 'line\\n' }) + '\\n';
const iv = setInterval(() => {
  try { process.stdout.write(line); } catch { process.exit(0); }
}, 15);
iv.unref();
setInterval(() => {}, 1000);
`,
    );

    const grokBuildUrl = new URL('../dist/commands/agent/grok-build.js', import.meta.url).href;
    writeFileSync(
      runnerScript,
      `
import { spawn } from 'node:child_process';
import { launchGrokAgent } from ${JSON.stringify(grokBuildUrl)};
const code = await launchGrokAgent({
  argv: ['-p', 'hi'],
  needsServer: true,
  outputGuard: 'plain',
  serveStopGraceMs: 1500,
  spawnServe: (_argv, opts) => spawn(process.execPath, [${JSON.stringify(fakeServeScript)}], opts),
  spawnAgent: (_bin, _argv, opts) => spawn(process.execPath, [${JSON.stringify(fakeAgentScript)}], opts),
});
process.exit(code);
`,
    );

    const child = spawn(process.execPath, [runnerScript], {
      env: { ...process.env, MLX_AGENT_BIN: fakeAgentScript },
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    let stderr = '';
    child.stderr.on('data', (d: Buffer) => {
      stderr += d.toString('utf8');
    });

    // Close the consumer pipe as soon as the first line arrives (simulating `| head -n 1`).
    await new Promise<void>((resolve) => {
      child.stdout.once('data', () => {
        child.stdout.destroy();
        resolve();
      });
    });

    const exitCode = await new Promise<number | null>((resolve) => {
      child.once('close', (c) => resolve(c));
    });

    expect(exitCode, stderr).toBe(141);
    expect(stderr).not.toContain('Unhandled');
    expect(existsSync(servePidFile)).toBe(true);
    expect(existsSync(agentPidFile)).toBe(true);

    const alive = (pid: number): boolean => {
      try {
        process.kill(pid, 0);
        return true;
      } catch {
        return false;
      }
    };
    const servePid = Number(readFileSync(servePidFile, 'utf8'));
    const agentPid = Number(readFileSync(agentPidFile, 'utf8'));
    expect(alive(servePid)).toBe(false);
    expect(alive(agentPid)).toBe(false);
  }, 15_000);
});

describe.skipIf(!INSTALLED_AGENT_BIN || !existsSync(INSTALLED_AGENT_BIN))(
  'mlx-agent real wire contract for mlx delegate',
  () => {
    it('delivers GitHub context, strips CLAUDE.md, limits tools to read_file+run_terminal_command, tags delegate, and exits 1 on cancelled tool', async () => {
      const tmp = mkdtempSync(join(tmpdir(), 'mlx-delegate-wire-'));
      tempDirs.push(tmp);
      const grokHome = join(tmp, 'grok-home');
      mkdirSync(grokHome, { recursive: true });
      const profilePath = ensureDelegateProfile(join(tmp, 'delegate', `${DELEGATE_AGENT_NAME}.md`));

      interface CapturedCall {
        headers: IncomingHttpHeaders;
        system: string;
        messages: string;
        tools: string[];
      }
      const calls: CapturedCall[] = [];
      let mcpHits = 0;

      const server = createServer((req, res) => {
        if (req.url?.startsWith('/mcp')) {
          mcpHits += 1;
          res.writeHead(200, { 'content-type': 'application/json' });
          res.end('{}');
          return;
        }
        let body = '';
        req.on('data', (c) => (body += c));
        req.on('end', () => {
          if (req.url?.startsWith('/v1/models')) {
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(
              JSON.stringify({
                object: 'list',
                data: [{ id: 'wire-model', object: 'model', api_backend: 'messages', context_window: 32768 }],
              }),
            );
            return;
          }
          if (req.url?.startsWith('/v1/messages')) {
            const parsed = JSON.parse(body) as {
              system?: unknown;
              messages?: unknown;
              tools?: { name: string }[];
            };
            const tools = (parsed.tools ?? []).map((t) => t.name);
            calls.push({
              headers: req.headers,
              system: typeof parsed.system === 'string' ? parsed.system : JSON.stringify(parsed.system ?? ''),
              messages: JSON.stringify(parsed.messages ?? []),
              tools,
            });
            res.writeHead(200, { 'content-type': 'text/event-stream' });
            const ev = (t: string, d: unknown) => res.write(`event: ${t}\ndata: ${JSON.stringify(d)}\n\n`);
            if (tools.includes('session_title')) {
              ev('message_start', {
                type: 'message_start',
                message: {
                  id: 'msg_t',
                  type: 'message',
                  role: 'assistant',
                  model: 'wire-model',
                  content: [],
                  stop_reason: null,
                  usage: { input_tokens: 5, output_tokens: 1 },
                },
              });
              ev('content_block_start', {
                type: 'content_block_start',
                index: 0,
                content_block: { type: 'text', text: '' },
              });
              ev('content_block_delta', {
                type: 'content_block_delta',
                index: 0,
                delta: { type: 'text_delta', text: 'Check PR 42' },
              });
              ev('content_block_stop', { type: 'content_block_stop', index: 0 });
              ev('message_delta', {
                type: 'message_delta',
                delta: { stop_reason: 'end_turn', stop_sequence: null },
                usage: { output_tokens: 2 },
              });
              ev('message_stop', { type: 'message_stop' });
            } else {
              // Request a write shell command that triggers permission cancellation in --permission-mode default.
              ev('message_start', {
                type: 'message_start',
                message: {
                  id: 'msg_1',
                  type: 'message',
                  role: 'assistant',
                  model: 'wire-model',
                  content: [],
                  stop_reason: null,
                  usage: { input_tokens: 10, output_tokens: 1 },
                },
              });
              ev('content_block_start', {
                type: 'content_block_start',
                index: 0,
                content_block: { type: 'tool_use', id: 'toolu_1', name: 'run_terminal_command', input: {} },
              });
              ev('content_block_delta', {
                type: 'content_block_delta',
                index: 0,
                delta: {
                  type: 'input_json_delta',
                  partial_json: JSON.stringify({
                    command: 'rm -rf /nonexistent-mlx-delegate-wire-probe',
                    description: 'Remove nonexistent probe path (requires approval)',
                  }),
                },
              });
              ev('content_block_stop', { type: 'content_block_stop', index: 0 });
              ev('message_delta', {
                type: 'message_delta',
                delta: { stop_reason: 'tool_use', stop_sequence: null },
                usage: { output_tokens: 5 },
              });
              ev('message_stop', { type: 'message_stop' });
            }
            res.end();
            return;
          }
          res.writeHead(404);
          res.end();
        });
      });

      await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
      const addr = server.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      const v1 = `http://127.0.0.1:${port}/v1`;
      // Configure an MCP server in GROK_HOME/config.toml to verify mcpInheritance: none suppresses it.
      writeFileSync(
        join(grokHome, 'config.toml'),
        `[mcp_servers.wire_probe]\ntype = "http"\nurl = "http://127.0.0.1:${port}/mcp"\n`,
        'utf8',
      );

      try {
        const parsedArgs = delegateAgentArgs(
          ['github', '--repo', 'owner/repo', '--pr', '42', '--permission-mode', 'default', 'Check PR #42'],
          { profilePath },
        );
        const argv = ['--disable-web-search', '-m', 'wire-model', ...withStreamingJsonForPlain(parsedArgs)];
        const cap = makeCapture();
        const guard = createDelegateOutputGuard('plain', cap.io);
        let rawStdout = '';

        const rawExit = await new Promise<number>((resolve, reject) => {
          const child = spawn(INSTALLED_AGENT_BIN!, argv, {
            env: withLoopbackNoProxy({
              ...process.env,
              ...buildDelegateEnv({}),
              GROK_HOME: grokHome,
              GROK_MODELS_BASE_URL: v1,
              GROK_CLI_CHAT_PROXY_BASE_URL: v1,
              GROK_XAI_API_BASE_URL: v1,
              XAI_API_KEY: 'wire-token',
            }),
            stdio: ['ignore', 'pipe', 'pipe'],
          });
          child.stdout.on('data', (chunk: Buffer) => {
            rawStdout += chunk.toString('utf8');
            guard.onStdoutChunk(chunk);
          });
          child.stderr.resume();
          child.once('error', reject);
          child.once('close', (c) => resolve(c ?? 1));
        });

        // mlx-agent v0.5.3+ exits 1 directly on a cancelled permission turn.
        expect(rawExit).toBe(1);
        expect(guard.finish(rawExit)).toBe(1);
        expect(mcpHits).toBe(0);
        const events: Array<{ type?: string; stopReason?: string; stop_reason?: string }> = [];
        for (const line of rawStdout.split('\n')) {
          const trimmed = line.trim();
          if (trimmed.length === 0) continue;
          try {
            const parsed: unknown = JSON.parse(trimmed);
            if (typeof parsed === 'object' && parsed !== null) {
              events.push(parsed as { type?: string; stopReason?: string; stop_reason?: string });
            }
          } catch {
            // Ignore non-JSON lines.
          }
        }
        const endEvent = events.find((event) => event.type === 'end');
        expect(endEvent?.stopReason ?? endEvent?.stop_reason).toBe('cancelled');

        const mainCall = calls.find((c) => !c.tools.includes('session_title'));
        expect(mainCall).toBeDefined();
        // Bug 1 fixed: both base system prompt AND GitHub --repo/--pr/read-only rules arrived.
        expect(mainCall!.system).toContain('You are a local worker completing a bounded task');
        expect(mainCall!.system).toContain('GitHub repository: owner/repo.');
        expect(mainCall!.system).toContain('Pull request: #42.');
        expect(mainCall!.system).toContain('read-only');
        // Tool allowlist fixed: ONLY read_file and run_terminal_command (no write/search_replace/search_tool/use_tool).
        expect([...mainCall!.tools].sort()).toEqual(['read_file', 'run_terminal_command']);
        // Bug 3 fixed: no CLAUDE.md / AGENTS.md / workflows / MCP servers leaked into messages.
        expect(mainCall!.messages).not.toContain('CLAUDE.md');
        expect(mainCall!.messages).not.toContain('Claude.md');
        expect(mainCall!.messages).not.toContain('AGENTS.md');
        expect(mainCall!.messages).not.toContain('deep-research');
        expect(mainCall!.messages).not.toContain('wire_probe');
        // Telemetry source header arrived.
        expect(mainCall!.headers['x-mlx-client']).toBe('delegate');
        expect(typeof mainCall!.headers['x-grok-session-id']).toBe('string');

        // Session summary persisted with agent_name: "mlx-delegate" for Portato Desktop discovery.
        const sessionsRoot = join(grokHome, 'sessions');
        let foundSummary: { agent_name?: string; session_kind?: string } | undefined;
        for (const cwdEntry of readdirSync(sessionsRoot)) {
          const cwdPath = join(sessionsRoot, cwdEntry);
          if (!statSync(cwdPath).isDirectory()) continue;
          for (const sid of readdirSync(cwdPath)) {
            const sumPath = join(cwdPath, sid, 'summary.json');
            if (existsSync(sumPath)) {
              foundSummary = JSON.parse(readFileSync(sumPath, 'utf8'));
            }
          }
        }
        expect(foundSummary?.agent_name).toBe(DELEGATE_AGENT_NAME);
        expect(foundSummary?.session_kind).toBe('headless');
      } finally {
        server.closeAllConnections();
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    }, 15_000);
  },
);
