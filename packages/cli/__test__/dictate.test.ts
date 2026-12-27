import { once } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { PassThrough } from 'node:stream';
import { text } from 'node:stream/consumers';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { run } from '../src/commands/dictate.js';

/** The microphone is a fake: no test opens a real one. */
const mic = vi.hoisted(() => ({
  load: async (): Promise<void> => {},
  text: '',
  cut: false,
  droppedFrames: 0,
  stopped: 0,
  disposed: 0,
}));
vi.mock('@mlx-node/asr', () => ({
  Qwen3AsrModel: {
    async load() {
      await mic.load();
      return { dispose: async () => void mic.disposed++ };
    },
  },
  startRealtimeTranscription: async () => ({
    deviceName: 'Fake microphone',
    async stop() {
      mic.stopped++;
      return {
        result: { text: mic.text, reachedMaxTokens: mic.cut },
        capture: { capturedFrames: 1, droppedFrames: mic.droppedFrames },
      };
    },
  }),
}));

const WAV = fileURLToPath(new URL('../../../examples/audio-ask-16k.wav', import.meta.url));
const SPEECH = ['--wav', WAV, '--asr', 'speech'];

interface Call {
  path: string;
  auth?: string;
  body: string;
}
type Reply = { status?: number; json: unknown };

let server: Server;
let port: string;
let calls: Call[];
let heard: string;
let finish: string;
let reply: (call: Call) => Reply;
let output: string[];
let errors: string[];
const realStdin = Object.getOwnPropertyDescriptor(process, 'stdin')!;

const says = (words: string): Reply => ({ json: { status: 'completed', output_text: `<output>${words}</output>` } });
const writes = () => calls.filter(({ path }) => path === '/v1/responses');
const dictate = (...args: string[]) => run(['--port', port, ...args]);

function stdin(isTTY: boolean): PassThrough & { isTTY: boolean } {
  const stream = Object.assign(new PassThrough(), { isTTY });
  Object.defineProperty(process, 'stdin', { value: stream, configurable: true });
  return stream;
}

beforeEach(async () => {
  vi.stubEnv('MLX_SERVER_AUTH_TOKEN', '');
  output = [];
  errors = [];
  vi.spyOn(console, 'log').mockImplementation((line: string) => void output.push(line));
  vi.spyOn(console, 'error').mockImplementation((line: string) => void errors.push(line));
  calls = [];
  heard = 'um test em el ex';
  finish = 'stop';
  reply = () => says('Test.');
  Object.assign(mic, {
    load: async () => {},
    text: 'um from the mic',
    cut: false,
    droppedFrames: 0,
    stopped: 0,
    disposed: 0,
  });
  server = createServer(async (req: IncomingMessage, res) => {
    const call = { path: req.url!, auth: req.headers.authorization, body: await text(req) };
    calls.push(call);
    let answer: Reply;
    if (call.path === '/v1/models') {
      const row = (id: string, family: string) => ({ id, task: 'asr', capabilities: { family } });
      answer = { json: { data: [row('speech', 'qwen3_asr'), row('cohere', 'cohere_asr_v2'), { id: 'writer' }] } };
    } else if (call.path === '/v1/audio/transcriptions') answer = { json: { text: heard, finish_reason: finish } };
    else answer = reply(call);
    res.writeHead(answer.status ?? 200, { 'content-type': 'application/json' });
    res.end(JSON.stringify(answer.json));
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  port = String((server.address() as AddressInfo).port);
});

afterEach(async () => {
  Object.defineProperty(process, 'stdin', realStdin);
  process.exitCode = undefined;
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  if (!server.listening) return;
  server.closeAllConnections();
  server.close();
  await once(server, 'close');
});

it('previews a prompt without a server, native addon or model', async () => {
  await dictate('--print-prompt', '--text', 'shorter', '--rewrite', '--selection', 'my draft');
  expect(JSON.parse(output[0]!)[1].content).toContain('<selected_text>\nmy draft');
  expect(calls).toHaveLength(0);
});

it('puts --structure, --language and --term in the prompt', async () => {
  const preview = async (...args: string[]) => {
    await dictate('--print-prompt', '--text', 'em el ex', '--term', 'MLX=em el ex', ...args);
    const messages = JSON.parse(output.at(-1)!) as { content: string }[];
    return { system: messages[0]!.content, user: messages.at(-1)!.content };
  };
  const plain = await preview();
  expect(plain.user).toContain('MLX');
  expect((await preview('--structure')).system).not.toBe(plain.system);
  expect((await preview('--language', 'zh')).system).toContain('中文');
  // Written text says what it means.
  for (const args of [['--translate', 'fr', '--selected'], ['--rewrite']]) {
    expect((await preview(...args)).user).toContain('em el ex');
  }
});

it.each([
  [['--print-prompt', '--mic', 'model'], 'text'],
  [['--wav', 'missing', '--raw'], '--asr'],
  [['-m', 'writer', '--text', 'a', '--term', '=em el ex'], '--term'],
  [['-m', 'writer', '--text', 'a', '--port', '0'], '--port'],
  [['-m', 'writer', '--text', 'a', '--port', 'x'], '--port'],
  [['-m', 'writer', '--text', 'a', '--structure', '--translate', 'fr'], '--structure'],
  [['-m', 'writer', '--text', 'a', '--structure', '--rewrite'], '--structure'],
  [['-m', 'writer', '--text', ' \n'], 'empty'],
  [['--text', 'a'], '--model'],
])('refuses %j', async (args, words) => {
  await expect(dictate(...args)).rejects.toMatchObject({
    name: 'DictateError',
    message: expect.stringContaining(words) as string,
  });
  expect(calls).toHaveLength(0);
});

describe('speech from a file', () => {
  it('sends the clip, the terms and the transcript, each with the token', async () => {
    vi.stubEnv('MLX_SERVER_AUTH_TOKEN', 'test-token');
    await dictate(...SPEECH, '-m', 'writer', '--term', 'MLX=em el ex');
    expect(calls.map(({ path }) => path)).toEqual(['/v1/models', '/v1/audio/transcriptions', '/v1/responses']);
    expect(calls.every(({ auth }) => auth === 'Bearer test-token')).toBe(true);
    expect(calls[1]!.body).toContain('RIFF');
    expect(calls[1]!.body).toContain('name="prompt"\r\n\r\nMLX\r\n');
    const request = JSON.parse(calls[2]!.body);
    expect(request).toMatchObject({ model: 'writer', store: false, reasoning: { effort: 'none' } });
    expect(request.max_output_tokens).toBeGreaterThan(0);
    expect(request.input[0].content).toContain('MLX (heard as: em el ex)');
    expect(request.input.at(-1).content).toContain('um test MLX');
    expect(output).toEqual(['Test.']);
    expect(errors).toEqual([]);
  });

  it('sends no prompt to a model that refuses one, and names the ones there are', async () => {
    await dictate('--wav', WAV, '--asr', 'cohere', '--raw', '--term', 'MLX=em el ex');
    expect(calls[1]!.body).not.toContain('name="prompt"');
    await expect(dictate('--wav', WAV, '--asr', 'writer', '--raw')).rejects.toThrow('It has: speech, cohere');
  });

  it('names the main language to the speech model and writes its words in that script', async () => {
    heard = '请把会议改到明天。';
    await dictate(...SPEECH, '--raw', '--language', 'zh-Hant');
    expect(calls[1]!.body).toContain('name="language"\r\n\r\nzh\r\n');
    expect(output).toEqual(['請把會議改到明天。']);
  });

  it('--raw writes a term for its alias and asks no text model', async () => {
    await dictate(...SPEECH, '--raw', '--json', '--term', 'MLX=em el ex');
    expect(JSON.parse(output[0]!)).toEqual({ text: 'um test MLX', warnings: [] });
    expect(writes()).toHaveLength(0);
  });

  it('cleans a spoken instruction before it follows it, and a typed one not', async () => {
    const edited = { json: { status: 'completed', output_text: 'Edited.' } };
    reply = ({ body }) => (body.includes('my draft') ? edited : says('Make it shorter.'));
    await dictate(...SPEECH, '-m', 'writer', '--rewrite', '--selection', 'my draft');
    expect(writes()).toHaveLength(2);
    expect(writes()[1]!.body).toContain('Make it shorter.');
    await dictate('-m', 'writer', '--rewrite', '--selection', 'my draft', '--text', 'um shorter');
    expect(writes()).toHaveLength(3);
    expect(output).toEqual(['Edited.', 'Edited.']);
  });

  it('says so when only a part could not be cleaned, and still succeeds', async () => {
    heard = 'um hello there.\n\n你好。';
    reply = ({ body }) => (body.includes('hello') ? says('Hello there.') : { status: 500, json: {} });
    await dictate(...SPEECH, '-m', 'writer');
    expect(output).toEqual(['Hello there.\n\n你好。']);
    expect(errors.join('\n')).toContain('Part 2 of 2 was not cleaned up');
    await dictate(...SPEECH, '-m', 'writer', '--json');
    expect(JSON.parse(output[1]!)).toMatchObject({ warnings: [{ code: 'kept-original' }] });
    expect(errors).toHaveLength(1);
    expect(process.exitCode).toBeUndefined();
  });

  it('refuses a transcript that was cut', async () => {
    finish = 'length';
    await expect(dictate(...SPEECH, '--raw')).rejects.toThrow('The transcript was cut before its end.');
  });

  it('refuses a clip without speech', async () => {
    heard = ' ';
    await expect(dictate(...SPEECH, '--raw')).rejects.toThrow('No speech was found.');
    calls = [];
    const wav = await readFile(WAV);
    const silent = join(await mkdtemp(join(tmpdir(), 'mlx-dictate-')), 'silent.wav');
    await writeFile(silent, wav.fill(0, 44));
    try {
      await expect(dictate('--wav', silent, '--asr', 'speech', '--raw')).rejects.toThrow('No speech was found.');
    } finally {
      await rm(dirname(silent), { recursive: true });
    }
    expect(calls).toHaveLength(0);
  });

  it.each([[[]], [['--translate', 'fr']], [['--rewrite', '--selection', 'my draft']]])(
    'keeps the words when the text model fails (%j)',
    async (task) => {
      reply = () => ({ status: 500, json: { error: { message: 'no memory' } } });
      await dictate(...SPEECH, '-m', 'writer', ...task);
      expect(output).toEqual(['um test em el ex']);
      expect(errors.join('\n')).toContain('mlx serve answered HTTP 500: no memory');
      expect(process.exitCode).toBe(1);
    },
  );
});

describe('text', () => {
  it('reads stdin', async () => {
    stdin(false).end('um Friday');
    await dictate('-m', 'writer');
    expect(output).toEqual(['Test.']);
    expect(writes()[0]!.body).toContain('um Friday');
    stdin(false).end('\n');
    await expect(dictate('-m', 'writer')).rejects.toThrow('The input is empty.');
  });

  it('translates, and rewrites with a title in --json', async () => {
    reply = () => says('Quand est la réunion ?');
    await dictate('-m', 'writer', '--translate', 'fr', '--selected', '--text', 'When is the meeting?');
    expect(output).toEqual(['Quand est la réunion ?']);
    expect(writes()[0]!.body).toContain('French');
    reply = () => ({ json: { status: 'completed', output_text: '{"title":"Thanks","content":"Thank you."}' } });
    await dictate('-m', 'writer', '--rewrite', '--text', 'Write a thank-you note', '--json');
    expect(JSON.parse(output[1]!)).toEqual({ title: 'Thanks', text: 'Thank you.', warnings: [] });
  });

  it('--rules replaces the built-in task prompt', async () => {
    const rules = fileURLToPath(new URL('./tsconfig.json', import.meta.url));
    await dictate('--print-prompt', '--translate', 'fr', '--text', 'Monday');
    await dictate('--print-prompt', '--translate', 'fr', '--text', 'Monday', '--rules', rules);
    const [builtIn, own] = output.map((line) => JSON.parse(line)[0].content as string);
    expect(builtIn).toContain('French');
    expect(own).toContain('compilerOptions');
    expect(own).not.toContain('French');
  });

  it('fails with the reason of the server, and prints nothing on stdout', async () => {
    const text = ['-m', 'writer', '--text', 'um Friday'];
    reply = () => ({ status: 401, json: { error: { message: 'Missing or invalid API key' } } });
    await expect(dictate(...text)).rejects.toThrow('Set MLX_SERVER_AUTH_TOKEN');
    reply = () => ({ status: 404, json: { error: { message: 'Model writer not found' } } });
    await expect(dictate(...text)).rejects.toThrow('mlx serve answered HTTP 404: Model writer not found');
    reply = () => ({ json: { status: 'incomplete', output_text: 'Fri' } });
    await expect(dictate(...text)).rejects.toThrow('cut before its end');
    expect(output).toEqual([]);
  });

  it('says how to start a server that is down', async () => {
    server.close();
    await once(server, 'close');
    for (const input of [['--text', 'um Friday'], SPEECH]) {
      await expect(dictate('-m', 'writer', ...input)).rejects.toThrow(
        `Nothing answers on port ${port}. Start the server first: mlx serve --port ${port}`,
      );
    }
  });
});

describe('the microphone', () => {
  it('an Enter pressed while the model loads does not end the recording', async () => {
    const terminal = stdin(true);
    mic.load = async () => {
      terminal.write('\n');
      await nextTurn();
    };
    const done = dictate('--mic', 'model', '-m', 'writer');
    await vi.waitFor(() => expect(errors).toEqual(['Listening on Fake microphone. Press Enter to finish.']));
    for (let turn = 0; turn < 5; turn++) await nextTurn();
    expect(mic.stopped).toBe(0);
    terminal.write('\n');
    await done;
    expect(mic).toMatchObject({ stopped: 1, disposed: 1 });
    expect(writes()[0]!.body).toContain('um from the mic');
    expect(output).toEqual(['Test.']);
  });

  it('keeps the words when the server is down', async () => {
    server.close();
    await once(server, 'close');
    const terminal = stdin(true);
    const done = dictate('--mic', 'model', '-m', 'writer', '--json');
    await vi.waitFor(() => expect(errors).toHaveLength(1));
    terminal.write('\n');
    await done;
    expect(JSON.parse(output[0]!)).toMatchObject({ text: 'um from the mic', warnings: [{ code: 'kept-original' }] });
    expect(errors[1]).toContain('Nothing answers on port');
    expect(process.exitCode).toBe(1);
  });

  it.each([['--raw'], ['--model', 'writer']])('prints the words of a transcript that was cut (%s)', async (...how) => {
    mic.cut = true;
    const terminal = stdin(true);
    const done = dictate('--mic', 'model', ...how);
    await vi.waitFor(() => expect(errors).toHaveLength(1));
    terminal.write('\n');
    await done;
    expect(output).toEqual(['um from the mic']);
    expect(errors[1]).toContain('the last words are missing');
    expect(process.exitCode).toBe(1);
    expect(mic.disposed).toBe(1);
  });

  it('says when sound was lost, and keeps the words', async () => {
    mic.droppedFrames = 480;
    const terminal = stdin(true);
    const done = dictate('--mic', 'model', '--raw', '--json');
    await vi.waitFor(() => expect(errors).toHaveLength(1));
    terminal.write('\n');
    await done;
    expect(errors[1]).toContain('words may be missing');
    expect(JSON.parse(output[0]!)).toMatchObject({ text: 'um from the mic' });
  });

  it('needs a terminal', async () => {
    stdin(false);
    await expect(dictate('--mic', 'model', '-m', 'writer')).rejects.toThrow('interactive terminal');
  });
});
