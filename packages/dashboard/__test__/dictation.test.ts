/** The voice input routes against a fake engine on 127.0.0.1: no model and no microphone. */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain } from '../src/api/dispatch.js';
import { until } from './helpers/chat-fake.js';
import {
  gate,
  startFakeEngine,
  type EngineAnswer,
  type EngineRequest,
  type FakeEngine,
} from './helpers/fake-engine.js';

const TOKEN = 'tok-VOICE-0123456789';
const MODELS = '/v1/models';
const SPEECH = '/v1/audio/transcriptions';
const WRITE = '/v1/responses';
/** Not a whole WAV header, so the host cannot measure it and sends it. In base64. */
const clip = (samples: number): string => {
  const wav = Buffer.alloc(44 + samples * 2);
  wav.write('RIFF');
  return wav.toString('base64');
};
const CLIP = { asr: 'speech', wav: clip(3) };
const WORDS = { task: 'transcribe', model: 'writer', text: 'um Monday', spoken: true };

let engine: FakeEngine;
let speech: () => EngineAnswer;
let write: (request: EngineRequest) => EngineAnswer;
let release: (() => void)[] = [];

const says = (text: string): EngineAnswer => ({
  json: { status: 'completed', output_text: `<output>${text}</output>` },
});
const refuses = (status: number, message: string, code?: string): EngineAnswer => ({
  status,
  json: { error: { message, code: code ?? null } },
});

beforeEach(async () => {
  speech = () => ({ json: { text: 'um Monday', finish_reason: 'stop' } });
  write = () => says('Monday.');
  engine = await startFakeEngine((request) => {
    if (request.path === MODELS) {
      return {
        json: {
          data: [
            { id: 'speech', task: 'asr', capabilities: { family: 'qwen3_asr' } },
            { id: 'cohere', task: 'asr', capabilities: { family: 'cohere_asr_v2' } },
            { id: 'voice', task: 'tts' },
            { id: 'writer' },
          ],
        },
      };
    }
    return request.path === SPEECH ? speech() : write(request);
  });
});

afterEach(async () => {
  for (const open of release) open();
  release = [];
  await engine.close();
});

function call(route: string, body?: unknown, options: { peer?: true; signal?: AbortSignal; ctx?: object } = {}) {
  const { ctx, ...input } = options;
  const context = {
    dictationEndpoint: async () => ({ url: engine.url, token: TOKEN, models: [{ name: 'writer' }] }),
    ...ctx,
  } as unknown as MainApiContext;
  const [method, pathname] = route.split(' ');
  return dispatchMain(context, { method, pathname, query: new URLSearchParams(), body, ...input });
}
const models = (options?: Parameters<typeof call>[2]) => call('GET /api/dictation/models', undefined, options);
const transcribe = (body: object = {}, options?: Parameters<typeof call>[2]) =>
  call('POST /api/dictation/transcribe', { ...CLIP, ...body }, options);
const clean = (body: object = {}, options?: Parameters<typeof call>[2]) =>
  call('POST /api/dictation', { ...WORDS, ...body }, options);

const calls = (path: string) => engine.requests.filter((request) => request.path === path);
/** The messages of the text model's call `at`. */
function prompt(at = 0): { system: string; user: string } {
  const { input } = JSON.parse(calls(WRITE)[at]!.body) as { input: { role: string; content: string }[] };
  return { system: input[0]!.content, user: input.at(-1)!.content };
}

describe('who may use it', () => {
  const ROUTES = [models, transcribe, clean] as const;
  const run = (route: (typeof ROUTES)[number], options: Parameters<typeof call>[2]) =>
    route === models ? models(options) : (route as typeof clean)({}, options);

  it('refuses a paired device on every route, before it reads the address of the engine', async () => {
    const dictationEndpoint = vi.fn();
    for (const route of ROUTES) {
      expect(await run(route, { peer: true, ctx: { dictationEndpoint } })).toMatchObject({
        status: 403,
        message: 'Voice input is not available from a connected device.',
      });
    }
    expect(dictationEndpoint).not.toHaveBeenCalled();
  });

  it('refuses the engine of another computer on every route', async () => {
    const dictationEndpoint = vi.fn();
    const remoteFeed = { current: () => ({ active: { mode: 'remote-engine' } }) };
    for (const route of ROUTES) {
      expect(await run(route, { ctx: { dictationEndpoint, remoteFeed } })).toMatchObject({ status: 403 });
    }
    expect(dictationEndpoint).not.toHaveBeenCalled();
  });

  it('refuses when the engine is changed while its address is read', async () => {
    let mode = 'local';
    const remoteFeed = { current: () => ({ active: { mode } }) };
    const dictationEndpoint = async () => {
      mode = 'remote-engine';
      return { url: engine.url, token: TOKEN, models: [{ name: 'writer' }] };
    };
    expect(await clean({}, { ctx: { dictationEndpoint, remoteFeed } })).toMatchObject({ status: 403 });
    expect(engine.requests).toHaveLength(0);
  });

  it('asks for the local engine when none runs', async () => {
    for (const route of ROUTES) {
      expect(await run(route, { ctx: { dictationEndpoint: async () => null } })).toMatchObject({
        status: 503,
        message: 'Start the local engine to use voice input.',
      });
    }
    expect(engine.requests).toHaveLength(0);
  });
});

describe('speech to words', () => {
  it('lists the speech models alone', async () => {
    expect(await models()).toMatchObject({ ok: true, body: { models: ['speech', 'cohere'] } });
  });

  it('sends the clip and the terms, writes a term for its alias, and shows the token to the engine alone', async () => {
    speech = () => ({ json: { text: ' um em el ex on Monday ', finish_reason: 'stop' } });
    const answer = await transcribe({ terms: 'MLX=em el ex\n\nPortato' });
    expect(answer).toMatchObject({ ok: true, body: { text: 'um MLX on Monday' } });
    expect(JSON.stringify(answer)).not.toContain(TOKEN);
    const [upload] = calls(SPEECH);
    expect(engine.requests.every(({ headers }) => headers['x-api-key'] === TOKEN)).toBe(true);
    expect(upload!.headers['content-type']).toContain('multipart/form-data; boundary=');
    expect(upload!.body).toContain('name="model"\r\n\r\nspeech\r\n');
    expect(upload!.body).toContain('name="prompt"\r\n\r\nMLX\r\nPortato\r\n');
    expect(upload!.body).toContain('RIFF');
    expect(calls(WRITE)).toHaveLength(0);
  });

  it('sends no prompt without terms, nor to a model that refuses one', async () => {
    expect(await transcribe()).toMatchObject({ ok: true });
    expect(await transcribe({ asr: 'cohere', terms: 'MLX=em el ex' })).toMatchObject({ ok: true });
    for (const { body } of calls(SPEECH)) expect(body).not.toContain('name="prompt"');
  });

  it('names the main language to the speech model and writes its words in that script', async () => {
    speech = () => ({ json: { text: '请把会议改到明天。', finish_reason: 'stop' } });
    expect(await transcribe({ mainLanguage: 'zh-Hant' })).toMatchObject({ body: { text: '請把會議改到明天。' } });
    expect(calls(SPEECH)[0]!.body).toContain('name="language"\r\n\r\nzh\r\n');
    expect(calls(SPEECH)[0]!.body).toContain('{"max_tokens":256}');
    await transcribe({ mainLanguage: 'en' });
    expect(calls(SPEECH)[1]!.body).not.toContain('name="language"');
  });

  it('takes a clip of two minutes, whole', async () => {
    expect(await transcribe({ wav: clip(120 * 16_000) })).toMatchObject({ ok: true });
    expect(Number(calls(SPEECH)[0]!.headers['content-length'])).toBeGreaterThan(120 * 16_000 * 2 + 44);
    expect(await transcribe({ wav: 'A'.repeat(5_200_001) })).toMatchObject({ status: 413 });
  });

  it.each([
    [{ text: '  ', finish_reason: 'stop' }, 'No speech was found. Try again.'],
    [
      { text: 'um Mon', finish_reason: 'length' },
      'The speech model stopped before the end. Try another one or a shorter clip.',
    ],
  ])('refuses %o, and lets the page try the clip again', async (json, message) => {
    speech = () => ({ json });
    const answer = await transcribe();
    expect(answer).toMatchObject({ status: 422, message });
    expect((answer as { reason?: string }).reason).toBeUndefined();
  });

  it('does not send a clip without speech', async () => {
    const silence = Buffer.from(clip(16_000), 'base64');
    silence.write('WAVEfmt ', 8);
    for (const [at, value] of [
      [16, 16],
      [20, 1],
      [22, 1],
      [24, 16_000],
      [34, 16],
    ]) {
      silence.writeUInt16LE(value!, at);
    }
    silence.write('data', 36);
    silence.writeUInt32LE(32_000, 40);
    expect(await transcribe({ wav: silence.toString('base64'), terms: 'MLX' })).toMatchObject({
      status: 422,
      message: 'No speech was found. Try again.',
      reason: 'silent-clip',
    });
    expect(calls(SPEECH)).toHaveLength(0);
  });

  it('refuses a missing clip or model before the upload', async () => {
    expect(await transcribe({ wav: '' })).toMatchObject({ status: 400 });
    expect(await transcribe({ asr: '' })).toMatchObject({ status: 400 });
    expect(await transcribe({ asr: 'voice' })).toMatchObject({
      status: 400,
      message: 'Choose an installed speech model.',
    });
    expect(calls(SPEECH)).toHaveLength(0);
  });
});

describe('words to text', () => {
  it('cleans the words with the chosen model and stores nothing', async () => {
    expect(await clean({ terms: 'MLX=em el ex' })).toMatchObject({
      ok: true,
      body: { text: 'Monday.', warnings: [] },
    });
    const sent = JSON.parse(calls(WRITE)[0]!.body) as Record<string, unknown>;
    expect(sent).toMatchObject({ model: 'writer', store: false, reasoning: { effort: 'none' }, temperature: 0 });
    expect(sent.max_output_tokens).toBeGreaterThanOrEqual(4096);
    expect(prompt().system).toContain('MLX (heard as: em el ex)');
    expect(prompt().user).toContain('um Monday');
  });

  it('uses the main language and the list setting of the page', async () => {
    const { composeDictation } = await import('@mlx-node/asr/dictation');
    await clean({ structure: true, mainLanguage: 'zh-Hans' });
    const input = { task: 'transcribe', text: 'um Monday', glossary: [], mainLanguage: 'zh-Hans' } as const;
    expect(prompt().system).toBe(composeDictation({ ...input, structure: true })[0]!.content);
    expect(prompt().system).not.toBe(composeDictation(input)[0]!.content);
  });

  it('answers 422 when the model does not translate', async () => {
    write = () => says('The report is due.');
    const body = { task: 'translate', targetLanguage: 'zh-Hans', text: 'The report is due.' };
    expect(await clean(body)).toMatchObject({
      status: 422,
      message: 'The model did not return a usable answer. Try again.',
    });
    expect(calls(WRITE)).toHaveLength(2);
  });

  it('adds the rules to the built-in prompt, and names no app without them', async () => {
    write = () => says('Lundi.');
    const translate = { task: 'translate', targetLanguage: 'fr' };
    await clean(translate);
    await clean({ ...translate, rules: 'Use the formal form.' });
    const [plain, ruled] = [prompt(0).system, prompt(1).system];
    expect(plain).not.toContain('Portato');
    expect(ruled).toContain('Portato');
    expect(ruled).toContain('Use the formal form.');
    for (const system of [plain, ruled]) expect(system).toContain('French');
    // Nothing of the built-in prompt went away for the rules.
    for (const line of plain.split('\n')) expect(ruled).toContain(line);
  });

  it('translates speech as speech, and written text as written text', async () => {
    write = () => says('Lundi.');
    for (const spoken of [true, false]) await clean({ task: 'translate', targetLanguage: 'fr', spoken });
    expect(prompt(0).system).not.toBe(prompt(1).system);
    const { composeDictation } = await import('@mlx-node/asr/dictation');
    const input = {
      task: 'translate',
      text: 'um Monday',
      targetLanguage: 'fr',
      mainLanguage: '',
      glossary: [],
    } as const;
    expect(prompt(0).system).toBe(composeDictation({ ...input, selected: false })[0]!.content);
    expect(prompt(1).system).toBe(composeDictation({ ...input, selected: true })[0]!.content);
  });

  it('cleans a spoken instruction first, and takes a typed one as it is', async () => {
    const rewrite = { task: 'rewrite', text: 'um shorter', selection: 'my draft' };
    const edited = { json: { status: 'completed', output_text: 'draft' } };
    write = (request) => (request.body.includes('my draft') ? edited : says('Make it shorter.'));
    expect(await clean({ ...rewrite, spoken: false })).toMatchObject({ body: { text: 'draft' } });
    expect(calls(WRITE)).toHaveLength(1);
    expect(prompt(0).user).toContain('um shorter');
    expect(await clean({ ...rewrite, spoken: true })).toMatchObject({ body: { text: 'draft' } });
    expect(calls(WRITE)).toHaveLength(3);
    expect(prompt(2).user).toContain('Make it shorter.');
    expect(prompt(2).user).toContain('my draft');
  });

  it('keeps the words of a part that failed, and fails when every part did', async () => {
    const sentence = 'We talked about the plan for the house and then we went on to the next point. ';
    const text = sentence.repeat(60);
    let at = 0;
    write = () => (at++ === 0 ? says('Cleaned.') : refuses(500, 'boom'));
    const answer = await clean({ text });
    expect(answer).toMatchObject({ ok: true, body: { warnings: ['kept-original'] } });
    expect((answer as { body: { text: string } }).body.text).toContain('Cleaned.');
    expect((answer as { body: { text: string } }).body.text).toContain('the next point.');
    expect(at).toBeGreaterThan(1);
    write = () => refuses(500, 'boom');
    expect(await clean({ text })).toMatchObject({ status: 503 });
  });

  it('refuses what it cannot do before it asks the engine', async () => {
    for (const body of [
      { task: 'sing' },
      { task: 'translate' },
      { model: '' },
      { model: 'missing' },
      { text: ' ' },
      { spoken: 'yes' },
      { rules: 7 },
    ]) {
      expect(await clean(body)).toMatchObject({ status: 400 });
    }
    expect(await clean({ text: 'x'.repeat(100_001) })).toMatchObject({ status: 413 });
    expect(engine.requests).toHaveLength(0);
  });
});

describe('when the engine does not do it', () => {
  const FAILED = 'The local engine could not do this. Check your models and try again.';

  it.each([
    [refuses(400, 'WAV contains no audio'), 400, 'WAV contains no audio'],
    [refuses(400, 'a\nstack'), 503, FAILED],
    [refuses(400, 'x'.repeat(301)), 503, FAILED],
    [refuses(400, `bad ${TOKEN}`), 503, FAILED],
    [refuses(400, 'context_length_exceeded: rendered prompt uses 9 tokens'), 413, 'This is too long for the model.'],
    [refuses(400, 'capacity_exhausted: could not allocate'), 503, 'There is not enough free memory for this model.'],
    [refuses(401, 'Missing or invalid API key'), 503, 'The local engine refused this app.'],
    [refuses(429, 'queue is full'), 503, 'The local engine is busy. Try again in a moment.'],
    [refuses(503, 'shutting down'), 503, 'The local engine is busy. Try again in a moment.'],
    [refuses(500, 'panicked at src/model.rs'), 503, FAILED],
    [{ json: [] }, 503, FAILED],
    [{ drop: true }, 503, 'The local engine did not answer. Start it and try again.'],
  ])('answer %#', async (answer, status, message) => {
    speech = write = () => answer;
    for (const reply of [await transcribe(), await clean()]) {
      expect(reply).toMatchObject({ ok: false, status });
      expect((reply as { message: string }).message).toContain(message);
    }
  });

  it('says that nothing answers at the address of an engine that went away', async () => {
    const { url } = engine;
    await engine.close();
    const ctx = { dictationEndpoint: async () => ({ url, token: TOKEN, models: [{ name: 'writer' }] }) };
    for (const reply of [await models({ ctx }), await transcribe({}, { ctx }), await clean({}, { ctx })]) {
      expect(reply).toMatchObject({
        status: 503,
        message: 'The local engine did not answer. Start it and try again.',
      });
    }
  });

  it('waits for a slow model as long as it takes', async () => {
    const hold = gate();
    const arrived = gate();
    release.push(hold.open);
    write = () => {
      arrived.open();
      return { until: hold.promise, ...says('Monday.') };
    };
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      const pending = clean();
      await arrived.promise;
      await vi.advanceTimersByTimeAsync(24 * 60 * 60_000);
      hold.open();
      expect(await pending).toMatchObject({ ok: true, body: { text: 'Monday.' } });
    } finally {
      vi.useRealTimers();
    }
  });

  it('says that nothing is left of a clip of fillers', async () => {
    write = () => says('');
    expect(await clean({ text: 'um' })).toMatchObject({
      status: 422,
      message: 'No words are left after the clean-up. Try again.',
    });
  });

  it('says that an answer was cut, and shows no half of it', async () => {
    write = () => ({ json: { status: 'incomplete', output_text: 'Mon' } });
    expect(await clean()).toMatchObject({
      status: 422,
      message: 'The answer was cut before its end. Try a shorter text.',
    });
  });

  it.each([
    ['transcribe', transcribe, SPEECH],
    ['clean', clean, WRITE],
  ] as const)('an abort of %s closes the call to the engine at once', async (_name, run, path) => {
    const hold = gate();
    release.push(hold.open);
    speech = write = () => ({ until: hold.promise, json: {} });
    const abort = new AbortController();
    const pending = run({}, { signal: abort.signal });
    await until(() => calls(path).length === 1);
    abort.abort();
    expect(await pending).toMatchObject({ ok: false, reason: 'aborted', message: 'Voice input was cancelled.' });
    await until(() => calls(path)[0]!.closedEarly);
    expect(calls(path)).toHaveLength(1);
  });
});
