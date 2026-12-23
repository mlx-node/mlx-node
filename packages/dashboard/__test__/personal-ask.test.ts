/** The app's own questions to the model: what goes over the wire, one at a time, the second try, and who may end one. */

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { createMessage, type MessageAnswer, type MessageRefusal, sendMessage } from '../src/chat/agent/select-model.js';
import { AskAgain, askWithLess, LocalAsker, type AskerDeps, SIDE_CALL_MODEL } from '../src/personal/ask-json.js';
import type { AskGate } from '../src/personal/engine-gate.js';
import { charsFor, clipTokens, firstJsonObject, tokensOf } from '../src/personal/json-text.js';
import type { AskInput, AskResult } from '../src/personal/ports.js';
import { type EngineAnswer, type FakeEngine, startFakeEngine } from './helpers/fake-engine.js';

const FREE: AskGate = {
  free: true,
  url: 'http://127.0.0.1:1',
  token: 'secret',
  modelId: 'qwen3.6-27b',
  loads: false,
  window: 32_768,
};

interface Sent {
  payload: {
    model: string;
    max_tokens: number;
    temperature: number;
    stream: boolean;
    thinking: unknown;
    system: string;
    messages: Array<{ role: string; content: string }>;
  };
  maxMs: number;
  session: string;
}

const said = (text: string, stopReason = 'end_turn'): MessageAnswer =>
  ({ text, stopReason, outputTokens: 5 }) as MessageAnswer;

function asker(answers: Array<MessageAnswer | MessageRefusal | Promise<MessageAnswer>>, gate: AskGate = FREE) {
  const sent: Sent[] = [];
  const own = new Set<string>();
  const deps: AskerDeps = {
    own,
    gate: async () => gate,
    send: async (_target, payload, { maxMs, signal, session }) => {
      sent.push({ payload: JSON.parse(payload) as Sent['payload'], maxMs, session });
      expect(own.has(session)).toBe(true);
      const next = answers.shift() ?? 'socket';
      const ended = new Promise<'aborted'>((resolve) => signal.addEventListener('abort', () => resolve('aborted')));
      return Promise.race([next, ended]);
    },
  };
  return { asker: new LocalAsker(deps), sent, own, deps };
}

const question = (over: Partial<AskInput<string>> = {}): AskInput<string> => ({
  need: 'quiet',
  system: 'Answer with JSON.',
  user: 'What is the word?',
  maxTokens: 100,
  read: (raw) => (typeof raw.word === 'string' ? raw.word : null),
  ...over,
});

describe('firstJsonObject', () => {
  it('finds the object in a fence, after a sentence and before one', () => {
    expect(firstJsonObject('```json\n{"a": 1}\n```')).toEqual({ a: 1 });
    expect(firstJsonObject('Here you go: {"a": {"b": "}"}} Anything else?')).toEqual({ a: { b: '}' } });
    expect(firstJsonObject('{notes} are: {"a": "say \\"hi\\" {"}')).toEqual({ a: 'say "hi" {' });
  });

  it('is null for a list, a cut object, a word and a wall of braces', () => {
    for (const text of ['', '[1, 2]', 'none', '{"a": 1', '{'.repeat(200_000)]) expect(firstJsonObject(text)).toBeNull();
  });
});

describe('the count of tokens', () => {
  it('gives Chinese text fewer characters than English text', () => {
    const chinese = '我对坚果过敏'.repeat(100);
    const english = 'I am allergic to nuts. '.repeat(100);
    expect(charsFor(100, chinese)).toBeLessThan(charsFor(100, english) / 2);
    expect(charsFor(0, english)).toBe(0);
    expect(charsFor(-5, english)).toBe(0);
  });

  it('cuts to the budget and never inside an emoji', () => {
    for (const text of ['我对坚果过敏'.repeat(50), 'some words '.repeat(50), '🙂'.repeat(50)]) {
      const cut = clipTokens(text, 20);
      expect(tokensOf(cut)).toBeLessThanOrEqual(20);
      expect(cut.endsWith('…')).toBe(true);
      expect(cut.isWellFormed()).toBe(true);
    }
    expect(clipTokens('short', 20)).toBe('short');
  });
});

describe('LocalAsker', () => {
  it('asks the model in memory, without its name, without thinking and at temperature 0', async () => {
    const { asker: ask, sent } = asker([said('{"word":"tea"}')]);
    expect(await ask.ask(question())).toEqual({ ok: true, value: 'tea', model: 'qwen3.6-27b' });
    expect(sent[0].payload).toMatchObject({
      model: SIDE_CALL_MODEL,
      temperature: 0,
      stream: false,
      thinking: { type: 'disabled' },
      system: 'Answer with JSON.',
      messages: [{ role: 'user', content: 'What is the word?' }],
    });
    expect(sent[0].payload.max_tokens).toBeGreaterThan(100);
  });

  it('names the model and waits for longer only when the question has to load it', async () => {
    const { asker: ask, sent } = asker([said('{"word":"tea"}')], { ...FREE, loads: true } as AskGate);
    await ask.ask(question({ mayLoad: true, maxMs: 1_000 }));
    expect(sent[0].payload.model).toBe('qwen3.6-27b');
    expect(sent[0].maxMs).toBeGreaterThan(600_000);
  });

  it('asks once more with what was wrong, then gives up', async () => {
    const good = asker([said('The word is tea.'), said('{"word":"tea"}')]);
    expect(await good.asker.ask(question())).toMatchObject({ ok: true, value: 'tea' });
    expect(good.sent[1].payload.messages.map((row) => row.role)).toEqual(['user', 'assistant', 'user']);
    expect(good.sent[1].payload.messages[1].content).toBe('The word is tea.');

    const bad = asker([said('{"other":1}'), said('')]);
    expect(await bad.asker.ask(question())).toEqual({ ok: false, why: 'not-json' });
    expect(bad.sent).toHaveLength(2);
  });

  it('does not take the start of a cut answer', async () => {
    const { asker: ask, sent } = asker([said('{"word":"tea"} and', 'max_tokens')]);
    expect(await ask.ask(question())).toEqual({ ok: false, why: 'cut-off' });
    expect(sent).toHaveLength(1);
  });

  it('says why there is no answer', async () => {
    const cases: Array<[MessageAnswer | MessageRefusal, AskResult<string>]> = [
      [{ status: 400 }, { ok: false, why: 'too-long' }],
      [{ status: 500 }, { ok: false, why: 'engine' }],
      ['busy', { ok: false, why: 'busy' }],
      ['timeout', { ok: false, why: 'timeout' }],
      ['auth', { ok: false, why: 'engine' }],
      ['socket', { ok: false, why: 'engine' }],
    ];
    for (const [answer, result] of cases) expect(await asker([answer]).asker.ask(question())).toEqual(result);
  });

  it('sends nothing when the gate is shut or the text does not fit the window', async () => {
    const shut = asker([], { free: false, why: 'busy' });
    expect(await shut.asker.ask(question())).toEqual({ ok: false, why: 'not-free' });
    const small = asker([], { ...FREE, window: 4_096 } as AskGate);
    expect(await small.asker.ask(question({ user: 'word '.repeat(3_000) }))).toEqual({ ok: false, why: 'too-long' });
    expect([...shut.sent, ...small.sent]).toEqual([]);
  });

  it('asks one question at a time, and a failed one does not hold up the next', async () => {
    let release: (answer: MessageAnswer) => void = () => undefined;
    const first = new Promise<MessageAnswer>((resolve) => (release = resolve));
    const { asker: ask, sent } = asker([first, said('{"word":"two"}')]);
    const one = ask.ask(
      question({
        read: () => {
          throw new Error('broken reader');
        },
      }),
    );
    const two = ask.ask(question());
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(sent).toHaveLength(1);
    expect(ask.isAsking()).toBe(true);
    release(said('{"word":"one"}'));
    expect(await one).toEqual({ ok: false, why: 'engine' });
    expect(await two).toMatchObject({ ok: true, value: 'two' });
    expect(ask.isAsking()).toBe(false);
  });

  it('ends the running question when the user types, also while the gate still looks', async () => {
    const running = asker([new Promise<MessageAnswer>(() => undefined), said('{"word":"next"}')]);
    const one = running.asker.ask(question());
    const two = running.asker.ask(question());
    await new Promise((resolve) => setTimeout(resolve, 5));
    running.asker.yieldToUser();
    expect(await one).toEqual({ ok: false, why: 'yielded' });
    expect(await two).toMatchObject({ ok: true, value: 'next' });

    let open: (gate: AskGate) => void = () => undefined;
    const looking = asker([said('{"word":"late"}')]);
    looking.deps.gate = () => new Promise((resolve) => (open = resolve));
    const late = looking.asker.ask(question());
    await new Promise((resolve) => setTimeout(resolve, 5));
    looking.asker.yieldToUser();
    open(FREE);
    expect(await late).toEqual({ ok: false, why: 'yielded' });
    expect(looking.sent).toEqual([]);
  });

  it('stops with nothing left, drops the waiting ones and works again after it', async () => {
    const { asker: ask, sent } = asker([new Promise<MessageAnswer>(() => undefined), said('{"word":"again"}')]);
    const one = ask.ask(question());
    const two = ask.ask(question());
    await new Promise((resolve) => setTimeout(resolve, 5));
    await ask.stop();
    expect(await Promise.all([one, two])).toEqual([
      { ok: false, why: 'closed' },
      { ok: false, why: 'closed' },
    ]);
    expect(sent).toHaveLength(1);
    expect(await ask.ask(question())).toMatchObject({ ok: true, value: 'again' });
  });

  it('ends with the signal of its caller', async () => {
    const stop = new AbortController();
    const { asker: ask } = asker([new Promise<MessageAnswer>(() => undefined)]);
    const one = ask.ask(question({ signal: stop.signal }));
    await new Promise((resolve) => setTimeout(resolve, 5));
    stop.abort();
    expect(await one).toEqual({ ok: false, why: 'closed' });
    expect(await ask.ask(question({ signal: stop.signal }))).toEqual({ ok: false, why: 'closed' });
  });
});

describe('askWithLess', () => {
  it('halves the text while it is too long, and stops at any other end', async () => {
    const shares: number[] = [];
    const make = (share: number): AskInput<string> => {
      shares.push(share);
      return question();
    };
    const fits = asker([{ status: 400 }, said('{"word":"tea"}')]);
    expect(await askWithLess(fits.asker, make)).toMatchObject({ ok: true, value: 'tea' });
    expect(shares).toEqual([1, 0.5]);
    const never = asker([{ status: 400 }, { status: 400 }, { status: 400 }]);
    expect(await askWithLess(never.asker, make)).toEqual({ ok: false, why: 'too-long' });
    expect(await askWithLess(asker(['busy']).asker, make)).toEqual({ ok: false, why: 'busy' });
    expect(shares).toHaveLength(6);
  });
});

describe('AskAgain', () => {
  it('waits longer each time and never gives up because the engine was busy', () => {
    const again = new AskAgain();
    let now = 0;
    for (let i = 0; i < 20; i++) {
      expect(again.failed('a', 'yielded', now)).toBe('later');
      expect(again.mayAsk('a', now + 1_000)).toBe(false);
      now += 300_000;
      expect(again.mayAsk('a', now)).toBe(true);
    }
  });

  it('gives up on a text after two bad answers, and starts anew with another text', () => {
    const again = new AskAgain();
    expect(again.failed('a', 'not-json', 0)).toBe('later');
    expect(again.mayAsk('b', 0)).toBe(true);
    expect(again.failed('a', 'cut-off', 60_000)).toBe('give-up');
    expect(again.failed('b', 'not-json', 60_000)).toBe('later');
  });

  it('does not wait for a clock that was set back', () => {
    const again = new AskAgain();
    again.failed('a', 'busy', 10_000_000);
    expect(again.mayAsk('a', 0)).toBe(true);
  });
});

describe('over a socket', () => {
  let engine: FakeEngine | null = null;
  afterEach(async () => {
    await engine?.close();
    engine = null;
  });

  const answer = (text: string): EngineAnswer => ({
    json: {
      type: 'message',
      role: 'assistant',
      content: [{ type: 'text', text }],
      stop_reason: 'end_turn',
      usage: { output_tokens: 3 },
    },
  });

  function over(url: string): { asker: LocalAsker; own: Set<string> } {
    const own = new Set<string>();
    return { asker: new LocalAsker({ own, gate: async () => ({ ...FREE, url }) as AskGate, send: sendMessage }), own };
  }

  it('names its request, so that the gate knows it', async () => {
    engine = await startFakeEngine(() => answer('{"word":"tea"}'));
    const { asker: ask, own } = over(engine.url);
    expect(await ask.ask(question())).toMatchObject({ ok: true, value: 'tea' });
    const [request] = engine.requests;
    expect(request.path).toBe('/v1/messages');
    expect(own.has(request.headers['x-grok-session-id'])).toBe(true);
  });

  it('closes the socket when the user types: the engine stops there', async () => {
    engine = await startFakeEngine(() => ({ until: new Promise(() => undefined) }));
    const { asker: ask } = over(engine.url);
    const one = ask.ask(question());
    await expect.poll(() => engine?.requests.length).toBe(1);
    ask.yieldToUser();
    expect(await one).toEqual({ ok: false, why: 'yielded' });
    await expect.poll(() => engine?.requests[0].closedEarly).toBe(true);
  });

  it('tells a text that does not fit from an engine that failed; the model check still hears one word for both', async () => {
    engine = await startFakeEngine(() => ({ status: 400, json: { error: 'too long' } }));
    const target = { url: engine.url, token: 't' };
    expect(await sendMessage(target, '{}', { maxMs: 5_000 })).toEqual({ status: 400 });
    expect(await createMessage(target, '{}', { maxMs: 5_000 })).toBe('failed');
    expect(engine.requests[1].headers['x-grok-session-id']).toBeUndefined();
  });
});
