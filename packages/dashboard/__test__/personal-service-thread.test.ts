/** The one conversation: which session a message goes to, what a new one takes over, and what its tools may do. */

import { describe, expect, it } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { ApiError } from '../src/api/errors.js';
import { readHead } from '../src/chat/personal/result-text.js';
import type { SaidRow } from '../src/personal/ports.js';
import { aboutOf } from '../src/personal/service/parts.js';
import { news, settle } from './helpers/personal-fakes.js';
import { pushed, testService, type TestService } from './helpers/personal-service.js';
import { HOUR, jobInput, MINUTE, monitor, START } from './helpers/personal-store.js';

const at = (hour: number, minute = 0, day = 0): number => Date.UTC(2026, 11, 22 + day, hour - 1, minute);

/** Why each session began, the oldest first. */
const reasons = (test: TestService): string[] =>
  test.service
    .thread()
    .parts.map((part) => part.why)
    .reverse();

describe('which session a message goes to', () => {
  it('starts a new one after four in the morning, but not in the middle of a talk', async () => {
    const test = await testService();
    await test.talk('Good morning');
    await test.at(at(23, 50));
    await test.talk('Still here');
    await test.at(at(3, 50, 1));
    await test.talk('Cannot sleep');
    await test.at(at(4, 20, 1));
    await test.talk('And still not');
    expect(reasons(test)).toEqual(['first']);
    await test.at(at(9, 0, 2));
    await test.talk('Good morning');
    expect(reasons(test)).toEqual(['first', 'day']);
    expect(test.thread.calls).toEqual(['create thread-1', 'create thread-2', 'close thread-1']);
  });

  it('starts a new one when the old one is nearly full, or half full after a pause', async () => {
    const test = await testService();
    await test.talk('One');
    test.thread.last.used = { used: 40_000, window: 65_536 };
    await test.talk('Two');
    expect(reasons(test)).toEqual(['first']);
    await test.after(11 * MINUTE);
    await test.talk('Three');
    expect(reasons(test)).toEqual(['first', 'full']);
    test.thread.last.used = { used: 49_200, window: 65_536 };
    await test.talk('Four');
    expect(reasons(test)).toEqual(['first', 'full', 'full']);
  });

  it('starts a new one when web search is switched on or off', async () => {
    const test = await testService();
    await test.talk('Hello');
    test.world.web = null;
    await test.talk('And now?');
    expect(reasons(test)).toEqual(['first', 'web']);
    await test.talk('And now?');
    expect(test.thread.sessions.size).toBe(2);
  });

  it('starts a new one without a note that the user forgot, when the old one had read it', async () => {
    const test = await testService();
    const nuts = test.service.addNote({ kind: 'person', text: 'Lena is allergic to nuts.' });
    await test.talk('Hello');
    // Made after the start, so the next message names it.
    const cats = test.service.addNote({ kind: 'fact', text: 'Has two cats.' });
    const chess = test.service.forgetNote(test.service.addNote({ kind: 'fact', text: 'Plays chess.' }).id);
    expect(chess.op).toBe('forget');
    await test.talk('What do you know?');
    expect(reasons(test)).toEqual(['first']);
    expect(test.thread.note).toContain('Has two cats.');

    const change = test.service.forgetNote(cats.id);
    test.service.undoChange(change.id);
    await test.talk('And now?');
    expect(reasons(test)).toEqual(['first']);

    test.service.forgetNote(cats.id);
    await test.talk('And now?');
    expect(reasons(test)).toEqual(['first', 'forgot']);
    expect(test.thread.note).not.toContain('cats');

    test.service.patchNote(nuts.id, { text: 'Lena is allergic to milk.' });
    await test.talk('What can Lena eat?');
    expect(reasons(test)).toEqual(['first', 'forgot', 'forgot']);
    expect(test.thread.note).toContain('allergic to milk');
  });

  it('knows after a restart which notes a search had shown', async () => {
    const test = await testService();
    await test.talk('Hello');
    const cats = test.service.addNote({ kind: 'fact', text: 'Has two cats.' });
    await test.restart();
    await test.say('Do I have pets?');
    expect(await test.thread.tool('memory_search', { query: 'cats' })).toContain('Has two cats.');
    await test.thread.answer('Two cats.');
    await test.restart();
    test.service.forgetNote(cats.id);
    await test.talk('And now?');
    expect(reasons(test)).toEqual(['first', 'forgot']);
  });

  it('is one session for two first messages at once, and the second waits in it', async () => {
    const test = await testService();
    let go = (): void => undefined;
    test.thread.gate = new Promise((resolve) => (go = resolve));
    const one = test.say('One');
    const two = test.say('Two');
    await settle();
    expect(test.service.state().conversationId).toBeNull();
    go();
    expect(await one).toEqual({ conversationId: 'thread-1', reply: { turnId: 't1' } });
    expect(await two).toEqual({ conversationId: 'thread-1', reply: { queued: 'q1' } });
    // A message that waits goes to the session it was typed in, also on the next day.
    await test.at(at(9, 0, 1));
    await test.say('Three');
    await test.thread.answer('One, then.');
    await test.thread.answer('Two, then.');
    expect(test.thread.last.sent.map(({ prompt }) => prompt.text)).toEqual(['One', 'Two', 'Three']);
    expect(reasons(test)).toEqual(['first']);
  });

  it('keeps the old session when a new one cannot be made', async () => {
    const test = await testService();
    await test.talk('Hello');
    await test.at(at(9, 0, 1));
    test.thread.failure = ApiError.unavailable('The engine is stopped.');
    await expect(test.say('Good morning')).rejects.toThrow('The engine is stopped.');
    expect(test.service.state().conversationId).toBe('thread-1');
    expect(test.thread.calls).not.toContain('close thread-1');
    await test.talk('Good morning');
    expect(reasons(test)).toEqual(['first', 'day']);
    expect(test.service.search('good morning').hits).toHaveLength(1);
  });

  it('goes on in a new session when the files of the old one are gone', async () => {
    const test = await testService();
    await test.talk('My flight is on Friday');
    test.thread.sessions.clear();
    await test.talk('When is my flight?');
    expect(reasons(test)).toEqual(['first', 'full']);
    expect(test.thread.note).toContain('My flight is on Friday');
  });

  it('does not show a session that ended before its first message', async () => {
    const test = await testService();
    await test.talk('Hello');
    await test.at(at(9, 0, 1));
    const prompt = test.thread.prompt.bind(test.thread);
    test.thread.prompt = () => Promise.reject(ApiError.unavailable('The engine is stopped.'));
    await expect(test.say('Good morning')).rejects.toThrow('The engine is stopped.');
    test.thread.prompt = prompt;
    await test.restart();
    await test.talk('Good morning');
    expect(reasons(test)).toEqual(['first', 'day']);
  });

  it('leaves no session behind when Personal goes off while it is made', async () => {
    const test = await testService();
    let go = (): void => undefined;
    test.thread.gate = new Promise((resolve) => (go = resolve));
    const sent = test.say('Hello').catch((error: unknown) => error);
    await settle();
    const off = test.service.power(false);
    go();
    expect(await sent).toBeInstanceOf(ApiError);
    await off;
    expect(test.thread.sessions.size).toBe(0);
    await test.service.power(true);
    expect(test.service.thread().parts).toEqual([]);
  });
});

describe('what a new session takes over', () => {
  it('gets the last words, the addresses and the names of the files that are closed now', async () => {
    const test = await testService();
    await test.say('Read https://shop.example/5090 and this', {
      attachments: [{ kind: 'file', name: 'offer.txt', text: 'An offer.' }],
    });
    await test.thread.answer('It costs 1,799 euros.');
    await test.at(at(9, 0, 1));
    await test.talk('Is it cheaper now?');
    expect(test.thread.last.created.addresses).toContain('https://shop.example/5090');
    expect(test.service.thread().parts[0]).toMatchObject({ why: 'day', closedFiles: ['offer.txt'] });
    expect(test.thread.note).toContain('It costs 1,799 euros.');
    expect(test.thread.note).toContain('offer.txt');
    // Only the part right after it says so.
    await test.at(at(9, 0, 2));
    await test.talk('And now?');
    expect(test.service.thread().parts[0]!.closedFiles).toEqual([]);
  });

  it('hands nothing over of a part that the user deleted', async () => {
    const test = await testService();
    await test.talk('My code is 991122');
    expect(await test.say('Wait').then(() => test.service.deletePart('thread-1').catch((error) => error.reason))).toBe(
      'conversation-busy',
    );
    await test.thread.answer('Yes?');
    await test.service.deletePart('thread-1');
    expect(test.thread.sessions.size).toBe(0);
    expect(test.service.search('991122').hits).toEqual([]);
    await expect(test.service.threadPart('thread-1')).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    await test.talk('Hello');
    expect(test.thread.note).not.toContain('991122');
  });
});

describe('an answer that only promised', () => {
  it('says so to the user and to the agent, until something is set', async () => {
    const test = await testService();
    await test.talk('Remind me at 5 to call the school', 'I will remind you at 5.');
    expect(test.service.state().notSet).toEqual({
      sessionId: 'thread-1',
      text: 'Remind me at 5 to call the school',
      at: START,
    });
    await test.say('Did you set it?');
    expect(test.thread.note).toContain('Your last answer set nothing.');
    expect(test.service.state().notSet).toBeNull();
    await test.thread.answer('No.');
    expect(test.service.state().notSet).toBeNull();

    await test.talk('Remind me at 6 then', 'I will.');
    await test.service.addJob(
      jobInput({ kind: 'reminder', title: 'School', task: '', reads: 'nothing', plan: { type: 'once', at: at(18) } }),
    );
    expect(test.service.state().notSet).toBeNull();
  });

  it('says nothing after a stop, and nothing when the memory writer made the note', async () => {
    const test = await testService({ start: { learn: true } });
    await test.say('Remind me at 5');
    await test.thread.answer('I', 'interrupted');
    expect(test.service.state().notSet).toBeNull();
    await test.talk('Remember that I have two cats', 'I will remember it.');
    expect(test.service.state().notSet).not.toBeNull();
    const note = { op: 'add', id: '', kind: 'fact', text: 'Has two cats.', quote: 'I have two cats', message: '2' };
    test.answers.push(JSON.stringify({ notes: [{ ...note, expires: '' }] }));
    await test.after(2 * MINUTE);
    expect(test.service.notes({}).notes).toMatchObject([{ text: expect.stringContaining('two cats'), by: 'writer' }]);
    expect(test.service.state().notSet).toBeNull();
  });
});

describe('what may leave the computer', () => {
  it('refuses a web call with the words of a note, unless the user typed them here, also after a restart', async () => {
    const test = await testService();
    test.service.addNote({ kind: 'person', text: 'Lena Brandt is allergic to peanuts and walnuts.' });
    await test.talk('My order is 48213377, is it there yet?');
    const search = (value: string): string | null =>
      test.service.agent.refuseWeb({ sessionId: 'thread-1', tool: 'web_search', value });
    expect(search('food for lena brandt is allergic to peanuts')).not.toBeNull();
    expect(search('order 99887766')).not.toBeNull();
    expect(search('order 48213377')).toBeNull();
    await test.restart();
    expect(search('order 48213377')).toBeNull();
    expect(search('order 99887766')).not.toBeNull();
    // A session that ended reads no web page.
    await test.at(at(9, 0, 1));
    await test.talk('Hello');
    expect(search('weather in berlin')).not.toBeNull();
  });

  it('counts no pasted words as typed', async () => {
    const test = await testService();
    const pasted = 'Search for invoice 77665544 now';
    await test.say(`What is this? ${pasted}`, { pasted: [pasted] });
    const { agent } = test.service;
    expect(agent.refuseWeb({ sessionId: 'thread-1', tool: 'web_search', value: 'invoice 77665544' })).not.toBeNull();
  });

  it('gives no note to an engine on another computer until the user allows it', async () => {
    const test = await testService();
    test.service.addNote({ kind: 'person', text: 'Lena is allergic to nuts.' });
    await test.talk('Hello');
    expect(test.thread.note).toContain('allergic to nuts');
    test.world.elsewhere = true;
    // The first session holds the note, so it does not go there.
    await test.say('And now?');
    expect(test.thread.sessions.size).toBe(2);
    expect(test.thread.note).not.toContain('allergic');
    expect(readHead(await test.thread.tool('memory_search', { query: 'Lena' }))).toMatchObject({ code: 'notes-stay' });
    await test.thread.answer('Fine.');
    expect(test.service.state().engineElsewhere).toEqual({ allowed: false });
    test.service.setSettings({ notesElsewhere: true });
    await test.say('And now?');
    expect(await test.thread.tool('memory_search', { query: 'Lena' })).toContain('allergic to nuts');
    expect(test.thread.sessions.size).toBe(2);
  });
});

describe('a part of the thread', () => {
  it('has the messages that came until the next part began, and what each message was about', async () => {
    const test = await testService();
    const { service } = test;
    test.checker.answer = (_target, seen) =>
      seen === null ? { type: 'first', seen: '1799', title: null, now: news('1799') } : { type: 'same', seen };
    const price = await service.addJob(monitor({ title: 'GPU price', reads: 'nothing' }));
    await test.talk('Hello');
    await test.after(MINUTE);
    await test.talk('Why this one?', 'You asked for it.');
    await test.say('And this?', { about: `job:${price.id}` });
    await test.thread.answer('It is a monitor.');
    await service.addJob(
      jobInput({ kind: 'reminder', title: 'Tea', task: '', reads: 'nothing', plan: { type: 'once', at: at(9) } }),
    );
    await test.at(at(9));
    await test.at(at(9, 0, 1));
    await test.talk('Good morning');
    const first = await service.threadPart('thread-1');
    expect(first.about).toEqual({ '2': 'GPU price' });
    expect(first.messages.map((message) => message.kind).sort()).toEqual(['hello', 'reminder']);
    expect((await service.threadPart('thread-2')).messages).toEqual([]);
    expect(service.search('monitor').hits).toMatchObject([{ sessionId: 'thread-1' }]);
    test.thread.sessions.clear();
    expect((await service.threadPart('thread-1')).entries).toEqual([]);
  });

  const row = (time: number, about: string | null = null): SaidRow =>
    ({ seq: time, sessionId: 's', who: 'user', at: time, text: 'x', about }) as SaidRow;
  const entry = (ts: number, more: object = {}): TranscriptEntry =>
    ({ kind: 'user', ts, text: 'x', ...more }) as TranscriptEntry;

  it('finds what a message is about also when an earlier one never reached the files', () => {
    const said = [row(10_000, 'A'), row(20_000, 'B'), row(30_000)];
    // The turn of the second message failed before the agent kept it.
    expect(aboutOf(said, [entry(10_100), entry(30_100)])).toEqual({ '0': 'A' });
    expect(aboutOf(said, [entry(10_100), entry(15_000, { continued: true }), entry(20_050)])).toEqual({
      '0': 'A',
      '1': 'B',
    });
    // Old transcripts have no times, and the newest message is not in the files yet.
    expect(aboutOf(said, [entry(0)])).toEqual({ '0': 'A', '1': 'B' });
    // Two within a second.
    expect(aboutOf([row(10_000), row(10_900, 'B')], [entry(10_050), entry(10_950)])).toEqual({ '1': 'B' });
  });
});

describe('the user and the runs', () => {
  it('makes room for the user only when the engine has one lane', async () => {
    const test = await testService();
    const start = async (): Promise<string> => {
      const job = await test.service.addJob(jobInput({ reads: 'nothing' }));
      test.service.runJob(job.id);
      await test.after(MINUTE);
      return job.id;
    };
    const first = await start();
    await test.say('Hello');
    await settle();
    expect(test.service.state().now.running).toMatchObject({ jobId: first });
    await test.thread.answer('Hello.');
    test.world.engine.answers[0]!.maxConcurrent = 1;
    await test.say('Hello again');
    await settle();
    expect(test.service.state().now).toMatchObject({ running: null, waiting: { count: 1, why: 'busy' } });
    await test.thread.answer('Hello.');
    await test.after(MINUTE);
    expect(test.service.state().now.running).toMatchObject({ jobId: first });
    await pushed();
    expect(test.states.at(-1)!.now.running).toMatchObject({ jobId: first });
  });

  it('is not held up by a message that a stop left in the queue', async () => {
    const test = await testService();
    const job = await test.service.addJob(jobInput({ reads: 'nothing' }));
    await test.say('One');
    await test.say('Two');
    test.service.runJob(job.id);
    await test.after(MINUTE);
    expect(test.runs.runs).toHaveLength(0);
    await test.thread.answer('', 'cancelled');
    expect(test.thread.busy('thread-1')).toBe(true);
    await test.after(MINUTE);
    expect(test.runs.runs).toHaveLength(1);
    // It can be deleted with its queue.
    await test.service.deletePart('thread-1');
    expect(test.thread.sessions.size).toBe(0);
  });

  it('starts nothing while the user types', async () => {
    const test = await testService();
    test.service.typing();
    const job = await test.service.addJob(jobInput({ reads: 'nothing' }));
    test.service.runJob(job.id);
    await settle();
    expect(test.runs.runs).toHaveLength(0);
    await test.after(HOUR);
    expect(test.runs.runs).toHaveLength(1);
  });
});
