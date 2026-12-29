/** Personal as a whole: a day with it, the switches, the store's problems, and what stops in which order. */

import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { askPersonal } from '../src/chat/personal/broker-client.js';
import { readHead } from '../src/chat/personal/result-text.js';
import { openPersonalStore } from '../src/personal/store/open.js';
import type { JobInput, PersonalJob } from '../src/personal/types.js';
import { news, settle, told } from './helpers/personal-fakes.js';
import { FIRST_RUN, HERE, pushed, testService, type TestService } from './helpers/personal-service.js';
import { DAY, HOUR, jobInput, MINUTE, monitor, newJob, START, tempDir } from './helpers/personal-store.js';

/** A time of Tuesday 22 December in Berlin; `day` 1 is Wednesday. */
const at = (hour: number, minute = 0, day = 0): number => Date.UTC(2026, 11, 22 + day, hour - 1, minute);

const reminder = (title: string, when: number): JobInput =>
  jobInput({ kind: 'reminder', title, task: '', reads: 'nothing', plan: { type: 'once', at: when } });

const filesOf = (dir: string): string[] => readdirSync(dir).sort();

const idIn = (answer: string): string => {
  const head = readHead(answer);
  if (head === null || !('id' in head)) throw new Error(`no record in ${answer}`);
  return head.id;
};

const jobNamed = (test: TestService, title: string): PersonalJob =>
  test.service.jobs().find((job) => job.title === title)!;

/** The run asks for its data, as a run of a monitor must. */
async function dataOfRun(test: TestService): Promise<string> {
  const { agent } = test.service;
  await agent.fresh();
  const { input, sessionId } = test.runs.last;
  const key = agent.issueKey('run', input.runId)!;
  agent.bindKey(key, sessionId!);
  return askPersonal(agent.endpoint, { key, tool: 'job_data', args: {} });
}

it('says in its first card what it does with notes', async () => {
  const hello = async (learn: boolean): Promise<string> =>
    (await testService({ start: { learn } })).service.messages({}).messages[0]!.text;
  expect(await hello(true)).toContain('keep notes of what you tell me');
  // Also read on a phone, which is not the computer that keeps the notes.
  expect(await hello(true)).toContain('I work only while Portato runs. Your notes stay on your computer.');
  expect(await hello(false)).toContain('keep the notes you ask me for');
});

describe('a day with Personal', () => {
  it('remembers, reminds, watches, works through a restart, goes off and on, and forgets everything', async () => {
    const test = await testService({
      start: {
        brief: { on: true, time: '08:30', days: 'daily', wishes: '' },
        quiet: { on: true, from: '22:00', to: '07:00' },
      },
    });
    const { service, notices } = test;
    expect(service.state()).toMatchObject({ on: true, isSetUp: true, problem: null, needs: 0, unread: [] });
    expect(service.messages({}).messages).toMatchObject([{ kind: 'hello', read: true }]);

    // 08:14: the first message makes the first session. The answer sets a reminder and saves a note.
    await test.say('Remind me at 5 to call the school. Remember that Lena is allergic to nuts.');
    expect(test.thread.last.created).toMatchObject({ modelId: 'model-1', thinking: 'low', addresses: [] });
    expect(test.thread.note).toContain('<about_user');
    expect(test.thread.note).toContain('Name: Mara');
    const reminder = await test.thread.tool('reminder_set', {
      title: 'Call the school',
      day: 'today',
      time: '17:00',
    });
    expect(readHead(reminder)).toMatchObject({ kind: 'reminder', at: '2026-12-22T17:00' });
    const saved = await test.thread.tool('memory_save', {
      kind: 'person',
      text: 'Lena is allergic to nuts.',
      quote: 'Lena is allergic to nuts',
    });
    expect(readHead(saved)?.kind).toBe('saved');
    await test.thread.answer('I will tell you today at 17:00.');
    expect(service.state().notSet).toBeNull();
    expect(service.notes({}).notes).toMatchObject([{ text: 'Lena is allergic to nuts.', by: 'agent' }]);

    // A routine is a draft until the user turns it on.
    await test.say('Every weekday at 9, look for papers about batteries.');
    const draft = idIn(
      await test.thread.tool('routine_draft', {
        title: 'Papers',
        task: 'Find new papers about batteries.',
        reads: 'web',
        repeat: 'weekdays',
        time: '09:00',
      }),
    );
    await test.thread.answer('It looks each weekday at nine. Turn it on with the card.');
    expect(service.today().needs).toMatchObject([{ id: `draft:${draft}`, kind: 'draft', title: 'Papers' }]);
    const card = service.job(draft).job;
    const on = service.answerProposal(draft, true, card.updatedAt);
    expect(on).toMatchObject({ state: 'on', nextAt: at(9) });
    expect(service.state().needs).toBe(0);

    // A monitor of the user looks at once.
    test.checker.answer = (_target, seen) =>
      seen === null ? { type: 'first', seen: '1799', title: null, now: news('1799') } : { type: 'same', seen };
    const price = await service.addJob(monitor({ title: 'GPU price', reads: 'nothing' }));
    await settle();
    expect(service.job(price.id).job).toMatchObject({ checkedAt: START, looksToday: 1, nextAt: START + HOUR });
    expect(service.today().watching).toEqual({ count: 1, checkedAt: START, changedAt: null });

    // 08:30: the brief, written by the app alone.
    await test.at(at(8, 30));
    expect(service.today().brief).toMatchObject({
      kind: 'brief',
      points: [{ text: expect.stringContaining('school') }],
    });

    // 09:00: the routine runs, and its result is told.
    await test.at(at(9));
    expect(test.runs.last.input).toMatchObject({ modelId: 'model-1', reads: 'web' });
    expect(service.state().now.running).toMatchObject({ title: 'Papers' });
    await test.runs.last.end({ value: told('One new paper has measured results.') });
    expect(notices.told.at(-1)).toMatchObject({ kind: 'routine', needsPerson: false });

    // 09:14: the price changed.
    test.checker.answer = () => ({ type: 'news', seen: '1499', news: news('1499') });
    await test.at(START + HOUR);
    expect(await dataOfRun(test)).toContain('New: 1499');
    await test.runs.last.end({ value: told('The card is 300 cheaper.') });
    const cheaper = service.messages({}).messages[0]!;
    expect(cheaper).toMatchObject({ kind: 'monitor', text: 'The card is 300 cheaper.', read: false });
    expect(service.state().unread).toContain(cheaper.id);
    test.checker.answer = (_target, seen) => ({ type: 'same', seen: seen! });

    // 17:00: the reminder needs the user until they are done with it.
    await test.at(at(17));
    const due = service.today().needs;
    expect(due).toMatchObject([{ kind: 'message', title: 'Call the school' }]);
    expect(notices.told.at(-1)).toMatchObject({ kind: 'reminder', needsPerson: true });
    service.answerMessage(due[0]!.messageId!, 'done');
    expect(notices.gone).toContain(due[0]!.messageId);
    expect(service.state().needs).toBe(0);

    // 23:00: told in the thread at once, and the notification waits for the morning.
    const before = notices.told.length;
    test.checker.answer = () => ({ type: 'news', seen: '1399', news: news('1399') });
    await test.at(at(23));
    await dataOfRun(test);
    await test.runs.last.end({ value: told('Cheaper again.') });
    expect(service.messages({}).messages[0]).toMatchObject({ text: 'Cheaper again.', notifyAt: at(7, 0, 1) });
    expect(notices.told).toHaveLength(before);
    test.checker.answer = (_target, seen) => ({ type: 'same', seen: seen! });

    // The app ends and starts again: everything is there, and the morning tells it.
    await test.restart();
    expect(test.service.state()).toMatchObject({ on: true, conversationId: 'thread-1' });
    await test.at(at(7, 5, 1));
    expect(notices.told).toHaveLength(before + 1);

    // The next day has a session of its own, with the note and what was said.
    await test.say('What did we talk about? And remind me at 10 to water the plants');
    expect(test.service.thread().parts.map((part) => part.why)).toEqual(['day', 'first']);
    expect(test.thread.calls).toContain('close thread-1');
    expect(test.thread.note).toContain('Lena is allergic to nuts.');
    expect(test.thread.note).toContain('<earlier_chat');
    expect(test.thread.note).toContain('I will tell you today at 17:00.');
    expect(test.thread.note).toContain('Cheaper again.');
    const water = await test.thread.tool('reminder_set', { title: 'Water the plants', day: 'today', time: '10:00' });
    expect(readHead(water)?.kind).toBe('reminder');
    await test.thread.answer('About the school and the price.');

    // Off at 08:00, on at noon: no catch-up, and what passed is listed.
    await test.at(at(8, 0, 1));
    await test.service.power(false);
    expect(test.service.state()).toMatchObject({ on: false, isSetUp: true, needs: 0, unread: [] });
    expect(() => test.service.jobs()).toThrow('Personal is off.');
    expect(test.service.notes({}).total).toBe(1);
    const runs = test.runs.runs.length;
    test.clock.now = at(12, 0, 1);
    await test.service.power(true);
    await settle();
    expect(test.runs.runs).toHaveLength(runs);
    expect(jobNamed(test, 'Papers').nextAt).toBe(at(9, 0, 2));
    expect(test.service.messages({}).messages[0]).toMatchObject({
      title: 'While Personal was off',
      text: expect.stringContaining('Water the plants'),
    });

    // Everything goes, and Personal is as it was before the first run.
    const state = await test.service.reset('all');
    expect(state).toMatchObject({ on: false, isSetUp: false, conversationId: null, unread: [] });
    expect(test.thread.calls.slice(-2)).toEqual(['stop', 'wipe']);
    const left = readdirSync(test.dir).filter((name) => !name.startsWith('personal.sqlite') && !name.endsWith('.sock'));
    expect(left).toEqual(['settings.json']);
    test.service.start(FIRST_RUN);
    expect(test.service.notes({}).total).toBe(0);
    expect(test.service.jobs()).toEqual([]);
    expect(test.faults).toEqual([]);
  });
});

describe('on and off', () => {
  /** A turn, a run and a reminder for later: everything that a stop has to end. */
  async function busyTest(): Promise<{ test: TestService; jobId: string }> {
    const test = await testService();
    await test.talk('Hello');
    const job = await test.service.addJob(jobInput({ title: 'Papers', reads: 'nothing' }));
    test.service.runJob(job.id);
    // The user has just typed, so the run waits a moment.
    await test.after(MINUTE);
    expect(test.runs.runs).toHaveLength(1);
    await test.say('And now?');
    return { test, jobId: job.id };
  }

  it('makes no file for someone who never used it', async () => {
    const test = await testService({ start: null });
    expect(test.service.state()).toMatchObject({ on: false, isSetUp: false, problem: null, conversationId: null });
    expect(existsSync(join(test.dir, 'personal.sqlite'))).toBe(false);
    expect(() => test.service.today()).toThrow('Personal is off.');
    await expect(test.say('Hello')).rejects.toMatchObject({ code: 'E_CONFLICT', reason: 'personal-off' });
  });

  it('stops the run, then the agent, then its keys, and drops what waits', async () => {
    const { test, jobId } = await busyTest();
    const order: string[] = [];
    test.runs.last.input.signal.addEventListener('abort', () => order.push('run'));
    const stop = test.thread.stop.bind(test.thread);
    test.thread.stop = async () => {
      order.push(`agent, served: ${test.service.agent.serves()}`);
      const answer = await test.thread.tool('jobs_list');
      order.push(`tool: ${readHead(answer)?.kind}`);
      await stop();
    };
    const key = test.thread.last.key!;
    await Promise.all([test.service.power(false), test.service.power(false)]);
    expect(order).toEqual(['run', 'agent, served: false', 'tool: error']);
    expect(test.service.agent.issueKey('thread')).toBeNull();
    expect(test.service.agent.secretNeedles()).not.toContain(key);
    await test.service.power(true);
    expect(test.service.job(jobId)).toMatchObject({ job: { state: 'on', live: null }, runs: [{ state: 'cancelled' }] });
  });

  it('is on when the last press says on, also while it still stops', async () => {
    const { test } = await busyTest();
    const off = test.service.power(false);
    const on = test.service.power(true);
    expect(test.service.agent.serves()).toBe(false);
    await Promise.all([off, on]);
    await settle();
    expect(test.service.state().on).toBe(true);
    expect(test.service.agent.serves()).toBe(true);
    await test.say('Are you there?');
    expect(test.thread.last.sent.at(-1)!.prompt.text).toBe('Are you there?');
  });

  it('takes the answers of the first run once', async () => {
    const test = await testService();
    test.service.start({ ...FIRST_RUN, userName: 'Somebody else' });
    expect(test.service.settings().userName).toBe('Mara');
    expect(test.service.messages({}).messages).toHaveLength(1);
  });

  it('pauses routines until the time, and says so to MAIN', async () => {
    const test = await testService();
    const job = await test.service.addJob(
      jobInput({ reads: 'nothing', plan: { type: 'every', minutes: 60 }, title: 'Hourly' }),
    );
    expect(test.service.state().now.next).toMatchObject({ jobId: job.id, at: START + HOUR });
    expect(test.service.pause('hour')).toMatchObject({ isPaused: true, pausedUntil: START + HOUR });
    await pushed();
    expect(test.main.state).toMatchObject({ on: true, paused: true, until: START + HOUR });
    await test.at(START + HOUR - MINUTE);
    expect(test.runs.runs).toHaveLength(0);
    await test.at(START + HOUR);
    expect(test.runs.last.input.runId).toBe(test.service.job(job.id).runs[0]!.id);
    await pushed();
    expect(test.main.state).toMatchObject({ paused: false, running: 'Hourly' });
    expect(test.main.isAwake).toBe(true);
    await test.runs.last.end({ value: told('Done.') });
    await pushed();
    expect(test.main.isAwake).toBe(false);
  });

  it('does what a button of a notification or the menu bar says, and nothing when it is off', async () => {
    const test = await testService();
    await test.service.addJob(
      jobInput({
        kind: 'reminder',
        title: 'Tea',
        task: '',
        reads: 'nothing',
        plan: { type: 'once', at: START + MINUTE },
      }),
    );
    await test.after(MINUTE);
    const [tea] = test.service.messages({}).messages;
    test.main.say({ action: 'answer', messageId: tea!.id, answer: 'later' });
    expect(test.service.message(tea!.id)).toMatchObject({ state: 'later', laterUntil: START + MINUTE + HOUR });
    test.main.say({ action: 'pause', until: null });
    expect(test.service.state()).toMatchObject({ isPaused: true, pausedUntil: null });
    test.main.say({ action: 'resume' });
    expect(test.service.state().isPaused).toBe(false);
    await test.service.power(false);
    test.main.say({ action: 'pause', until: 'hour' });
    test.main.say({ action: 'answer', messageId: 'm_999', answer: 'done' });
    expect(test.service.state()).toMatchObject({ on: false, isPaused: false });
  });

  it('names the zone it uses: its own, or the one of the computer', async () => {
    const test = await testService();
    expect(test.service.state().zone).toBe('Europe/Berlin');
    test.world.zone = 'Asia/Tokyo';
    await test.after(MINUTE);
    expect(test.service.state().zone).toBe('Asia/Tokyo');
    test.service.setSettings({ timeZone: 'America/Lima' });
    expect(test.service.state().zone).toBe('America/Lima');
  });

  it('deletes what the user forgot also while it is off, without the agent', async () => {
    const test = await testService();
    const { service, dir } = test;
    await test.talk('My PIN is 4711.');
    const { id } = service.addNote({ kind: 'fact', text: 'The PIN is 4711.' });
    await service.power(false);
    service.forgetNote(id);
    expect(JSON.stringify(service.changes())).toContain('4711');
    const calls = test.thread.calls.length;
    await test.after(DAY + MINUTE);
    await test.after(HOUR);
    expect(JSON.stringify(service.changes())).not.toContain('4711');
    // What the user typed is a year old then, and the files of that session go too.
    for (let day = 0; day < 3; day++) await test.after(150 * DAY);
    await test.after(HOUR);
    expect(test.thread.calls.slice(calls).every((call) => call.startsWith('remove '))).toBe(true);
    await service.close();
    for (const name of filesOf(dir)) expect(readFileSync(join(dir, name)).includes('4711'), name).toBe(false);
  });

  it('keeps 08:00 at 08:00 when the computer wakes up in another zone', async () => {
    const test = await testService();
    const job = await test.service.addJob(jobInput());
    expect(job.nextAt).toBe(at(8, 0, 3));
    test.main.presence({ ...HERE, asleep: true });
    test.world.zone = 'America/New_York';
    test.main.presence(HERE);
    expect(test.service.job(job.id).job.nextAt).toBe(Date.UTC(2026, 11, 25, 13));
    expect(test.service.settings().timeZone).toBeNull();
  });

  it('starts nothing on battery when the setting says so, and starts it with the power back', async () => {
    const test = await testService();
    test.service.setSettings({ onBattery: false });
    test.main.presence({ ...HERE, onBattery: true });
    await test.service.addJob(jobInput({ reads: 'nothing', plan: { type: 'every', minutes: 60 } }));
    await test.after(HOUR);
    expect(test.runs.runs).toHaveLength(0);
    expect(test.service.state().now.waiting).toEqual({ count: 1, why: 'battery' });
    test.main.presence(HERE);
    await settle();
    expect(test.runs.runs).toHaveLength(1);
  });

  it('keeps the run for the next start when the app quits, and closes once', async () => {
    const { test, jobId } = await busyTest();
    await Promise.all([test.service.close(), test.service.close()]);
    expect(test.thread.calls.filter((call) => call === 'stop')).toHaveLength(1);
    expect(() => test.service.jobs()).toThrow('Personal is closing.');
    await test.restart();
    expect(test.runs.runs).toHaveLength(1);
    expect(test.service.job(jobId).job.live).toMatchObject({ state: 'running' });
  });
});

describe('the state', () => {
  it('is one push for a burst, with numbers that go up from the start of the app', async () => {
    const test = await testService();
    await pushed();
    const before = test.states.length;
    const { rev } = test.service.state();
    expect(rev.notes).toBeGreaterThanOrEqual(START);
    test.service.addNote({ kind: 'fact', text: 'Has two cats.' });
    test.service.addNote({ kind: 'fact', text: 'Lives in Berlin.' });
    test.service.readMessages(['m_1']);
    await pushed();
    expect(test.states).toHaveLength(before + 1);
    expect(test.states.at(-1)!.rev.notes).toBeGreaterThan(rev.notes);
    expect(test.states.at(-1)!.rev.jobs).toBe(rev.jobs);
    const seen: number[] = [];
    const stop = test.service.watch((state) => seen.push(state.rev.notes));
    test.service.addNote({ kind: 'fact', text: 'Plays chess.' });
    await pushed();
    stop();
    test.service.addNote({ kind: 'fact', text: 'Runs on Sundays.' });
    await pushed();
    expect(seen).toHaveLength(1);
  });

  it('counts what needs the user as the design does', async () => {
    const test = await testService();
    const { service } = test;
    await test.say('Watch something');
    const id = idIn(await test.thread.tool('monitor_draft', { title: 'News', watch: 'search', target: 'solid state' }));
    await test.thread.answer('Turn it on.');
    await service.addJob(reminder('Tea', START + MINUTE));
    const routine = await service.addJob(jobInput({ reads: 'nothing', title: 'Quiet' }));
    await test.after(MINUTE);
    service.runJob(routine.id);
    await settle();
    await test.runs.last.end({ value: told('Nothing you have to do.') });
    await test.after(MINUTE);
    service.runJob(routine.id);
    await settle();
    await test.runs.last.end({ value: told('A question.', { question: 'Which size?' }) });
    expect(service.today().needs.map((need) => [need.kind, need.detail, need.asks])).toEqual([
      ['message', 'Which size?', true],
      ['message', '', false],
      ['draft', 'Every 6 hours', undefined],
    ]);
    service.doneMessages(service.today().needs.flatMap((need) => need.messageId ?? []));
    service.answerProposal(id, false, 0);
    expect(service.state().needs).toBe(0);
    expect(service.job(id).job).toMatchObject({ state: 'ended', neverOn: true });
    expect(service.jobs().find((job) => job.id === routine.id)?.neverOn).toBe(false);
  });

  it('names the day of what still waits from another day', async () => {
    const test = await testService();
    const { service } = test;
    await service.addJob(reminder('Tea', START + MINUTE));
    const routine = await service.addJob(jobInput({ reads: 'nothing', title: 'Trip' }));
    await test.after(MINUTE);
    service.runJob(routine.id);
    await settle();
    await test.runs.last.end({ value: told('Two trains.', { question: 'Shall I look for tomorrow?' }) });
    const words = (): string[] => service.today().needs.map((need) => need.detail);
    // A reminder on time has only its title.
    expect(words()).toEqual(['Shall I look for tomorrow?', '']);
    await test.at(at(9, 0, 1));
    expect(words()).toEqual(['Yesterday: Shall I look for tomorrow?', '']);
    await test.at(at(9, 0, 3));
    expect(words()).toEqual(['Tuesday: Shall I look for tomorrow?', '']);
  });

  it('counts a reminder that was read for seven days, and one that nobody has seen until it is read', async () => {
    const test = await testService();
    const { service } = test;
    await service.addJob(reminder('Pay the bill', START + MINUTE));
    await service.addJob(reminder('Water the plants', START + 2 * MINUTE));
    await test.after(2 * MINUTE);
    const titles = (): string[] => service.today().needs.map((need) => need.title);
    const bill = service.messages({}).messages.find((message) => message.title === 'Pay the bill')!;
    service.readMessages([bill.id]);
    await test.at(START + 6 * DAY);
    expect(titles()).toEqual(['Water the plants', 'Pay the bill']);
    await test.at(START + 8 * DAY);
    expect(titles()).toEqual(['Water the plants']);
    expect(service.state().needs).toBe(1);
    // The card itself stays open, and one that the user puts off counts again from its return.
    expect(service.message(bill.id)).toMatchObject({ state: 'open' });
    service.answerMessage(bill.id, 'later', START + 9 * DAY);
    await test.at(START + 9 * DAY);
    service.readMessages([bill.id]);
    expect(titles()).toEqual(['Pay the bill', 'Water the plants']);
  });

  it('has what the user put off in the list of what comes, and not as the next thing to do', async () => {
    const test = await testService();
    const { service } = test;
    const tea = await service.addJob(reminder('Tea', START + MINUTE));
    await service.addJob(reminder('Bins', at(12)));
    await test.after(MINUTE);
    const { id } = service.messages({}).messages[0]!;
    service.answerMessage(id, 'later', at(18));
    expect(service.today().comingUp).toMatchObject([
      { title: 'Bins', at: at(12) },
      { jobId: tea.id, kind: 'reminder', title: 'Tea', at: at(18), messageId: id },
    ]);
    expect(service.state().now.next?.title).toBe('Bins');
    service.answerMessage(id, 'later', at(8, 0, 3));
    expect(service.today().comingUp).toHaveLength(1);
    service.answerMessage(id, 'done');
    expect(service.today().comingUp).toHaveLength(1);
  });

  it('moves the jobs when a day begins: "Tomorrow" is "Today" then', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(reminder('Tea', at(17, 0, 1)));
    expect(service.job(id).job.when).toBe('Tomorrow at 17:00');
    await test.at(at(23, 59));
    const { jobs } = service.state().rev;
    await test.at(at(0, 0, 1));
    expect(service.job(id).job.when).toBe('Today at 17:00');
    expect(service.state().rev.jobs).toBe(jobs + 1);
  });

  it('moves the jobs when the zone changes: a single time has another hour there', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(reminder('Tea', at(17)));
    let { jobs } = service.state().rev;
    service.setSettings({ timeZone: 'America/New_York' });
    expect(service.job(id).job.when).toBe('Today at 11:00');
    expect(service.state().rev.jobs).toBe(jobs + 1);
    service.setSettings({ timeZone: null });
    ({ jobs } = service.state().rev);
    test.world.zone = 'Asia/Tokyo';
    await test.after(MINUTE);
    expect(service.job(id).job.when).toBe('Tomorrow at 01:00');
    expect(service.state().rev.jobs).toBe(jobs + 1);
  });
});

describe('a store with a problem', () => {
  it('waits for the other copy of the app and goes on by itself', async () => {
    const dir = tempDir();
    writeFileSync(join(dir, 'settings.json'), JSON.stringify({ on: true, isSetUp: true, settings: {} }));
    const other = openPersonalStore({ dir });
    if ('problem' in other) throw new Error('the store does not open');
    const files = filesOf(dir);
    const test = await testService({ dir, start: null });
    expect(test.service.state()).toMatchObject({ on: true, problem: 'locked', conversationId: null });
    expect(test.main.state).toMatchObject({ on: true });
    expect(() => test.service.exportNotes()).toThrow(/Another copy/);
    await expect(test.service.reset('all')).rejects.toMatchObject({ reason: 'personal-store' });
    expect(filesOf(dir)).toEqual(files);
    other.store.close();
    await test.after(20_000);
    expect(test.service.state()).toMatchObject({ on: true, problem: null });
    await test.say('Hello');
    expect(test.thread.sessions.size).toBe(1);
  });

  it('has its settings and goes off and on all the same, because they are in a file of their own', async () => {
    const dir = tempDir();
    const file = join(dir, 'settings.json');
    const write = (more: object): void => writeFileSync(file, JSON.stringify({ on: true, isSetUp: true, ...more }));
    write({ settings: { userName: 'Mara' } });
    const other = openPersonalStore({ dir });
    if ('problem' in other) throw new Error('the store does not open');
    const test = await testService({ dir, start: null });
    const { service } = test;
    expect(service.settings().userName).toBe('Mara');
    // The copy with the store may have changed the file meanwhile: nothing of it is lost.
    write({ settings: { userName: 'Mara', perDay: 3 } });
    expect(service.setSettings({ style: 'warm' })).toMatchObject({ userName: 'Mara', perDay: 3, style: 'warm' });
    expect(await service.power(false)).toMatchObject({ on: false, problem: 'locked' });
    await pushed();
    expect(test.main.state).toMatchObject({ on: false });
    expect(JSON.parse(readFileSync(file, 'utf8'))).toMatchObject({ on: false, settings: { style: 'warm' } });
    // It stays off when the store opens later, and works once it is on again.
    other.store.close();
    await test.after(20_000);
    expect(service.state()).toMatchObject({ on: false, problem: null });
    expect(await service.power(true)).toMatchObject({ on: true });
    await test.say('Hello');
    expect(test.thread.sessions.size).toBe(1);
  });

  it('makes up for nothing when it was off, and was turned on while another copy had the store', async () => {
    const dir = tempDir();
    writeFileSync(join(dir, 'settings.json'), JSON.stringify({ on: false, isSetUp: true, settings: {} }));
    const other = openPersonalStore({ dir });
    if ('problem' in other) throw new Error('the store does not open');
    const plan = { type: 'once', at: START - DAY } as const;
    other.store.addJob(newJob({ kind: 'reminder', title: 'Tea', reads: 'nothing', plan, nextAt: plan.at }));
    const test = await testService({ dir, start: null });
    await test.service.power(true);
    other.store.close();
    await test.after(20_000);
    expect(test.service.messages({}).messages).toMatchObject([{ title: 'While Personal was off' }]);
  });

  it('may be turned on again before its store opens', async () => {
    const dir = tempDir();
    writeFileSync(join(dir, 'settings.json'), JSON.stringify({ on: false, isSetUp: true, settings: {} }));
    writeFileSync(join(dir, 'personal.sqlite'), 'not a database '.repeat(400));
    const test = await testService({ dir, start: null });
    expect(await test.service.power(true)).toMatchObject({ on: true, problem: 'unreadable' });
    await test.service.reset('aside');
    await test.say('Hello');
    expect(test.thread.sessions.size).toBe(1);
  });

  it('leaves a damaged file as it is until the user sets it aside', async () => {
    const dir = tempDir();
    const damaged = 'not a database '.repeat(400);
    writeFileSync(
      join(dir, 'settings.json'),
      JSON.stringify({ on: true, isSetUp: true, settings: { userName: 'Mara' } }),
    );
    writeFileSync(join(dir, 'personal.sqlite'), damaged);
    const files = filesOf(dir);
    const test = await testService({ dir, start: null });
    expect(test.service.state()).toMatchObject({ on: true, problem: 'unreadable' });
    expect(() => test.service.exportNotes()).toThrow(/damaged/);
    await expect(test.say('Hello')).rejects.toMatchObject({ reason: 'personal-store' });
    await test.after(HOUR);
    expect(filesOf(dir)).toEqual(files);
    expect(readFileSync(join(dir, 'personal.sqlite'), 'utf8')).toBe(damaged);

    expect(await test.service.reset('aside')).toMatchObject({ on: true, problem: null });
    const aside = filesOf(dir).find((name) => name.startsWith('personal-damaged'))!;
    expect(readFileSync(join(dir, aside), 'utf8')).toBe(damaged);
    expect(test.service.settings().userName).toBe('Mara');
    await test.say('Hello');
    expect(test.thread.sessions.size).toBe(1);
    await expect(test.service.reset('aside')).rejects.toMatchObject({ code: 'E_CONFLICT' });
  });
});

describe('deleting the memory', () => {
  it('ends the session that knew the notes and lets the run go on', async () => {
    const test = await testService();
    test.service.addNote({ kind: 'fact', text: 'Lena is allergic to nuts.' });
    await test.talk('My code is 991122.', 'I keep it to myself.');
    const job = await test.service.addJob(jobInput({ reads: 'nothing' }));
    test.service.runJob(job.id);
    await test.after(MINUTE);
    expect(test.runs.runs).toHaveLength(1);
    await test.say('And another thing');
    const reset = test.service.reset('memory');
    const sent = test.say('Who is Lena?');
    expect(await reset).toMatchObject({ on: true });
    await sent;
    expect(test.service.notes({}).total).toBe(0);
    expect(test.service.search('991122').hits).toEqual([]);
    expect(test.thread.sessions.size).toBe(2);
    expect(test.thread.note).not.toMatch(/nuts|991122|another thing/);
    expect(test.service.thread().parts.map((part) => part.why)).toEqual(['forgot', 'first']);
    await test.thread.answer('I do not know.');
    await test.after(MINUTE);
    // The same run started again.
    expect(test.service.job(job.id)).toMatchObject({ job: { problem: null }, runs: [{ state: 'running' }] });
    expect(test.runs.runs).toHaveLength(2);
  });
});
