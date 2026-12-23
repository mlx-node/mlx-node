import { describe, expect, it } from 'vite-plus/test';

import { DAY, HOUR, monitor, newJob, newMessage, newRun, START, testStore } from './helpers/personal-store.js';

describe('messages', () => {
  it('close the older one of the same job, and a brief the brief before it', () => {
    const { store } = testStore();
    const [a, b] = [store.addJob(newJob()).id, store.addJob(newJob()).id];
    const first = store.addMessage(newMessage({ jobId: a }), START).id;
    const other = store.addMessage(newMessage({ jobId: b }), START + 1).id;
    const later = store.addMessage(newMessage({ jobId: a }), START + 2).id;
    store.answerMessage(later, 'later', START + 3);
    store.addMessage(newMessage({ jobId: a }), START + 4);
    const brief = store.addMessage(newMessage({ kind: 'brief' }), START + 5).id;
    const hello = store.addMessage(newMessage({ kind: 'hello' }), START + 6).id;
    store.addMessage(newMessage({ kind: 'brief' }), START + 7);
    const states = Object.fromEntries(store.messages({ limit: 9 }).map((message) => [message.id, message.state]));
    expect(states).toMatchObject({
      [first]: 'done',
      [later]: 'done',
      [other]: 'open',
      [brief]: 'done',
      [hello]: 'open',
    });
    expect(store.returnMessages(START + DAY)).toEqual([]);
    expect(store.unread(9)).toEqual(['m_7', 'm_6', 'm_4', 'm_2']);
  });

  it('come newest first by their place, without the report, in pages and between two times', () => {
    const { store } = testStore();
    for (let i = 0; i < 5; i++) store.addMessage(newMessage({ report: `# ${i}` }), START + Math.floor(i / 2));
    const page = store.messages({ limit: 2 });
    expect(page.map((message) => [message.id, message.report, message.hasReport])).toEqual([
      ['m_5', null, true],
      ['m_4', null, true],
    ]);
    expect(store.message('m_5')!.report).toBe('# 4');
    expect(store.messages({ limit: 9, before: 'm_4' }).map((message) => message.id)).toEqual(['m_3', 'm_2', 'm_1']);
    expect(store.messages({ limit: 9, since: START, until: START + 1 }).map((message) => message.id)).toEqual([
      'm_2',
      'm_1',
    ]);
    store.answerMessage('m_5', 'done', START);
    expect(store.messages({ limit: 1, open: true }).map((message) => message.id)).toEqual(['m_4']);
  });

  it('that wait for the end of the night notify once, and not when they were seen before', () => {
    const { store, moves } = testStore();
    const morning = START + 8 * HOUR;
    const ids = Array.from({ length: 4 }, () => store.addMessage(newMessage({ notifyAt: morning }), START).id);
    const never = store.addMessage(newMessage({ notifyAt: null }), START);
    expect(never).toMatchObject({ silent: true, notifyAt: null });
    expect(store.message(ids[0])).toMatchObject({ silent: false, notifyAt: morning });
    store.readMessages([ids[1], 'm_99'], START);
    store.answerMessage(ids[2], 'done', START);
    expect(store.dueNotices(morning - 1)).toEqual([]);
    expect(store.dueNotices(morning).map((message) => message.id)).toEqual([ids[0], ids[3]]);
    moves();
    store.notified([ids[0], ids[3]], morning);
    expect(moves()).toEqual(['messages']);
    expect(store.dueNotices(morning + DAY)).toEqual([]);
    expect(store.message(ids[0])).toMatchObject({ notifyAt: null, notifiedAt: morning });
  });

  it('count against the limit of the day when they notified, and not once more when they come back', () => {
    const { store, moves } = testStore();
    const [a, free] = [newMessage(), newMessage({ counts: false })].map((input) => store.addMessage(input, START).id);
    expect(store.countNotified(START)).toBe(0);
    moves();
    store.notified([a, free], START);
    expect(moves()).toEqual([]);
    expect(store.countNotified(START)).toBe(1);
    store.answerMessage(a, 'later', START, { until: START + HOUR });
    const [back] = store.returnMessages(START + HOUR);
    expect(back).toMatchObject({ id: a, state: 'open', read: false, at: START + HOUR, laterUntil: null });
    expect(store.dueNotices(START + HOUR).map((message) => message.id)).toEqual([a]);
    store.notified([a], START + HOUR);
    expect(store.countNotified(START)).toBe(1);
    expect(store.countNotified(START + 1)).toBe(0);
  });

  it('that went out as one notification count as one', () => {
    const { store } = testStore();
    const add = (counts: boolean): string => store.addMessage(newMessage({ counts }), START).id;
    store.notified([add(false), add(true), add(true), add(true)], START, true);
    expect(store.countNotified(START)).toBe(1);
    expect(store.dueNotices(START + HOUR)).toEqual([]);
    store.notified([add(true), add(true)], START);
    expect(store.countNotified(START)).toBe(3);
  });

  it('say that they ended their job, until the job goes on or is gone', () => {
    const { store, moves } = testStore();
    const { id } = store.addJob(monitor({ stopWhen: 'It is sold.' }));
    const tell = (slot: string, stop: boolean): string => {
      const run = store.claimRun(newRun(id, slot))!.id;
      const end = { at: START, state: 'done', result: 'told', why: 'x', output: JSON.stringify({ stop }) } as const;
      const job = stop ? { job: { state: 'ended' as const } } : {};
      const { message } = store.finishRun(run, end, { message: newMessage({ jobId: id }), ...job })!;
      expect(message!.jobEnded).toBe(stop);
      return message!.id;
    };
    const ids = [tell('a', false), tell('b', true)];
    const ended = (): Array<boolean | undefined> => ids.map((message) => store.message(message)!.jobEnded);
    expect(ended()).toEqual([false, true]);
    expect(store.messages({ limit: 9 }).map((message) => message.jobEnded)).toEqual([true, false]);
    moves();
    store.deleteJob(id);
    expect(ended()).toEqual([false, false]);
    store.restoreJob(id);
    expect(ended()).toEqual([false, true]);
    store.patchJob(id, { state: 'on' });
    expect(ended()).toEqual([false, false]);
    expect(moves()).toEqual(['activity jobs messages', 'activity jobs messages', 'jobs messages']);
  });
});

describe('an answer', () => {
  it('may be sent twice, and the second one moves nothing', () => {
    const { store, moves } = testStore();
    const { id } = store.addMessage(newMessage(), START);
    const until = START + HOUR;
    const later = store.answerMessage(id, 'later', START, { until });
    expect(later).toMatchObject({ state: 'later', laterUntil: until, read: true });
    moves();
    expect(store.answerMessage(id, 'later', START + 5, { until })).toEqual(later);
    expect(moves()).toEqual([]);
    const done = store.answerMessage(id, 'done', START + 6);
    expect(done).toMatchObject({ state: 'done', laterUntil: null });
    moves();
    expect(store.answerMessage(id, 'done', START + 7)).toEqual(done);
    expect(store.answerMessage(id, 'later', START + 8)).toEqual(done);
    expect(moves()).toEqual([]);
    expect(store.answerMessage('m_9', 'done', START)).toBeNull();
  });

  it('Later without a time is an hour, and one whose time has passed is back at once', () => {
    const { store } = testStore();
    const { id } = store.addMessage(newMessage(), START);
    expect(store.answerMessage(id, 'later', START)!.laterUntil).toBe(START + HOUR);
    const back = store.answerMessage(id, 'later', START + DAY, { until: START + HOUR });
    expect(back).toMatchObject({ state: 'open', read: false, at: START + DAY });
    expect(store.unread(9)).toEqual([id]);
  });

  it('with a reply closes the question, also when a phone had closed it before', () => {
    const { store } = testStore();
    const { id } = store.addMessage(newMessage({ question: 'Which size?' }), START);
    store.answerMessage(id, 'done', START);
    expect(store.answerMessage(id, 'answered', START + 1, { reply: 'L' })).toMatchObject({ state: 'done', reply: 'L' });
    expect(store.answerMessage(id, 'done', START + 2)!.reply).toBe('L');
  });

  it('Less of this sends the results of a routine or a monitor to the brief, and leaves a reminder alone', () => {
    const { store, moves } = testStore();
    const [watch, reminder] = [monitor(), newJob({ kind: 'reminder' })].map((job) => store.addJob(job));
    const ids = [watch, reminder].map((job) => store.addMessage(newMessage({ jobId: job.id }), START).id);
    moves();
    for (const id of ids) expect(store.answerMessage(id, 'quieter', START)!.state).toBe('done');
    expect(moves()).toEqual(['jobs messages', 'messages']);
    expect(store.job(watch.id)!.delivery).toBe('brief');
    expect(store.job(watch.id)!.updatedAt).toBeGreaterThan(watch.updatedAt);
    expect(store.job(reminder.id)!.delivery).toBe('message');
  });
});

describe('what was put off', () => {
  it('is listed by itself, and not once it is back or done', () => {
    const { store } = testStore();
    const [first, second, open] = ['Tea', 'Bins', 'Pills'].map(
      (title, i) => store.addMessage(newMessage({ kind: 'reminder', title }), START + i).id,
    );
    store.answerMessage(first!, 'later', START, { until: START + 2 * HOUR });
    store.answerMessage(second!, 'later', START, { until: START + HOUR });
    const later = (): string[] => store.messages({ limit: 9, later: true }).map((message) => message.id);
    expect(later().sort()).toEqual([first, second]);
    expect(store.messages({ limit: 9 }).map((message) => message.id)).toContain(open);
    store.returnMessages(START + HOUR);
    expect(later()).toEqual([first]);
    store.answerMessage(first!, 'done', START + HOUR);
    expect(later()).toEqual([]);
  });
});

describe('the lines for the brief', () => {
  it('stay until they were used', () => {
    const { store } = testStore();
    const line = { text: 'A line', actBy: START + DAY, sources: [], jobId: null, runId: null };
    store.addBriefItems([
      { ...line, at: START },
      { ...line, at: START + 1, jobId: 'j_9' },
    ]);
    const [first, second] = store.briefItems();
    expect(first).toEqual({ ...line, id: 1, at: START });
    expect(second.jobId).toBeNull();
    store.dropBriefItems([first.id, 99]);
    expect(store.briefItems()).toEqual([second]);
  });
});
