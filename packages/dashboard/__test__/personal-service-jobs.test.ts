/** Jobs, messages, notes and Today as a page or a phone uses them, by hand and beside the agent. */

import { describe, expect, it } from 'vite-plus/test';

import { readHead } from '../src/chat/personal/result-text.js';
import type { Runner } from '../src/personal/runner.js';
import { openPersonalStore } from '../src/personal/store/open.js';
import { type JobInput, PERSONAL_LIMITS } from '../src/personal/types.js';
import { news, settle, told } from './helpers/personal-fakes.js';
import { pushed, testService, type TestService } from './helpers/personal-service.js';
import { DAY, HOUR, jobInput, MINUTE, monitor, newNote, START, tempDir } from './helpers/personal-store.js';

const at = (hour: number, minute = 0, day = 0): number => Date.UTC(2026, 11, 22 + day, hour - 1, minute);

const reminder = (title: string, when: number): JobInput =>
  jobInput({ kind: 'reminder', title, task: '', reads: 'nothing', plan: { type: 'once', at: when } });

const quietRoutine = (more: Partial<JobInput> = {}): JobInput => jobInput({ reads: 'nothing', ...more });

const headOf = (answer: string): Record<string, unknown> => ({ ...readHead(answer) });

async function ran(test: TestService, id: string, value: Record<string, unknown>): Promise<void> {
  test.service.runJob(id);
  await settle();
  await test.runs.last.end({ value });
}

describe('a job made by hand', () => {
  it('runs a task at once when its time is 0, and says so before', async () => {
    const test = await testService();
    const input = quietRoutine({ kind: 'task', title: 'Look it up', plan: { type: 'once', at: 0 } });
    expect(await test.service.previewJob(input)).toEqual({ when: 'At once', next: [START], problem: null });
    const job = await test.service.addJob(input);
    await settle();
    expect(test.runs.runs).toHaveLength(1);
    expect(test.service.job(job.id).job).toMatchObject({
      plan: { type: 'once', at: START },
      live: { state: 'running' },
    });
  });

  it('is refused with a sentence when it cannot work', async () => {
    const test = await testService();
    const refused = async (input: JobInput): Promise<string> => {
      const { problem } = await test.service.previewJob(input);
      await expect(test.service.addJob(input)).rejects.toMatchObject({ code: 'E_UNPROCESSABLE', message: problem });
      return problem!;
    };
    expect(await refused(reminder('Tea', START - MINUTE))).toMatch(/passed/);
    test.world.web = null;
    expect(await refused(jobInput())).toMatch(/Web search is not set up/);
    test.checker.problem = async () => 'This page needs a login.';
    expect(await refused(monitor())).toBe('This page needs a login.');
    expect(test.service.jobs()).toEqual([]);
  });

  it('stops at the limits, and one that ended makes room', async () => {
    const test = await testService();
    const { service } = test;
    const { jobs, monitors } = PERSONAL_LIMITS;
    const full = `There can be ${jobs} routines, monitors, reminders and tasks in all.`;
    for (let n = 0; n < monitors; n++) await service.addJob(monitor({ title: `M ${n}`, reads: 'nothing' }));
    await expect(service.addJob(monitor())).rejects.toThrow(`There can be ${monitors} monitors.`);
    for (let n = monitors; n < jobs; n++) await service.addJob(reminder(`R ${n}`, START + DAY));
    await expect(service.addJob(reminder('Tea', START + DAY))).rejects.toThrow(full);
    const [first] = service.jobs().filter((job) => job.kind === 'reminder');
    service.setJobState(first!.id, 'ended');
    await service.addJob(reminder('Tea', START + DAY));
    expect(() => service.setJobState(first!.id, 'on')).toThrow(full);
  });

  it('moves its next time with its plan, and only then', async () => {
    const test = await testService();
    const { service } = test;
    const job = await service.addJob(jobInput());
    await test.after(MINUTE);
    const titled = await service.patchJob(job.id, { title: 'Battery papers' });
    expect(titled).toMatchObject({ title: 'Battery papers', nextAt: job.nextAt });
    const moved = await service.patchJob(job.id, {
      plan: { type: 'week', days: ['tue'], time: '20:00', every: 1, from: '2026-12-21' },
    });
    expect(moved).toMatchObject({ nextAt: at(20), when: expect.stringContaining('20:00') });
    await expect(service.patchJob(job.id, { kind: 'monitor' })).rejects.toMatchObject({ code: 'E_UNPROCESSABLE' });
    await expect(service.patchJob('j_99', { title: 'x' })).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
  });

  it('looks at once at a new target, and drops what it found at the old one', async () => {
    const test = await testService();
    const { service, checker } = test;
    checker.answer = (_target, seen) =>
      seen === null
        ? { type: 'first', seen: '1799', title: null, now: news('1799') }
        : { type: 'news', seen: '1499', news: news('1499') };
    const job = await service.addJob(monitor({ reads: 'nothing' }));
    await settle();
    await test.after(HOUR);
    expect(service.job(job.id).job.live).toMatchObject({ state: 'running' });
    const url = 'https://shop.example/5080';
    await service.patchJob(job.id, { target: { type: 'page', url, lookFor: null } });
    await settle();
    expect(checker.looks.at(-1)).toMatchObject({ target: { url }, seen: null });
    expect(service.job(job.id)).toMatchObject({ job: { live: null }, runs: [{ state: 'cancelled' }] });
  });
});

describe('the state of a job', () => {
  it('tells a reminder late whose time passed in its pause, and never one that was ended', async () => {
    const test = await testService();
    const { service } = test;
    const tea = await service.addJob(reminder('Tea', START + MINUTE));
    const bins = await service.addJob(reminder('Bins', START + MINUTE));
    expect(service.setJobState(tea.id, 'paused')).toMatchObject({ state: 'paused', nextAt: null });
    service.setJobState(bins.id, 'ended');
    await test.after(HOUR);
    expect(service.messages({}).messages.map((message) => message.kind)).toEqual(['hello']);
    service.setJobState(tea.id, 'on');
    await settle();
    expect(service.messages({}).messages[0]).toMatchObject({ kind: 'reminder', title: 'Tea' });
    expect(() => service.setJobState(bins.id, 'on')).toThrow(/passed/);
  });

  it('comes back from a pause by itself', async () => {
    const test = await testService();
    const { service } = test;
    const job = await service.addJob(quietRoutine({ plan: { type: 'every', minutes: 60 } }));
    expect(service.setJobState(job.id, 'paused', START + 3 * HOUR)).toMatchObject({ pausedUntil: START + 3 * HOUR });
    await test.after(2 * HOUR);
    expect(test.runs.runs).toHaveLength(0);
    await test.after(HOUR);
    expect(service.job(job.id).job).toMatchObject({ state: 'on', pausedUntil: null });
  });

  it('stops the run of a job that is ended or deleted, and brings a deleted one back', async () => {
    const test = await testService();
    const { service } = test;
    const job = await service.addJob(quietRoutine());
    service.runJob(job.id);
    await settle();
    service.deleteJob(job.id);
    expect(test.runs.last.input.signal.aborted).toBe(true);
    expect(service.jobs()).toEqual([]);
    expect(() => service.deleteJob(job.id)).toThrow('It is not there any more.');
    await test.after(MINUTE);
    expect(service.restoreJob(job.id)).toMatchObject({ id: job.id, state: 'on', nextAt: job.nextAt });
    const run = service.runJob(job.id);
    await settle();
    service.stopRun(run.id);
    await settle();
    expect(service.job(job.id).runs[0]).toMatchObject({ id: run.id, state: 'cancelled' });
    expect(() => service.stopRun('r_999')).toThrow('This is not kept any more.');
  });
});

describe('the preview of a target', () => {
  const page = (url: string, lookFor: string | null = null) => ({ type: 'page', url, lookFor }) as const;

  /** Who chose the target, by its address: the site hears only of one that the person chose. */
  async function previews(): Promise<{
    test: TestService;
    asks: (url: string, jobId?: string, lookFor?: string) => Promise<string>;
  }> {
    const test = await testService();
    let by = '';
    Object.assign(test.checker, {
      problem: async (_target: unknown, who: string) => {
        by = who;
        return null;
      },
    });
    const asks = async (url: string, jobId?: string, lookFor?: string): Promise<string> => {
      await test.service.previewJob(jobInput(monitor({ target: page(url, lookFor) })), jobId);
      return by;
    };
    return { test, asks };
  }

  it('is a check of the agent as long as the user has not accepted it', async () => {
    const { test, asks } = await previews();
    await test.say('Watch the shop');
    const url = 'https://shop.example/5090';
    // A search of the agent listed it.
    test.thread.last.addresses.add(url);
    const { id } = headOf(await test.thread.tool('monitor_draft', { title: 'GPU', watch: 'page', target: url }));
    await test.thread.answer('Turn it on.');
    const { target, updatedAt } = test.service.job(id as string).job;
    expect(target).toMatchObject({ url });
    expect(await asks(url, id as string)).toBe('agent');
    // The address stays the one of the agent when the user writes what to look for.
    expect(await asks(url, id as string, 'price')).toBe('agent');
    // Another one, that the user wrote into the form, and a form of its own.
    expect(await asks('https://other.example/', id as string)).toBe('person');
    expect(await asks(url)).toBe('person');
    expect(await asks(url, 'j_99')).toBe('person');
    test.service.answerProposal(id as string, true, updatedAt);
    expect(await asks(url, id as string)).toBe('person');
  });

  it('is one also for a target that a change of the job proposes', async () => {
    const { test, asks } = await previews();
    const job = await test.service.addJob(jobInput(monitor({ target: page('https://a.example/') })));
    await test.say('Watch the other shop');
    test.thread.last.addresses.add('https://b.example/');
    const draft = { id: job.id, title: 'GPU', watch: 'page', target: 'https://b.example/' };
    await test.thread.tool('monitor_draft', draft);
    await test.thread.answer('Use the card.');
    expect(test.service.job(job.id).job.proposal?.input.target).toMatchObject({ url: 'https://b.example/' });
    expect(await asks('https://b.example/', job.id)).toBe('agent');
  });
});

describe('a change that the agent proposes', () => {
  const change = { title: 'Papers', task: 'Only papers with results.', reads: 'nothing', repeat: 'fri', time: '08:00' };

  async function proposed(): Promise<{ test: TestService; id: string }> {
    const test = await testService();
    const { id } = await test.service.addJob(quietRoutine());
    await test.say('Only papers with measured results, please.');
    const answer = await test.thread.tool('routine_draft', { id, ...change });
    expect(headOf(answer)).toMatchObject({ kind: 'draft', id });
    await test.thread.answer('Use the card.');
    return { test, id };
  }

  it('waits as a card, and takes effect with Use this, once', async () => {
    const { test, id } = await proposed();
    const { service } = test;
    const { job } = service.job(id);
    expect(job).toMatchObject({ task: 'The papers of this week.', proposal: { input: { task: change.task } } });
    expect(service.today().needs).toMatchObject([{ id: `change:${id}`, kind: 'change' }]);
    expect(service.answerProposal(id, true, job.updatedAt)).toMatchObject({ task: change.task, proposal: null });
    // The second press, on the phone.
    expect(service.answerProposal(id, true, job.updatedAt)).toMatchObject({ task: change.task, proposal: null });
    expect(service.state().needs).toBe(0);
  });

  it('is refused when the user saw an older one, and keeps what they changed by hand', async () => {
    const { test, id } = await proposed();
    const { service } = test;
    const seen = service.job(id).job.updatedAt;
    await test.after(MINUTE);
    await service.patchJob(id, { title: 'Battery papers' });
    expect(() => service.answerProposal(id, true, seen)).toThrow(/changed in the meantime/);
    const now = service.job(id).job;
    expect(service.answerProposal(id, true, now.updatedAt)).toMatchObject({
      title: 'Battery papers',
      task: change.task,
    });
  });

  it('goes with Not now, also when it is an old one', async () => {
    const { test, id } = await proposed();
    expect(test.service.answerProposal(id, false, 0)).toMatchObject({
      state: 'on',
      task: 'The papers of this week.',
      proposal: null,
    });
  });
});

describe('messages', () => {
  it('takes an answer twice, tells every device, and comes back at the chosen time', async () => {
    const test = await testService();
    const { service, notices } = test;
    await service.addJob(reminder('Tea', START + MINUTE));
    await test.after(MINUTE);
    const [tea] = service.messages({}).messages;
    expect(service.state().unread).toEqual([tea!.id]);
    expect(service.answerMessage(tea!.id, 'later', 'evening')).toMatchObject({ state: 'later', laterUntil: at(19) });
    expect(notices.gone).toEqual([tea!.id]);
    expect(service.state().needs).toBe(0);
    const before = notices.told.length;
    await test.at(at(19));
    expect(notices.told).toHaveLength(before + 1);
    expect(service.state().needs).toBe(1);
    expect(service.answerMessage(tea!.id, 'done').state).toBe('done');
    expect(service.answerMessage(tea!.id, 'done').state).toBe('done');
    expect(() => service.answerMessage('m_99', 'done')).toThrow('This message is gone.');
  });

  it('closes a question with the words of the user, and the next run reads them', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(quietRoutine());
    await ran(test, id, told('Two are left.', { question: 'Which size?' }));
    const [asked] = service.today().needs;
    expect(asked).toMatchObject({ kind: 'message', detail: 'Which size?' });
    await test.say('Size 42, please', { about: `message:${asked!.messageId}` });
    expect(service.message(asked!.messageId!)).toMatchObject({ state: 'done', reply: 'Size 42, please' });
    expect(service.job(id).job.answers).toMatchObject([{ question: 'Which size?', reply: 'Size 42, please' }]);
    expect(test.notices.gone).toContain(asked!.messageId);
    expect(test.thread.note).toContain('Which size?');
    await test.thread.answer('Noted.');
    await test.after(MINUTE);
    service.runJob(id);
    await settle();
    expect(test.runs.last.input.prompt).toContain('Size 42, please');
  });

  it('gives a run that got the web nothing of what a private one said', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(jobInput({ reads: 'private' }));
    await ran(test, id, told('Your test at Dr Kern is on 4 March.', { question: 'Shall I move it?' }));
    const [asked] = service.today().needs;
    await service.patchJob(id, { reads: 'web' });
    // The answer to the old question comes after the change.
    await test.say('Yes, to 5 March', { about: `message:${asked!.messageId}` });
    await test.thread.answer('Noted.');
    expect(service.job(id).job.answers).toEqual([]);
    await test.after(MINUTE);
    service.runJob(id);
    await settle();
    const { input } = test.runs.last;
    expect(input.reads).toBe('web');
    const { runner } = (test.service as unknown as { core: { room: { runner: Runner } } }).core.room;
    const given = `${input.prompt}${runner.jobData(input.runId, 1)?.text}`;
    expect(given).toContain('Told last time: nothing yet.');
    expect(given).not.toMatch(/Kern|March/);
    // From then on it hears of its own runs again.
    await test.runs.last.end({ value: told('Three new papers.') });
    await test.after(MINUTE);
    service.runJob(id);
    await settle();
    expect(runner.jobData(test.runs.last.input.runId, 1)?.text).toContain('Three new papers.');
  });

  it('sends less of this to the brief, also when a change of the job waits', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(quietRoutine());
    await ran(test, id, told('One new paper.'));
    await test.say('Only with results');
    const draft = { title: 'Papers', task: 'With results.', reads: 'nothing', repeat: 'fri', time: '08:00' };
    await test.thread.tool('routine_draft', { id, ...draft });
    await test.thread.answer('Use the card.');
    const message = service.messages({}).messages.find((row) => row.jobId === id)!;
    service.answerMessage(message.id, 'quieter');
    const { job } = service.job(id);
    expect(job).toMatchObject({ delivery: 'brief', proposal: { input: { delivery: 'brief' } } });
    expect(service.answerProposal(id, true, job.updatedAt).delivery).toBe('brief');
  });

  it('comes in pages', async () => {
    const test = await testService();
    for (const title of ['A', 'B', 'C']) await test.service.addJob(reminder(title, START + MINUTE));
    await test.after(MINUTE);
    const first = test.service.messages({ limit: 2 });
    expect(first).toMatchObject({ hasMore: true });
    const rest = test.service.messages({ limit: 2, before: first.messages.at(-1)!.id });
    expect(rest.hasMore).toBe(false);
    const titles = [...first.messages, ...rest.messages].map((message) => message.title);
    expect(titles.sort()).toEqual(['A', 'B', 'C', 'Hello']);
  });
});

describe('what a run did', () => {
  it('shows the message and the steps, and only the row when the files are gone', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(quietRoutine());
    await ran(test, id, told('One new paper.'));
    const [run] = service.job(id).runs;
    test.thread.entries = async () => ({
      entries: [{ kind: 'user', ts: START, text: 'Look', promptIndex: 0 }],
      turns: [],
      transcriptError: null,
    });
    expect(await service.run(run!.id)).toMatchObject({
      run: { state: 'done' },
      message: { text: 'One new paper.' },
      entries: [{ text: 'Look' }],
    });
    test.thread.entries = () => Promise.reject(new Error('gone'));
    expect((await service.run(run!.id)).entries).toEqual([]);
    await expect(service.run('r_99')).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
  });
});

describe('what a run wrote without a message', () => {
  it('is on its page: the text, the report and the question', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(quietRoutine({ delivery: 'log', plan: { type: 'every', minutes: 60 } }));
    const ends = async (value: Record<string, unknown>): Promise<string> => {
      await test.after(HOUR);
      await test.runs.last.end({ value });
      return service.job(id).runs[0]!.id;
    };
    const run = await ends(told('One new paper.', { report: '# The paper', question: 'Read it?' }));
    expect(await service.run(run)).toMatchObject({
      run: { result: 'quiet', messageId: null },
      message: null,
      output: { message: 'One new paper.', report: '# The paper', question: 'Read it?' },
    });
    expect((await service.run(await ends({ result: 'silent', reason: 'Nothing.' }))).output).toBeNull();
    await service.patchJob(id, { delivery: 'message' });
    expect(await service.run(await ends(told('Two.')))).toMatchObject({ message: { text: 'Two.' }, output: null });
  });
});

describe('notes', () => {
  it('are there while Personal is off, with Undo and in the export', async () => {
    const test = await testService();
    const { service } = test;
    await service.addJob(jobInput({ title: 'Papers', tellWhen: 'one has results' }));
    await service.power(false);
    const note = service.addNote({ kind: 'plan', text: 'In Lisbon.', expiresAt: at(24, 0, 3) });
    service.patchNote(note.id, { text: 'In Porto\nwith Lena.' });
    const change = service.forgetNote(note.id);
    expect(service.notes({}).total).toBe(0);
    expect(service.undoChange(change.id)).toMatchObject({ text: 'In Porto\nwith Lena.' });
    expect(() => service.undoChange(change.id)).toThrow(/taken back/);
    const { name, text } = service.exportNotes();
    expect(name).toBe('Personal 2026-12-22.md');
    expect(text).toContain('- In Porto with Lena. (2026-12-22, until 2026-12-25)');
    expect(text).toContain('- Papers (');
    expect(text).toContain('Tells when: one has results');
    expect(() => service.forgetNote('n_99')).toThrow('This note is gone.');
  });

  it('come with the jobs in the export: when each is next, and how long it is paused', async () => {
    const { service } = await testService();
    const plan: JobInput['plan'] = { type: 'week', days: ['tue'], time: '18:00', every: 2, from: '2026-12-29' };
    await service.addJob(quietRoutine({ title: 'Bins', plan }));
    await service.addJob(quietRoutine({ title: 'Shops', plan: { type: 'every', minutes: 60 } }));
    const later = await service.addJob(quietRoutine({ title: 'Papers', plan }));
    service.setJobState(later.id, 'paused', at(8, 0, 2));
    const gone = await service.addJob(quietRoutine({ title: 'Prices', plan }));
    service.setJobState(gone.id, 'paused');
    const { text } = service.exportNotes();
    expect(text).toContain('- Bins (Every second Tuesday at 18:00, on, next Tuesday 2026-12-29 18:00)');
    expect(text).toContain('- Shops (Every hour, on)');
    expect(text).toContain('- Papers (Every second Tuesday at 18:00, paused until Thursday 2026-12-24 08:00)');
    expect(text).toContain('- Prices (Every second Tuesday at 18:00, paused)');
  });

  it('refuse an undo that would undo a later change too', async () => {
    const { service } = await testService();
    const note = service.addNote({ kind: 'fact', text: 'Lives in Berlin.' });
    service.patchNote(note.id, { text: 'Lives in Graz.' });
    const [edit] = service.changes().changes;
    service.patchNote(note.id, { text: 'Lives in Wien.' });
    expect(() => service.undoChange(edit!.id)).toThrow(expect.objectContaining({ reason: 'personal-changed' }));
    expect(service.notes({}).notes[0]!.text).toBe('Lives in Wien.');
  });

  it('come in pages', async () => {
    const { service } = await testService();
    for (let n = 0; n < 5; n++) service.addNote({ kind: 'fact', text: `Fact ${n}.` });
    const first = service.notes({ limit: 3 });
    const rest = service.notes({ limit: 3, before: first.notes.at(-1)!.id });
    expect([first.hasMore, rest.hasMore, rest.total]).toEqual([true, false, 5]);
    expect(new Set([...first.notes, ...rest.notes].map((note) => note.id)).size).toBe(5);
  });

  it('stop at the limit', async () => {
    const dir = tempDir();
    const opened = openPersonalStore({ dir });
    if ('problem' in opened) throw new Error('the store does not open');
    for (let n = 0; n < PERSONAL_LIMITS.notes; n++) opened.store.addNote(newNote(`Fact ${n}.`), 'person');
    opened.store.close();
    const { service } = await testService({ dir });
    expect(() => service.addNote({ kind: 'fact', text: 'One more.' })).toThrow(/There can be 2000 notes/);
  });
});

describe('the agent and the switches', () => {
  it('pauses everything and one job for the user, and the state follows', async () => {
    const test = await testService();
    const { service } = test;
    const { id } = await service.addJob(quietRoutine());
    await test.say('Pause it until tomorrow, and then everything');
    await test.thread.tool('job_set', { id, state: 'paused', until: 'tomorrow' });
    expect(service.job(id).job).toMatchObject({ state: 'paused', pausedUntil: expect.any(Number) });
    await test.thread.tool('job_set', { id: 'all', state: 'paused' });
    expect(service.state()).toMatchObject({ isPaused: true, pausedUntil: null });
    await pushed();
    expect(test.main.state).toMatchObject({ paused: true, until: null });
    await test.thread.tool('job_set', { id: 'all', state: 'on' });
    expect(service.state().isPaused).toBe(false);
    expect(service.state().notSet).toBeNull();
  });
});
