/**
 * The default permission mode in Settings on the fake agent: only a confirm's `up` raises it, a move down is at once
 * and calls back a raise that waits, the New screen's draft shows it, and a Work conversation made from the New screen
 * with no pick of its own starts in it through the same move up as a pick (its line and mark by `default`). A failed
 * move up leaves Ask and the turn runs. Chat, a create with no draft and open conversations do not change.
 */

import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { ApiError } from '../src/api/errors.js';
import { PermissionLog, type PermissionLine } from '../src/chat/permission-log.js';
import { routeError } from '../src/chat/route-errors.js';
import type { ChatService } from '../src/chat/service.js';
import type { ChatHostEvent, ConversationEvent, Interaction, PermissionMark } from '../src/chat/types.js';
import { readWorkSettingsSync } from '../src/chat/work-settings.js';
import { applyConversationEvent, type ConversationState } from '../ui/src/lib/chat-store.js';
import { fakeService, until, type FakeService, type Json } from './helpers/chat-fake.js';

const END = [{ text: 'Done.', chunk: 5 }, { end: { stopReason: 'end_turn' } }];

const SCRIPTS = (scenario: Json): void => {
  const ask = (command: string): Json => ({
    permission: {
      toolName: 'run_terminal_command',
      kind: 'execute',
      title: `Execute \`${command}\``,
      rawInput: { variant: 'Bash', command, description: 'run', is_background: false },
      output: 'ok',
    },
  });
  scenario.prompts = [
    { match: 'printf', steps: [ask("printf '%d\\n' 5"), ...END] },
    { match: '', steps: [ask('ls'), ...END] },
  ];
};

class Page {
  readonly events: ConversationEvent[] = [];
  state: ConversationState | null = null;
  readonly detach: () => void;

  constructor(service: ChatService, id: string) {
    this.detach = service.watchConversation(id, (event) => {
      this.events.push(event);
      const next = applyConversationEvent(this.state, event);
      if (next !== 'resync') this.state = next;
    });
  }

  cards(): Interaction[] {
    const seen = new Map<string, Interaction>();
    for (const e of this.events) {
      const list = e.type === 'interaction' ? [e.interaction] : e.type === 'sync' ? e.interactions : [];
      for (const card of list) if (!seen.has(card.id)) seen.set(card.id, card);
    }
    return [...seen.values()];
  }

  marks(): PermissionMark[] {
    return this.state?.permissionMarks ?? [];
  }

  ended(): boolean {
    return this.state !== null && this.state.turn === null && this.state.entries.length > 1;
  }
}

async function apiError(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    return routeError('chat', error);
  }
  throw new Error('expected a failure');
}

function hostState(svc: ChatService): {
  last: () => Extract<ChatHostEvent, { type: 'state' }> | undefined;
  off: () => void;
} {
  const events: ChatHostEvent[] = [];
  const off = svc.watchHost((e) => events.push(e));
  return {
    last: () => events.filter((e): e is Extract<ChatHostEvent, { type: 'state' }> => e.type === 'state').at(-1),
    off,
  };
}

async function withWork(
  run: (fake: FakeService, project: string) => Promise<void>,
  options: Parameters<typeof fakeService>[1] = {},
): Promise<void> {
  const fake = fakeService('work-permission', { mutate: SCRIPTS, ...options });
  const project = join(fake.root, 'home', 'code', 'app');
  mkdirSync(project, { recursive: true });
  const window = hostState(fake.service);
  try {
    await run(fake, project);
  } finally {
    window.off();
    await fake.close();
  }
}

function logLines(fake: FakeService, id: string): Json[] {
  const file = join(fake.paths.permissionLog, `${id}.jsonl`);
  if (!existsSync(file)) return [];
  return readFileSync(file, 'utf8')
    .split('\n')
    .filter((l) => l !== '')
    .map((l) => JSON.parse(l) as Json);
}

function modeLines(fake: FakeService, id: string): string[] {
  return logLines(fake, id)
    .filter((l) => l.kind === 'mode')
    .map((l) => `${String(l.from)}>${String(l.mode)}:${String(l.by)}`);
}

function savedFile(fake: FakeService): Json {
  return JSON.parse(readFileSync(fake.paths.workSettings, 'utf8')) as Json;
}

async function patchAppend(
  wrap: (line: PermissionLine, original: () => Promise<void>) => Promise<void>,
  run: () => Promise<void>,
): Promise<void> {
  const original = Object.getOwnPropertyDescriptor(PermissionLog.prototype, 'append')!;
  PermissionLog.prototype.append = function (this: PermissionLog, cid: string, line: PermissionLine) {
    return wrap(
      line,
      () => Reflect.apply(original.value as PermissionLog['append'], this, [cid, line]) as Promise<void>,
    );
  };
  try {
    await run();
  } finally {
    Object.defineProperty(PermissionLog.prototype, 'append', original);
  }
}

/** Answers the conversation's one `ls` card with Deny and waits for its turn to end. */
async function rejectCard(svc: ChatService, id: string): Promise<void> {
  const page = new Page(svc, id);
  await until(() => page.cards().length === 1, 5_000);
  await svc.answer(id, page.cards()[0]!.id, { optionId: 'reject-once' });
  await until(() => page.ended(), 5_000);
  page.detach();
}

describe('the default in Settings: only a confirm raises it', () => {
  it('a raise without up is 409 and changes nothing; with up it is saved and read back after a restart', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      for (const mode of ['auto', 'bypass'] as const) {
        const refused = await apiError(svc.setWorkSettings({ defaultPermissionMode: mode }));
        expect([mode, refused.code, refused.reason]).toEqual([mode, 'E_CONFLICT', 'mode-changed']);
      }
      expect(svc.getWorkSettings()).toEqual({
        claudeCode: true,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      expect(existsSync(fake.paths.workSettings)).toBe(false);
      expect(await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true })).toEqual({
        claudeCode: true,
        defaultPermissionMode: 'bypass',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      expect(savedFile(fake)).toEqual({
        version: 1,
        claudeCode: true,
        defaultPermissionMode: 'bypass',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      expect((await svc.state()).permissionDefault).toBe('bypass');
      // A move down needs no confirm; the same mode is no change.
      expect(await svc.setWorkSettings({ defaultPermissionMode: 'bypass' })).toMatchObject({
        defaultPermissionMode: 'bypass',
      });
      expect(await svc.setWorkSettings({ defaultPermissionMode: 'auto' })).toMatchObject({
        defaultPermissionMode: 'auto',
      });
      expect(savedFile(fake)).toEqual({
        version: 1,
        claudeCode: true,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      // claudeCode alone keeps the default.
      expect(await svc.setWorkSettings({ claudeCode: false })).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      await svc.close();
      expect(fake.restart().getWorkSettings()).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
    });
  }, 30_000);

  it('a move down is in memory in its tick and calls back a raise that waits', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      const raising = apiError(svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true }));
      const down = svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
      const refused = await raising;
      expect([refused.code, refused.reason]).toEqual(['E_CONFLICT', 'mode-changed']);
      expect((await down).defaultPermissionMode).toBe('ask');
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');

      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const lowered = svc.setWorkSettings({ defaultPermissionMode: 'auto' });
      // A New screen's draft and the next create see the lower default at once.
      expect((await svc.state()).permissionDefault).toBe('auto');
      await lowered;
      expect(savedFile(fake).defaultPermissionMode).toBe('auto');
      // A stale raise without up after a move down is 409, and calls back a raise that waits.
      const waiting = apiError(svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true }));
      const stale = await apiError(svc.setWorkSettings({ defaultPermissionMode: 'bypass' }));
      expect([stale.code, stale.reason]).toEqual(['E_CONFLICT', 'mode-changed']);
      expect((await waiting).reason).toBe('mode-changed');
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('auto');
    });
  }, 30_000);
});

describe('the default at the first message of the New Work screen', () => {
  it('no pick: the draft shows the default; the conversation starts in it with a mode line and mark by default', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      const host = hostState(svc);
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      await until(() => host.last()?.state.permissionDefault === 'bypass');
      expect(host.last()?.state.permissionDraft).toBeNull();
      const made = await svc.create({
        mode: 'work',
        text: 'printf',
        cwd: project,
        draft: 'd1',
        shownMode: 'bypass',
      });
      const id = made.conversation.id;
      expect([made.conversation.permissionMode, svc.modeOf(id)]).toEqual(['bypass', 'bypass']);
      expect(logLines(fake, id)[0]).toMatchObject({ kind: 'mode', mode: 'bypass', from: 'ask', by: 'default' });
      const page = new Page(svc, id);
      await until(() => page.ended(), 8_000);
      expect(page.cards()).toEqual([]);
      expect(page.marks()[0]).toMatchObject({ kind: 'mode', mode: 'bypass', from: 'ask', by: 'default' });
      expect(page.marks().map((m) => m.kind)).toEqual(['mode', 'allowed']);
      page.detach();
      // A move down on the stale New screen goes to the conversation the draft made.
      expect(await svc.setDraftPermissionMode('d1', 'ask', false, null, null)).toEqual({ mode: 'ask' });
      expect(svc.modeOf(id)).toBe('ask');
      host.off();
    });
  }, 30_000);

  it('Auto by default: the host names the temp folder itself, only on this path', async () => {
    const holder = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-temp-holder-')));
    const top = join(holder, 't');
    mkdirSync(top);
    try {
      await withWork(
        async (fake, project) => {
          const svc = fake.service;
          await svc.setWorkSettings({ defaultPermissionMode: 'auto', up: true, temp: '/tmp' });
          const made = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'auto' });
          expect(made.conversation.permissionMode).toBe('auto');
          expect(logLines(fake, made.conversation.id)[0]).toMatchObject({
            kind: 'mode',
            mode: 'auto',
            by: 'default',
            temp: true,
          });
          await svc.cancel(made.conversation.id);
          // A conversation's own move up still needs its confirm to name the temp folder.
          const bare = await svc.create({ mode: 'work', text: 'ls', cwd: project });
          const refused = await apiError(svc.setPermissionMode(bare.conversation.id, 'auto', true, null));
          expect([refused.code, refused.reason]).toEqual(['E_CONFLICT', 'temp-unnamed']);
          await svc.cancel(bare.conversation.id);
        },
        { tempRoots: [{ top, spellings: [top, '/tmp'], kind: 'temp' }] },
      );
    } finally {
      rmSync(holder, { recursive: true, force: true });
    }
  }, 30_000);

  it('never above the mode the page showed: a default raised or lowered after the chip was drawn, a pick, or no value', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      // The page drew Ask; the default went to Bypass before the first message arrived.
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const a = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'ask' });
      expect([a.conversation.permissionMode, svc.modeOf(a.conversation.id)]).toEqual(['ask', 'ask']);
      expect(logLines(fake, a.conversation.id)).toEqual([]);
      await rejectCard(svc, a.conversation.id);
      // The page drew Bypass; the default went down to Auto: Auto, the lower of the two.
      await svc.setWorkSettings({ defaultPermissionMode: 'auto' });
      const b = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd2', shownMode: 'bypass' });
      expect(b.conversation.permissionMode).toBe('auto');
      expect(modeLines(fake, b.conversation.id)).toEqual(['ask>auto:default']);
      await svc.cancel(b.conversation.id);
      // No value: Ask.
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const c = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd3' });
      expect([c.conversation.permissionMode, svc.modeOf(c.conversation.id)]).toEqual(['ask', 'ask']);
      await rejectCard(svc, c.conversation.id);
      // A confirmed pick too: the page still showed Auto.
      await svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      await svc.setDraftPermissionMode('d4', 'bypass', true, project, null);
      const d = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd4', shownMode: 'auto' });
      expect(d.conversation.permissionMode).toBe('auto');
      expect(modeLines(fake, d.conversation.id)).toEqual(['ask>auto:user']);
      await svc.cancel(d.conversation.id);
    });
  }, 30_000);

  it('a pick below the default, Ask too, wins; a pick above it needs its confirm', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      expect(await svc.setDraftPermissionMode('d1', 'ask', false, null, null)).toEqual({ mode: 'ask' });
      expect((await svc.state()).permissionDraft).toEqual({ draft: 'd1', mode: 'ask' });
      const a = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'ask' });
      expect(a.conversation.permissionMode).toBe('ask');
      expect(logLines(fake, a.conversation.id)).toEqual([]);
      await rejectCard(svc, a.conversation.id);

      expect(await svc.setDraftPermissionMode('d2', 'auto', false, null, null)).toEqual({ mode: 'auto' });
      const b = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd2', shownMode: 'auto' });
      expect(b.conversation.permissionMode).toBe('auto');
      expect(modeLines(fake, b.conversation.id)).toEqual(['ask>auto:user']);
      await svc.cancel(b.conversation.id);

      await svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      const stale = await apiError(svc.setDraftPermissionMode('d3', 'auto', false, null, null));
      expect(stale.reason).toBe('mode-changed');
      expect(await svc.setDraftPermissionMode('d3', 'auto', true, project, null)).toEqual({ mode: 'auto' });
      const c = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd3', shownMode: 'auto' });
      expect(modeLines(fake, c.conversation.id)).toEqual(['ask>auto:user']);
      await svc.cancel(c.conversation.id);
    });
  }, 30_000);

  it('a mode line that cannot be written: Ask, no line above Ask, and the turn runs with its card', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      let made: Awaited<ReturnType<ChatService['create']>> | null = null;
      await patchAppend(
        async (line, original) => {
          if (line.kind === 'mode') throw new Error('disk full');
          await original();
        },
        async () => {
          made = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'bypass' });
        },
      );
      const id = made!.conversation.id;
      expect([made!.conversation.permissionMode, svc.modeOf(id)]).toEqual(['ask', 'ask']);
      expect(logLines(fake, id)).toEqual([]);
      await rejectCard(svc, id);
    });
  }, 30_000);

  it('a folder that fails its check: Ask, and the turn still starts', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const target = svc as unknown as { folderState: (c: unknown) => Promise<unknown> };
      const original = target.folderState;
      let calls = 0;
      target.folderState = async (c: unknown) => {
        calls += 1;
        return calls === 1 ? 'missing' : Reflect.apply(original, svc, [c]);
      };
      let made: Awaited<ReturnType<ChatService['create']>>;
      try {
        made = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'bypass' });
      } finally {
        target.folderState = original;
      }
      expect([made.conversation.permissionMode, svc.modeOf(made.conversation.id)]).toEqual(['ask', 'ask']);
      expect(logLines(fake, made.conversation.id)).toEqual([]);
      await rejectCard(svc, made.conversation.id);
    });
  }, 30_000);

  it('only the New screen: no draft, Chat, and open conversations stay in Ask', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      const open = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd0' });
      expect(open.conversation.permissionMode).toBe('ask');
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      expect(svc.modeOf(open.conversation.id)).toBe('ask');
      await rejectCard(svc, open.conversation.id);
      const bare = await svc.create({ mode: 'work', text: 'ls', cwd: project });
      expect([bare.conversation.permissionMode, svc.modeOf(bare.conversation.id)]).toEqual(['ask', 'ask']);
      await rejectCard(svc, bare.conversation.id);
      expect(logLines(fake, bare.conversation.id)).toEqual([]);
    });
  }, 30_000);

  it('Chat ignores the default', async () => {
    const fake = fakeService('chat-basic');
    const window = hostState(fake.service);
    try {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const chat = await svc.create({ mode: 'chat', text: 'hi' });
      expect([chat.conversation.permissionMode, svc.modeOf(chat.conversation.id)]).toEqual(['ask', 'ask']);
      expect((await svc.state()).permissionRaised).toEqual([]);
      await until(() => !svc.busyConversations().includes(chat.conversation.id), 5_000);
    } finally {
      window.off();
      await fake.close();
    }
  }, 30_000);

  it('a lower default after the first message does not change the conversation', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const made = await svc.create({
        mode: 'work',
        text: 'printf',
        cwd: project,
        draft: 'd1',
        shownMode: 'bypass',
      });
      await svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      expect(svc.modeOf(made.conversation.id)).toBe('bypass');
      const page = new Page(svc, made.conversation.id);
      await until(() => page.ended(), 8_000);
      page.detach();
      expect(modeLines(fake, made.conversation.id)).toEqual(['ask>bypass:default']);
    });
  }, 30_000);
});

/** Holds the service's next write of `work-settings.json` until released; later writes run at once. */
function holdSettingsWrite(svc: ChatService): { waiting: () => boolean; release: () => void } {
  const target = svc as unknown as { writeSettingsFile: (next: unknown) => Promise<void> };
  const original = target.writeSettingsFile.bind(svc);
  let release = (): void => {};
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  let waiting = false;
  let held = false;
  target.writeSettingsFile = async (next: unknown) => {
    if (!held) {
      held = true;
      waiting = true;
      await gate;
      waiting = false;
    }
    return original(next);
  };
  return { waiting: () => waiting, release };
}

function settled(promise: Promise<unknown>): () => boolean {
  let done = false;
  promise.then(
    () => (done = true),
    () => (done = true),
  );
  return () => done;
}

describe('the default in Settings: an older save never undoes a newer one', () => {
  it('a claudeCode save mid write, then Ask: Ask is live and on disk', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const hold = holdSettingsWrite(svc);
      const code = svc.setWorkSettings({ claudeCode: false });
      await until(() => hold.waiting());
      const ask = svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
      hold.release();
      expect(await code).toMatchObject({ claudeCode: false });
      expect(await ask).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      expect(svc.getWorkSettings()).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
      expect(readWorkSettingsSync(fake.paths.workSettings)).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'ask',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
    });
  }, 30_000);

  it('a raise refused after its write landed writes back the live value before its 409', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      const hold = holdSettingsWrite(svc);
      const up = apiError(svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true }));
      await until(() => hold.waiting());
      const stale = await apiError(svc.setWorkSettings({ defaultPermissionMode: 'auto' }));
      expect([stale.code, stale.reason]).toEqual(['E_CONFLICT', 'mode-changed']);
      hold.release();
      const refused = await up;
      expect([refused.code, refused.reason]).toEqual(['E_CONFLICT', 'mode-changed']);
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
      expect(readWorkSettingsSync(fake.paths.workSettings).defaultPermissionMode).toBe('ask');
    });
  }, 30_000);

  it('a move down answers only once its value is on disk', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      const hold = holdSettingsWrite(svc);
      const down = svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      const done = settled(down);
      await until(() => hold.waiting());
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(done()).toBe(false);
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
      hold.release();
      expect((await down).defaultPermissionMode).toBe('ask');
      expect(readWorkSettingsSync(fake.paths.workSettings).defaultPermissionMode).toBe('ask');
    });
  }, 30_000);
});

describe('the default at the first message: a refused start and a fixed pick', () => {
  it('the draft moved to Ask while the start line was written: Ask, the move and the move back both marked', async () => {
    await withWork(async (fake, project) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      let release = (): void => {};
      const gate = new Promise<void>((resolve) => {
        release = resolve;
      });
      let writing = false;
      let made: Awaited<ReturnType<ChatService['create']>> | null = null;
      await patchAppend(
        async (line, original) => {
          if (line.kind === 'mode' && line.mode === 'bypass') {
            writing = true;
            await gate;
          }
          await original();
        },
        async () => {
          const making = svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'bypass' });
          await until(() => writing, 5_000);
          expect(await svc.setDraftPermissionMode('d1', 'ask', false, null, null)).toEqual({ mode: 'ask' });
          release();
          made = await making;
        },
      );
      const id = made!.conversation.id;
      expect([made!.conversation.permissionMode, svc.modeOf(id)]).toEqual(['ask', 'ask']);
      const page = new Page(svc, id);
      await until(() => page.marks().filter((m) => m.kind === 'mode').length === 2, 5_000);
      const marks = page.marks().filter((m): m is Extract<PermissionMark, { kind: 'mode' }> => m.kind === 'mode');
      // The line was written, so the mark says the move, by the default; the move back to Ask follows it.
      expect(marks.map((m) => `${m.from}>${m.mode}:${m.by}`)).toEqual(['ask>bypass:default', 'bypass>ask:user']);
      page.detach();
      await rejectCard(svc, id);
    });
  }, 30_000);

  it('a pick below the default is fixed: a default lowered then raised again does not move it', async () => {
    await withWork(async (_fake, project) => {
      const svc = _fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      await svc.setDraftPermissionMode('d1', 'auto', false, null, null);
      await svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      expect((await svc.state()).permissionDraft).toEqual({ draft: 'd1', mode: 'auto' });
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      expect((await svc.state()).permissionDraft).toEqual({ draft: 'd1', mode: 'auto' });
      const made = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'auto' });
      expect(made.conversation.permissionMode).toBe('auto');
      await svc.cancel(made.conversation.id);
    });
  }, 30_000);
});

/** The service's next `count` writes of `work-settings.json` fail; later writes run. */
function failSettingsWrites(svc: ChatService, count: number): void {
  const target = svc as unknown as { writeSettingsFile: (next: unknown) => Promise<void> };
  const original = target.writeSettingsFile.bind(svc);
  let left = count;
  target.writeSettingsFile = async (next: unknown) => {
    if (left > 0) {
      left -= 1;
      throw new Error('disk full');
    }
    return original(next);
  };
}

describe('the default in Settings: a save that failed is written again', () => {
  it('a move down whose write failed stays live, and the same pick again writes it', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      failSettingsWrites(svc, 1);
      await expect(svc.setWorkSettings({ defaultPermissionMode: 'ask' })).rejects.toThrow();
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
      expect(readWorkSettingsSync(fake.paths.workSettings).defaultPermissionMode).toBe('bypass');
      expect((await svc.setWorkSettings({ defaultPermissionMode: 'ask' })).defaultPermissionMode).toBe('ask');
      expect(readWorkSettingsSync(fake.paths.workSettings).defaultPermissionMode).toBe('ask');
    });
  }, 30_000);

  it('a later claudeCode save writes the move down that failed', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      failSettingsWrites(svc, 1);
      await expect(svc.setWorkSettings({ defaultPermissionMode: 'auto' })).rejects.toThrow();
      await svc.setWorkSettings({ claudeCode: false });
      expect(readWorkSettingsSync(fake.paths.workSettings)).toEqual({
        claudeCode: false,
        defaultPermissionMode: 'auto',
        maxAnswerTokens: 65536,
        autoCompactTokens: {},
      });
    });
  }, 30_000);

  it('a refused raise whose write-back failed is written by the next save', async () => {
    await withWork(async (fake) => {
      const svc = fake.service;
      const hold = holdSettingsWrite(svc);
      const up = apiError(svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true }));
      await until(() => hold.waiting());
      await apiError(svc.setWorkSettings({ defaultPermissionMode: 'auto' }));
      failSettingsWrites(svc, 1);
      hold.release();
      await up;
      expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
      expect(readWorkSettingsSync(fake.paths.workSettings).defaultPermissionMode).toBe('bypass');
      await svc.setWorkSettings({ defaultPermissionMode: 'ask' });
      expect(readWorkSettingsSync(fake.paths.workSettings).defaultPermissionMode).toBe('ask');
    });
  }, 30_000);
});

describe('the New screen: an explicit Ask and a draft that leaves', () => {
  it('an Ask picked under an Ask default stays the pick when the default goes up', async () => {
    await withWork(async (_fake, project) => {
      const svc = _fake.service;
      await svc.setDraftPermissionMode('d1', 'auto', true, project, null);
      expect(await svc.setDraftPermissionMode('d1', 'ask', false, null, null)).toEqual({ mode: 'ask' });
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      expect((await svc.state()).permissionDraft).toEqual({ draft: 'd1', mode: 'ask' });
      const made = await svc.create({ mode: 'work', text: 'ls', cwd: project, draft: 'd1', shownMode: 'bypass' });
      expect(made.conversation.permissionMode).toBe('ask');
      await rejectCard(svc, made.conversation.id);
    });
  }, 30_000);

  it('a draft that leaves drops only its own slot and writes no pick', async () => {
    await withWork(async (_fake) => {
      const svc = _fake.service;
      await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
      await svc.setDraftPermissionMode('d2', 'auto', false, null, null);
      svc.leaveDraft('d1');
      expect((await svc.state()).permissionDraft).toEqual({ draft: 'd2', mode: 'auto' });
      svc.leaveDraft('d2');
      expect((await svc.state()).permissionDraft).toBeNull();
    });
  }, 30_000);
});

describe('the default in Settings: Auto names the temp folder', () => {
  it('a raise to Auto must name the temp root a default Auto start covers', async () => {
    const holder = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-temp-holder-')));
    const top = join(holder, 't');
    mkdirSync(top);
    try {
      await withWork(
        async (fake) => {
          const svc = fake.service;
          for (const temp of [undefined, top, '/private/tmp']) {
            const refused = await apiError(svc.setWorkSettings({ defaultPermissionMode: 'auto', up: true, temp }));
            expect([temp, refused.code, refused.reason]).toEqual([temp, 'E_CONFLICT', 'temp-unnamed']);
          }
          expect(svc.getWorkSettings().defaultPermissionMode).toBe('ask');
          expect(existsSync(fake.paths.workSettings)).toBe(false);
          await svc.setWorkSettings({ defaultPermissionMode: 'auto', up: true, temp: '/tmp' });
          expect(svc.getWorkSettings().defaultPermissionMode).toBe('auto');
          // Bypass names no temp folder.
          await svc.setWorkSettings({ defaultPermissionMode: 'bypass', up: true });
          expect(svc.getWorkSettings().defaultPermissionMode).toBe('bypass');
        },
        { tempRoots: [{ top, spellings: [top, '/tmp'], kind: 'temp' }] },
      );
    } finally {
      rmSync(holder, { recursive: true, force: true });
    }
  }, 30_000);
});
