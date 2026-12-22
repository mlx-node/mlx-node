/**
 * The host state's `unlisted` on the fake agent: a conversation `create` made is listed there while a turn of it runs
 * and no turn of it has reached the agent (the stored list hides it until the agent stores a prompt). A first turn
 * that ended unsent leaves it, and a retry that waits for the model lists it again.
 */

import { mkdirSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import type { ChatService } from '../src/chat/service.js';
import { promptTitle } from '../src/chat/titles.js';
import type { ChatHostState, ConversationEvent, ListedMode } from '../src/chat/types.js';
import { fakeService, until, type FakeService, type Json } from './helpers/chat-fake.js';
import { gate, SELECT_PATH, type EngineAnswer } from './helpers/fake-engine.js';

const ANSWER_STEPS = [{ text: 'Done.', chunk: 5 }, { end: { stopReason: 'end_turn' } }];

const ANSWER = (scenario: Json): void => {
  scenario.prompts = [{ match: '', steps: ANSWER_STEPS }];
};

const HOOK_TEXT = 'hookblock: deploy to prod';

/** `hookblock` prompts are blocked by a `user_prompt_submit` hook; any other prompt is answered. */
const HOOK_THEN_ANSWER = (scenario: Json): void => {
  scenario.prompts = [
    {
      match: 'hookblock',
      promptBlocked: {
        hook: 'global/policy:user_prompt_submit[0].hooks[0]',
        reason: 'no deploys on Friday',
        waitMs: 20,
      },
      steps: [],
    },
    { match: '', steps: ANSWER_STEPS },
  ];
};

const SELECTED: EngineAnswer = { json: { input_tokens: 1 } };
const TEXT = 'Plan the trip to Kyoto';

const MODES = ['chat', 'work'] as const satisfies readonly ListedMode[];

describe('the host state lists a conversation until its first turn ends', () => {
  for (const mode of MODES) {
    it(`${mode}: listed from create while the model loads, gone at the turn end and after a delete`, async () => {
      let release = (): void => {};
      const load = new Promise<void>((resolve) => {
        release = resolve;
      });
      const fake = fakeService(mode === 'work' ? 'work-permission' : 'chat-basic', {
        mutate: ANSWER,
        engine: (request) =>
          request.path === SELECT_PATH ? { json: { input_tokens: 1 }, until: load } : { status: 404, json: {} },
      });
      const project = join(fake.root, 'home', 'code', 'app');
      mkdirSync(project, { recursive: true });
      const pushed: ChatHostState[] = [];
      const off = fake.service.watchHost((event) => {
        if (event.type === 'state') pushed.push(event.state);
      });
      try {
        const svc = fake.service;
        const text = 'Plan the trip to Kyoto';
        const { conversation } = await svc.create(mode === 'work' ? { mode, text, cwd: project } : { mode, text });
        const id = conversation.id;
        let ends = 0;
        let synced = false;
        const detach = svc.watchConversation(id, (event) => {
          if (event.type === 'sync') synced = true;
          if (event.type === 'turn' && event.turn === null) ends += 1;
        });
        await until(() => synced, 5_000);
        const engine = await fake.engine();
        await until(() => engine.selects().length === 1, 5_000);
        const row = { id, mode, title: promptTitle(text) };
        expect((await svc.state()).unlisted).toMatchObject([row]);
        await until(() => pushed.at(-1)?.unlisted.some((info) => info.id === id) === true, 5_000);
        expect(pushed.at(-1)!.unlisted).toMatchObject([row]);
        if (mode === 'chat') expect(fake.reader.list().sessions.some((s) => s.id === id)).toBe(false);

        release();
        await until(() => ends === 1, 5_000);
        expect((await svc.state()).unlisted).toEqual([]);
        await until(() => pushed.at(-1)?.unlisted.length === 0, 5_000);

        detach();
        await svc.delete(id);
        expect((await svc.state()).unlisted).toEqual([]);
      } finally {
        off();
        release();
        await fake.close();
      }
    }, 20_000);
  }
});

interface Rig {
  fake: FakeService;
  svc: ChatService;
  mode: ListedMode;
  pushed: ChatHostState[];
  /** How the next select calls answer. */
  answer: (next: EngineAnswer) => void;
  /** The turn ends of the conversation `start` made, in order. */
  ends: ConversationEvent[];
  /** Creates a conversation whose first select answers `first` once `open` is called: no end is missed. */
  start: (text: string, first: EngineAnswer) => Promise<{ id: string; open: () => void }>;
  selects: () => number;
  listed: (id: string) => Promise<boolean>;
  pushedListed: (id: string) => boolean;
  close: () => Promise<void>;
}

async function rig(mode: ListedMode, mutate: (scenario: Json) => void): Promise<Rig> {
  let next: EngineAnswer = SELECTED;
  const fake = fakeService(mode === 'work' ? 'work-permission' : 'chat-basic', {
    mutate,
    engine: (request) => (request.path === SELECT_PATH ? next : { status: 404, json: {} }),
  });
  const project = join(fake.root, 'home', 'code', 'app');
  mkdirSync(project, { recursive: true });
  const pushed: ChatHostState[] = [];
  const off = fake.service.watchHost((event) => {
    if (event.type === 'state') pushed.push(event.state);
  });
  const ends: ConversationEvent[] = [];
  const detaches: Array<() => void> = [];
  const gates: Array<{ open: () => void }> = [];
  const svc = fake.service;
  const engine = await fake.engine();
  return {
    fake,
    svc,
    mode,
    pushed,
    answer: (a) => {
      next = a;
    },
    ends,
    start: async (text, first) => {
      const held = gate();
      gates.push(held);
      next = { ...first, until: held.promise };
      const { conversation } = await svc.create(mode === 'work' ? { mode, text, cwd: project } : { mode, text });
      const id = conversation.id;
      let synced = false;
      detaches.push(
        svc.watchConversation(id, (event) => {
          if (event.type === 'sync') synced = true;
          if (event.type === 'turn' && event.turn === null) ends.push(event);
        }),
      );
      // The watcher attaches after async reads (Work: the folder and its hooks); a turn end before it is not sent.
      await until(() => synced, 5_000);
      return { id, open: held.open };
    },
    selects: () => engine.selects().length,
    listed: async (id) => (await svc.state()).unlisted.some((info) => info.id === id),
    pushedListed: (id) => pushed.at(-1)?.unlisted.some((info) => info.id === id) === true,
    close: async () => {
      for (const held of gates) held.open();
      for (const detach of detaches) detach();
      off();
      await fake.close();
    },
  };
}

/** A prompt retry while its model load is held: listed again (state and push), and gone at its end. */
async function retryListed(r: Rig, id: string, text: string, selectsBefore: number): Promise<void> {
  const held = gate();
  r.answer({ ...SELECTED, until: held.promise });
  try {
    await r.svc.prompt(id, text);
    await until(() => r.selects() === selectsBefore + 1, 5_000);
    expect(await r.listed(id)).toBe(true);
    expect((await r.svc.state()).unlisted).toMatchObject([{ id, mode: r.mode }]);
    await until(() => r.pushedListed(id), 5_000);
    const endsBefore = r.ends.length;
    held.open();
    await until(() => r.ends.length === endsBefore + 1, 5_000);
    expect(await r.listed(id)).toBe(false);
    await until(() => r.pushed.at(-1)?.unlisted.length === 0, 5_000);
  } finally {
    held.open();
  }
}

describe('a retry of a first turn that never reached the agent is listed again', () => {
  // Mutation: an unconditional delete at the turn end → the retry is never listed.
  for (const mode of MODES) {
    it(`${mode}: the model load fails, the conversation leaves; a held retry is listed until its end`, async () => {
      const r = await rig(mode, ANSWER);
      try {
        const { id, open } = await r.start(TEXT, { status: 500, json: {} });
        expect(await r.listed(id)).toBe(true);
        open();
        await until(() => r.ends.length === 1, 5_000);
        expect(r.ends[0]).toMatchObject({ unsent: true, failure: { code: 'model-load-failed' } });
        expect(await r.listed(id)).toBe(false);
        await until(() => r.pushed.at(-1)?.unlisted.length === 0, 5_000);

        await retryListed(r, id, TEXT, 1);
        expect(r.ends[1]).toMatchObject({ outcome: 'completed' });
        expect(r.ends[1]).not.toHaveProperty('unsent');
      } finally {
        await r.close();
      }
    }, 20_000);

    it(`${mode}: Stop during the load, then a held retry is listed until its end`, async () => {
      const r = await rig(mode, ANSWER);
      try {
        const { id } = await r.start(TEXT, SELECTED);
        await until(() => r.selects() === 1, 5_000);
        expect(await r.listed(id)).toBe(true);
        expect(await r.svc.cancel(id)).toEqual({ cancelled: true });
        await until(() => r.ends.length === 1, 5_000);
        expect(r.ends[0]).toMatchObject({ unsent: true, outcome: 'cancelled' });
        expect(await r.listed(id)).toBe(false);

        await retryListed(r, id, TEXT, 1);
        expect(r.ends[1]).toMatchObject({ outcome: 'completed' });
      } finally {
        await r.close();
      }
    }, 20_000);

    it(`${mode}: a hook blocks the first prompt; a held retry is listed until its end`, async () => {
      const r = await rig(mode, HOOK_THEN_ANSWER);
      try {
        const { id, open } = await r.start(HOOK_TEXT, SELECTED);
        open();
        await until(() => r.ends.length === 1, 8_000);
        expect(r.ends[0]).toMatchObject({ outcome: 'hook-stopped' });
        expect(r.ends[0]).not.toHaveProperty('unsent');
        expect(await r.listed(id)).toBe(false);

        await retryListed(r, id, TEXT, 1);
        expect(r.ends[1]).toMatchObject({ outcome: 'completed' });
      } finally {
        await r.close();
      }
    }, 20_000);

    it(`${mode}: after a first turn the agent answered, a held later turn is never listed`, async () => {
      const r = await rig(mode, ANSWER);
      const held = gate();
      try {
        const { id, open } = await r.start(TEXT, SELECTED);
        open();
        await until(() => r.ends.length === 1, 5_000);
        expect(r.ends[0]).toMatchObject({ outcome: 'completed' });
        await until(() => r.pushed.at(-1)?.unlisted.length === 0, 5_000);

        const mark = r.pushed.length;
        r.answer({ ...SELECTED, until: held.promise });
        await r.svc.prompt(id, 'And the trip to Osaka');
        await until(() => r.selects() === 2, 5_000);
        await until(
          () => r.pushed.slice(mark).some((s) => s.active.some((a) => a.conversationId === id && a.busy)),
          5_000,
        );
        expect(await r.listed(id)).toBe(false);
        held.open();
        await until(() => r.ends.length === 2, 5_000);
        expect(await r.listed(id)).toBe(false);
        expect(r.pushed.slice(mark).some((s) => s.unlisted.some((info) => info.id === id))).toBe(false);
      } finally {
        held.open();
        await r.close();
      }
    }, 20_000);
  }
});
