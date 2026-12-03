/**
 * The model note on the host, with the fake agent: a prompt carries the note of the current model, as its last block,
 * when the model answering is not the one the model was last told of (the About block's model, the last typed prompt's,
 * or the About block's again after a compaction; read from `updates.jsonl` after an app restart or a rewind). Never on
 * a new conversation, never twice, never on a `continue`, never when the agent takes no embedded resources. A model
 * picked while the session was cold is set after its load: the agent restores the stored model there.
 */

import { readFileSync, realpathSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { parseUpdates, promptModels } from '../src/agent-sessions/transcript.js';
import { modelSwitchNote } from '../src/chat/agent/about.js';
import { MODEL_NOTE_NAME, promptParams } from '../src/chat/agent/profiles.js';
import { isModelNoteText, type AttachmentInput } from '../src/chat/attachment-rule.js';
import { CONTINUE_PROMPT } from '../src/chat/types.js';
import { endpointModel, fakeHost, noProviders, until, type FakeHost, type Json } from './helpers/chat-fake.js';

const MODEL = 'qwen3.5-4b';
const NEXT = 'qwen3.5-9b';
const ENDPOINT = [endpointModel(MODEL, `/models/${MODEL}`), endpointModel(NEXT, `/models/${NEXT}`)];

function chatDir(fake: FakeHost, id: string): string {
  return join(fake.paths.chatSessions, encodeURIComponent(realpathSync(fake.paths.chatWorkspace)), id);
}

function workDir(fake: FakeHost, id: string): string {
  return join(fake.agentHome, 'sessions', encodeURIComponent(realpathSync(fake.project)), id);
}

async function withHost(
  name: string,
  run: (fake: FakeHost) => Promise<void>,
  options: Parameters<typeof fakeHost>[1] = {},
): Promise<void> {
  let fake: FakeHost | null = null;
  fake = await fakeHost(name, {
    endpointModels: ENDPOINT,
    sessionDir: (id) => (fake === null ? null : options.mode === 'work' ? workDir(fake, id) : chatDir(fake, id)),
    ...options,
  });
  try {
    await run(fake);
  } finally {
    await fake.close();
  }
}

const prompts = (fake: FakeHost): Json[][] =>
  fake
    .sent()
    .filter((m) => m.method === 'session/prompt')
    .map((m) => (m.params as Json).prompt as Json[]);

const notesOf = (blocks: Json[]): Json[] =>
  blocks.filter((b) => b.type === 'resource' && isModelNoteText(String((b.resource as Json).text)));

/** The note block for NEXT as the fake host's endpoint and agent describe it. */
function nextNote(fake: FakeHost): Json {
  const text = modelSwitchNote({
    modelId: NEXT,
    model: { format: 'mlx', variant: 'MLX', path: `/models/${NEXT}` },
    contextTokens: 65_536,
    home: join(fake.root, 'home'),
  });
  return { type: 'resource', resource: { uri: `file:///attached/${MODEL_NOTE_NAME}`, mimeType: 'text/plain', text } };
}

async function send(fake: FakeHost, id: string, text: string, modelId: string): Promise<void> {
  expect((await fake.host.startTurn(id, text, { modelId }).done).outcome).toBe('completed');
}

/** A Control Panel restart, as the host sees it: a new agent process and no memory of the session. */
async function appRestart(fake: FakeHost, id: string): Promise<void> {
  await fake.host.restart();
  fake.host.forgetSession(id);
}

describe('promptParams with a model note', () => {
  it('puts the note after every other block', () => {
    const file: AttachmentInput = { kind: 'file', name: 'a.md', text: '# a\n' };
    const picture: AttachmentInput = { kind: 'image', mediaType: 'image/png', data: 'iVBORw0KGgoAAAANSUhEUg==' };
    const blocks = promptParams('s1', 'hi', [file, picture], undefined, 'NOTE').prompt as Json[];
    expect(blocks.map((b) => b.type)).toEqual(['text', 'resource', 'image', 'resource']);
    expect(blocks.at(-1)).toEqual({
      type: 'resource',
      resource: { uri: 'file:///attached/model-switch', mimeType: 'text/plain', text: 'NOTE' },
    });
    expect(promptParams('s1', 'hi')).toEqual({ sessionId: 's1', prompt: [{ type: 'text', text: 'hi' }] });
  });
});

describe('The model note on the host', () => {
  it('a new conversation gets none; a switch before its first prompt does', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: plain } = await fake.host.createSession({ modelId: MODEL });
      await send(fake, plain, 'one', MODEL);
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      await fake.host.setModel(id, NEXT);
      await send(fake, id, 'one', NEXT);
      const sent = prompts(fake);
      expect(sent[0]).toEqual([{ type: 'text', text: 'one' }]);
      expect(sent[1]).toEqual([{ type: 'text', text: 'one' }, nextNote(fake)]);
    });
  });

  // Mutation: never move `heard` after a prompt → the third prompt carries the note again → red.
  it('after a switch, the next prompt carries the note once; the disk shows no chip and the models', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      await send(fake, id, 'one', MODEL);
      await fake.host.setModel(id, NEXT);
      await send(fake, id, 'two', NEXT);
      await send(fake, id, 'three', NEXT);
      const sent = prompts(fake);
      expect(sent.map((blocks) => notesOf(blocks).length)).toEqual([0, 1, 0]);
      expect(sent[1]!.at(-1)).toEqual(nextNote(fake));
      const text = readFileSync(join(chatDir(fake, id), 'updates.jsonl'), 'utf8');
      expect(promptModels(text)).toEqual({ start: MODEL, heard: NEXT });
      const users = parseUpdates(text).transcript.filter((e) => e.kind === 'user');
      expect(users.map((e) => [e.text, e.kind === 'user' ? (e.attachments ?? []) : null])).toEqual([
        ['one', []],
        ['two', []],
        ['three', []],
      ]);
    });
  });

  // Mutation: read nothing from the disk after a restart (heard stays unknown or the old model) → red.
  it('after an app restart the disk says which model the model heard of last', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      await send(fake, id, 'one', MODEL);
      await fake.host.setModel(id, NEXT);
      await appRestart(fake, id);
      await send(fake, id, 'two', NEXT);
      await appRestart(fake, id);
      await send(fake, id, 'three', NEXT);
      expect(prompts(fake).map((blocks) => notesOf(blocks).length)).toEqual([0, 1, 0]);
      expect(fake.sent().filter((m) => m.method === 'session/set_model')).toHaveLength(1);
    });
  });

  // Mutation: drop the set_model after a cold load → the guard refuses the turn as model-unavailable → red.
  it('a model picked while the session is cold is set after its load, and the prompt carries the note', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      await send(fake, id, 'one', MODEL);
      await fake.host.restart();
      expect(fake.host.isHot(id)).toBe(false);
      await send(fake, id, 'two', NEXT);
      const methods = fake.sent().map((m) => m.method);
      const load = methods.lastIndexOf('session/load');
      expect(methods.indexOf('session/set_model', load)).toBeGreaterThan(load);
      expect(fake.sent().find((m) => m.method === 'session/set_model')?.params).toEqual({
        sessionId: id,
        modelId: NEXT,
      });
      expect(fake.host.sessionModel(id)).toBe(NEXT);
      expect(prompts(fake)[1]!.at(-1)).toEqual(nextNote(fake));
    });
  });

  // Mutation: keep `heard` through a compaction → the prompt after it carries no note → red.
  it('after a compaction the model hears again unless the model is the one the About block names', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      await send(fake, id, 'one', MODEL);
      await fake.host.setModel(id, NEXT);
      await send(fake, id, 'two', NEXT);
      expect(await fake.host.compact(id, { modelId: NEXT }, null).done).toBe('compacted');
      await send(fake, id, 'three', NEXT);
      expect(await fake.host.compact(id, { modelId: NEXT }, null).done).toBe('compacted');
      await appRestart(fake, id);
      await send(fake, id, 'four', NEXT);
      await fake.host.setModel(id, MODEL);
      expect(await fake.host.compact(id, { modelId: MODEL }, null).done).toBe('compacted');
      await send(fake, id, 'five', MODEL);
      expect(prompts(fake).map((blocks) => notesOf(blocks).length)).toEqual([0, 1, 1, 1, 0]);
    });
  }, 20_000);

  // Mutation: keep `heard` through a rewind → the prompt after it carries no note → red.
  it('after a rewind past the noted prompt, the next prompt carries the note again', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      await send(fake, id, 'one', MODEL);
      await fake.host.setModel(id, NEXT);
      await send(fake, id, 'two', NEXT);
      const rewind = { target: 1, mode: 'conversation' as const, tasks: [], schedules: [], runs: [], files: [] };
      expect(await fake.host.rewind(id, { modelId: NEXT }, rewind).done).toEqual({ outcome: 'done', restored: 0 });
      await send(fake, id, 'three', NEXT);
      expect(prompts(fake).map((blocks) => notesOf(blocks).length)).toEqual([0, 1, 1]);
    });
  });

  // Mutation: let a failed read of the session folder throw → the turn ends `agent-crashed` → red.
  it('a failed disk read never fails the turn: not known counts as another model', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, id, 'one', MODEL);
        await appRestart(fake, id);
        await send(fake, id, 'two', MODEL);
        expect(prompts(fake).map((blocks) => notesOf(blocks).length)).toEqual([0, 1]);
      },
      {
        sessionDir: () => {
          throw new Error('scan failed');
        },
      },
    );
  });

  it('no note on the continue after a length stop', async () => {
    await withHost(
      'work-length',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL, cwd: fake.project });
        await fake.host.setModel(id, NEXT);
        const done = await fake.host.startTurn(id, 'fix it', { modelId: NEXT, cwd: fake.project }).done;
        expect(done).toMatchObject({ outcome: 'completed', continues: 1 });
        const sent = prompts(fake);
        expect(sent).toHaveLength(2);
        expect(notesOf(sent[0]!)).toHaveLength(1);
        expect(sent[1]).toEqual(promptParams(id, CONTINUE_PROMPT).prompt);
      },
      {
        mode: 'work',
        providers: noProviders(),
        mutate: (s) => {
          ((s.prompts as Json[])[1]!.steps as Json[])[1] = { lengthError: { endAfterMs: 200 } };
        },
      },
    );
  });

  it('no note when the agent takes no embedded resources', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, id, 'one', MODEL);
        await fake.host.setModel(id, NEXT);
        await send(fake, id, 'two', NEXT);
        expect(prompts(fake)[1]).toEqual([{ type: 'text', text: 'two' }]);
      },
      { mutate: (s) => ((s.initialize as Json).embeddedContext = false) },
    );
  });

  // Mutation: send the note's turn as told when its prompt starts → the blocked prompt takes it, `two` has none → red.
  it('a prompt a hook blocks does not take the note: the next prompt carries it', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, id, 'one', MODEL);
        await fake.host.setModel(id, NEXT);
        const blocked = await fake.host.startTurn(id, 'deploy now', { modelId: NEXT }).done;
        expect(blocked.outcome).toBe('hook-stopped');
        await send(fake, id, 'two', NEXT);
        await send(fake, id, 'three', NEXT);
        expect(prompts(fake).map((blocks) => notesOf(blocks).length)).toEqual([0, 1, 1, 0]);
      },
      {
        mutate: (scenario) => {
          scenario.prompts = [
            {
              match: 'deploy',
              promptBlocked: { hook: 'global/policy:user_prompt_submit[0].hooks[0]', reason: 'no deploys' },
              steps: [],
            },
            ...(scenario.prompts as Json[]),
          ];
        },
      },
    );
  });

  // Mutation: send the note's turn as told when its prompt starts → the built-in takes it, `fix it` has none → red.
  it('a built-in that calls no model does not take the note', async () => {
    await withHost(
      'work-length',
      async (fake) => {
        const load = { modelId: MODEL, cwd: fake.project };
        const { sessionId: id } = await fake.host.createSession(load);
        await fake.host.setModel(id, NEXT);
        const runs = await fake.host.startTurn(id, '/workflow runs', { ...load, modelId: NEXT }).done;
        expect(runs.outcome).toBe('completed');
        expect(fake.records().filter((r) => r.kind === 'host-turn')).toHaveLength(1);
        for (const text of ['fix it', 'and this']) {
          expect((await fake.host.startTurn(id, text, { ...load, modelId: NEXT }).done).outcome).toBe('completed');
        }
        expect(prompts(fake).map((blocks) => notesOf(blocks).length)).toEqual([1, 1, 0]);
      },
      {
        mode: 'work',
        providers: noProviders(),
        mutate: (scenario) => {
          scenario.prompts = [{ match: '', steps: [{ text: 'Done.' }, { end: { stopReason: 'end_turn' } }] }];
          scenario.hostTurnText = { workflow: 'No runs.' };
        },
      },
    );
  });
});

describe('A model switch the agent answers late', () => {
  const lateSwitch =
    (ms: number) =>
    (scenario: Json): void => {
      (scenario.session as Json).setModelLateMs = ms;
      scenario.prompts = [
        { match: 'long', steps: [{ sleepMs: 12_000 }, { text: 'Done.' }, { end: { stopReason: 'end_turn' } }] },
        ...(scenario.prompts as Json[]),
      ];
    };
  const starts = (fake: FakeHost): number => fake.records().filter((r) => r.kind === 'start').length;

  // Mutation: send the cold turn's set_model with the 10 s hard deadline → the agent is stopped at 10 s and the other
  // conversation's turn ends with it → red.
  it('a switch past the 10 s hard deadline stops no agent; another conversation’s turn runs on', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, id, 'one', MODEL);
        const { sessionId: other } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, other, 'one', MODEL);
        await fake.host.restart();
        const long = fake.host.startTurn(other, 'long', { modelId: MODEL }).done;
        await send(fake, id, 'two', NEXT);
        const before = starts(fake);
        expect((await long).outcome).toBe('completed');
        expect(starts(fake)).toBe(before);
        expect(fake.host.sessionModel(id)).toBe(NEXT);
        expect(prompts(fake).at(-1)!.at(-1)).toEqual(nextNote(fake));
      },
      { mutate: lateSwitch(11_000) },
    );
  }, 40_000);

  // Mutation: go on after a missed set_model without the info check → the turn runs and completes → red.
  it('a switch the agent does not confirm in time fails that turn only, as agent-slow; the agent stays', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, id, 'one', MODEL);
        await fake.host.restart();
        const missed = await fake.host.startTurn(id, 'two', { modelId: NEXT }).done;
        expect(missed).toMatchObject({ unsent: true, failure: { code: 'agent-slow' } });
        const before = starts(fake);
        await new Promise((resolve) => setTimeout(resolve, 1_500));
        await send(fake, id, 'three', NEXT);
        expect(starts(fake)).toBe(before);
        expect(fake.host.sessionModel(id)).toBe(NEXT);
      },
      { mutate: lateSwitch(1_000), timings: { modelSwitchMs: 200 } },
    );
  }, 20_000);

  // Mutation: drop the turn's check after a shared load → the prompt goes out on the recap's model → red.
  it('a turn that joins a recap’s cold load runs on the turn’s model, not the recap’s', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        await send(fake, id, 'slow once', MODEL);
        await fake.host.restart();
        const loads = fake.sent().filter((m) => m.method === 'session/load').length;
        void fake.host.recap(id, { modelId: NEXT }).done;
        await until(() => fake.sent().filter((m) => m.method === 'session/load').length > loads);
        const turn = fake.host.startTurn(id, 'two', { modelId: MODEL });
        expect((await turn.done).outcome).toBe('completed');
        const switches = fake.sent().filter((m) => m.method === 'session/set_model');
        expect(switches.map((m) => (m.params as Json).modelId)).toEqual([NEXT, MODEL]);
        expect(fake.host.sessionModel(id)).toBe(MODEL);
        expect(promptModels(readFileSync(join(chatDir(fake, id), 'updates.jsonl'), 'utf8')).heard).toBe(MODEL);
      },
      {
        mutate: (scenario) => {
          scenario.prompts = [
            { match: 'slow once', steps: [{ slowLoad: 800 }, { text: 'ok' }, { end: { stopReason: 'end_turn' } }] },
            ...(scenario.prompts as Json[]),
          ];
        },
      },
    );
  }, 20_000);
});
