/**
 * The Context panel on the host and the service: `_x.ai/session/info` read only while the conversation is loaded, under
 * a soft deadline that never ends the agent, and never a start or a load for a panel. The use is measured from an
 * answer's end in the agent's current load, or from the context record of the last user turn while it holds, until
 * anything changes the count.
 */

import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { DiskContextParts } from '../src/agent-sessions/context-parts.js';
import type { UpdateLine } from '../src/agent-sessions/transcript.js';
import type { SessionInfoFacts } from '../src/chat/acp/messages.js';
import type { TraceCall, TurnQuery } from '../src/chat/context-sources.js';
import { Conversation, type HostView } from '../src/chat/conversation.js';
import { conversationContext } from '../src/chat/service.js';
import { applyConversationEvent, type ConversationState } from '../ui/src/lib/chat-store.js';
import { fakeHost, fakeService, until, type FakeHost, type FakeHostOptions, type Json } from './helpers/chat-fake.js';

const MODEL = 'qwen3.5-4b';
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

const gates: string[] = [];
afterEach(() => {
  for (const dir of gates.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function gate(): string {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-context-gate-'));
  gates.push(dir);
  return join(dir, 'go');
}

async function withHost(name: string, run: (fake: FakeHost) => Promise<void>, options: FakeHostOptions = {}) {
  const fake = await fakeHost(name, options);
  try {
    await run(fake);
  } finally {
    await fake.close();
  }
}

const asked = (fake: { sent(): Json[] }, method: string): Json[] => fake.sent().filter((m) => m.method === method);
const starts = (fake: { records(): Json[] }): number => fake.records().filter((r) => r.kind === 'start').length;

/**
 * One answer whose reply carries its own count (`input + output`, as the agent's last call gave it); every stored line
 * holds `stored`, the agent's estimate from before that answer.
 */
function measured(stored: number, input: number, output: number): (scenario: Json) => void {
  return (scenario) => {
    scenario.initialize = { models: [{ modelId: MODEL, totalContextTokens: 262144 }] };
    scenario.prompts = [
      {
        match: '',
        steps: [
          { text: 'Answer.', totalTokens: stored },
          { turnCompleted: { inputTokens: input, outputTokens: output } },
          {
            end: {
              stopReason: 'end_turn',
              meta: { promptId: true, totalTokens: input + output, inputTokens: input, outputTokens: output },
            },
          },
        ],
      },
    ];
  };
}

/** One answer that leaves the context at `used` tokens. */
function counted(used: number, window = 262144): (scenario: Json) => void {
  return (scenario) => {
    scenario.initialize = { models: [{ modelId: MODEL, totalContextTokens: window }] };
    scenario.prompts = [
      {
        match: '',
        steps: [
          { text: 'Answer.', totalTokens: used },
          { turnCompleted: { inputTokens: 400, outputTokens: 30 } },
          { end: { stopReason: 'end_turn' } },
        ],
      },
    ];
  };
}

const facts: SessionInfoFacts = {
  agentName: 'mlx-chat',
  model: MODEL,
  apiBackend: 'Messages',
  toolDefinitionsCount: 2,
  systemPromptTokens: 432,
  toolDefinitionsTokens: 261,
  usageCategories: [],
  used: 5_000,
  total: 262144,
  messageTokens: 4_300,
  freeTokens: 257144,
  compactionCount: 1,
  autoCompactThresholdPercent: 85,
  turnIndex: 2,
};

describe('conversationContext', () => {
  it('the parts need the numbers they show and a window; the use is the agent’s when the parts are there and none is measured', () => {
    const parts = {
      systemTokens: 432,
      toolCount: 2,
      toolTokens: 261,
      autoCompactPercent: 85,
      files: null,
      summaryTokens: null,
      kinds: null,
      counts: null,
      exact: false,
    };
    expect(conversationContext(facts, 4_000, false)).toEqual({ used: 5_000, measured: false, parts });
    // Right after a load the agent's count is its own estimate of the loaded items: a measured use wins.
    expect(conversationContext(facts, 4_000, true)).toEqual({ used: 4_000, measured: true, parts });
    // Cold: the parts a context record kept, when it holds.
    const kept = { system: 432, toolCount: 2, tools: 261, threshold: 85, categories: [] };
    expect(conversationContext(null, 4_000, true, kept)).toEqual({ used: 4_000, measured: true, parts });
    expect(conversationContext(facts, 4_000, false, { ...kept, system: 1 })).toMatchObject({ parts });
    expect(conversationContext(null, 4_000, false)).toEqual({ used: 4_000, measured: false, parts: null });
    // The agent's answer when its session gave none: zeros and no window.
    expect(conversationContext({ ...facts, total: 0, used: 0 }, 4_000, false)).toEqual({
      used: 4_000,
      measured: false,
      parts: null,
    });
    // The panel draws neither the agent's message estimate nor its compaction count: neither gates the parts.
    expect(conversationContext({ ...facts, messageTokens: null, compactionCount: null }, null, false)).toEqual({
      used: 5_000,
      measured: false,
      parts,
    });
    expect(conversationContext({ ...facts, autoCompactThresholdPercent: null }, 7, false)).toEqual({
      used: 7,
      measured: false,
      parts: null,
    });
    expect(conversationContext({ ...facts, used: null }, 7, true)).toEqual({ used: 7, measured: true, parts });
    expect(conversationContext(facts, null, true)).toEqual({ used: 5_000, measured: true, parts });
  });

  it('the session folder adds files, summary and kinds; with no agent and no record it gives system and tools', () => {
    const disk: DiskContextParts = {
      system: 500,
      tools: { count: 3, tokens: 300 },
      files: { rules: 40, skills: 50, mcp: 6 },
      summary: null,
      kinds: {
        user: 1,
        attachments: 0,
        pictures: 0,
        replies: 2,
        thinking: 3,
        toolCalls: 4,
        toolResults: 5,
        background: 0,
      },
      counts: { pictures: 0, toolCalls: 1, toolResults: 1 },
      wire: null,
    };
    const extra = { files: disk.files, summaryTokens: null, kinds: disk.kinds, counts: disk.counts, exact: false };
    // The agent's own estimates win over the folder's while it is loaded, and the record's when cold.
    expect(conversationContext(facts, 4_000, false, null, disk, 70)).toEqual({
      used: 5_000,
      measured: false,
      parts: { systemTokens: 432, toolCount: 2, toolTokens: 261, autoCompactPercent: 85, ...extra },
    });
    const kept = { system: 432, toolCount: 2, tools: 261, threshold: 85, categories: [] };
    expect(conversationContext(null, 4_000, true, kept, disk, 70)).toMatchObject({
      parts: { systemTokens: 432, autoCompactPercent: 85, files: disk.files },
    });
    expect(conversationContext(null, 4_000, false, null, disk, 70)).toEqual({
      used: 4_000,
      measured: false,
      parts: { systemTokens: 500, toolCount: 3, toolTokens: 300, autoCompactPercent: 70, ...extra },
    });
    expect(conversationContext(null, 4_000, false, null, disk, null)).toMatchObject({
      parts: { autoCompactPercent: null },
    });
    // A folder with no system item or no tools file cannot split the context alone.
    expect(conversationContext(null, 4_000, false, null, { ...disk, tools: null }, 70).parts).toBeNull();
    expect(conversationContext(null, 4_000, false, null, { ...disk, system: null }, 70).parts).toBeNull();
  });
});

const HOST_VIEW: HostView = {
  turn: null,
  interactions: [],
  compaction: null,
  hookRun: null,
  recap: null,
  runs: [],
  live: { helpers: [], agents: [], tasks: [], schedules: [], reports: [], stoppedByYou: [] },
  commands: null,
};

/** A live `turn_completed`: its stop reason and the model calls of its turn. */
const turnEnd = (stopReason: string, modelCalls = 1): UpdateLine => ({
  xai: true,
  update: { sessionUpdate: 'turn_completed', prompt_id: 'p', stop_reason: stopReason, usage: { modelCalls } },
  meta: undefined,
});

describe('the measure on the conversation', () => {
  it('starts at an end_turn with model calls; a new count, model change, finished compaction, reload or rewind ends it', () => {
    const conversation = new Conversation(
      {
        id: 'c-measure',
        mode: 'chat',
        title: 'Measure',
        cwd: null,
        modelId: MODEL,
        createdAt: 1,
        updatedAt: 1,
        hot: true,
        permissionMode: 'ask',
      },
      { needles: () => [], flushMs: 1 },
    );
    const answer = (): void => conversation.applyLine(turnEnd('end_turn'));
    conversation.seed([], [], null, 900);
    expect(conversation.contextMeasured()).toBe(false);
    conversation.applyLine({
      xai: false,
      update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Hi' } },
      meta: { totalTokens: 1_000 },
    });
    expect(conversation.contextMeasured()).toBe(false);
    answer();
    expect([conversation.contextUsed(), conversation.contextMeasured()]).toEqual([1_000, true]);

    // A count after the answer (an advertise between turns) is the agent's estimate again.
    conversation.applyLine({
      xai: false,
      update: { sessionUpdate: 'available_commands_update', availableCommands: [] },
      meta: { totalTokens: 1_100 },
    });
    expect([conversation.contextUsed(), conversation.contextMeasured()]).toEqual([1_100, false]);

    // An end with no model call (a blocked prompt) or a stopped one is no answer.
    conversation.applyLine(turnEnd('end_turn', 0));
    expect(conversation.contextMeasured()).toBe(false);
    answer();
    conversation.applyLine(turnEnd('cancelled'));
    expect(conversation.contextMeasured()).toBe(false);
    answer();
    conversation.applyLine({ ...turnEnd('end_turn'), meta: { cancellationCategory: 'action_stationarity' } });
    expect(conversation.contextMeasured()).toBe(false);

    answer();
    conversation.modelSwitch('qwen3.5-9b');
    expect(conversation.contextMeasured()).toBe(false);

    // A finished compaction whose count is not lower leaves the shown count as it was, and no longer the agent's.
    answer();
    conversation.applyLine({
      xai: true,
      update: { sessionUpdate: 'auto_compact_completed', tokens_before: 1_100, tokens_after: 2_000 },
      meta: undefined,
    });
    expect([conversation.contextUsed(), conversation.contextMeasured()]).toEqual([1_100, false]);

    // A prompt that leaves the thread without a turn end (a start held back, never sent) keeps the count the agent's.
    answer();
    conversation.userPrompt('blocked');
    conversation.dropTypedPrompt(HOST_VIEW);
    expect(conversation.contextMeasured()).toBe(true);

    conversation.agentUnloaded();
    expect(conversation.contextMeasured()).toBe(false);

    answer();
    conversation.cut(1, HOST_VIEW);
    expect(conversation.contextMeasured()).toBe(false);
  });
});

describe('the Context panel on the host', () => {
  it('reads the loaded session, also while an answer runs; nothing for a session it does not hold', async () => {
    const go = gate();
    await withHost(
      'chat-basic',
      async (fake) => {
        expect(await fake.host.contextInfo('nobody')).toBeNull();
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        const before = asked(fake, '_x.ai/session/info').length;
        const turn = fake.host.startTurn(id, 'hello', { modelId: MODEL });
        await until(() => fake.host.isBusy(id) && asked(fake, 'session/prompt').length === 1, 5_000);
        await sleep(50);
        const info = await fake.host.contextInfo(id);
        expect(info).toMatchObject({
          used: 1_234,
          total: 262144,
          systemPromptTokens: 432,
          toolDefinitionsCount: 2,
          toolDefinitionsTokens: 261,
          messageTokens: 541,
          compactionCount: 0,
          autoCompactThresholdPercent: 85,
        });
        expect(asked(fake, '_x.ai/session/info').slice(before)).toEqual([
          expect.objectContaining({ params: { sessionId: id } }),
        ]);
        writeFileSync(go, '');
        expect((await turn.done).outcome).toBe('completed');
      },
      {
        mutate: (scenario) => {
          scenario.initialize = { models: [{ modelId: MODEL, totalContextTokens: 262144 }] };
          scenario.prompts = [
            {
              match: '',
              steps: [
                { text: 'Half', totalTokens: 1_234 },
                { holdOn: go },
                { text: ' done.' },
                { turnCompleted: { inputTokens: 400, outputTokens: 30 } },
                { end: { stopReason: 'end_turn' } },
              ],
            },
          ];
        },
      },
    );
  }, 20_000);

  it('a late answer misses the soft deadline: no parts, and the agent lives on', async () => {
    await withHost(
      'chat-basic',
      async (fake) => {
        const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
        const pid = fake.records().find((r) => r.kind === 'start')!.pid as number;
        const asked0 = Date.now();
        expect(await fake.host.contextInfo(id)).toBeNull();
        expect(Date.now() - asked0).toBeLessThan(250);
        await sleep(400);
        expect(starts(fake)).toBe(1);
        expect(() => process.kill(pid, 0)).not.toThrow();
        expect(fake.host.isHot(id)).toBe(true);
        expect((await fake.host.startTurn(id, 'hi', { modelId: MODEL }).done).outcome).toBe('completed');
      },
      {
        timings: { contextInfoMs: 100 },
        mutate: (scenario) => {
          (scenario.session as Json).infoLateMs = 300;
        },
      },
    );
  }, 20_000);

  it('nothing once the process stopped: the panel starts no agent', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: id } = await fake.host.createSession({ modelId: MODEL });
      expect(await fake.host.contextInfo(id)).not.toBeNull();
      await fake.host.restart();
      expect(await fake.host.contextInfo(id)).toBeNull();
      await sleep(50);
      expect(starts(fake)).toBe(1);
    });
  }, 20_000);

  it('a session the new process has not loaded is not asked, while another one runs there', async () => {
    await withHost('chat-basic', async (fake) => {
      const { sessionId: old } = await fake.host.createSession({ modelId: MODEL });
      await fake.host.restart();
      const { sessionId: fresh } = await fake.host.createSession({ modelId: MODEL });
      expect(starts(fake)).toBe(2);
      const before = asked(fake, '_x.ai/session/info').length;
      expect(await fake.host.contextInfo(old)).toBeNull();
      expect(asked(fake, '_x.ai/session/info').slice(before)).toEqual([]);
      expect(await fake.host.contextInfo(fresh)).not.toBeNull();
    });
  }, 20_000);
});

describe('the Context panel through the service', () => {
  it('hot: the agent’s parts and measured use; cold after a restart: the stored use, not measured, no parts, no agent start', async () => {
    const fake = fakeService('chat-basic', { mutate: counted(4_321) });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      expect(await fake.service.context(id)).toEqual({
        used: 4_321,
        measured: true,
        parts: {
          systemTokens: 432,
          toolCount: 2,
          toolTokens: 261,
          autoCompactPercent: 85,
          files: null,
          summaryTokens: null,
          kinds: null,
          counts: null,
          exact: false,
        },
      });
      await fake.service.close();
      // A reply with no counts of its own leaves no context record.
      expect(existsSync(join(fake.paths.context, `${id}.json`))).toBe(false);
      const next = fake.restart();
      const startsBefore = starts(fake);
      const infoBefore = asked(fake, '_x.ai/session/info').length;
      expect(await next.context(id)).toEqual({ used: 4_321, measured: false, parts: null });
      await sleep(50);
      expect(starts(fake)).toBe(startsBefore);
      expect(asked(fake, '_x.ai/session/info').length).toBe(infoBefore);
      expect(asked(fake, 'session/load')).toEqual([]);
      await expect(next.context('no-such-id')).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
    } finally {
      await fake.close();
    }
  }, 30_000);

  it('after Compact now the use drops and is no longer measured, until the next answer ends', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        counted(41_000)(scenario);
        scenario.compactNow = { tokensBefore: 41_000, tokensAfter: 9_000 };
      },
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      expect(await fake.service.context(id)).toMatchObject({ used: 41_000, measured: true, parts: { toolCount: 2 } });
      expect(await fake.service.compact(id)).toEqual({});
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      expect(await fake.service.context(id)).toMatchObject({ used: 9_000, measured: false, parts: { toolCount: 2 } });
      await fake.service.prompt(id, 'again');
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      expect(await fake.service.context(id)).toMatchObject({ used: 41_000, measured: true });
    } finally {
      await fake.close();
    }
  }, 30_000);

  it('measured only after an answer of the agent’s current load: not after its restart, a load, a model switch or a rewind', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        counted(4_321)(scenario);
        (scenario.initialize as Json).models = [
          { modelId: MODEL, totalContextTokens: 262144 },
          { modelId: 'qwen3.5-9b', totalContextTokens: 262144 },
        ];
      },
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'one' });
      const id = conversation.id;
      // A page stays attached: the agent's stop re-reads the disk for it instead of dropping the transcript.
      let state: ConversationState | null = null;
      const off = svc.watchConversation(id, (event) => {
        const next = applyConversationEvent(state, event);
        if (next !== 'resync') state = next;
      });
      const page = (): ConversationState | null => state;
      const answered = async (): Promise<void> => {
        await until(() => !svc.busyConversations().includes(id) && page()?.turn === null, 8_000);
      };
      await answered();
      expect(await svc.context(id)).toMatchObject({ used: 4_321, measured: true });

      // The agent stops: the stored count is the one written before the answer.
      await svc.agentAction({ action: 'restart', mode: 'chat' });
      expect(await svc.context(id)).toEqual({ used: 4_321, measured: false, parts: null });

      // A load with no answer after it: the agent counts the loaded items by its own estimate.
      expect(await svc.recap(id)).toEqual({});
      await until(() => page()?.recap == null && page()!.entries.some((e) => e.kind === 'recap'), 8_000);
      expect(asked(fake, 'session/load')).toHaveLength(1);
      expect(await svc.context(id)).toMatchObject({ measured: false, parts: { toolCount: 2 } });

      await svc.prompt(id, 'two');
      await answered();
      expect(await svc.context(id)).toMatchObject({ used: 4_321, measured: true });

      await svc.patch(id, { modelId: 'qwen3.5-9b' });
      expect(await svc.context(id)).toMatchObject({ measured: false });

      await svc.prompt(id, 'three');
      await answered();
      expect(await svc.context(id)).toMatchObject({ measured: true });
      const at = page()!.entries.findIndex((e) => e.kind === 'user' && e.text === 'three');
      const plan = await svc.rewindPlan(id, at, page()!.entries[at]!.ts);
      await svc.rewind(id, { token: plan.token, mode: 'conversation' });
      await until(() => page()?.rewindEnd != null, 8_000);
      expect(await svc.context(id)).toMatchObject({ measured: false });
      off();
    } finally {
      await fake.close();
    }
  }, 40_000);
});

describe('the context record', () => {
  const PARTS = {
    systemTokens: 432,
    toolCount: 2,
    toolTokens: 261,
    autoCompactPercent: 85,
    files: null,
    summaryTokens: null,
    kinds: null,
    counts: null,
    exact: false,
  };

  it('a user turn’s own count shows measured and is kept: cold after a restart, its count and parts, no agent start', async () => {
    const fake = fakeService('chat-basic', { mutate: measured(44_094, 44_111, 1_615) });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      // The agent's own count is the last stored estimate: the reply's count wins.
      expect(await fake.service.context(id)).toEqual({ used: 45_726, measured: true, parts: PARTS });
      // The agent stops with no page attached: the base goes, and the next read seeds it again from disk.
      await fake.service.agentAction({ action: 'restart', mode: 'chat' });
      expect(await fake.service.context(id)).toEqual({ used: 45_726, measured: true, parts: PARTS });
      await fake.service.close();
      const file = join(fake.paths.context, `${id}.json`);
      expect(statSync(file).mode & 0o777).toBe(0o600);
      const record = JSON.parse(readFileSync(file, 'utf8')) as Json;
      expect(record).toMatchObject({
        v: 1,
        used: 45_726,
        model: MODEL,
        parts: { system: 432, toolCount: 2, tools: 261, threshold: 85 },
      });
      expect((record.parts as Json).categories).toContainEqual({ label: 'Skills', tokens: 94, detail: '1 skill' });

      const next = fake.restart();
      const startsBefore = starts(fake);
      const infoBefore = asked(fake, '_x.ai/session/info').length;
      expect(await next.context(id)).toEqual({ used: 45_726, measured: true, parts: PARTS });
      await sleep(50);
      expect(starts(fake)).toBe(startsBefore);
      expect(asked(fake, '_x.ai/session/info').length).toBe(infoBefore);
      expect(asked(fake, 'session/load')).toEqual([]);

      await next.delete(id);
      expect(existsSync(file)).toBe(false);
    } finally {
      await fake.close();
    }
  }, 30_000);

  it('every reseed from disk takes the record’s count, and a load’s own count outside a turn stays out', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        measured(44_094, 44_111, 1_615)(scenario);
        scenario.session = { ...(scenario.session as Json | undefined), loadTotalTokens: 28_537 };
      },
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'one' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      await fake.service.close();

      // A new app run reads the conversation from disk.
      const svc = fake.restart();
      let state: ConversationState | null = null;
      let syncs = 0;
      const off = svc.watchConversation(id, (event) => {
        if (event.type === 'sync') syncs += 1;
        const next = applyConversationEvent(state, event);
        if (next !== 'resync') state = next;
      });
      const page = (): ConversationState | null => state;
      await until(() => page() !== null, 5_000);
      expect(page()!.contextUsed).toBe(45_726);
      expect(await svc.context(id)).toEqual({ used: 45_726, measured: true, parts: PARTS });

      // A load with no turn: the agent's count after it is its own estimate of the loaded items.
      expect(await svc.recap(id)).toEqual({});
      await until(() => page()?.recap == null && page()!.entries.some((e) => e.kind === 'recap'), 8_000);
      expect(asked(fake, 'session/load')).toHaveLength(1);
      expect(page()!.contextUsed).toBe(45_726);
      expect(await svc.context(id)).toEqual({ used: 45_726, measured: true, parts: PARTS });

      // The agent stops with the page attached: the page is read again from disk.
      const before = syncs;
      await svc.agentAction({ action: 'restart', mode: 'chat' });
      await until(() => syncs > before, 5_000);
      expect(page()!.contextUsed).toBe(45_726);
      expect(await svc.context(id)).toEqual({ used: 45_726, measured: true, parts: PARTS });

      off();
    } finally {
      await fake.close();
    }
  }, 40_000);

  it('stops holding after a model switch or a finished compaction; a fork gets none', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        measured(44_094, 44_111, 1_615)(scenario);
        (scenario.initialize as Json).models = [
          { modelId: MODEL, totalContextTokens: 262144 },
          { modelId: 'qwen3.5-9b', totalContextTokens: 262144 },
        ];
        scenario.compactNow = { tokensBefore: 45_726, tokensAfter: 9_000 };
      },
    });
    try {
      const svc = fake.service;
      const { conversation: first } = await svc.create({ mode: 'chat', text: 'one' });
      const { conversation: second } = await svc.create({ mode: 'chat', text: 'two' });
      await until(() => svc.busyConversations().length === 0, 8_000);
      await svc.patch(first.id, { modelId: 'qwen3.5-9b' });
      expect(await svc.context(first.id)).toMatchObject({ measured: false });
      expect(await svc.compact(second.id)).toEqual({});
      await until(() => !svc.busyConversations().includes(second.id), 5_000);
      expect(await svc.context(second.id)).toMatchObject({ used: 9_000, measured: false });
      const { id: copy } = await svc.fork(second.id);
      await svc.close();
      expect(existsSync(join(fake.paths.context, `${first.id}.json`))).toBe(true);
      expect(existsSync(join(fake.paths.context, `${copy}.json`))).toBe(false);

      const next = fake.restart();
      expect(await next.context(first.id)).toMatchObject({ used: 44_094, measured: false, parts: null });
      expect(await next.context(second.id)).toMatchObject({ measured: false, parts: null });
      expect(await next.context(copy)).toMatchObject({ measured: false, parts: null });
    } finally {
      await fake.close();
    }
  }, 40_000);

  it('a reply that did not end on the model’s answer keeps no count: its total and last call are an older answer’s', async () => {
    // The agent's total and last call move only with a model answer: a stop or a loop stop keeps the older pair.
    const stale = { promptId: true, totalTokens: 45_726, inputTokens: 44_111, outputTokens: 1_615 };
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        measured(44_094, 44_111, 1_615)(scenario);
        const first = (scenario.prompts as Json[])[0]!;
        first.match = 'one';
        scenario.prompts = [
          first,
          {
            match: 'stopped',
            steps: [
              { text: 'More.', totalTokens: 52_000 },
              { turnCompleted: { stopReason: 'cancelled', inputTokens: 1, outputTokens: 1 } },
              { end: { stopReason: 'cancelled', meta: { ...stale, cancellationCategory: 'UserCancelled' } } },
            ],
          },
          {
            match: 'looped',
            steps: [
              { text: 'Again.', totalTokens: 53_000 },
              { turnCompleted: { stopReason: 'cancelled', inputTokens: 1, outputTokens: 1 } },
              { end: { stopReason: 'end_turn', meta: { ...stale, cancellationCategory: 'action_stationarity' } } },
            ],
          },
        ];
      },
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'one' });
      const id = conversation.id;
      await until(() => !svc.busyConversations().includes(id), 5_000);
      expect(await svc.context(id)).toMatchObject({ used: 45_726, measured: true });
      await svc.prompt(id, 'stopped');
      await until(() => !svc.busyConversations().includes(id), 5_000);
      expect(await svc.context(id)).toMatchObject({ used: 52_000, measured: false });
      await svc.prompt(id, 'looped');
      await until(() => !svc.busyConversations().includes(id), 5_000);
      expect(await svc.context(id)).toMatchObject({ used: 53_000, measured: false });
      await svc.close();

      const next = fake.restart();
      expect(await next.context(id)).toEqual({ used: 53_000, measured: false, parts: null });
    } finally {
      await fake.close();
    }
  }, 40_000);

  it('a prompt or an answer’s step after the newest turn end (the agent died mid-turn) ends the hold', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        measured(44_094, 44_111, 1_615)(scenario);
        const first = (scenario.prompts as Json[])[0]!;
        first.match = 'one';
        scenario.prompts = [first, { match: 'two', steps: [{ text: 'Partial.', totalTokens: 47_000 }, { exit: 1 }] }];
      },
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'one' });
      const id = conversation.id;
      await until(() => !svc.busyConversations().includes(id), 5_000);
      expect(await svc.context(id)).toMatchObject({ used: 45_726, measured: true });
      await svc.prompt(id, 'two');
      await until(() => !svc.busyConversations().includes(id), 8_000);
      expect(await svc.context(id)).toMatchObject({ used: 47_000, measured: false });
      await svc.close();

      const next = fake.restart();
      expect(await next.context(id)).toEqual({ used: 47_000, measured: false, parts: null });
    } finally {
      await fake.close();
    }
  }, 40_000);
});

describe('the session folder and the engine’s trace rows', () => {
  /** Filler items the agent would keep: its system prompt, its setup, one prompt, one answer with a tool call. */
  function writeFolder(dir: string): void {
    const items = [
      { type: 'system', content: 'x'.repeat(2_000) },
      { type: 'user', content: [{ type: 'text', text: `<user_info>${'x'.repeat(400)}</user_info>` }] },
      {
        type: 'user',
        synthetic_reason: 'system_reminder',
        content: [{ type: 'text', text: `<system-reminder>\nThe following skills are available${'x'.repeat(800)}` }],
      },
      { type: 'user', prompt_index: 0, content: [{ type: 'text', text: '<user_query>\nxxxx\n</user_query>' }] },
      { type: 'assistant', content: 'x'.repeat(40), tool_calls: [{ id: 'c', name: 'n', arguments: 'x'.repeat(80) }] },
      { type: 'tool_result', tool_call_id: 'c', content: 'x'.repeat(4_000) },
    ];
    writeFileSync(join(dir, 'chat_history.jsonl'), items.map((item) => JSON.stringify(item)).join('\n') + '\n');
    const tool = { type: 'function', function: { name: 'n', description: 'x'.repeat(100), parameters: {} } };
    writeFileSync(join(dir, 'tool_definitions.json'), JSON.stringify([tool, tool]));
  }

  const FOLDER = {
    files: { rules: 105, skills: 213, mcp: 0 },
    summaryTokens: null,
    kinds: {
      user: 7,
      attachments: 0,
      pictures: 0,
      replies: 10,
      thinking: 0,
      toolCalls: 20,
      toolResults: 1_000,
      background: 0,
    },
    counts: { pictures: 0, toolCalls: 1, toolResults: 1 },
    exact: false,
  };

  it('cold with no record: system, tools and kinds from the folder, the agent’s default threshold; hot: the agent’s split', async () => {
    const fake = fakeService('chat-basic', { mutate: counted(4_321) });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      writeFolder(fake.reader.scan().sessions.get(id)!.dir);
      expect(await fake.service.context(id)).toEqual({
        used: 4_321,
        measured: true,
        parts: { systemTokens: 432, toolCount: 2, toolTokens: 261, autoCompactPercent: 85, ...FOLDER },
      });
      await fake.service.close();
      const next = fake.restart();
      expect(await next.context(id)).toEqual({
        used: 4_321,
        measured: false,
        parts: { systemTokens: 500, toolCount: 2, toolTokens: 50, autoCompactPercent: 85, ...FOLDER },
      });
      expect(asked(fake, 'session/load')).toEqual([]);
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutations: seed from the record only → the cold use is not measured; read signals.json after the guess → no
  // threshold; take the folder's summary first → the older summary's 25.
  it('mlx-agent v0.3.10, cold with no record: the turn end’s count, the threshold of signals.json, the compaction’s summary', async () => {
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        measured(44_094, 44_111, 1_615)(scenario);
        const steps = (scenario.prompts as Json[])[0]!.steps as Json[];
        (steps[1]!.turnCompleted as Json).totalTokens = 45_726;
        scenario.compactNow = { tokensBefore: 45_726, tokensAfter: 9_000, summaryTokens: 4_210 };
      },
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      const dir = fake.reader.scan().sessions.get(id)!.dir;
      writeFolder(dir);
      writeFileSync(join(dir, 'signals.json'), JSON.stringify({ turnCount: 1, autoCompactThresholdPercent: 70 }));
      await fake.service.close();
      // A threshold of the user's own: only the agent can say which one it took.
      writeFileSync(join(fake.paths.chatAgent, 'config.toml'), '[session]\nauto_compact_threshold_percent = 70\n');
      rmSync(join(fake.paths.context, `${id}.json`));

      const next = fake.restart();
      expect(await next.context(id)).toEqual({
        used: 45_726,
        measured: true,
        parts: { systemTokens: 500, toolCount: 2, toolTokens: 50, autoCompactPercent: 70, ...FOLDER },
      });
      await next.close();

      // A compaction with its summary's size: that size is the Summary part, over the folder's older item.
      const items = readFileSync(join(dir, 'chat_history.jsonl'), 'utf8');
      const text = `This session is being continued ${'x'.repeat(68)}`;
      const older = { type: 'user', synthetic_reason: 'compaction_meta', content: [{ type: 'text', text }] };
      writeFileSync(join(dir, 'chat_history.jsonl'), `${items}${JSON.stringify(older)}\n`);
      const after = fake.restart();
      expect(await after.context(id)).toMatchObject({ parts: { summaryTokens: 25 } });
      expect(await after.compact(id)).toEqual({});
      await until(() => !after.busyConversations().includes(id), 5_000);
      await after.close();
      const last = fake.restart();
      // The compaction's own count stands, an estimate: never the 45,726 the turn end measured before it.
      expect(await last.context(id)).toMatchObject({ used: 9_000, measured: false, parts: { summaryTokens: 4_210 } });
    } finally {
      await fake.close();
    }
  }, 40_000);

  it('the trace rows of the newest turn give its count when they check out: kept as its record, read once', async () => {
    let calls: readonly TraceCall[] | null = [];
    const queries: TurnQuery[] = [];
    let clock = 0;
    const fake = fakeService('chat-basic', {
      mutate: counted(4_321),
      now: () => Date.now() + clock,
      readTraceCalls: async (query) => {
        queries.push(query);
        return calls;
      },
    });
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      writeFolder(fake.reader.scan().sessions.get(id)!.dir);
      // Measured in this load: the rows are not read.
      expect(await fake.service.context(id)).toMatchObject({ used: 4_321, measured: true });
      expect(queries).toEqual([]);
      await fake.service.close();

      // Rows that do not add up to the stored turn: the stored count stays an estimate.
      let svc = fake.restart();
      const other: TraceCall = {
        traceId: 't',
        ts: 0,
        promptTokens: 400,
        outputTokens: 31,
        reasoningTokens: null,
        promptParts: null,
        toolCount: 2,
        clientSession: null,
        clientCall: null,
        clientTurn: null,
      };
      calls = [other];
      expect(await svc.context(id)).toMatchObject({ used: 4_321, measured: false });
      expect(queries).toHaveLength(1);
      expect(queries[0]!.model.toLowerCase()).toBe(MODEL);
      expect(queries[0]!.to - queries[0]!.from).toBeGreaterThan(0);
      // Not long after the turn the rows may still be on their way: they are read again.
      calls = [{ ...other, toolCount: 9 }];
      expect(await svc.context(id)).toMatchObject({ measured: false });
      expect(queries).toHaveLength(2);
      // Later a read the worker did not answer is no miss: it is asked again.
      clock = 10 * 60_000;
      calls = null;
      expect(await svc.context(id)).toMatchObject({ measured: false });
      expect(await svc.context(id)).toMatchObject({ measured: false });
      expect(queries).toHaveLength(4);
      // Rows read that do not check out are a miss, kept.
      calls = [{ ...other, toolCount: 9 }];
      expect(await svc.context(id)).toMatchObject({ measured: false });
      expect(await svc.context(id)).toMatchObject({ measured: false });
      expect(queries).toHaveLength(5);
      await svc.close();

      svc = fake.restart();
      calls = [{ ...other, outputTokens: 30 }];
      expect(await svc.context(id)).toMatchObject({ used: 430, measured: true, parts: { toolCount: 2 } });
      expect(queries).toHaveLength(6);
      await svc.close();
      const record = JSON.parse(readFileSync(join(fake.paths.context, `${id}.json`), 'utf8')) as Json;
      expect(record).toMatchObject({ v: 1, used: 430, model: MODEL, parts: null });

      // The record holds now: the next run shows its count without the rows.
      svc = fake.restart();
      expect(await svc.context(id)).toMatchObject({ used: 430, measured: true });
      expect(queries).toHaveLength(6);
    } finally {
      await fake.close();
    }
  }, 40_000);

  it('the server sized the final call: every part is exact while the file is that call’s; a delete removes it', async () => {
    const sizesDir = mkdtempSync(join(tmpdir(), 'mlx-context-sizes-'));
    gates.push(sizesDir);
    let queries = 0;
    let rows: TraceCall[] = [];
    const fake = fakeService('chat-basic', {
      mutate: measured(44_000, 400, 30),
      contextSizes: sizesDir,
      readTraceCalls: async () => {
        queries += 1;
        return rows;
      },
    });
    const sizes = (traceId: string) => ({
      v: 1,
      traceId,
      ts: 1,
      promptTokens: 400,
      outputTokens: 30,
      tools: 50,
      open: 2,
      messages: [
        { r: 's', n: 100 },
        { r: 'u', n: 40 },
        { r: 'u', n: 60 },
        { r: 'u', n: 10 },
        { r: 'a', n: 30, tc: 8 },
        { r: 't', n: 108 },
      ],
    });
    const exact = {
      used: 430,
      measured: true,
      parts: {
        systemTokens: 100,
        toolCount: 2,
        toolTokens: 50,
        autoCompactPercent: 85,
        files: { rules: 40, skills: 60, mcp: 0 },
        summaryTokens: null,
        kinds: {
          user: 10,
          attachments: 0,
          pictures: 0,
          replies: 2 + 22 + 20,
          thinking: 10,
          toolCalls: 8,
          toolResults: 108,
          background: 0,
        },
        counts: FOLDER.counts,
        exact: true,
      },
    };
    try {
      const { conversation } = await fake.service.create({ mode: 'chat', text: 'hello there' });
      const id = conversation.id;
      await until(() => !fake.service.busyConversations().includes(id), 5_000);
      writeFolder(fake.reader.scan().sessions.get(id)!.dir);
      rows = [
        {
          traceId: 'final',
          ts: Date.now(),
          promptTokens: 400,
          outputTokens: 30,
          reasoningTokens: 10,
          promptParts: {
            system: 100,
            tools: 50,
            user: 110,
            thinking: 0,
            text: 24,
            toolCalls: 8,
            toolResults: 108,
            images: 0,
          },
          toolCount: 2,
          clientSession: id,
          clientCall: 'turn',
          clientTurn: 1,
        },
      ];
      await fake.service.close();
      // Cold, the context record holds. No size file: the estimates, and no row is read.
      const next = fake.restart();
      expect(await next.context(id)).toMatchObject({ used: 430, measured: true, parts: { exact: false } });
      expect(queries).toBe(0);
      const file = join(sizesDir, `${id}.json`);
      writeFileSync(file, JSON.stringify(sizes('final')));
      expect(await next.context(id)).toEqual(exact);
      expect(await next.context(id)).toEqual(exact);
      expect(queries).toBe(1);
      // A newer call's file: the estimates again.
      writeFileSync(file, JSON.stringify(sizes('newer')));
      expect(await next.context(id)).toMatchObject({ used: 430, parts: { exact: false, systemTokens: 432 } });
      writeFileSync(file, JSON.stringify(sizes('final')));
      expect(await next.context(id)).toEqual(exact);
      await next.delete(id);
      expect(existsSync(file)).toBe(false);
    } finally {
      await fake.close();
    }
  }, 40_000);

  it('a prompt after the newest turn end (the agent died mid-turn) keeps the rows of that turn out', async () => {
    const queries: TurnQuery[] = [];
    const fake = fakeService('chat-basic', {
      mutate: (scenario) => {
        counted(4_321)(scenario);
        const first = (scenario.prompts as Json[])[0]!;
        first.match = 'one';
        scenario.prompts = [first, { match: 'two', steps: [{ text: 'Partial.', totalTokens: 47_000 }, { exit: 1 }] }];
      },
      readTraceCalls: async (query) => {
        queries.push(query);
        const row: TraceCall = {
          traceId: 't',
          ts: 0,
          promptTokens: 400,
          outputTokens: 30,
          reasoningTokens: null,
          promptParts: null,
          toolCount: 2,
          clientSession: null,
          clientCall: null,
          clientTurn: null,
        };
        return [row];
      },
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'one' });
      const id = conversation.id;
      await until(() => !svc.busyConversations().includes(id), 5_000);
      writeFolder(fake.reader.scan().sessions.get(id)!.dir);
      await svc.prompt(id, 'two');
      await until(() => !svc.busyConversations().includes(id), 8_000);
      await svc.close();

      const next = fake.restart();
      expect(await next.context(id)).toMatchObject({ used: 47_000, measured: false });
      expect(queries).toHaveLength(1);
      await next.close();
      expect(existsSync(join(fake.paths.context, `${id}.json`))).toBe(false);
    } finally {
      await fake.close();
    }
  }, 40_000);
});
