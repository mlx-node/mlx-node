/**
 * Personal on the real agent binary (`MLX_AGENT_E2E_BIN`) with a scripted engine and no model: the model sees one tool,
 * `use_tool`, and exactly the app's system prompt; a call reaches the app through `mlx_personal` with the key of its
 * session; the hidden block reaches the model and no page; a refused call lets the turn go on; a background run gives
 * its value, is asked once more when it does not, and ends at its limit of steps. Closed sessions keep their files
 * until they are removed. Skipped without the variable.
 */

import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { AGENT_ARGS } from '../src/chat/agent/profiles.js';
import { personalPaths } from '../src/chat/paths.js';
import type { ProvidersService } from '../src/chat/providers/service.js';
import { personalServerScript, webServerScript } from '../src/chat/service.js';
import type { ConversationEvent } from '../src/chat/types.js';
import { PersonalBroker } from '../src/personal/broker.js';
import type { HostRunInput, ToolCall } from '../src/personal/ports.js';
import { BRIEF_SCHEMA, RUN_SCHEMA } from '../src/personal/prompts.js';
import {
  FakePersonal,
  fakeService,
  memoryProviders,
  nowBlock,
  page,
  until,
  type FakeService,
  type Json,
} from './helpers/chat-fake.js';
import {
  hasToolResult,
  lastMessage,
  startScriptedEngine,
  type ModelReply,
  type ModelRequest,
} from './helpers/scripted-engine.js';

const BIN = process.env.MLX_AGENT_E2E_BIN;
const MODEL = 'qwen3.5-4b';
const WAIT_MS = 30_000;

const isTitle = (q: ModelRequest): boolean => q.tools.length === 1 && q.tools[0] === 'session_title';
const calls = (tool: string, input: Json): ModelReply => ({
  blocks: [{ type: 'tool_use', name: 'use_tool', input: { tool_name: `mlx_personal__${tool}`, tool_input: input } }],
});
/** The agent adds a reminder of its own behind the last message, so the whole request is searched. */
const said = (q: ModelRequest, words: string): boolean => JSON.stringify(q.messages).includes(words);
const says = (text: string): ModelReply => ({ blocks: [{ type: 'text', text }] });
const value = (input: Json): ModelReply => ({ blocks: [{ type: 'tool_use', name: 'StructuredOutput', input }] });

interface Rig {
  fake: FakeService;
  personal: FakePersonal;
  /** What the tools of the app were asked. */
  asked: ToolCall[];
  /** Every model call but the ones for a title. */
  seen: ModelRequest[];
  answer: (script: (q: ModelRequest) => ModelReply) => void;
  providers: () => ProvidersService | null;
}

async function withAgent(run: (rig: Rig) => Promise<void>): Promise<void> {
  const outer = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-e2e-personal-')));
  const agentTmp = join(outer, 'tmp');
  mkdirSync(agentTmp);
  const asked: ToolCall[] = [];
  const seen: ModelRequest[] = [];
  let script: (q: ModelRequest) => ModelReply = () => says('Hello.');
  let providers: ProvidersService | null = null;
  const broker = new PersonalBroker({
    dir: join(outer, 'socket'),
    tools: {
      call: (call) => {
        asked.push(call);
        return Promise.resolve(`PERSONAL_OK for ${call.tool}`);
      },
    },
  });
  await broker.listen();
  const personal = new FakePersonal({
    endpoint: broker.endpoint,
    issueKey: (kind, runId = null) => broker.issue(kind, runId),
    bindKey: (key, sessionId) => broker.bind(key, sessionId),
    revokeKey: (key) => broker.revoke(key),
  });
  const fake = fakeService('chat-basic', {
    personal,
    launch: { command: BIN!, args: [...AGENT_ARGS], source: 'env', tag: null, versionVerified: false },
    providers: (paths) => (providers = memoryProviders(paths)),
    startEngine: () =>
      startScriptedEngine([{ id: MODEL, contextWindow: 262_144 }], (q): ModelReply => {
        if (isTitle(q)) {
          return { blocks: [{ type: 'tool_use', name: 'session_title', input: { session_title: 'Probe' } }] };
        }
        seen.push(q);
        return script(q);
      }),
    env: { TMPDIR: `${agentTmp}/` },
    webServer: { command: process.execPath, script: webServerScript() },
    personalServer: { command: process.execPath, script: personalServerScript() },
  });
  try {
    await run({ fake, personal, asked, seen, answer: (next) => (script = next), providers: () => providers });
  } finally {
    await fake.close();
    await broker.close();
    rmSync(outer, { recursive: true, force: true });
  }
}

/** The stored summary of a session, or null when its folder is gone. */
function summaryOf(fake: FakeService, id: string): Json | null {
  const root = personalPaths(fake.paths).chatAgent;
  const file = readdirSync(root, { recursive: true, encoding: 'utf8' }).find((f) =>
    f.endsWith(join(id, 'summary.json')),
  );
  return file === undefined ? null : (JSON.parse(readFileSync(join(root, file), 'utf8')) as Json);
}

function runInput(more: Partial<HostRunInput> = {}): HostRunInput {
  return {
    runId: 'run-1',
    modelId: MODEL,
    system: 'PERSONAL RUN SYSTEM',
    prompt: 'Job: look at the data.',
    addresses: [],
    reads: 'nothing',
    schema: RUN_SCHEMA,
    askAgain: 'Call StructuredOutput now.',
    maxTurns: 6,
    maxMs: 60_000,
    thinking: 'low',
    signal: new AbortController().signal,
    onSession: () => {},
    onPrompt: () => {},
    onText: () => {},
    onStep: () => {},
    ...more,
  };
}

describe.skipIf(BIN === undefined)('Personal on the real agent', () => {
  it("the thread: one tool, the app's prompt, the hidden block, a call, a refused call and a restart", async () => {
    await withAgent(async ({ fake, personal, asked, seen, answer }) => {
      personal.block = { text: nowBlock('SECRET BLOCK 08:14'), addresses: [] };
      answer((q) =>
        hasToolResult(lastMessage(q))
          ? says('I will remind you.')
          : calls('reminder_set', { title: 'Milk', time: '18:00' }),
      );
      const { threadHost } = fake.service;
      const { conversationId: id } = await threadHost.create({ modelId: null, thinking: 'low', addresses: [] });
      const view = page(fake.service, id);
      await view.synced;
      const reply = await threadHost.prompt(id, { text: 'Remind me of milk', pasted: [], about: null }, null, false);
      expect(await view.endOf((reply as { turnId: string }).turnId)).toMatchObject({ outcome: 'completed' });

      expect(new Set(seen.flatMap((q) => q.tools))).toEqual(new Set(['use_tool']));
      expect(seen[0]!.system).toContain('PERSONAL THREAD SYSTEM');
      const first = JSON.stringify(seen[0]!.messages);
      expect(first).toContain('Remind me of milk');
      expect(first).toContain('SECRET BLOCK 08:14');
      expect(asked).toEqual([
        { kind: 'thread', sessionId: id, runId: null, tool: 'reminder_set', args: { title: 'Milk', time: '18:00' } },
      ]);
      expect(personal.sent.map((s) => s.prompt.text)).toEqual(['Remind me of milk']);
      expect(personal.answered).toMatchObject([
        { conversationId: id, text: 'I will remind you.', outcome: 'completed' },
      ]);
      expect(threadHost.context(id)).toEqual({ used: expect.any(Number), window: 262_144 });

      // A name of another agent's tool: refused with the names it has, and the turn goes on.
      answer((q) =>
        said(q, 'Now run ls') && !said(q, 'mlx_personal__job_set')
          ? { blocks: [{ type: 'tool_use', name: 'use_tool', input: { tool_name: 'shell__run', tool_input: {} } }] }
          : says('I cannot do that here.'),
      );
      const next = await threadHost.prompt(id, { text: 'Now run ls', pasted: [], about: null }, null, false);
      expect(await view.endOf((next as { turnId: string }).turnId)).toMatchObject({ outcome: 'completed' });
      expect(asked).toHaveLength(1);
      view.off();

      const events: ConversationEvent[] = [];
      const shown = JSON.stringify((await threadHost.entries(id)).entries);
      expect(shown).not.toContain('SECRET BLOCK');
      expect(shown).toContain('Remind me of milk');

      // The same thread after a restart of the app: the block stays hidden, and the session answers again.
      await fake.service.close();
      personal.current = { ...personal.current, conversationId: id };
      const service = fake.restart();
      const again = page(service, id);
      await again.synced;
      events.push(...again.events);
      expect(JSON.stringify(events)).toContain('Remind me of milk');
      expect(JSON.stringify(events)).not.toContain('SECRET BLOCK');
      answer(() => says('Still here.'));
      const last = await service.threadHost.prompt(
        id,
        { text: 'Are you there?', pasted: [], about: null },
        null,
        false,
      );
      expect(await again.endOf((last as { turnId: string }).turnId)).toMatchObject({ outcome: 'completed' });
      expect(personal.notes.at(-1)).toMatchObject({ sessionId: id, first: false });
      expect(JSON.stringify(seen.at(-1)!.messages)).toContain('Remind me of milk');

      // Closed on the agent, its files stay; then removed with everything beside them.
      await service.threadHost.close(id);
      expect(summaryOf(fake, id)).not.toBeNull();
      expect((await service.threadHost.entries(id)).entries.length).toBeGreaterThan(0);
      const holdsWords = (): string[] =>
        readdirSync(fake.paths.root, { recursive: true, withFileTypes: true })
          .filter((f) => f.isFile() && readFileSync(join(f.parentPath, f.name)).includes('Remind me of milk'))
          .map((f) => f.name);
      expect(holdsWords()).not.toEqual([]);
      await service.threadHost.remove([id]);
      expect(summaryOf(fake, id)).toBeNull();
      expect(holdsWords()).toEqual([]);
      expect(readdirSync(personalPaths(fake.paths).webLedger)).toEqual([]);
    });
  }, 180_000);

  it('a path in a message brings no file to the model, and the page shows the words as they were typed', async () => {
    await withAgent(async ({ fake, seen, answer }) => {
      answer(() => says('A letter.'));
      const { threadHost, runHost } = fake.service;
      const { conversationId: id } = await threadHost.create({ modelId: null, thinking: 'low', addresses: [] });
      const view = page(fake.service, id);
      await view.synced;
      const file = join(fake.paths.root, 'letter.txt');
      writeFileSync(file, 'WORDS OF THE FILE');
      const up = `${'../'.repeat(30)}${file.slice(1)}`;
      const ways = [`@${file}`, `@@${file}`, `@ ${file}`, `@${up}`, `@a/${up}`, `https://a.example/@${file}`];
      const letter = `Dear Mara, write to a@b.example, look at https://v.example/@mara or see\n${ways.join('\n')}`;
      const prompt = { text: `What is this?\n${letter}`, pasted: [letter], about: null };
      const reply = await threadHost.prompt(id, prompt, null, false);
      expect(await view.endOf((reply as { turnId: string }).turnId)).toMatchObject({ outcome: 'completed' });
      view.off();
      await runHost.run(runInput({ prompt: `Job: read ${ways.join(' ')}` }));
      const sent = JSON.stringify(seen.map((q) => q.messages));
      expect(sent).toContain('letter.txt');
      expect(sent).toContain('a@b.example');
      expect(sent).toContain('https://v.example/@mara');
      expect(sent).not.toContain('WORDS OF THE FILE');
      expect(JSON.stringify((await threadHost.entries(id)).entries)).toContain(JSON.stringify(letter).slice(1, -1));
    });
  }, 180_000);

  it('a model that calls a tool by its own name, gives nothing, or makes one call again and again', async () => {
    await withAgent(async ({ fake, personal, asked, seen, answer }) => {
      const { threadHost } = fake.service;
      const { conversationId: id } = await threadHost.create({ modelId: null, thinking: 'low', addresses: [] });
      const view = page(fake.service, id);
      await view.synced;
      const sends = async (text: string): Promise<unknown> => {
        const reply = await threadHost.prompt(id, { text, pasted: [], about: null }, null, false);
        return (await view.endOf((reply as { turnId: string }).turnId)).outcome;
      };
      const milk = { title: 'Milk', time: '18:00' };
      const direct: ModelReply = { blocks: [{ type: 'tool_use', name: 'mlx_personal__reminder_set', input: milk }] };
      answer((q) => (hasToolResult(lastMessage(q)) ? says('I will remind you.') : direct));
      expect(await sends('Remind me of milk')).toBe('completed');
      expect(asked).toMatchObject([{ kind: 'thread', tool: 'reminder_set', args: milk }]);

      // Only thoughts and no answer: three tries and no more, and what was made stays.
      seen.length = 0;
      answer(() => ({ blocks: [{ type: 'thinking', thinking: 'Hm.' }] }));
      expect(await sends('And now?')).toBe('model-error');
      expect(seen).toHaveLength(3);
      expect(asked).toHaveLength(1);

      answer(() => calls('jobs_list', {}));
      expect(await sends('What is on?')).toBe('tool-loop');
      expect(personal.answered.map(({ outcome }) => outcome)).toEqual(['completed', 'model-error', 'tool-loop']);
      const { entries } = await threadHost.entries(id);
      expect(entries.findLast((entry) => entry.kind === 'turn-end')).toMatchObject({
        stopReason: 'end_turn',
        agentStopped: true,
      });
      view.off();
    });
  }, 180_000);

  it('a run: a value with a slip in its form comes through at the first call', async () => {
    await withAgent(async ({ fake, seen, answer }) => {
      const told = { result: 'tell', message: 'Tickets are on sale.' };
      const nulls = { report: null, question: null, act_by: null, sources: null, stop: null, reason: null };
      const point = { item: 1, text: 'Call the school.' };
      const slips: Array<[Record<string, unknown>, Json]> = [
        [RUN_SCHEMA, told],
        [RUN_SCHEMA, { ...told, ...nulls }],
        [RUN_SCHEMA, { ...told, question: '', stop: '', sources: 'https://a.example' }],
        [RUN_SCHEMA, { ...told, confidence: 0.9 }],
        [BRIEF_SCHEMA, { points: [{ ...point, why: 'today' }], reason: null }],
        [BRIEF_SCHEMA, { points: Array(5).fill(point) }],
      ];
      for (const [schema, slip] of slips) {
        seen.length = 0;
        answer(() => value(slip));
        const { value: got } = await fake.service.runHost.run(runInput({ schema }));
        expect([got, seen.length]).toEqual([slip, 1]);
      }
    });
  }, 180_000);

  it('a run: its value, the second question, the limit of steps, and a hidden session', async () => {
    await withAgent(async ({ fake, asked, seen, answer, providers }) => {
      const { runHost, threadHost } = fake.service;
      const steps: string[] = [];
      const sessions: string[] = [];
      const input = { onStep: (tool: string) => steps.push(tool), onSession: (id: string) => sessions.push(id) };

      // 1. The data, then the value.
      answer((q) =>
        hasToolResult(lastMessage(q)) ? value({ result: 'silent', reason: 'nothing new' }) : calls('job_data', {}),
      );
      const good = await runHost.run(runInput(input));
      expect(good).toMatchObject({
        outcome: 'completed',
        value: { result: 'silent', reason: 'nothing new' },
        text: null,
        cut: null,
        error: null,
      });
      expect(good.tokens).toBeGreaterThan(0);
      expect(sessions).toEqual([good.sessionId]);
      expect(steps).toEqual(['job_data']);
      expect(asked).toEqual([{ kind: 'run', sessionId: good.sessionId, runId: 'run-1', tool: 'job_data', args: {} }]);
      expect(new Set(seen.flatMap((q) => q.tools))).toEqual(new Set(['use_tool', 'StructuredOutput']));
      expect(seen[0]!.system).toContain('PERSONAL RUN SYSTEM');

      // 2. Words instead of the value: asked once more, in the same session.
      answer((q) =>
        said(q, 'Call StructuredOutput now.')
          ? value({ result: 'tell', message: 'Tickets are on sale.', reason: 'new' })
          : says('Tickets are on sale.'),
      );
      const second = await runHost.run(runInput({ ...input, runId: 'run-2' }));
      expect(second).toMatchObject({ outcome: 'completed', value: { result: 'tell' }, text: null });

      // 3. A model that only calls: the agent stops it after `maxTurns` steps, and the second question still gets no value.
      seen.length = 0;
      answer(() => calls('job_data', {}));
      const spent = await runHost.run(runInput({ ...input, runId: 'run-3', maxTurns: 3 }));
      expect(spent).toMatchObject({ value: null, cut: 'steps' });
      expect(seen.length).toBeLessThanOrEqual(8);

      // 4. With the web tools: an address from nowhere is refused with a note, and the run goes on to its value.
      answer((q) =>
        said(q, 'not-listed.example')
          ? value({ result: 'failed', reason: 'no page' })
          : {
              blocks: [
                {
                  type: 'tool_use',
                  name: 'use_tool',
                  input: { tool_name: 'mlx_web__web_fetch', tool_input: { url: 'https://not-listed.example/x' } },
                },
              ],
            },
      );
      expect(await runHost.run(runInput({ ...input, runId: 'run-5', reads: 'web' }))).toMatchObject({
        error: 'no-web',
      });
      await providers()!.select({ search: 'duckduckgo' });
      const web = await runHost.run(runInput({ ...input, runId: 'run-4', reads: 'web' }));
      expect(web).toMatchObject({ outcome: 'completed', value: { result: 'failed' }, pages: [] });
      expect(said(seen.at(-1)!, 'mlx_web')).toBe(true);

      // A run is hidden: marked in its files, and no conversation of the app.
      await until(() => summaryOf(fake, good.sessionId!) !== null, WAIT_MS);
      expect(summaryOf(fake, good.sessionId!)).toMatchObject({ session_kind: 'headless' });
      await expect(fake.service.cancel(good.sessionId!)).rejects.toMatchObject({ code: 'E_NOT_FOUND' });
      expect((await threadHost.entries(good.sessionId!)).entries.some((e) => e.kind === 'tool')).toBe(true);
      await threadHost.remove([good.sessionId!, second.sessionId!]);
      expect(summaryOf(fake, good.sessionId!)).toBeNull();
      expect(summaryOf(fake, spent.sessionId!)).not.toBeNull();
      await threadHost.wipe();
      expect(existsSync(personalPaths(fake.paths).chatAgent)).toBe(false);
    });
  }, 180_000);
});
