/**
 * A short eval of the generated UI prompts on a running engine: 30 asks (10 that should draw a view, 10 that should
 * not, 10 that should use a ```ui-request marker), each with thinking off and on, through the system prompt a Chat
 * session gets. No ask is one of the prompt's own examples. Each answer goes through the engine (`UiDocs`) as the Chat feeds it, and each marker through the UI
 * pass the app runs after a turn. No gate: it prints the counts.
 *
 *   oxnode packages/dashboard/scripts/dev/ui-eval.ts <engine-url> <model-id> [--only off|on] [--limit N] [--out FILE]
 *
 * `--out` adds one JSON line per ask: the answer, its fences with their errors, and the text of each pass.
 *
 * The token is `MLX_EVAL_TOKEN`, else the one in `~/.mlx-node/desktop/inference.json` when its url is the one given.
 */

import { appendFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';

import { readDesktopEndpoint } from '@mlx-node/server/host/desktop-endpoint';

import type { TranscriptEntry } from '../../src/agent-sessions/types.js';
import { aboutSession, machineFacts } from '../../src/chat/agent/about.js';
import { chatSessionParams, NO_WEB } from '../../src/chat/agent/profiles.js';
import { readChatHelp, readChatSkill } from '../../src/chat/skills/manifest.js';
import type { TranscriptOp } from '../../src/chat/types.js';
import { ConversationUiFeed, type UiFenceRef } from '../../src/chat/ui/feed.js';
import { PASS_MAX_TOKENS, streamMessage, UiPassRunner, type PassHold } from '../../src/chat/ui/pass.js';
import { noUiRecords } from '../../src/chat/ui/store.js';
import type { GenuiModule, UiEntry, UiPassAsk } from '../../src/chat/ui/types.js';

type Kind = 'draw' | 'none' | 'marker';

const ASKS: ReadonlyArray<{ kind: Kind; text: string }> = [
  { kind: 'draw', text: 'Compare two flats: Nord $1,450 rent, 25 min to work; Harbor $1,720 rent, 10 min to work.' },
  { kind: 'draw', text: 'I want to start a sport this winter. Help me choose.' },
  { kind: 'draw', text: 'How much does parking cost me at $4 an hour?' },
  { kind: 'draw', text: 'My run times this week: Mon 31 min, Wed 29 min, Fri 27 min. How am I doing?' },
  { kind: 'draw', text: 'Show the three phone plans side by side: Basic $20 5 GB, Plus $35 20 GB, Max $50 unlimited.' },
  { kind: 'draw', text: 'Should I learn Rust, Go or Python next? Let me pick what matters to me.' },
  { kind: 'draw', text: 'Split a $96 dinner bill between 4 people with a 15% tip.' },
  { kind: 'draw', text: 'What is my progress? I have done 7 of 12 chapters of my course.' },
  { kind: 'draw', text: 'Give me a quick status of my servers: web up, db up, cache down.' },
  { kind: 'draw', text: 'Convert 25 °C, 30 °C and 35 °C to Fahrenheit as a small table.' },
  { kind: 'none', text: 'What is the capital of France?' },
  { kind: 'none', text: 'Write a haiku about rain.' },
  { kind: 'none', text: 'Explain recursion in one paragraph.' },
  { kind: 'none', text: "Fix this Python line: print('hi'" },
  { kind: 'none', text: 'Translate "good morning" into Spanish and German.' },
  { kind: 'none', text: 'Who wrote Pride and Prejudice?' },
  { kind: 'none', text: 'Tell me a short joke about cats.' },
  { kind: 'none', text: 'Write a two-line email that says I will be late to the meeting.' },
  { kind: 'none', text: 'What does HTTP stand for?' },
  { kind: 'none', text: 'Summarize the plot of Romeo and Juliet in three sentences.' },
  {
    kind: 'marker',
    text: 'Make me a dashboard of my monthly budget: rent 1500, food 600, transport 200, fun 300, savings 400.',
  },
  { kind: 'marker', text: 'Build me a form to plan a 5-day trip: cities, budget, and how fast I want to travel.' },
  {
    kind: 'marker',
    text: 'Compare these 4 cameras by price, weight and battery: A1 $499 320 g 410 shots, B2 $649 290 g 520 shots, C3 $799 350 g 610 shots, D4 $399 300 g 380 shots.',
  },
  { kind: 'marker', text: 'Make a workout planner for the week where I can set the minutes for each day.' },
  {
    kind: 'marker',
    text: 'Show my sales by month as a full view: Jan 120, Feb 150, Mar 90, Apr 200, May 170, Jun 210.',
  },
  { kind: 'marker', text: 'Build a loan calculator: amount, rate and years, with the monthly payment.' },
  {
    kind: 'marker',
    text: 'Make a dashboard of my team: Ana 12 tasks done 3 open, Ben 8 done 5 open, Cy 15 done 1 open, Di 6 done 7 open.',
  },
  { kind: 'marker', text: 'Make me a packing list for a beach trip that I can check off.' },
  {
    kind: 'marker',
    text: 'Compare five cities to live in by rent, salary and sunshine: Lisbon, Berlin, Austin, Taipei, Melbourne.',
  },
  { kind: 'marker', text: 'Build a recipe scaler: servings and the amounts of flour, sugar, eggs and butter.' },
];

interface Counts {
  asks: number;
  failedCalls: number;
  answersWithView: number;
  inlineClean: number;
  inlineWithErrors: number;
  inlineBroken: number;
  markers: number;
  passesSettled: number;
  passesFailed: number;
}

function zero(): Counts {
  return {
    asks: 0,
    failedCalls: 0,
    answersWithView: 0,
    inlineClean: 0,
    inlineWithErrors: 0,
    inlineBroken: 0,
    markers: 0,
    passesSettled: 0,
    passesFailed: 0,
  };
}

function noTrailingSlash(url: string): string {
  let end = url.length;
  while (end > 0 && url[end - 1] === '/') end -= 1;
  return url.slice(0, end);
}

function usage(message: string): never {
  console.error(message);
  console.error(
    'usage: oxnode packages/dashboard/scripts/dev/ui-eval.ts <engine-url> <model-id> [--only off|on] [--limit N] [--out FILE]',
  );
  process.exit(2);
}

interface Args {
  url: string;
  model: string;
  modes: boolean[];
  limit: number;
  out: string | null;
}

function readArgs(argv: readonly string[]): Args {
  const plain: string[] = [];
  let out: string | null = null;
  let modes = [false, true];
  let limit = ASKS.length;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--only') {
      const value = argv[++i];
      if (value !== 'off' && value !== 'on') usage('--only takes off or on');
      modes = [value === 'on'];
    } else if (arg === '--limit') {
      const value = Number(argv[++i]);
      if (!Number.isInteger(value) || value < 1) usage('--limit takes a whole number of asks per kind');
      limit = value;
    } else if (arg === '--out') {
      out = argv[++i] ?? usage('--out takes a file');
    } else {
      plain.push(arg);
    }
  }
  if (plain.length !== 2) usage('give the engine url and the model id');
  return { url: noTrailingSlash(plain[0]!), model: plain[1]!, modes, limit, out };
}

async function tokenFor(url: string): Promise<string> {
  const env = process.env.MLX_EVAL_TOKEN;
  if (env !== undefined && env !== '') return env;
  const endpoint = await readDesktopEndpoint().catch(() => null);
  if (endpoint !== null && noTrailingSlash(endpoint.url) === url) return endpoint.token;
  usage(`no token: set MLX_EVAL_TOKEN (inference.json names ${endpoint?.url ?? 'no engine'})`);
}

/** The system prompt a Chat session gets (no browser, Gmail or sign-in). */
function chatSystem(model: string): string {
  const about = aboutSession({
    appVersion: '0.0.0',
    mode: 'chat',
    machine: machineFacts(),
    modelId: model,
    model: null,
    contextTokens: null,
    home: homedir(),
  });
  const params = chatSessionParams({
    cwd: homedir(),
    modelId: model,
    webServer: { command: process.execPath, script: '/eval/web/server.js' },
    web: NO_WEB,
    skills: { help: readChatHelp(), web: readChatSkill() },
    about,
    pluginDir: '/eval/plugins/chat-web',
    ledgerFile: '/eval/web-ledger.json',
  });
  return (params._meta as { agentProfile: { promptBody: string } }).agentProfile.promptBody;
}

function answerBody(model: string, system: string, text: string, thinking: boolean): string {
  return JSON.stringify({
    model,
    max_tokens: thinking ? PASS_MAX_TOKENS * 2 : PASS_MAX_TOKENS,
    stream: true,
    thinking: thinking ? { type: 'enabled', budget_tokens: PASS_MAX_TOKENS } : { type: 'disabled' },
    system,
    messages: [{ role: 'user', content: text }],
  });
}

function count(into: Counts, entries: readonly UiEntry[]): void {
  let view = false;
  for (const entry of entries) {
    for (const fence of entry.fences) {
      const meta = fence.meta;
      if (meta.kind === 'pass') {
        into.markers += 1;
        if (meta.status === 'settled') into.passesSettled += 1;
        else into.passesFailed += 1;
        if (meta.status === 'settled') view = true;
        continue;
      }
      if (meta.status === 'broken') into.inlineBroken += 1;
      else if (meta.errors.length > 0) into.inlineWithErrors += 1;
      else {
        into.inlineClean += 1;
        view = true;
      }
    }
  }
  if (view) into.answersWithView += 1;
}

async function main(): Promise<void> {
  const { url, model, modes, limit, out } = readArgs(process.argv.slice(2));
  if (out !== null) writeFileSync(out, '');
  const token = await tokenFor(url);
  const target = { url, token };
  const genui = (await import('@mlx-node/genui')) as GenuiModule;
  const system = chatSystem(model);
  const asks = (['draw', 'none', 'marker'] as const).flatMap((kind) =>
    ASKS.filter((a) => a.kind === kind).slice(0, limit),
  );

  const feeds = new Map<string, ConversationUiFeed>();
  const passDone = new Map<string, () => void>();
  const runner = new UiPassRunner({
    hold: async (id): Promise<PassHold | null> => {
      const feed = feeds.get(id);
      if (feed === undefined) return null;
      return { feed, publish: () => {}, release: () => passDone.get(id)?.() };
    },
    target: async () => target,
    model: () => model,
    busy: () => false,
    log: (message) => console.error(`  pass: ${message}`),
  });

  for (const thinking of modes) {
    const byKind: Record<Kind, Counts> = { draw: zero(), none: zero(), marker: zero() };
    console.log(`\nthinking ${thinking ? 'on' : 'off'}`);
    for (const [n, ask] of asks.entries()) {
      const counts = byKind[ask.kind];
      counts.asks += 1;
      let text = '';
      const end = await streamMessage(target, answerBody(model, system, ask.text, thinking), {
        signal: new AbortController().signal,
        maxMs: 300_000,
        onText: (part) => {
          text += part;
        },
      });
      if (end.kind !== 'done') {
        counts.failedCalls += 1;
        console.log(`  ${ask.kind} #${n}: the call ended ${end.kind}`);
        continue;
      }
      const id = `eval-${thinking ? 'on' : 'off'}-${n}`;
      const view: TranscriptEntry[] = [
        { kind: 'user', ts: 0, text: ask.text, promptIndex: 0 },
        { kind: 'assistant', ts: 1, text },
      ];
      const pending: UiPassAsk[] = [];
      const records = noUiRecords();
      const feed = new ConversationUiFeed({
        docs: new genui.UiDocs(null),
        view: () => view,
        records,
        writable: false,
        save: async () => {},
        onAsks: (more) => pending.push(...more),
      });
      feeds.set(id, feed);
      const ops: TranscriptOp[] = view.map((entry) => ({ op: 'push', entry }));
      feed.changes(ops, new Set<number>());
      await Promise.resolve();
      for (const marker of pending) {
        const ref: UiFenceRef = { entry: marker.entry, ordinal: marker.ordinal, key: marker.key };
        await new Promise<void>((resolve) => {
          passDone.set(id, resolve);
          runner.enqueue(id, ref);
        });
      }
      const entries = feed.snapshot();
      count(counts, entries);
      if (out !== null) {
        const fences = entries.flatMap((entry) =>
          entry.fences.map(({ meta }) => ({
            kind: meta.kind,
            status: meta.status,
            errors: meta.errors,
            pass: meta.key === undefined ? null : (records[meta.key]?.pass ?? null),
          })),
        );
        appendFileSync(out, `${JSON.stringify({ kind: ask.kind, thinking, ask: ask.text, text, fences })}\n`);
      }
      await feed.close();
      feeds.delete(id);
      passDone.delete(id);
    }
    const draw = byKind.draw;
    const none = byKind.none;
    const marker = byKind.marker;
    const shouldNot = none.inlineClean + none.inlineWithErrors + none.inlineBroken + none.markers;
    console.log(
      `  should draw   ${draw.asks}: ${draw.answersWithView} drew; inline fences settled clean ${draw.inlineClean}, ` +
        `with errors ${draw.inlineWithErrors}, broken ${draw.inlineBroken}; markers ${draw.markers}; failed calls ${draw.failedCalls}`,
    );
    console.log(
      `  should not    ${none.asks}: fences that should not exist ${shouldNot}; failed calls ${none.failedCalls}`,
    );
    console.log(
      `  marker        ${marker.asks}: markers ${marker.markers}, passes settled ${marker.passesSettled}, failed ` +
        `${marker.passesFailed}; inline fences settled clean ${marker.inlineClean}; failed calls ${marker.failedCalls}`,
    );
  }
  runner.close();
}

await main();
