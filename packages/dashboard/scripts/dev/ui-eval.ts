/**
 * A short eval of the generated UI prompts on a running engine: 50 asks (10 that should draw a view, 12 that should
 * not, 10 that should use a ```ui-request marker, 18 that one part fits best), each with thinking off and on, through the system prompt a Chat
 * session gets. No ask is one of the prompt's own examples. Each answer goes through the engine (`UiDocs`) as the Chat feeds it, and each marker through the UI
 * pass the app runs after a turn. No gate: it prints the counts.
 *
 *   oxnode packages/dashboard/scripts/dev/ui-eval.ts <engine-url> <model-id> [--only off|on] [--kind draw|none|marker|part] [--limit N] [--ask TEXT] [--out FILE]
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

const KINDS = ['draw', 'none', 'marker', 'part'] as const;
type Kind = (typeof KINDS)[number];

/** `fits`: the tags, chart kinds or props that answer the ask well. */
const ASKS: ReadonlyArray<{ kind: Kind; text: string; fits?: readonly string[] }> = [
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
  { kind: 'none', text: 'Write a TypeScript function that debounces another function.' },
  { kind: 'none', text: 'Give me a bash script that renames all .jpeg files to .jpg.' },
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
  {
    kind: 'part',
    fits: ['share'],
    text: 'Where does my day go: 8 h sleep, 8 h work, 2 h travel, 3 h family, 3 h free?',
  },
  {
    kind: 'part',
    fits: ['radar'],
    text: 'Compare two laptops by their scores out of 10. Air: speed 7, screen 8, battery 9, keyboard 8, price 6. Pro: speed 9, screen 9, battery 7, keyboard 8, price 4.',
  },
  {
    kind: 'part',
    fits: ['funnel'],
    text: 'Of 900 people who got my newsletter, 320 opened it, 75 clicked and 12 bought. Show me where I lose them.',
  },
  {
    kind: 'part',
    fits: ['Flow'],
    text: 'Show where our power comes from and where it goes: solar 40 and grid 60 kWh into the house, then heating 55, cooking 15 and the car 30.',
  },
  {
    kind: 'part',
    fits: ['Rings', 'Progress'],
    text: 'My goals today: 1.4 of 2 litres of water, 6,100 of 8,000 steps, 25 of 30 minutes of reading.',
  },
  { kind: 'part', fits: ['Timeline'], text: 'Plan my Saturday in Lisbon hour by hour.' },
  {
    kind: 'part',
    fits: ['Details'],
    text: 'Show the four phases of the French Revolution. I want to open a phase to read more about it.',
  },
  {
    kind: 'part',
    fits: ['Rating'],
    text: 'Show the review stars of three cafes: Luna 4.6, Moka 4.1, Brisa 3.7, with one good dish of each.',
  },
  { kind: 'part', fits: ['Check'], text: 'Give me a cleaning list for my flat that I can tick off.' },
  { kind: 'part', fits: ['DateField'], text: 'Let me pick a start date and show me when a 30-day challenge ends.' },
  {
    kind: 'part',
    fits: ['TimeField'],
    text: 'Let me set my wake-up time and tell me when to go to bed for 8 hours of sleep.',
  },
  {
    kind: 'part',
    fits: ['trend', 'line', 'area'],
    text: 'My weight in the last 6 weeks: 82, 81.4, 81, 80.1, 79.8, 79.2 kg. Show where I am now.',
  },
  {
    kind: 'part',
    fits: ['CodeSteps'],
    text: 'Show me step by step how to turn this callback code into async/await: function load(id, done) { fetchUser(id, (err, user) => { if (err) return done(err); done(null, user.name); }); }',
  },
  {
    kind: 'part',
    fits: ['CodeSteps'],
    text: 'Teach me how a Python for loop that collects squares of even numbers becomes a list comprehension, one small change at a time.',
  },
  {
    kind: 'part',
    fits: ['Route'],
    text: 'Plan a loop on foot through the old town of Vienna with six stops and the walking time between them. Show me the way.',
  },
  {
    kind: 'part',
    fits: ['Route', 'Timeline'],
    text: '帮我做一页京都一日游的旅行笔记，要有地图、每一站的时间和提醒。',
  },
  {
    kind: 'part',
    fits: ['Ticket'],
    text: 'Keep my bookings in one view: flight LX 1216 to Oslo on 5 March, booking ZRH884; Hotel Nord, 2 nights, code N-1209; opera on 6 March, seats 14 and 15, code OP-77.',
  },
  {
    kind: 'part',
    fits: ['Forecast'],
    text: 'Show this forecast for Bergen: Mon rain 4 to 8 °C 90%, Tue rain 5 to 9 °C 80%, Wed cloudy 3 to 9 °C 30%, Thu sunny 1 to 11 °C.',
  },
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
  /** Asks answered with a part that fits. */
  fitting: number;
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
    fitting: 0,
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
    'usage: oxnode packages/dashboard/scripts/dev/ui-eval.ts <engine-url> <model-id> [--only off|on] [--kind draw|none|marker|part] [--limit N] [--ask TEXT] [--out FILE]',
  );
  process.exit(2);
}

interface Args {
  url: string;
  model: string;
  modes: boolean[];
  kinds: readonly Kind[];
  limit: number;
  /** Only the asks with this text in them. */
  ask: string;
  out: string | null;
}

function readArgs(argv: readonly string[]): Args {
  const plain: string[] = [];
  let out: string | null = null;
  let modes = [false, true];
  let kinds: readonly Kind[] = KINDS;
  let limit = ASKS.length;
  let ask = '';
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--only') {
      const value = argv[++i];
      if (value !== 'off' && value !== 'on') usage('--only takes off or on');
      modes = [value === 'on'];
    } else if (arg === '--kind') {
      const value = argv[++i];
      kinds = KINDS.filter((kind) => kind === value);
      if (kinds.length === 0) usage('--kind takes draw, none, marker or part');
    } else if (arg === '--limit') {
      const value = Number(argv[++i]);
      if (!Number.isInteger(value) || value < 1) usage('--limit takes a whole number of asks per kind');
      limit = value;
    } else if (arg === '--ask') {
      ask = argv[++i] ?? usage('--ask takes a text');
    } else if (arg === '--out') {
      out = argv[++i] ?? usage('--out takes a file');
    } else {
      plain.push(arg);
    }
  }
  if (plain.length !== 2) usage('give the engine url and the model id');
  return { url: noTrailingSlash(plain[0]!), model: plain[1]!, modes, kinds, limit, ask, out };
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

/** The tags, chart kinds and props of a view that an ask can fit. */
function usedParts(entries: readonly UiEntry[]): string[] {
  const used = new Set<string>();
  for (const node of entries.flatMap((entry) => entry.fences.flatMap((fence) => fence.nodes))) {
    used.add(node.tag);
    if (typeof node.props.kind === 'string') used.add(node.props.kind);
    if (Array.isArray(node.props.trend)) used.add('trend');
  }
  return [...used];
}

async function main(): Promise<void> {
  const { url, model, modes, kinds, limit, ask, out } = readArgs(process.argv.slice(2));
  if (out !== null) writeFileSync(out, '');
  const token = await tokenFor(url);
  const target = { url, token };
  const genui = (await import('@mlx-node/genui')) as GenuiModule;
  const system = chatSystem(model);
  const asks = kinds.flatMap((kind) => ASKS.filter((a) => a.kind === kind && a.text.includes(ask)).slice(0, limit));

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
    const byKind: Record<Kind, Counts> = { draw: zero(), none: zero(), marker: zero(), part: zero() };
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
      const used = usedParts(entries);
      const fits = ask.fits?.some((part) => used.includes(part)) ?? null;
      if (fits === true) counts.fitting += 1;
      if (out !== null) {
        const fences = entries.flatMap((entry) =>
          entry.fences.map(({ meta }) => ({
            kind: meta.kind,
            status: meta.status,
            errors: meta.errors,
            pass: meta.key === undefined ? null : (records[meta.key]?.pass ?? null),
          })),
        );
        appendFileSync(
          out,
          `${JSON.stringify({ kind: ask.kind, thinking, ask: ask.text, fits, used, text, fences })}\n`,
        );
      }
      await feed.close();
      feeds.delete(id);
      passDone.delete(id);
    }
    const { draw, none, marker, part } = byKind;
    const drawn = (c: Counts): string =>
      `${c.answersWithView} drew; inline fences settled clean ${c.inlineClean}, with errors ${c.inlineWithErrors}, ` +
      `broken ${c.inlineBroken}; markers ${c.markers}, passes settled ${c.passesSettled}, failed ${c.passesFailed}; ` +
      `failed calls ${c.failedCalls}`;
    if (draw.asks > 0) console.log(`  should draw   ${draw.asks}: ${drawn(draw)}`);
    if (none.asks > 0) {
      const shouldNot = none.inlineClean + none.inlineWithErrors + none.inlineBroken + none.markers;
      console.log(
        `  should not    ${none.asks}: fences that should not exist ${shouldNot}; failed calls ${none.failedCalls}`,
      );
    }
    if (marker.asks > 0) console.log(`  large view    ${marker.asks}: ${drawn(marker)}`);
    if (part.asks > 0) console.log(`  one part fits ${part.asks}: ${part.fitting} used it, ${drawn(part)}`);
  }
  runner.close();
}

await main();
