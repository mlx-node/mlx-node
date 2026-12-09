/**
 * The 1Password rules that span files, each driven from the table its owner exports, so a new op, reply kind or route
 * is covered without an edit here:
 * - I2: the relay refuses every op only MAIN may send (`MAIN_ONLY_OPS`), and MAIN turns every reply kind an op cannot
 *   have (`RELAY_REPLY_KINDS`, `MAIN_ONLY_REPLY_KINDS`) into `failed`, through the real broker and the real helper host
 *   with a helper child that answers the wrong kind;
 * - I3: the Control Panel's readers take no reply that carries a login value;
 * - I10 and I14: the 1Password and Peek sign-in sources, parsed to syntax trees, write no log line of their own, no
 *   stderr, and never the clipboard;
 * - I13: a paired peer reaches no `/api/onepassword` route of the route table.
 * Fake helper child and fake ports; no SDK, no timers.
 */

import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  type ApiCall,
  createRemoteScopedRuntime,
  type OnePasswordHelperReply,
  type OnePasswordHelperRequest,
  readHelperReply,
  readKeyReply,
  ROUTES,
  type PeerRuntime,
} from '@mlx-node/dashboard';
import { parseSync } from 'oxc-parser';
import { describe, expect, expectTypeOf, it } from 'vite-plus/test';

import { ONEPASSWORD_CALL_MESSAGE, readOnePasswordCallMessage } from '../src/control-panel/liveness.js';
import {
  createControlPanelBroker,
  type BrokerDeps,
  type BrokerEvent,
  type BrokerPort,
  type ControlPanelChild,
} from '../src/main/broker.js';
import { createOnePasswordHost } from '../src/main/onepassword-host.js';
import {
  type HelperCall,
  type HelperReply,
  type HelperRequest,
  MAIN_ONLY_OPS,
  MAIN_ONLY_REPLY_KINDS,
  type MainOnlyReply,
  type MainOnlyRequest,
  readHelperCall,
  readHelperRequest,
  readRelayRequest,
  RELAY_REPLY_KINDS,
  type RelayRequest,
} from '../src/onepassword/protocol.js';

const SECRET = 'S3CRET-invariant';

/** One well-formed request per relay op. */
const RELAY_SAMPLES: { [Op in RelayRequest['op']]: Extract<RelayRequest, { op: Op }> } = {
  switch: { op: 'switch' },
  status: { op: 'status', account: 'Personal' },
  connect: { op: 'connect', account: 'Personal' },
  forget: { op: 'forget', account: 'Personal' },
  vaults: { op: 'vaults', account: 'Personal' },
  items: { op: 'items', account: 'Personal', kind: 'logins' },
  usernames: { op: 'usernames', account: 'Personal', items: [{ vaultId: 'v1', itemId: 'i1' }] },
  describe: { op: 'describe', account: 'Personal', vaultId: 'v1', itemId: 'i1' },
  'resolve-key': {
    op: 'resolve-key',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'exa',
    sectionId: null,
    fieldId: 'credential',
  },
};

/** One well-formed request per MAIN-only op: MAIN's own reader takes each, so only the relay rule refuses it. */
const MAIN_ONLY_SAMPLES: { [Op in MainOnlyRequest['op']]: Extract<MainOnlyRequest, { op: Op }> } = {
  'reveal-login': { op: 'reveal-login', account: 'Personal', vaultId: 'v1', itemId: 'i1', origin: 'https://x.test' },
  'reveal-code': { op: 'reveal-code', account: 'Personal', vaultId: 'v1', itemId: 'i1', origin: 'https://x.test' },
  'create-login': {
    op: 'create-login',
    account: 'Personal',
    vaultId: null,
    title: 'x.test',
    username: 'octo',
    password: SECRET,
    url: 'https://x.test',
  },
  'update-password': {
    op: 'update-password',
    account: 'Personal',
    vaultId: 'v1',
    itemId: 'i1',
    password: SECRET,
    origin: 'https://x.test',
  },
  'make-login': {
    op: 'make-login',
    account: 'Personal',
    vaultId: 'v1',
    title: 'x.test',
    username: null,
    url: 'https://x.test',
  },
};

/** One reply of every kind the helper can answer; each value it may carry is {@link SECRET}. */
const REPLY_SAMPLES: { [Kind in HelperReply['kind']]: Extract<HelperReply, { kind: Kind }> } = {
  switch: { kind: 'switch', app: 'running', sdk: 'off' },
  status: { kind: 'status', okAt: 1_000 },
  ok: { kind: 'ok' },
  'sdk-error': { kind: 'sdk-error', name: null, message: 'The account was not found.' },
  stopped: { kind: 'stopped', message: 'The 1Password helper stopped.' },
  code: { kind: 'code', code: 'busy' },
  vaults: { kind: 'vaults', vaults: [{ id: 'v1', title: 'Personal', personal: true }] },
  items: {
    kind: 'items',
    items: [
      {
        vaultId: 'v1',
        vault: 'Personal',
        itemId: 'i1',
        title: 'GitHub',
        category: 'login',
        websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
        username: null,
      },
    ],
  },
  usernames: { kind: 'usernames', usernames: [{ vaultId: 'v1', itemId: 'i1', username: 'octo' }] },
  item: {
    kind: 'item',
    item: {
      vaultId: 'v1',
      itemId: 'i1',
      title: 'GitHub',
      category: 'login',
      websites: [{ url: 'https://github.com', autofill: 'anywhere' }],
      username: 'octo',
      methods: { password: true, otp: true },
      fields: [],
    },
  },
  'key-secret': { kind: 'key-secret', value: SECRET },
  'login-secret': { kind: 'login-secret', username: 'octo', password: SECRET },
  'code-secret': { kind: 'code-secret', code: SECRET },
  created: { kind: 'created', vaultId: 'v1', itemId: 'i1', vault: 'Personal' },
  made: { kind: 'made', vaultId: 'v1', itemId: 'i1', vault: 'Personal', password: SECRET },
  lost: { kind: 'lost' },
};

const FAILED = { kind: 'code', code: 'failed' };

const keysOf = <T extends object>(table: T): Array<keyof T & string> => Object.keys(table) as Array<keyof T & string>;

const RELAY_OPS = keysOf(RELAY_REPLY_KINDS);
/** The relay ops MAIN posts to the helper: it answers `status` and `switch` itself. */
const POSTED_OPS = RELAY_OPS.filter((op) => op !== 'status' && op !== 'switch');
const MAIN_ONLY_OP_NAMES = keysOf(MAIN_ONLY_OPS);
const MAIN_ONLY_KINDS = keysOf(MAIN_ONLY_REPLY_KINDS);

const flush = async (): Promise<void> => {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
};

/**
 * MAIN as it runs: the real Control Panel broker hands each `mlx-onepassword` call to the real helper host, whose
 * helper child is a fake that reads the call with the helper's own reader and answers what `answer` gives.
 */
function relay(answer: (request: HelperRequest) => unknown) {
  const asked: HelperCall[] = [];
  let spawned = 0;
  const host = createOnePasswordHost({
    spawn(events) {
      spawned += 1;
      return {
        postMessage(message: unknown): void {
          const call = readHelperCall(message);
          if (call === null) throw new Error('the helper cannot read this call');
          asked.push(call);
          queueMicrotask(() => events.onMessage({ id: call.id, reply: answer(call.request) }));
        },
        kill(): void {},
      };
    },
    now: () => 1_000,
    delay: () => () => {},
    log: () => {},
  });
  const replies: Array<{ id: string; reply: unknown }> = [];
  const events: BrokerEvent[] = [];
  let say: (message: unknown) => void = () => {};
  const port = (): BrokerPort => ({ close(): void {} });
  const deps: BrokerDeps<object> = {
    spawn(handlers): ControlPanelChild {
      say = (message) => handlers.onMessage(message);
      return {
        sendPort(): void {},
        kill(): void {},
        forceKill(): void {},
        ping(): void {},
        sendAppUpdate(): void {},
        sendOnePasswordReply(id: string, reply: unknown): void {
          replies.push({ id, reply });
        },
        pid: () => 1,
      };
    },
    createChannel: () => ({ port1: port(), port2: port() }),
    sendToRenderer(): void {},
    isRendererAlive: () => true,
    report: (event) => events.push(event),
    engine(): void {},
    appUpdate(): void {},
    onePassword: (request) => host.call(request),
    record: () => null,
    now: () => 1_000,
    delay: () => () => {},
  };
  createControlPanelBroker(deps).attach({});
  return {
    async call(id: string, request: unknown): Promise<void> {
      say({ type: ONEPASSWORD_CALL_MESSAGE, id, request });
      await flush();
    },
    /** Starts the helper with one call and forgets it: a Forget with no helper running is answered by the host. */
    async start(): Promise<void> {
      say({ type: ONEPASSWORD_CALL_MESSAGE, id: 'start', request: RELAY_SAMPLES.vaults });
      await flush();
      asked.length = 0;
      replies.length = 0;
    },
    replies,
    events,
    asked,
    spawned: () => spawned,
  };
}

describe('I2: the relay refuses every op only MAIN may send', () => {
  it('splits every op the helper takes into relay ops and MAIN-only ops, and the Control Panel knows only the first', () => {
    expectTypeOf<keyof typeof RELAY_REPLY_KINDS | keyof typeof MAIN_ONLY_OPS>().toEqualTypeOf<HelperRequest['op']>();
    expectTypeOf<Extract<OnePasswordHelperRequest, { op: MainOnlyRequest['op'] }>>().toBeNever();
    expectTypeOf<Extract<OnePasswordHelperReply, { kind: MainOnlyReply['kind'] }>>().toBeNever();
    expect(MAIN_ONLY_OP_NAMES.filter((op) => (RELAY_OPS as string[]).includes(op))).toEqual([]);
    expect(keysOf(MAIN_ONLY_SAMPLES).sort()).toEqual([...MAIN_ONLY_OP_NAMES].sort());
    expect(keysOf(RELAY_SAMPLES).sort()).toEqual([...RELAY_OPS].sort());
    for (const op of RELAY_OPS) expect(readRelayRequest(RELAY_SAMPLES[op])).toEqual(RELAY_SAMPLES[op]);
  });

  it.each(MAIN_ONLY_OP_NAMES)('refuses %s at the reader and in the broker, and no helper is asked', async (op) => {
    const request = MAIN_ONLY_SAMPLES[op];
    expect(readHelperRequest(request)).toEqual(request);
    expect(readRelayRequest(request)).toBeNull();
    expect(readOnePasswordCallMessage({ type: ONEPASSWORD_CALL_MESSAGE, id: '1', request })).toBe('invalid');
    const main = relay(() => REPLY_SAMPLES.ok);
    await main.call('1', request);
    expect(main.events).toContainEqual({ type: 'onepassword-message-ignored' });
    expect(main.spawned()).toBe(0);
    expect(main.asked).toEqual([]);
    expect(main.replies).toEqual([]);
  });
});

describe('I2: a relayed reply carries only the kinds its op may have', () => {
  it('lists no MAIN-only reply kind for any relay op, and a linked key only for resolve-key', () => {
    for (const op of RELAY_OPS) {
      const kinds: readonly string[] = RELAY_REPLY_KINDS[op];
      expect(kinds.filter((kind) => (MAIN_ONLY_KINDS as string[]).includes(kind))).toEqual([]);
      expect(kinds.includes('key-secret')).toBe(op === 'resolve-key');
    }
  });

  it.each(POSTED_OPS)('turns every MAIN-only reply kind the helper answers to %s into failed', async (op) => {
    for (const kind of MAIN_ONLY_KINDS) {
      const main = relay(() => REPLY_SAMPLES[kind]);
      await main.start();
      await main.call('c', RELAY_SAMPLES[op]);
      expect(main.asked.map((call) => call.request)).toEqual([RELAY_SAMPLES[op]]);
      expect(main.replies).toEqual([{ id: 'c', reply: FAILED }]);
      expect(JSON.stringify(main.replies)).not.toContain(SECRET);
    }
  });

  it.each(POSTED_OPS)('passes a reply to %s only when its kind is listed for it', async (op) => {
    const listed: readonly string[] = RELAY_REPLY_KINDS[op];
    for (const kind of keysOf(REPLY_SAMPLES)) {
      const main = relay(() => REPLY_SAMPLES[kind]);
      await main.start();
      await main.call('c', RELAY_SAMPLES[op]);
      expect(main.replies).toEqual([{ id: 'c', reply: listed.includes(kind) ? REPLY_SAMPLES[kind] : FAILED }]);
    }
  });

  it('answers status in MAIN with a time only: no helper starts or is asked, whatever a helper would answer', async () => {
    const main = relay(() => REPLY_SAMPLES['key-secret']);
    await main.call('s', RELAY_SAMPLES.status);
    expect(main.spawned()).toBe(0);
    expect(main.replies).toEqual([{ id: 's', reply: { kind: 'status', okAt: null } }]);
    const answered = relay(() => REPLY_SAMPLES.vaults);
    await answered.start();
    await answered.call('s', RELAY_SAMPLES.status);
    expect(answered.asked).toEqual([]);
    expect(answered.replies).toEqual([{ id: 's', reply: { kind: 'status', okAt: 1_000 } }]);
    expect(readHelperReply(answered.replies[0]?.reply)).toEqual({ kind: 'status', okAt: 1_000 });
  });

  it('answers switch in MAIN with its own read: no helper starts or is asked, whatever a helper would answer', async () => {
    const main = relay(() => REPLY_SAMPLES['key-secret']);
    await main.call('w', RELAY_SAMPLES.switch);
    expect(main.spawned()).toBe(0);
    expect(main.replies).toEqual([{ id: 'w', reply: { kind: 'switch', app: 'unknown', sdk: 'unknown' } }]);
    const answered = relay(() => REPLY_SAMPLES.vaults);
    await answered.start();
    await answered.call('w', RELAY_SAMPLES.switch);
    expect(answered.asked).toEqual([]);
    expect(readHelperReply(answered.replies[0]?.reply)).toEqual({ kind: 'switch', app: 'unknown', sdk: 'unknown' });
  });
});

describe('I3: the Control Panel reads no reply that carries a login value', () => {
  it.each(MAIN_ONLY_KINDS)('refuses %s in both readers', (kind) => {
    expect(readHelperReply(REPLY_SAMPLES[kind])).toBeNull();
    expect(readKeyReply(REPLY_SAMPLES[kind])).toBeNull();
  });

  it('reads a linked key only through readKeyReply, and the metadata kinds as sent', () => {
    expect(readHelperReply(REPLY_SAMPLES['key-secret'])).toBeNull();
    expect(readKeyReply(REPLY_SAMPLES['key-secret'])).toEqual(REPLY_SAMPLES['key-secret']);
    for (const kind of [
      'switch',
      'status',
      'ok',
      'sdk-error',
      'stopped',
      'code',
      'vaults',
      'items',
      'usernames',
      'item',
    ] as const) {
      expect(readHelperReply(REPLY_SAMPLES[kind])).toEqual(REPLY_SAMPLES[kind]);
    }
  });
});

const WORKTREE = fileURLToPath(new URL('../../..', import.meta.url));
const DESKTOP_SRC = join(WORKTREE, 'packages/desktop/src');
const DASHBOARD_SRC = join(WORKTREE, 'packages/dashboard/src');
const UI_SRC = join(WORKTREE, 'packages/dashboard/ui/src');

/** The 1Password and Peek sign-in sources: a folder, and the start of the names taken from it (all when empty). */
const SCANNED: ReadonlyArray<readonly [string, string]> = [
  [join(DESKTOP_SRC, 'onepassword'), ''],
  [join(DESKTOP_SRC, 'main'), 'peek-signin'],
  [join(DESKTOP_SRC, 'main'), 'onepassword-'],
  [join(DESKTOP_SRC, 'main'), 'signin-verdict'],
  [join(DESKTOP_SRC, 'preload'), 'frame.'],
  [join(DESKTOP_SRC, 'remote'), 'token-link'],
  [join(DASHBOARD_SRC, 'onepassword'), ''],
  [join(DASHBOARD_SRC, 'chat/logins'), ''],
  [join(DASHBOARD_SRC, 'api/handlers'), 'onepassword'],
  [join(UI_SRC, 'lib'), 'peek-'],
  [join(UI_SRC, 'lib'), 'password-book-'],
  [join(UI_SRC, 'lib'), 'onepassword-'],
  [join(UI_SRC, 'lib'), 'login-tools'],
  [join(UI_SRC, 'shell'), 'peek-'],
  [join(UI_SRC, 'pages'), 'password-book'],
  [join(UI_SRC, 'pages/password-book'), ''],
  [join(UI_SRC, 'pages/settings'), 'onepassword-'],
  [join(UI_SRC, 'pages/chat'), 'login-ask'],
];

/** The two processes that write a fixed line of their own with `writeSync`: the helper's fork check, `mlx_logins`. */
const WRITE_SYNC_FILES: ReadonlySet<string> = new Set([
  'packages/desktop/src/onepassword/index.ts',
  'packages/dashboard/src/chat/logins/mcp.ts',
]);

/** The one file that writes stdout: `mlx_logins`' MCP frames to the agent, which are not a log. */
const STDOUT_FILES: ReadonlySet<string> = new Set(['packages/dashboard/src/chat/logins/server.ts']);

/** The tables of fixed lines a log or stderr line may name. */
const LINE_TABLES: ReadonlySet<string> = new Set(['PEEK_LOG', 'STDERR_LINES']);

/**
 * What a helper host log line may put in its template: the exit code, the restart count and delay, the give-up cause,
 * and for a slow call its op, its reply's kind or code (`replyWord` names only known ones) and the seconds it took.
 */
const LOG_HOLES: ReadonlySet<string> = new Set([
  'String(code)',
  'restarts',
  'decision.delayMs',
  'gaveUp',
  'call.op',
  'replyWord(reply)',
  'seconds',
]);

const LOG_CALLEES: ReadonlySet<string> = new Set(['log', 'onLog']);

function isSource(name: string): boolean {
  return (
    (name.endsWith('.ts') || name.endsWith('.tsx') || name.endsWith('.cts') || name.endsWith('.mts')) &&
    !name.endsWith('.d.ts')
  );
}

function sourcesIn(dir: string, prefix: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (!name.startsWith(prefix) || !statSync(path).isFile() || !isSource(name)) continue;
    out.push(path);
  }
  return out;
}

type Node = { readonly type: string; readonly start: number; readonly end: number; readonly [key: string]: unknown };

function isNode(value: unknown): value is Node {
  return typeof value === 'object' && value !== null && typeof (value as { type?: unknown }).type === 'string';
}

function lineOf(text: string, offset: number): number {
  let line = 1;
  for (let i = 0; i < offset && i < text.length; i += 1) if (text[i] === '\n') line += 1;
  return line;
}

function nameOf(node: unknown): string | null {
  return isNode(node) && node.type === 'Identifier' && typeof node.name === 'string' ? node.name : null;
}

function isStringLiteral(node: unknown): boolean {
  return isNode(node) && node.type === 'Literal' && typeof node.value === 'string';
}

/** `TABLE.name` or `TABLE[key]` for a table of fixed lines. */
function isLineTableMember(node: unknown): boolean {
  return isNode(node) && node.type === 'MemberExpression' && LINE_TABLES.has(nameOf(node.object) ?? '');
}

function unwrap(node: unknown): unknown {
  let current = node;
  while (
    isNode(current) &&
    (current.type === 'TSAsExpression' ||
      current.type === 'TSSatisfiesExpression' ||
      current.type === 'ParenthesizedExpression')
  ) {
    current = current.expression;
  }
  return current;
}

/** A line a log call may write: a literal, a fixed-line table member, or a template with only {@link LOG_HOLES}. */
function isFixedLine(node: unknown, text: string): boolean {
  if (isStringLiteral(node) || isLineTableMember(node)) return true;
  if (!isNode(node) || node.type !== 'TemplateLiteral' || !Array.isArray(node.expressions)) return false;
  return node.expressions.every((hole: unknown) => isNode(hole) && LOG_HOLES.has(text.slice(hole.start, hole.end)));
}

/** A name, or the text of a string, a template piece or JSX text; null for any other node. */
function wordOf(node: Node): string | null {
  if (node.type === 'Identifier' || node.type === 'JSXIdentifier' || node.type === 'PrivateIdentifier') {
    return typeof node.name === 'string' ? node.name : null;
  }
  if (node.type === 'Literal' || node.type === 'JSXText') return typeof node.value === 'string' ? node.value : null;
  if (node.type === 'TemplateElement') {
    const raw = (node.value as { raw?: unknown } | null)?.raw;
    return typeof raw === 'string' ? raw : null;
  }
  return null;
}

/** `file:line: what` for every break of I10 or I14 in one source, and a parse error when it does not parse. */
function invariantHits(file: string, text: string): string[] {
  const result = parseSync(file, text, { lang: file.endsWith('.tsx') ? 'tsx' : 'ts' });
  if (result.errors.length > 0) return result.errors.map((error) => `${file}: parse error: ${error.message}`);
  const hits: string[] = [];
  const hit = (node: Node, what: string): void => {
    hits.push(`${file}:${lineOf(text, node.start)}: ${what}`);
  };
  const visit = (value: unknown): void => {
    if (Array.isArray(value)) {
      for (const item of value) visit(item);
      return;
    }
    if (!isNode(value)) return;
    const word = wordOf(value);
    if (word !== null) {
      const isName = value.type !== 'Literal' && value.type !== 'TemplateElement' && value.type !== 'JSXText';
      if (word === 'console' && (isName || value.type === 'Literal')) hit(value, 'console');
      if (word.toLowerCase().includes('clipboard')) hit(value, 'clipboard');
      if (word === 'executeJavaScript') hit(value, 'executeJavaScript');
      if (word === 'exposeInMainWorld') hit(value, 'exposeInMainWorld');
      if (word === 'writeSync' && isName && !WRITE_SYNC_FILES.has(file)) hit(value, 'writeSync');
    }
    if (value.type === 'MemberExpression' && nameOf(value.object) === 'process') {
      const stream = nameOf(value.property);
      if (stream === 'stderr' || (stream === 'stdout' && !STDOUT_FILES.has(file))) hit(value, `process.${stream}`);
    }
    if (value.type === 'CallExpression' && Array.isArray(value.arguments)) {
      const callee = value.callee;
      const called =
        nameOf(callee) ?? (isNode(callee) && callee.type === 'MemberExpression' ? nameOf(callee.property) : null);
      if (called === 'writeSync' && !isStringLiteral(value.arguments[1]) && !isLineTableMember(value.arguments[1])) {
        hit(value, 'writeSync of a line that is not fixed');
      }
      if (called !== null && LOG_CALLEES.has(called)) {
        if (value.arguments.length !== 1 || !isFixedLine(value.arguments[0], text))
          hit(value, `${called} of a line that is not fixed`);
      }
    }
    if (value.type === 'VariableDeclarator' && LINE_TABLES.has(nameOf(value.id) ?? '')) {
      const table = unwrap(value.init);
      const fixed =
        isNode(table) &&
        table.type === 'ObjectExpression' &&
        Array.isArray(table.properties) &&
        table.properties.every((property: unknown) => isNode(property) && isStringLiteral(property.value));
      if (!fixed) hit(value, 'a table of lines that are not all literals');
    }
    for (const key of Object.keys(value)) if (key !== 'parent') visit(value[key]);
  };
  visit(result.program);
  return hits;
}

describe('I10 and I14: no log line of their own, no stderr, never the clipboard', () => {
  it.each([
    ['a console call', 'console.error("x");'],
    ['console by its global', 'globalThis["console"].log("x");'],
    ['the clipboard', 'clipboard.writeText(v);'],
    ['the clipboard in a string', 'const p = "clipboard-sanitized-write";'],
    ['navigator.clipboard', 'void navigator.clipboard.writeText(v);'],
    ['executeJavaScript', 'void contents.executeJavaScript(code);'],
    ['exposeInMainWorld', 'contextBridge.exposeInMainWorld("x", {});'],
    ['writeSync elsewhere', 'import { writeSync } from "node:fs";'],
    ['stderr', 'process.stderr.write("x");'],
    ['stdout elsewhere', 'process.stdout.write("x");'],
    ['a log line with a title', 'deps.log(`[mlx] filled ${title}`);'],
    ['a log line from a variable', 'deps.log(line);'],
    ['an onLog line from a message', 'options.onLog(error.message);'],
    ['a table of lines that are built', 'const PEEK_LOG = { a: `x ${origin}` } as const;'],
  ])('flags %s', (_what, source) => {
    expect(invariantHits('sample.ts', source)).not.toEqual([]);
  });

  it.each([
    ['a host in a string', 'const d = "the page (console.example.com)";'],
    ['a fixed log line', 'deps.log("[mlx] 1password helper started");'],
    ['a log line from its table', 'deps.log(PEEK_LOG.lateAnswer);'],
    ['a log line with an exit code', 'deps.log(`[mlx] 1password helper exited (code ${String(code)})`);'],
    ['a table of literals', 'const PEEK_LOG = { a: "x", b: "y" } as const;'],
    ['comments', '// console.log, the clipboard and executeJavaScript\nconst a = 1;'],
  ])('leaves alone %s', (_what, source) => {
    expect(invariantHits('sample.ts', source)).toEqual([]);
  });

  it('allows writeSync of a fixed line in the two files that need it, and stdout only for the MCP frames', () => {
    const fatal =
      'import { writeSync } from "node:fs";\nwriteSync(2, "[mlx] fatal\\n");\nwriteSync(2, STDERR_LINES[line]);';
    expect(invariantHits('packages/desktop/src/onepassword/index.ts', fatal)).toEqual([]);
    expect(invariantHits('packages/dashboard/src/chat/logins/mcp.ts', fatal)).toEqual([]);
    expect(
      invariantHits('packages/dashboard/src/chat/logins/mcp.ts', 'writeSync(2, `mlx_logins: ${message}\\n`);'),
    ).toHaveLength(1);
    expect(invariantHits('packages/dashboard/src/chat/logins/server.ts', 'process.stdout.write(frame);')).toEqual([]);
  });

  it('finds none in the 1Password and Peek sign-in sources', () => {
    const files = SCANNED.flatMap(([dir, prefix]) => {
      const found = sourcesIn(dir, prefix);
      expect(found, `${relative(WORKTREE, dir)}/${prefix}*`).not.toEqual([]);
      return found;
    });
    const hits = files.flatMap((path) => {
      const file = relative(WORKTREE, path).split('\\').join('/');
      return invariantHits(file, readFileSync(path, 'utf8'));
    });
    expect(hits).toEqual([]);
  });
});

describe('I13: a paired peer reaches no /api/onepassword route', () => {
  const onePasswordRoutes = ROUTES.filter(
    (route) => route.segments[0] === 'api' && route.segments[1] === 'onepassword',
  );

  it('keeps every 1Password route under /api/onepassword', () => {
    expect(onePasswordRoutes.length).toBeGreaterThan(0);
    const elsewhere = ROUTES.filter(
      (route) =>
        !onePasswordRoutes.includes(route) &&
        route.segments.some((segment) => segment.toLowerCase().includes('onepassword')),
    );
    expect(elsewhere.map((route) => `${route.method} /${route.segments.join('/')}`)).toEqual([]);
  });

  it('refuses each one for a peer and forwards none to the host', async () => {
    const forwarded: ApiCall[] = [];
    const host: PeerRuntime = {
      call: (apiCall) => {
        forwarded.push(apiCall);
        return Promise.resolve({ ok: true, status: 200, body: {} });
      },
      callPeer: (apiCall) => {
        forwarded.push(apiCall);
        return Promise.resolve({ ok: true, status: 200, body: {} });
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
    };
    const peer = createRemoteScopedRuntime(host);
    for (const route of onePasswordRoutes) {
      const path = `/${route.segments.map((segment) => (segment.startsWith(':') ? 'x1' : segment)).join('/')}`;
      expect(
        await peer.call({ method: route.method, path, body: { account: 'Personal' } }),
        `${route.method} ${path}`,
      ).toEqual({
        ok: false,
        code: 'E_FORBIDDEN',
        status: 403,
        message: '1Password can only be set up on the host Mac.',
      });
    }
    expect(forwarded).toEqual([]);
  });
});
