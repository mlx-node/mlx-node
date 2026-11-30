/**
 * The tokenizer of `code-highlight.ts`, in its own module worker: Shiki's TextMate grammars on the JavaScript regex
 * engine (no WebAssembly, no eval, nothing fetched). One regex search cannot be stopped, so before each line it tells
 * the page which line it starts, and the page ends this worker when it stays silent.
 */

import { createJavaScriptRegexEngine } from '@shikijs/engine-javascript';
import {
  codeToTokensBase,
  createShikiPrimitive,
  getLastGrammarState,
  type CodeToTokensBaseOptions,
  type Grammar,
  type LanguageRegistration,
  type ShikiPrimitive,
  type ThemedToken,
} from '@shikijs/primitive';

import type { CodeLine, CodeToken, FromWorker, ToWorker } from './code-highlight';
import type { CodeGrammar } from './code-lang';
import { CODE_ROLES, codeTextMateTheme, codeVariable, type CodeRole } from './code-theme';

const THEME = 'portato';
/** Lines past these caps stay plain. */
const MAX_LINES = 2000;
const MAX_CHARS = 200_000;
/** Tokenizing time before a job lets the other sessions run. */
const SLICE_MS = 8;
/**
 * Tokenizing time of one pass over a block, every read of the open last line included; then the rest stays plain.
 * Lines just under the page's watchdog would otherwise keep a core busy: 300 shell lines of 600 `<` took 22 s, and
 * one streamed shell line read again on each update took 51 s.
 */
const PASS_MS = 5000;

type LineState = CodeToTokensBaseOptions['grammarState'];
type GrammarModule = { default: LanguageRegistration[] };

/** Literal specifiers only: a grammar is never loaded by a name that came from model text. */
const GRAMMARS: Record<CodeGrammar, () => Promise<GrammarModule>> = {
  python: () => import('@shikijs/langs/python'),
  typescript: () => import('@shikijs/langs/typescript'),
  tsx: () => import('@shikijs/langs/tsx'),
  javascript: () => import('@shikijs/langs/javascript'),
  shellscript: () => import('@shikijs/langs/shellscript'),
  shellsession: () => import('@shikijs/langs/shellsession'),
  json: () => import('@shikijs/langs/json'),
  jsonc: () => import('@shikijs/langs/jsonc'),
  yaml: () => import('@shikijs/langs/yaml'),
  toml: () => import('@shikijs/langs/toml'),
  rust: () => import('@shikijs/langs/rust'),
  go: () => import('@shikijs/langs/go'),
  diff: () => import('@shikijs/langs/diff'),
  sql: () => import('@shikijs/langs/sql'),
  css: () => import('@shikijs/langs/css'),
  html: () => import('@shikijs/langs/html'),
  'objective-cpp': () => import('@shikijs/langs/objective-cpp'),
  swift: () => import('@shikijs/langs/swift'),
  java: () => import('@shikijs/langs/java'),
  kotlin: () => import('@shikijs/langs/kotlin'),
  csharp: () => import('@shikijs/langs/csharp'),
  markdown: () => import('@shikijs/langs/markdown'),
  xml: () => import('@shikijs/langs/xml'),
  docker: () => import('@shikijs/langs/docker'),
  make: () => import('@shikijs/langs/make'),
  cmake: () => import('@shikijs/langs/cmake'),
  powershell: () => import('@shikijs/langs/powershell'),
  ini: () => import('@shikijs/langs/ini'),
  zig: () => import('@shikijs/langs/zig'),
};

/**
 * The grammars of ours that Markdown colors fences in. Shiki builds a new Markdown grammar (and old states no longer
 * fit it) each time one of them loads later, so they all load before Markdown.
 */
const MARKDOWN_FENCES: readonly CodeGrammar[] = [
  'css',
  'html',
  'ini',
  'java',
  'make',
  'sql',
  'xml',
  'yaml',
  'diff',
  'docker',
  'go',
  'javascript',
  'json',
  'jsonc',
  'swift',
  'powershell',
  'python',
  'rust',
  'shellscript',
  'typescript',
  'tsx',
  'csharp',
];

const ROLE_OF_COLOR: ReadonlyMap<string, CodeRole> = new Map(CODE_ROLES.map((role) => [codeVariable(role), role]));

/**
 * Compiled patterns kept for new scanners: all of our 29 grammars' own patterns fit (3,215 with their anchor forms,
 * 357,415 characters).
 */
const PATTERNS_MAX = 4096;
const PATTERN_CHARS_MAX = 500_000;

/**
 * The engine's pattern cache, least recently used out first. An end pattern with a back-reference (a heredoc's
 * delimiter) is made from the code, so the engine's own unbounded `Map` would keep one entry per delimiter for good.
 */
class Patterns<Compiled> extends Map<string, Compiled> {
  private chars = 0;

  override get(key: string): Compiled | undefined {
    const value = super.get(key);
    if (value !== undefined) {
      super.delete(key);
      super.set(key, value);
    }
    return value;
  }

  override set(key: string, value: Compiled): this {
    if (super.delete(key)) this.chars -= key.length;
    super.set(key, value);
    this.chars += key.length;
    while (this.size > PATTERNS_MAX || this.chars > PATTERN_CHARS_MAX) {
      const oldest = this.keys().next().value as string;
      super.delete(oldest);
      this.chars -= oldest.length;
    }
    return this;
  }
}

let primitive: ShikiPrimitive | undefined;

function shiki(): ShikiPrimitive {
  if (primitive === undefined) {
    const colors = {} as Record<CodeRole, string>;
    for (const role of CODE_ROLES) colors[role] = codeVariable(role);
    primitive = createShikiPrimitive({
      themes: [codeTextMateTheme(THEME, 'light', colors, 'transparent')],
      langs: [],
      engine: createJavaScriptRegexEngine({ forgiving: true, cache: new Patterns() }),
    });
  }
  return primitive;
}

const loads = new Map<CodeGrammar, Promise<void>>();
/** Grammars that have tokenized a line in this worker: the first line also compiles the grammar's patterns. */
const warm = new Set<CodeGrammar>();

function load(grammar: CodeGrammar): Promise<void> {
  let loading = loads.get(grammar);
  if (loading === undefined) {
    loading = (async () => {
      if (grammar === 'markdown') await Promise.all(MARKDOWN_FENCES.map(load));
      const module = await GRAMMARS[grammar]();
      shiki().loadLanguageSync(module.default);
    })();
    loads.set(grammar, loading);
  }
  return loading;
}

function lineOf(tokens: readonly ThemedToken[]): CodeLine {
  const line: CodeToken[] = [];
  for (const token of tokens) {
    const role = ROLE_OF_COLOR.get(token.color ?? '') ?? 'variable';
    const last = line[line.length - 1];
    if (last !== undefined && last.role === role) last.text += token.content;
    else line.push({ role, text: token.content });
  }
  return line;
}

const EMPTY_LINE: CodeLine = [];

interface Job {
  readonly epoch: number;
  readonly from: number;
  readonly text: string;
  readonly slowChars: number;
  /** Where the next line starts in `text`. */
  at: number;
  /** Finished lines not yet posted. */
  out: CodeLine[];
}

interface Session {
  readonly grammar: CodeGrammar;
  readonly lineChars: number;
  readonly epoch: number;
  /** The grammar object `state` belongs to. */
  source: Grammar | undefined;
  state: LineState;
  /** Where `state` stands in the session's code, and the lines before it. */
  done: number;
  lines: number;
  /** Tokenizing time of this pass. */
  spent: number;
  job: Job | null;
}

const sessions = new Map<number, Session>();
/** Sessions with a job, in the order they get their next slice. */
const queue: number[] = [];
let running = false;
const wake = new MessageChannel();

type End = Extract<FromWorker, { kind: 'end' }>;

function post(message: FromWorker): void {
  postMessage(message);
}

/** Before a line: the lines finished since the last message, and where the line starts. */
function step(id: number, session: Session, job: Job): void {
  post({
    kind: 'step',
    session: id,
    epoch: job.epoch,
    lines: job.out,
    done: session.done,
    cold: !warm.has(session.grammar),
  });
  job.out = [];
}

function finish(id: number, session: Session, job: Job, end: Pick<End, 'tail' | 'stop' | 'lost' | 'failed'>): void {
  if (session.job === job) session.job = null;
  post({ kind: 'end', session: id, epoch: job.epoch, lines: job.out, done: session.done, ...end });
  job.out = [];
}

function lost(id: number, epoch: number, done: number): void {
  post({ kind: 'end', session: id, epoch, lines: [], done, tail: null, stop: null, lost: true });
}

function tokenize(session: Session, text: string): { tokens: CodeLine; state: LineState } {
  // A CRLF text: the grammar reads the line without its carriage return, which is drawn after it.
  if (text.endsWith('\r')) {
    const body = tokenize(session, text.slice(0, -1));
    return { tokens: [...body.tokens, { role: 'variable', text: '\r' }], state: body.state };
  }
  if (text === '') return { tokens: EMPTY_LINE, state: session.state };
  const tokens = codeToTokensBase(shiki(), text, { lang: session.grammar, theme: THEME, grammarState: session.state });
  warm.add(session.grammar);
  return { tokens: lineOf(tokens[0] ?? []), state: getLastGrammarState(shiki(), tokens) ?? session.state };
}

/** Why `text`, the next line, is not read, or null. */
function blocked(session: Session, job: Job, text: string): 'line' | 'block' | null {
  if (session.lines >= MAX_LINES || session.done >= MAX_CHARS || session.spent >= PASS_MS) return 'block';
  if (text.length > session.lineChars || text.length >= job.slowChars) return 'line';
  return null;
}

/** Runs one slice of a job. Returns true when the job is over. */
function slice(id: number, session: Session, job: Job): boolean {
  const start = performance.now();
  const source = shiki().getLanguage(session.grammar);
  session.source ??= source;
  if (session.source !== source) {
    finish(id, session, job, { tail: null, stop: null, lost: true });
    return true;
  }
  const { text } = job;
  while (true) {
    const feed = text.indexOf('\n', job.at);
    const line = feed === -1 ? text.slice(job.at) : text.slice(job.at, feed);
    if (feed === -1 && line === '') {
      finish(id, session, job, { tail: null, stop: null });
      return true;
    }
    const stop = blocked(session, job, line);
    if (stop !== null) {
      finish(id, session, job, { tail: null, stop });
      return true;
    }
    if (line !== '') step(id, session, job);
    const before = performance.now();
    const read = tokenize(session, line);
    // Before the open-line return: that line is read again on every update while it streams.
    session.spent += performance.now() - before;
    if (feed === -1) {
      finish(id, session, job, { tail: read.tokens, stop: null });
      return true;
    }
    session.state = read.state;
    session.lines += 1;
    job.at = feed + 1;
    session.done = job.from + job.at;
    job.out.push(read.tokens);
    if (performance.now() - start >= SLICE_MS) return false;
  }
}

async function run(): Promise<void> {
  const id = queue.shift();
  const session = id === undefined ? undefined : sessions.get(id);
  const job = session?.job ?? null;
  if (id === undefined || session === undefined || job === null) return;
  if (!warm.has(session.grammar)) step(id, session, job);
  let loaded = true;
  try {
    await load(session.grammar);
  } catch {
    loaded = false;
  }
  // The session was closed or started over while its grammar loaded: that job was answered then.
  if (sessions.get(id) !== session || session.job !== job) return;
  if (!loaded) {
    finish(id, session, job, { tail: null, stop: 'block', failed: true });
    return;
  }
  let over: boolean;
  try {
    over = slice(id, session, job);
  } catch {
    finish(id, session, job, { tail: null, stop: 'block', failed: true });
    return;
  }
  if (!over) queue.push(id);
}

function schedule(): void {
  if (running || queue.length === 0) return;
  running = true;
  wake.port2.postMessage(null);
}

wake.port1.onmessage = () => {
  void run().finally(() => {
    running = false;
    schedule();
  });
};

/** Answers the job a session still has, before the session goes. */
function release(id: number): void {
  const session = sessions.get(id);
  sessions.delete(id);
  const job = session?.job ?? null;
  if (session !== undefined && job !== null) {
    session.job = null;
    lost(id, job.epoch, session.done);
  }
}

function receive(message: ToWorker): void {
  if (message.kind === 'close') {
    release(message.session);
    return;
  }
  let session = sessions.get(message.session);
  if (message.reset) {
    if (message.from !== 0) {
      lost(message.session, message.epoch, 0);
      return;
    }
    release(message.session);
    session = {
      grammar: message.grammar,
      lineChars: message.lineChars,
      epoch: message.epoch,
      source: undefined,
      state: undefined,
      done: 0,
      lines: 0,
      spent: 0,
      job: null,
    };
    sessions.set(message.session, session);
  } else if (
    session === undefined ||
    session.epoch !== message.epoch ||
    session.done !== message.from ||
    session.job !== null
  ) {
    lost(message.session, message.epoch, session?.done ?? 0);
    return;
  }
  session.job = {
    epoch: message.epoch,
    from: message.from,
    text: message.text,
    slowChars: message.slowChars,
    at: 0,
    out: [],
  };
  if (!queue.includes(message.session)) queue.push(message.session);
  schedule();
}

addEventListener('message', (event: MessageEvent<ToWorker>) => {
  receive(event.data);
});

post({ kind: 'ready' });
