// Checks of the Portato pictures the site draws with the app's own components (src/portato, design 5.8).
//
//   node scripts/check-portato-mock.mjs        (in website/, after `vp run build`)
//
// 1. Nav drift. The mocks' sidebar reads src/portato/routes-table.ts in place of the app's shell/routes.tsx. Every
//    route row (id, path, label, icon, section, parent, end; not the page element), the NAV_SECTIONS rows and the
//    lucide-react icon imports of the two files are equal, in order.
// 2. Banned text. No file of the recorded run (src/data/portato-run.json, .ts) and no text file in dist/client holds a
//    home path, this machine's user name, the git name or e-mail, or a scratch-path marker. The list is built at run
//    time, so no personal word is written here.
//    The recorded run also holds only what the mocks draw: no thought text, the Work run from the answer "Found a
//    bug." on, and only the edit's "allowed" mark. Each entry holds only the fields of its kind in ENTRY_FIELDS, and a
//    tool call its `output` only on the row the mocks draw open (the edit). No string in it holds an e-mail address or
//    an absolute or home path outside the sample folder `/path/to/todo-lib`. The capture's Work folder
//    (`/private/var/tmp/todo-lib`, which the recorder writes as `/path/to/todo-lib`) is in no recorded file and no
//    text file of dist/client.
// 3. Colored code. Every code block a mock draws (figure[data-language] inside [data-portato-mock]) holds at least
//    one role span, so a build never ships a block the highlighter did not color.
// 4. Budget (design section 6). The site CSS, raw and gzip, against today's 182,032 B and 32,400 B plus the budget;
//    the mocks' share of the HTML of / and /portato (the page against itself with its mocks removed); no highlighter
//    worker or Shiki file in dist/client and no client script that holds a mock.
//
// Hand parsers only, no regular expressions. Exit 1 on any failure.
import { execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { homedir, userInfo } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const SITE = dirname(dirname(fileURLToPath(import.meta.url)));
const REPO = dirname(SITE);
const DIST = join(SITE, 'dist', 'client');
const MOCK_ATTRIBUTE = 'data-portato-mock';

if (!existsSync(join(DIST, 'index.html'))) {
  console.error('check-portato-mock: dist/client is missing. Run `vp run build` in website/ first.');
  process.exit(1);
}

const failures = [];
const fail = (check, message) => failures.push(`${check}: ${message}`);
const kB = (bytes) => `${(bytes / 1000).toFixed(1)} kB`;

// ---------- a small HTML parser ----------

const VOID_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'source',
  'track',
  'wbr',
]);
const RAW_TAGS = new Set(['script', 'style']);
const isSpace = (ch) => ch === ' ' || ch === '\n' || ch === '\t' || ch === '\r' || ch === '\f';
const isNameChar = (ch) =>
  ch !== undefined && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch === '-');

/** Reads the attributes of an opening tag from `at` (just after the name). Values stay as written. */
function readAttributes(html, at) {
  const attrs = {};
  let i = at;
  while (i < html.length) {
    while (isSpace(html[i])) i++;
    if (html[i] === '>') return { attrs, end: i + 1, selfClosing: false };
    if (html[i] === '/' && html[i + 1] === '>') return { attrs, end: i + 2, selfClosing: true };
    let name = '';
    while (
      i < html.length &&
      !isSpace(html[i]) &&
      html[i] !== '=' &&
      html[i] !== '>' &&
      !(html[i] === '/' && html[i + 1] === '>')
    ) {
      name += html[i];
      i++;
    }
    while (isSpace(html[i])) i++;
    let value = '';
    if (html[i] === '=') {
      i++;
      while (isSpace(html[i])) i++;
      const quote = html[i];
      if (quote === '"' || quote === "'") {
        const close = html.indexOf(quote, i + 1);
        value = html.slice(i + 1, close);
        i = close + 1;
      } else {
        while (i < html.length && !isSpace(html[i]) && html[i] !== '>') {
          value += html[i];
          i++;
        }
      }
    }
    if (name) attrs[name.toLowerCase()] = value;
    else i++;
  }
  return { attrs, end: html.length, selfClosing: false };
}

/** A tree of elements, each with its `start` and `end` offsets in the HTML. */
function parse(html) {
  const root = { tag: '#root', attrs: {}, children: [], parent: null, start: 0, end: html.length };
  let current = root;
  let i = 0;
  while (i < html.length) {
    if (html.startsWith('<!--', i)) {
      const end = html.indexOf('-->', i + 4);
      i = end < 0 ? html.length : end + 3;
      continue;
    }
    if (html[i] === '<' && (html[i + 1] === '!' || html[i + 1] === '?')) {
      i = html.indexOf('>', i) + 1;
      continue;
    }
    if (html[i] === '<' && html[i + 1] === '/') {
      const end = html.indexOf('>', i);
      const name = html
        .slice(i + 2, end)
        .trim()
        .toLowerCase();
      let node = current;
      while (node !== root && node.tag !== name) node = node.parent;
      if (node !== root) {
        node.end = end + 1;
        current = node.parent;
      }
      i = end + 1;
      continue;
    }
    if (html[i] === '<' && isNameChar(html[i + 1])) {
      let j = i + 1;
      while (isNameChar(html[j])) j++;
      const tag = html.slice(i + 1, j).toLowerCase();
      const { attrs, end, selfClosing } = readAttributes(html, j);
      const element = { tag, attrs, children: [], parent: current, start: i, end };
      current.children.push(element);
      i = end;
      if (RAW_TAGS.has(tag)) {
        const close = html.indexOf(`</${tag}`, i);
        i = close < 0 ? html.length : html.indexOf('>', close) + 1;
        element.end = i;
        continue;
      }
      if (!VOID_TAGS.has(tag) && !selfClosing) current = element;
      continue;
    }
    const next = html.indexOf('<', i + 1);
    i = next < 0 ? html.length : next;
  }
  return root;
}

function all(node, test) {
  const out = [];
  const visit = (parent) => {
    for (const child of parent.children) {
      if (test(child)) out.push(child);
      visit(child);
    }
  };
  visit(node);
  return out;
}

/** The outermost mocks of a page. */
function mocksIn(doc) {
  const out = [];
  const visit = (parent) => {
    for (const child of parent.children) {
      if (MOCK_ATTRIBUTE in child.attrs) out.push(child);
      else visit(child);
    }
  };
  visit(doc);
  return out;
}

function htmlFiles(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) out.push(...htmlFiles(path));
    else if (name.endsWith('.html')) out.push(path);
  }
  return out;
}

// ---------- 1. nav drift ----------

/** The text of a TypeScript file with its comments blanked (strings kept). */
function withoutComments(text) {
  let out = '';
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === "'" || ch === '"' || ch === '`') {
      let j = i + 1;
      while (j < text.length && text[j] !== ch) j += text[j] === '\\' ? 2 : 1;
      out += text.slice(i, j + 1);
      i = j + 1;
    } else if (text.startsWith('//', i)) {
      const end = text.indexOf('\n', i);
      i = end < 0 ? text.length : end;
    } else if (text.startsWith('/*', i)) {
      const end = text.indexOf('*/', i + 2);
      i = end < 0 ? text.length : end + 2;
    } else {
      out += ch;
      i++;
    }
  }
  return out;
}

/** Splits `text` at `separator` where no bracket is open and no string runs. */
function splitTop(text, separator) {
  const parts = [];
  let depth = 0;
  let quote = null;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quote) {
      if (ch === '\\') i++;
      else if (ch === quote) quote = null;
    } else if (ch === "'" || ch === '"' || ch === '`') quote = ch;
    else if (ch === '{' || ch === '[' || ch === '(') depth++;
    else if (ch === '}' || ch === ']' || ch === ')') depth--;
    else if (ch === separator && depth === 0) {
      parts.push(text.slice(start, i));
      start = i + 1;
    }
  }
  parts.push(text.slice(start));
  return parts.map((part) => part.trim()).filter((part) => part !== '');
}

/** The rows of `export const <name> ... = [ {...}, ... ];` as plain objects (strings unquoted, `element` dropped). */
function arrayRows(text, name, file) {
  const at = text.indexOf(`export const ${name}`);
  if (at < 0) {
    fail('nav', `${file} has no ${name}`);
    return [];
  }
  const open = text.indexOf('[', text.indexOf('=', at));
  let depth = 0;
  let close = open;
  for (; close < text.length; close++) {
    if (text[close] === '[') depth++;
    else if (text[close] === ']' && --depth === 0) break;
  }
  return splitTop(text.slice(open + 1, close), ',').map((item) => {
    const row = {};
    const body = item.startsWith('{') && item.endsWith('}') ? item.slice(1, -1) : item;
    for (const field of splitTop(body, ',')) {
      const colon = field.indexOf(':');
      const key = field.slice(0, colon).trim();
      let value = field.slice(colon + 1).trim();
      if (key === 'element') continue;
      if (value.length >= 2 && (value[0] === "'" || value[0] === '"') && value[value.length - 1] === value[0]) {
        value = value.slice(1, -1);
      }
      row[key] = value;
    }
    return row;
  });
}

/** The names imported from lucide-react, as written ("Settings as SettingsIcon" stays one entry). */
function lucideImports(text) {
  const from = text.indexOf("from 'lucide-react'");
  if (from < 0) return [];
  const open = text.lastIndexOf('{', from);
  const close = text.indexOf('}', open);
  return splitTop(text.slice(open + 1, close), ',');
}

const realFile = 'packages/dashboard/ui/src/shell/routes.tsx';
const tableFile = 'website/src/portato/routes-table.ts';
const real = withoutComments(readFileSync(join(REPO, realFile), 'utf8'));
const table = withoutComments(readFileSync(join(REPO, tableFile), 'utf8'));
let navRows = 0;
for (const name of ['APP_ROUTES', 'NAV_SECTIONS']) {
  const want = arrayRows(real, name, realFile);
  const have = arrayRows(table, name, tableFile);
  navRows += want.length;
  if (want.length === 0) fail('nav', `${realFile} ${name} has no rows`);
  const rows = Math.max(want.length, have.length);
  for (let i = 0; i < rows; i++) {
    const a = JSON.stringify(want[i] ?? null);
    const b = JSON.stringify(have[i] ?? null);
    if (a !== b) fail('nav', `${name} row ${i + 1}: the app has ${a}, routes-table.ts has ${b}`);
  }
}
const realIcons = lucideImports(real);
const tableIcons = lucideImports(table);
if (realIcons.join() !== tableIcons.join())
  fail('nav', `lucide-react imports differ: the app ${realIcons.join(', ')}; routes-table.ts ${tableIcons.join(', ')}`);

// ---------- 2. banned text ----------

function quiet(command, list) {
  try {
    const text = execFileSync(command, list, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
    return text === '' ? null : text;
  } catch {
    return null;
  }
}

/** Plain words: a home path, scratch markers, the git identity. The user name is matched as a whole word. */
const banned = new Set(['/Users/', '/home/', '/private/tmp/', 'scratchpad', 'live-home', 'Volumes/']);
const addBanned = (word) => {
  if (word !== null && word !== undefined && word.length >= 3) banned.add(word);
};
addBanned(homedir());
addBanned(quiet('git', ['config', 'user.name']));
addBanned(quiet('git', ['config', 'user.email']));
if (typeof process.getuid === 'function') addBanned(`claude-${process.getuid()}`);
// A CI runner's account is not a person; its home is under /home/, which the list holds.
const user = process.env.CI === 'true' ? null : userInfo().username;

const isWordChar = (ch) => ch !== undefined && (isNameChar(ch) || ch === '_');
function holdsWord(text, word) {
  let at = text.indexOf(word);
  while (at >= 0) {
    if (!isWordChar(text[at - 1]) && !isWordChar(text[at + word.length])) return true;
    at = text.indexOf(word, at + 1);
  }
  return false;
}

const TEXT_FILES = ['.html', '.css', '.js', '.json', '.txt', '.xml', '.svg', '.map', '_headers'];
function textFiles(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) out.push(...textFiles(path));
    else if (TEXT_FILES.some((end) => name.endsWith(end))) out.push(path);
  }
  return out;
}

const scanned = [join(SITE, 'src/data/portato-run.json'), join(SITE, 'src/data/portato-run.ts'), ...textFiles(DIST)];
for (const file of scanned) {
  const text = readFileSync(file, 'utf8');
  const where = file.slice(SITE.length + 1);
  for (const word of banned)
    if (text.includes(word)) fail('banned', `${where} holds a banned word (${word.length} characters)`);
  if (user !== null && user.length >= 3 && holdsWord(text, user))
    fail('banned', `${where} holds this machine's user name`);
}

// ---------- 2b. the recorded run holds only what the mocks draw ----------

const recorded = JSON.parse(readFileSync(join(SITE, 'src/data/portato-run.json'), 'utf8'));
for (const [name, conversation] of Object.entries(recorded.conversations)) {
  for (const entry of conversation.entries) {
    if (entry.kind === 'thinking' && entry.text !== '') fail('recorded', `${name}: a thought keeps its text`);
  }
}
const recordedWork = recorded.conversations.work;
const firstWork = recordedWork.entries[0];
if (firstWork?.kind !== 'assistant' || !firstWork.text.trimStart().startsWith('Found a bug.'))
  fail('recorded', 'work: the entries do not start at the answer "Found a bug."');
const workMarks = recordedWork.marks;
if (workMarks.length !== 1 || workMarks[0].kind !== 'allowed' || workMarks[0].toolCallId !== recordedWork.editCallId)
  fail('recorded', 'work: the marks are not the one "allowed" mark of the edit');
if ('tailFrom' in recordedWork) fail('recorded', 'work: tailFrom is back');

/** The fields each entry kind may hold. The tool list is TOOL_FIELDS of scripts/record-portato-run.ts. */
const ENTRY_FIELDS = {
  user: ['kind', 'ts', 'text', 'promptIndex'],
  thinking: ['kind', 'ts', 'text', 'endTs', 'timed'],
  assistant: ['kind', 'ts', 'text', 'endTs'],
  'turn-end': ['kind', 'ts', 'stopReason', 'elapsedMs'],
  tool: ['kind', 'ts', 'id', 'name', 'title', 'status', 'endTs', 'input', 'edits'],
};
let entryCount = 0;
for (const [name, conversation] of Object.entries(recorded.conversations)) {
  for (const entry of conversation.entries) {
    entryCount++;
    const allowed = ENTRY_FIELDS[entry.kind];
    if (allowed === undefined) {
      fail('recorded', `${name}: an entry of kind "${entry.kind}", which no mock draws`);
      continue;
    }
    for (const key of Object.keys(entry)) {
      if (allowed.includes(key)) continue;
      if (entry.kind === 'tool' && key === 'output' && entry.id === recordedWork.editCallId) continue;
      fail('recorded', `${name}: a ${entry.kind} entry holds "${key}", which no mock draws`);
    }
  }
}

/** What the mocks show for the capture's Work folder (CAPTURE_FOLDER); scripts/record-portato-run.ts maps one to the other. */
const SAMPLE_FOLDER = '/path/to/todo-lib';
const CAPTURE_FOLDER = '/private/var/tmp/todo-lib';
if (recordedWork.folder !== SAMPLE_FOLDER) fail('recorded', `work: the folder is not ${SAMPLE_FOLDER}`);
// No capture path remains: the recorded run and every text file of dist/client.
for (const file of scanned) {
  const text = readFileSync(file, 'utf8');
  if (text.includes(CAPTURE_FOLDER) || text.includes('/var/tmp/'))
    fail('capture path', `${file.slice(SITE.length + 1)} holds the capture's Work folder`);
}
const PATH_BEFORE = new Set([' ', '\n', '\t', '\r', '"', "'", '`', '(', '[', '{', '<', '=', ':', ',', ';', '|']);
const isPathChar = (ch) => isWordChar(ch) || ch === '.' || ch === '-' || ch === '~' || ch === '+' || ch === '@';
const isLetter = (ch) => ch !== undefined && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));

/** The first absolute path ("/a/b"), home path ("~/a") or drive path ("C:\") outside the sample folder, or null. */
function strayPath(text) {
  for (let i = 0; i < text.length; i++) {
    if (i > 0 && !PATH_BEFORE.has(text[i - 1])) continue;
    if (text[i] === '~' && text[i + 1] === '/') return text.slice(i, i + 40);
    if (isLetter(text[i]) && text[i + 1] === ':' && text[i + 2] === '\\') return text.slice(i, i + 40);
    if (text[i] !== '/') continue;
    let j = i + 1;
    while (isPathChar(text[j])) j++;
    if (j === i + 1 || text[j] !== '/' || !isPathChar(text[j + 1])) continue;
    while (isPathChar(text[j]) || text[j] === '/') j++;
    const path = text.slice(i, j);
    const inFolder = path.length === SAMPLE_FOLDER.length || path[SAMPLE_FOLDER.length] === '/';
    if (path.startsWith(SAMPLE_FOLDER) && inFolder && !path.includes('/..')) continue;
    return path;
  }
  return null;
}

const isLocalChar = (ch) => isWordChar(ch) || ch === '.' || ch === '%' || ch === '+' || ch === '-';
const isDomainChar = (ch) => isWordChar(ch) || ch === '.' || ch === '-';

/** True when the text holds an e-mail address: name@host.tld, the top-level part two letters or more. */
function holdsEmail(text) {
  for (let at = text.indexOf('@'); at >= 0; at = text.indexOf('@', at + 1)) {
    if (!isLocalChar(text[at - 1])) continue;
    let end = at + 1;
    while (isDomainChar(text[end])) end++;
    let domain = text.slice(at + 1, end);
    while (domain.endsWith('.')) domain = domain.slice(0, -1);
    const dot = domain.lastIndexOf('.');
    const tld = dot < 0 ? '' : domain.slice(dot + 1);
    if (dot > 0 && tld.length >= 2 && [...tld].every(isLetter)) return true;
  }
  return false;
}

let stringCount = 0;
const scanStrings = (value, where) => {
  if (typeof value === 'string') {
    stringCount++;
    if (holdsEmail(value)) fail('recorded', `${where} holds an e-mail address`);
    const path = strayPath(value);
    if (path !== null) fail('recorded', `${where} holds a path outside ${SAMPLE_FOLDER}: ${JSON.stringify(path)}`);
  } else if (Array.isArray(value)) value.forEach((item, index) => scanStrings(item, `${where}[${index}]`));
  else if (value !== null && typeof value === 'object')
    for (const [key, item] of Object.entries(value)) scanStrings(item, `${where}.${key}`);
};
scanStrings(recorded, 'portato-run.json');

// ---------- 3. colored code, and 4. the mocks' share of the HTML ----------

const pages = htmlFiles(DIST).map((path) => ({ where: path.slice(DIST.length), html: readFileSync(path, 'utf8') }));
const blocksPerPage = [];
const htmlShare = new Map();
for (const { where, html } of pages) {
  const doc = parse(html);
  const mocks = mocksIn(doc);
  if (mocks.length === 0) continue;
  let blocks = 0;
  for (const mock of mocks) {
    for (const figure of all(mock, (element) => element.tag === 'figure' && 'data-language' in element.attrs)) {
      blocks++;
      const colored = all(figure, (element) => element.tag === 'span').some((span) =>
        (span.attrs.class ?? '').split(' ').some((name) => name.includes('role')),
      );
      if (!colored) fail('code', `${where}: a ${figure.attrs['data-language']} block in a mock has no role span`);
    }
  }
  blocksPerPage.push(`${where} ${mocks.length} mocks, ${blocks} code blocks`);
  let stripped = '';
  let at = 0;
  for (const mock of mocks) {
    stripped += html.slice(at, mock.start);
    at = mock.end;
  }
  stripped += html.slice(at);
  htmlShare.set(where, {
    raw: Buffer.byteLength(html) - Buffer.byteLength(stripped),
    gzip: gzipSync(html).length - gzipSync(stripped).length,
    total: Buffer.byteLength(html),
  });
}
if (blocksPerPage.length === 0) fail('code', 'no page in dist/client draws a mock');

// ---------- 4. budget ----------

/** Design section 6. Today's site CSS is the build before the mocks (stage comp-1: 182,032 B, 32.40 kB gzip). */
const CSS_TODAY = { raw: 182_032, gzip: 32_400 };
const CSS_BUDGET = { raw: 320_000, gzip: 55_000 };
const HTML_BUDGET = { '/index.html': { raw: 180_000, gzip: 30_000 }, '/portato.html': { raw: 260_000, gzip: 40_000 } };

const assets = readdirSync(join(DIST, 'assets'));
const css = assets.filter((name) => name.endsWith('.css')).map((name) => readFileSync(join(DIST, 'assets', name)));
const cssRaw = css.reduce((sum, file) => sum + file.length, 0);
const cssGzip = css.reduce((sum, file) => sum + gzipSync(file).length, 0);
if (cssRaw > CSS_TODAY.raw + CSS_BUDGET.raw)
  fail('budget', `site CSS ${cssRaw} B raw, over ${CSS_TODAY.raw + CSS_BUDGET.raw}`);
if (cssGzip > CSS_TODAY.gzip + CSS_BUDGET.gzip)
  fail('budget', `site CSS ${cssGzip} B gzip, over ${CSS_TODAY.gzip + CSS_BUDGET.gzip}`);

for (const [where, budget] of Object.entries(HTML_BUDGET)) {
  const share = htmlShare.get(where);
  if (share === undefined) {
    fail('budget', `${where} draws no mock`);
    continue;
  }
  if (share.raw > budget.raw) fail('budget', `the mocks of ${where} are ${share.raw} B raw, over ${budget.raw}`);
  if (share.gzip > budget.gzip) fail('budget', `the mocks of ${where} add ${share.gzip} B gzip, over ${budget.gzip}`);
}

for (const name of assets) {
  const lower = name.toLowerCase();
  if (lower.includes('worker') || lower.includes('shiki') || lower.includes('code-highlight'))
    fail('budget', `dist/client/assets/${name}: the highlighter is not to be shipped`);
  if (lower.endsWith('.js') && readFileSync(join(DIST, 'assets', name), 'utf8').includes(MOCK_ATTRIBUTE))
    fail('budget', `dist/client/assets/${name} holds a mock: a picture needs no script`);
}

// ---------- report ----------

console.log(`check-portato-mock: ${navRows} nav rows and ${realIcons.length} icon imports equal to the app's`);
console.log(
  `check-portato-mock: ${scanned.length} files scanned for ${banned.size + (user === null ? 0 : 1)} banned words`,
);
console.log(
  `check-portato-mock: ${entryCount} recorded entries hold only drawn fields; ${stringCount} strings scanned for ` +
    'e-mail addresses and stray paths',
);
for (const line of blocksPerPage) console.log(`check-portato-mock: ${line}`);
console.log(
  `check-portato-mock: site CSS ${cssRaw} B (${kB(cssGzip)} gzip), budget ${CSS_TODAY.raw + CSS_BUDGET.raw} B ` +
    `(${kB(CSS_TODAY.gzip + CSS_BUDGET.gzip)} gzip)`,
);
for (const [where, share] of htmlShare) {
  console.log(`check-portato-mock: ${where} ${share.total} B, mocks ${share.raw} B raw, ${kB(share.gzip)} gzip`);
}
if (failures.length) {
  for (const line of failures) console.error(`  ${line}`);
  console.error(`check-portato-mock: ${failures.length} failure(s)`);
  process.exit(1);
}
console.log('check-portato-mock: ok');
