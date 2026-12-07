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
//    The recorded run also holds only what the mocks draw: no thought text, the Work run as one whole turn of the
//    woff-build session (WORK_TURN) plus the one call the bento opens, and only the "allowed" marks of those calls.
//    Each entry holds only the fields of its kind in ENTRY_FIELDS, a tool call its `output` only on the open call,
//    each attachment only what its chip draws (CHIP_FIELDS: no page pictures, no sent picture). No string of the
//    recorded files (portato-run.json, work-session.json, control-panel.json) holds an
//    e-mail address or an absolute or home path outside the shown Work folder `~/workspace/github/woff-build` (the
//    owner approved it, with the repository's public remote, the one `git@` string allowed) and the agent's scratch
//    folder `/tmp/preapprove-test`. The old capture folder (`/private/var/tmp/todo-lib`) is in no recorded file and no
//    text file of dist/client.
// 3. Colored code. Every code block a mock draws (figure[data-language] inside [data-portato-mock]) holds at least
//    one role span, so a build never ships a block the highlighter did not color. Pictures: every <img> in a mock is
//    one of MOCK_PICTURES (the made-up letter photo's tile, src/portato/picture-strip.site.ts), each of them is drawn
//    and is in dist/client as public/ holds it. The whole photo (FULL_PICTURES, the hover card's and the viewer's) is
//    in dist/client as public/ holds it, is named by a client script and by no HTML file, so no page loads it up front.
// 4. Budget (design section 6). The main CSS (every stylesheet but the frame's), raw and gzip, against today's
//    182,032 B and 32,400 B plus the budget; the mocks' share of the HTML of / (the page against itself
//    with its mocks removed); no highlighter worker or Shiki file in dist/client. No client script holds a mock but the
//    Control Panel frame's chunk (PanelViews-*.js), and only the frame page's island (PanelFrame-*.js) names that
//    chunk, so no other page loads the frame's code. The frame's chunk, its stylesheet and panel-frame.html have
//    budgets of their own. Other scripts hold code of the app. The picture island (src/portato/LivePictures.tsx,
//    the live photo tile): on /, the chunks it loads that the page's other islands do not (read from the
//    build manifest; the bento island is not counted among those others) have a budget. The bento island
//    (src/portato/BentoPlay.tsx, which plays the bento's pictures and draws the app's NumberValue for the count-up):
//    on /, the chunks it loads that no other island of the page does have a budget, and no other page has it.
//    The tour island of / (src/sections/portato/ControlPanel.tsx: the control, the frame's box and what the
//    two say to each other) has a budget for the chunks it loads that no other island of the page does, and so do
//    the What's new island of / (the app's tour and demos) and the changelog island of /changelog.
// 5. The Control Panel's data (src/data/control-panel.json, design 3 and 5). The glue that puts the Metrics and
//    session pages and the shell together (src/portato/cp) holds the labels and the motion lines the app's files
//    hold, and the app's session facts are the 13 the glue knows. Every label the frame turns off (limits.ts) is in
//    the app's source. Only the two catalog models of the pictures are named. Its numbers agree with each
//    other: totals with their series, the year with its days, the session with its turns, the timeline with its spans,
//    the live turn with its rate, every time near the frozen clock, every speed in its measured band. The session is
//    the recorded one of work-session.json, unchanged, with no subagent; its speeds and times are the recorded ones
//    scaled by the rule of scripts/engine-scale.ts (PR #456), which this script redoes from the recorded figures.
//    The live replay (liveFeed): its first frame is the frozen snapshot, the frame after its last is its first (the
//    loop has no seam), no answer loses a token, every answer ends with its whole output and gets its row, the lane
//    time of a second is at most a second, and every rate is in its model's band.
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

const CONTROL_PANEL = join(SITE, 'src/data/control-panel.json');
const WORK_SESSION = join(SITE, 'src/data/work-session.json');
const scanned = [
  join(SITE, 'src/data/portato-run.json'),
  join(SITE, 'src/data/portato-run.ts'),
  CONTROL_PANEL,
  WORK_SESSION,
  ...textFiles(DIST),
];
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
const workSession = JSON.parse(readFileSync(WORK_SESSION, 'utf8'));
/** The turn of the woff-build session the Work pictures draw whole (WORK_SLICE of scripts/record-portato-run.ts). */
const WORK_TURN = 6;
{
  // The slice is turn WORK_TURN of the session page's transcript, entry for entry (kinds and times).
  const page = workSession.detail.transcript;
  const ends = page.flatMap((entry, index) => (entry.kind === 'turn-end' ? [index] : []));
  const turn = page.slice((ends[WORK_TURN - 2] ?? -1) + 1, ends[WORK_TURN - 1] + 1);
  const same =
    turn.length === recordedWork.entries.length &&
    turn.every((entry, i) => entry.kind === recordedWork.entries[i].kind && entry.ts === recordedWork.entries[i].ts);
  if (!same) fail('recorded', `work: the entries are not turn ${WORK_TURN} of work-session.json`);
  if (JSON.stringify(recordedWork.turns) !== JSON.stringify([workSession.detail.turns[WORK_TURN - 1]]))
    fail('recorded', `work: the turn figures are not turn ${WORK_TURN} of work-session.json`);
  if (recordedWork.open?.kind !== 'tool' || typeof recordedWork.open.output !== 'string')
    fail('recorded', 'work: the open call is no tool call with its output');
}
const workCalls = new Set([
  recordedWork.open?.id,
  ...recordedWork.entries.flatMap((entry) => (entry.kind === 'tool' ? [entry.id] : [])),
]);
if (recordedWork.marks.some((mark) => mark.kind !== 'allowed' || !workCalls.has(mark.toolCallId)))
  fail('recorded', 'work: a mark that is not the "allowed" mark of a drawn call');

/** The fields each entry kind may hold. The tool list is TOOL_FIELDS of scripts/record-portato-run.ts. */
const ENTRY_FIELDS = {
  user: ['kind', 'ts', 'text', 'promptIndex', 'attachments'],
  thinking: ['kind', 'ts', 'text', 'endTs', 'timed'],
  assistant: ['kind', 'ts', 'text', 'endTs'],
  'turn-end': ['kind', 'ts', 'stopReason', 'elapsedMs'],
  wake: ['kind', 'ts', 'cause', 'text', 'task'],
  tool: ['kind', 'ts', 'id', 'name', 'title', 'status', 'endTs', 'input', 'edits', 'task', 'exitCode'],
};
/** What an attachment chip draws. The lists are CHIP_FIELDS of scripts/record-portato-run.ts. */
const CHIP_FIELDS = {
  pdf: ['kind', 'name', 'pages', 'way', 'bytes'],
  file: ['kind', 'name', 'bytes'],
  image: ['kind', 'mediaType', 'bytes'],
};
let entryCount = 0;
for (const [name, conversation] of Object.entries(recorded.conversations)) {
  for (const entry of name === 'work' ? [...conversation.entries, conversation.open] : conversation.entries) {
    entryCount++;
    for (const item of entry.kind === 'user' ? (entry.attachments ?? []) : []) {
      const chip = CHIP_FIELDS[item.kind];
      if (chip === undefined) fail('recorded', `${name}: an attachment of kind "${item.kind}", which no mock draws`);
      else if (Object.keys(item).some((key) => !chip.includes(key)))
        fail('recorded', `${name}: a ${item.kind} attachment holds more than its chip draws`);
    }
    const allowed = ENTRY_FIELDS[entry.kind];
    if (allowed === undefined) {
      fail('recorded', `${name}: an entry of kind "${entry.kind}", which no mock draws`);
      continue;
    }
    for (const key of Object.keys(entry)) {
      if (allowed.includes(key)) continue;
      if (entry.kind === 'tool' && key === 'output' && entry === recordedWork.open) continue;
      fail('recorded', `${name}: a ${entry.kind} entry holds "${key}", which no mock draws`);
    }
  }
}

/** The Work session's folder as the pictures show it (scripts/record-portato-run.ts, patch 4). */
const WORK_FOLDER = '~/workspace/github/woff-build';
/** The session's one remote: the owner's public GitHub repository, approved to show. */
const WORK_REMOTE = 'git@github.com:Brooooooklyn/woff-build.git';
/** The scratch folder the agent made and removed in /tmp during the session: it names nothing private. */
const AGENT_SCRATCH = '/tmp/preapprove-test';
/** The capture folder of the old Work picture: it must stay out of every file. */
const CAPTURE_FOLDER = '/private/var/tmp/todo-lib';
if (recordedWork.folder !== WORK_FOLDER) fail('recorded', `work: the folder is not ${WORK_FOLDER}`);
if (JSON.stringify(workSession.detail.session.remotes) !== JSON.stringify([WORK_REMOTE]))
  fail('recorded', `work-session.json: the remotes are not ${WORK_REMOTE}`);
// No capture path remains: the recorded run and every text file of dist/client.
for (const file of scanned) {
  const text = readFileSync(file, 'utf8');
  if (text.includes(CAPTURE_FOLDER) || text.includes('/var/tmp/'))
    fail('capture path', `${file.slice(SITE.length + 1)} holds the capture's Work folder`);
}
const PATH_BEFORE = new Set([' ', '\n', '\t', '\r', '"', "'", '`', '(', '[', '{', '<', '=', ':', ',', ';', '|']);
const isPathChar = (ch) => isWordChar(ch) || ch === '.' || ch === '-' || ch === '~' || ch === '+' || ch === '@';
const isLetter = (ch) => ch !== undefined && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));

/** The first absolute path ("/a/b"), home path ("~/a") or drive path ("C:\") outside the given folders, or null. */
function strayPath(text, folders) {
  for (let i = 0; i < text.length; i++) {
    if (i > 0 && !PATH_BEFORE.has(text[i - 1])) continue;
    if (text[i] === '~' && text[i + 1] === '/') {
      let j = i + 2;
      while (isPathChar(text[j]) || text[j] === '/') j++;
      const path = text.slice(i, j);
      const inside = folders.some(
        (folder) => path.startsWith(folder) && (path.length === folder.length || path[folder.length] === '/'),
      );
      if (inside && !path.includes('/..')) continue;
      return text.slice(i, i + 40);
    }
    if (isLetter(text[i]) && text[i + 1] === ':' && text[i + 2] === '\\') return text.slice(i, i + 40);
    if (text[i] !== '/') continue;
    let j = i + 1;
    while (isPathChar(text[j])) j++;
    if (j === i + 1 || text[j] !== '/' || !isPathChar(text[j + 1])) continue;
    while (isPathChar(text[j]) || text[j] === '/') j++;
    const path = text.slice(i, j);
    const inFolder = (folder) =>
      path.startsWith(folder) && (path.length === folder.length || path[folder.length] === '/');
    if (folders.some(inFolder) && !path.includes('/..')) continue;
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
const RECORDED_FOLDERS = [WORK_FOLDER, AGENT_SCRATCH];
const scanStrings = (value, where, folders = RECORDED_FOLDERS) => {
  if (typeof value === 'string') {
    stringCount++;
    if (holdsEmail(value.split(WORK_REMOTE).join(''))) fail('recorded', `${where} holds an e-mail address`);
    const path = strayPath(value, folders);
    if (path !== null) fail('recorded', `${where} holds a path outside ${folders.join(', ')}: ${JSON.stringify(path)}`);
  } else if (Array.isArray(value)) value.forEach((item, index) => scanStrings(item, `${where}[${index}]`, folders));
  else if (value !== null && typeof value === 'object')
    for (const [key, item] of Object.entries(value)) scanStrings(item, `${where}.${key}`, folders);
};
scanStrings(recorded, 'portato-run.json');
scanStrings(workSession, 'work-session.json');
// The Control Panel data: the session's folder and two invented ones, the three folders its meta lists.
const cp = JSON.parse(readFileSync(CONTROL_PANEL, 'utf8'));
const CP_FOLDERS = [WORK_FOLDER, '/path/to/models', '/path/to/cache'];
if (JSON.stringify(cp.meta.paths) !== JSON.stringify(CP_FOLDERS))
  fail('recorded', `control-panel.json: meta.paths is not ${CP_FOLDERS.join(', ')}`);
scanStrings(cp, 'control-panel.json', CP_FOLDERS);

// ---------- 3. colored code, and 4. the mocks' share of the HTML ----------

const pages = htmlFiles(DIST).map((path) => ({ where: path.slice(DIST.length), html: readFileSync(path, 'utf8') }));
const blocksPerPage = [];
const htmlShare = new Map();
/** The only pictures a mock may draw. */
const MOCK_PICTURES = ['/letter-tile.webp'];
/** The whole photo behind that tile: the picture island loads it on demand. */
const FULL_PICTURES = ['/letter.webp'];
const picturesDrawn = new Set();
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
    for (const img of all(mock, (element) => element.tag === 'img')) {
      if (MOCK_PICTURES.includes(img.attrs.src)) picturesDrawn.add(img.attrs.src);
      else fail('pictures', `${where}: a mock draws ${img.attrs.src}, which is not one of ${MOCK_PICTURES.join(', ')}`);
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
for (const picture of MOCK_PICTURES) {
  if (!picturesDrawn.has(picture)) fail('pictures', `no mock draws ${picture}`);
  const built = join(DIST, picture);
  const source = join(SITE, 'public', picture);
  if (!existsSync(built) || !existsSync(source) || !readFileSync(built).equals(readFileSync(source)))
    fail('pictures', `${picture} is not in dist/client as public/ holds it`);
}
const clientScripts = readdirSync(join(DIST, 'assets'))
  .filter((name) => name.endsWith('.js'))
  .map((name) => readFileSync(join(DIST, 'assets', name), 'utf8'));
for (const picture of FULL_PICTURES) {
  const built = join(DIST, picture);
  const source = join(SITE, 'public', picture);
  if (!existsSync(built) || !existsSync(source) || !readFileSync(built).equals(readFileSync(source)))
    fail('pictures', `${picture} is not in dist/client as public/ holds it`);
  const quoted = [`"${picture}"`, `'${picture}'`, `\`${picture}\``];
  if (!clientScripts.some((code) => quoted.some((name) => code.includes(name))))
    fail('pictures', `no client script names ${picture}`);
  for (const { where, html } of pages) if (html.includes(picture)) fail('pictures', `${where} names ${picture}`);
}

// ---------- 4. budget ----------

/** Design section 6. Today's site CSS is the build before the mocks (stage comp-1: 182,032 B, 32.40 kB gzip). */
const CSS_TODAY = { raw: 182_032, gzip: 32_400 };
// The frame's limits below were set on 2026-12-01 for seven still views (Models and Engine, the Speed and Speculation
// tabs, and their data) at their sizes plus about 8 %: PanelViews-*.js 1,081,794 B (309,208 B gzip; its data alone,
// control-panel.json, is 80.9 kB gzip, of which the Speed tab's 1,000 scatter rows are 42.5 kB), PanelViews-*.css
// 83,099 B (13,847 B gzip), panel-frame.html 2,342 B. The live frame of the same day (one document with the app's
// router, page motion and sidebar glide, the replay and its 71 frames, the limits) is 1,096,688 B (310,919 B gzip)
// with its own chunks, 26,811 B (5,060 B gzip) more than the still one, and its stylesheet 83,384 B (13.9 kB gzip):
// the limits stay, with 6.7 % and 7.4 % of room.
// 2026-12-06: raw raised by 10,000 B for the landing's Remote section (its two demos' stylesheet, 8,605 B, and the
// section's own, 1,072 B), which left 1,708 B of room; gzip was 85.2 kB, under its limit, and stays.
// 2026-12-07: raw raised by 6,000 B for the Chat thread's look (#509): the tool-call, reasoning-block and event-row
// styles the Chat mock draws add 5,595 B, to 515,767 B in all, 2,265 B under the limit; gzip is 86.0 kB and stays.
// 2026-12-07: / became the one Portato page (it took /portato's sections) and gained the What's new tour, the
// permission modes' edit example (the app's permission card), the changelog's demos and the Arc Pro footer-marquee:
// 548,676 B (91,285 B gzip), from 515,767 B (86.0 kB). Raw raised by 34,000 B (3,356 B of room left), gzip by 4,500 B
// (615 B left).
const CSS_BUDGET = { raw: 370_000, gzip: 59_500 };
// 2026-12-07: /portato's limits (260,000 B raw, 40,000 B gzip) are gone with the page; / holds its pictures now, and
// the edit example's three frames: 256,413 B raw (30,254 B gzip), from 154,337 B (19.1 kB). Raised from 180,000 B and
// 30,000 B.
const HTML_BUDGET = { '/index.html': { raw: 270_000, gzip: 32_000 } };

const assets = readdirSync(join(DIST, 'assets'));
/** The Control Panel frame's own files: they load only inside /panel-frame (design 5 B). */
const FRAME_CHUNK = 'PanelViews-';
const FRAME_ISLAND = 'PanelFrame-';
const isFrameFile = (name) => name.startsWith(FRAME_CHUNK);
const css = assets
  .filter((name) => name.endsWith('.css') && !isFrameFile(name))
  .map((name) => readFileSync(join(DIST, 'assets', name)));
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
  if (!lower.endsWith('.js')) continue;
  const code = readFileSync(join(DIST, 'assets', name), 'utf8');
  if (code.includes(MOCK_ATTRIBUTE) && !isFrameFile(name))
    fail('budget', `dist/client/assets/${name} holds a mock: only the frame's chunk may draw one with script`);
  if (code.includes(FRAME_CHUNK) && !name.startsWith(FRAME_ISLAND) && !isFrameFile(name))
    fail('budget', `dist/client/assets/${name} names the frame's chunk: only the frame page's island may load it`);
}
for (const { where, html } of pages) {
  if (html.includes(FRAME_CHUNK)) fail('budget', `${where} names the frame's chunk: no page may load it up front`);
}

const manifest = JSON.parse(readFileSync(join(DIST, '.vite', 'manifest.json'), 'utf8'));
const closure = (keys) => {
  const seen = new Set();
  const todo = [...keys];
  while (todo.length > 0) {
    const key = todo.pop();
    if (seen.has(key) || manifest[key] === undefined) continue;
    seen.add(key);
    todo.push(...(manifest[key].imports ?? []));
  }
  return seen;
};
const PICTURE_ISLAND = 'src/portato/LivePictures.tsx';
/** The islands runtime: React's client and the runtime's own module, loaded for every island page. */
const islandsRuntime = (manifest['virtual:void-islands-client']?.dynamicImports ?? []).filter(
  (key) => !key.startsWith('src/'),
);
/** Bytes of the chunks `entry` loads that none of `base` does. */
function ownScript(entry, base) {
  const others = closure(['virtual:void-islands-client', ...islandsRuntime, ...base]);
  let raw = 0;
  let gzip = 0;
  for (const key of closure([entry])) {
    if (others.has(key)) continue;
    const bytes = readFileSync(join(DIST, manifest[key].file));
    raw += bytes.length;
    gzip += gzipSync(bytes).length;
  }
  return { raw, gzip };
}

const FRAME_BUDGET = [
  { what: 'PanelViews-*.css', test: (name) => isFrameFile(name) && name.endsWith('.css'), raw: 90_000, gzip: 15_000 },
];
const frameSizes = [];
// The frame's script: PanelViews-*.js and the chunks it loads that no island of the site loads but the picture island
// (the code the two share went to a chunk of its own on 2026-12-01).
const FRAME_VIEWS = 'src/portato/cp/PanelViews.tsx';
const FRAME_JS_BUDGET = { raw: 1_170_000, gzip: 334_000 };
if (manifest[FRAME_VIEWS] === undefined) fail('budget', `the build manifest has no ${FRAME_VIEWS}`);
else {
  const siteIslands = (manifest['virtual:void-islands-client']?.dynamicImports ?? []).filter(
    (key) => key.startsWith('src/') && key !== PICTURE_ISLAND,
  );
  const { raw, gzip } = ownScript(FRAME_VIEWS, siteIslands);
  frameSizes.push(`PanelViews-*.js and its own chunks ${raw} B (${kB(gzip)} gzip)`);
  if (raw > FRAME_JS_BUDGET.raw) fail('budget', `the frame's script is ${raw} B raw, over ${FRAME_JS_BUDGET.raw}`);
  if (gzip > FRAME_JS_BUDGET.gzip) fail('budget', `the frame's script is ${gzip} B gzip, over ${FRAME_JS_BUDGET.gzip}`);
}
for (const { what, test, raw, gzip } of FRAME_BUDGET) {
  const files = assets.filter(test);
  if (files.length !== 1) {
    fail('budget', `${files.length} files ${what} in dist/client/assets, expected 1`);
    continue;
  }
  const bytes = readFileSync(join(DIST, 'assets', files[0]));
  const zipped = gzipSync(bytes).length;
  frameSizes.push(`${what} ${bytes.length} B (${kB(zipped)} gzip)`);
  if (bytes.length > raw) fail('budget', `${files[0]} is ${bytes.length} B raw, over ${raw}`);
  if (zipped > gzip) fail('budget', `${files[0]} is ${zipped} B gzip, over ${gzip}`);
}
// The picture island's own script on a page: the chunks it loads that the page's other islands do not. Measured on
// 2026-12-01 at 186,790 B raw and 63.2 kB gzip on / and /portato alike (most of it is Radix's popover, dialog and
// tooltip, floating-ui and the app's string table), plus about 8 %. It loads when the browser is idle.
const PICTURE_BUDGET = { raw: 202_000, gzip: 68_300 };
/** The `data-island` ids of a page, in order. */
function islandIds(html) {
  const ids = [];
  const mark = 'data-island="';
  for (let at = html.indexOf(mark); at !== -1; at = html.indexOf(mark, at + 1)) {
    const end = html.indexOf('"', at + mark.length);
    ids.push(html.slice(at + mark.length, end));
  }
  return ids;
}
// The bento island's own script on /: the chunks it loads that no other island of the page loads, so the figure is
// what the island adds to the page. Measured on 2026-12-01 at 17,242 B raw and 7.0 kB gzip (the island 2.9 kB, the
// app's NumberValue with Arc's AnimatedCounter 3.6 kB, motion's useTransform 0.6 kB), plus about 8 %. It loads when
// the browser is idle. The code it shares with the picture island (2.2 kB gzip) stays in that island's figure.
const BENTO_ISLAND = 'src/portato/BentoPlay.tsx';
const BENTO_BUDGET = { raw: 18_500, gzip: 7_600 };
const pictureSizes = [];
if (manifest[PICTURE_ISLAND] === undefined) fail('budget', `the build manifest has no ${PICTURE_ISLAND}`);
for (const where of ['/index.html']) {
  const page = pages.find((item) => item.where === where);
  if (page === undefined) continue;
  const ids = islandIds(page.html);
  const keys = ids.map((id) => [`${id}.tsx`, `${id}.ts`].find((key) => manifest[key] !== undefined));
  if (keys.some((key) => key === undefined)) fail('budget', `${where} has an island the build manifest does not list`);
  if (!keys.includes(PICTURE_ISLAND)) fail('budget', `${where} has no picture island`);
  const { raw, gzip } = ownScript(
    PICTURE_ISLAND,
    keys.filter((key) => key !== PICTURE_ISLAND && key !== BENTO_ISLAND),
  );
  pictureSizes.push(`${where} ${raw} B (${kB(gzip)} gzip)`);
  if (raw > PICTURE_BUDGET.raw)
    fail('budget', `the picture island adds ${raw} B raw to ${where}, over ${PICTURE_BUDGET.raw}`);
  if (gzip > PICTURE_BUDGET.gzip)
    fail('budget', `the picture island adds ${gzip} B gzip to ${where}, over ${PICTURE_BUDGET.gzip}`);
}

let bentoSize = '';
if (manifest[BENTO_ISLAND] === undefined) fail('budget', `the build manifest has no ${BENTO_ISLAND}`);
for (const { where, html } of pages) {
  const keys = islandIds(html).map((id) => [`${id}.tsx`, `${id}.ts`].find((key) => manifest[key] !== undefined));
  const has = keys.includes(BENTO_ISLAND);
  if (where !== '/index.html') {
    if (has) fail('budget', `${where} has the bento island: only / plays the bento`);
    continue;
  }
  if (!has) {
    fail('budget', `${where} has no bento island`);
    continue;
  }
  const { raw, gzip } = ownScript(
    BENTO_ISLAND,
    keys.filter((key) => key !== BENTO_ISLAND),
  );
  bentoSize = `${raw} B (${kB(gzip)} gzip)`;
  if (raw > BENTO_BUDGET.raw)
    fail('budget', `the bento island adds ${raw} B raw to ${where}, over ${BENTO_BUDGET.raw}`);
  if (gzip > BENTO_BUDGET.gzip)
    fail('budget', `the bento island adds ${gzip} B gzip to ${where}, over ${BENTO_BUDGET.gzip}`);
}

// The tour island's own script on / (on /portato until 2026-12-07): the chunks it loads that no other island of the
// page loads (the control, the frame's box and its height spring, protocol.ts). Measured on 2026-12-01 at 8,384 B raw
// and 3,647 B gzip, plus
// about 8 %; the still tour before it was 7,592 B and 3,192 B. All island script of /portato together grew by 859 B
// (494 B gzip): motion and Arc's SegmentedControl were on the page already.
const TOUR_ISLAND = 'src/sections/portato/ControlPanel.tsx';
const TOUR_BUDGET = { raw: 9_100, gzip: 3_950 };
let tourSize = '';
if (manifest[TOUR_ISLAND] === undefined) fail('budget', `the build manifest has no ${TOUR_ISLAND}`);
for (const { where, html } of pages) {
  const keys = islandIds(html).map((id) => [`${id}.tsx`, `${id}.ts`].find((key) => manifest[key] !== undefined));
  const has = keys.includes(TOUR_ISLAND);
  if (where !== '/index.html') {
    if (has) fail('budget', `${where} has the tour island: only / frames the Control Panel`);
    continue;
  }
  if (!has) {
    fail('budget', `${where} has no tour island`);
    continue;
  }
  const { raw, gzip } = ownScript(
    TOUR_ISLAND,
    keys.filter((key) => key !== TOUR_ISLAND),
  );
  tourSize = `${raw} B (${gzip} B gzip)`;
  if (raw > TOUR_BUDGET.raw) fail('budget', `the tour island adds ${raw} B raw to ${where}, over ${TOUR_BUDGET.raw}`);
  if (gzip > TOUR_BUDGET.gzip)
    fail('budget', `the tour island adds ${gzip} B gzip to ${where}, over ${TOUR_BUDGET.gzip}`);
}

// The app's What's new demos: the What's new island of / (its tour and five demos, loaded when the section comes into
// view) and the changelog island, which plays them under their highlights. Each one's own script on its page: the
// chunks it loads that no other island of the page loads. Measured on 2026-12-07 at 100,917 B raw and 35.9 kB gzip
// (the tour) and 23,366 B and 9,016 B (the changelog), plus about 8 %. The changelog's player and the demos
// (highlight-play.tsx, 326,654 B raw, 117,174 B gzip on 2026-12-07) are a dynamic import, loaded only when a stage
// that was below the window at load comes within one window height of it and motion is allowed, so they are not
// counted; a static import would put them in the island's own script and over its budget.
const DEMO_ISLANDS = [
  { where: '/index.html', key: 'src/sections/portato/WhatsNewTour.tsx', raw: 109_000, gzip: 38_800 },
  { where: '/changelog.html', key: 'src/sections/Changelog.tsx', raw: 25_300, gzip: 9_800 },
];
const demoSizes = [];
for (const island of DEMO_ISLANDS) {
  const page = pages.find((item) => item.where === island.where);
  if (manifest[island.key] === undefined || page === undefined) {
    fail('budget', `no ${island.key} on ${island.where}`);
    continue;
  }
  const keys = islandIds(page.html).map((id) => [`${id}.tsx`, `${id}.ts`].find((key) => manifest[key] !== undefined));
  const { raw, gzip } = ownScript(
    island.key,
    keys.filter((key) => key !== island.key),
  );
  demoSizes.push(`${island.key} on ${island.where} ${raw} B (${kB(gzip)} gzip)`);
  if (raw > island.raw) fail('budget', `${island.key} adds ${raw} B raw to ${island.where}, over ${island.raw}`);
  if (gzip > island.gzip) fail('budget', `${island.key} adds ${gzip} B gzip to ${island.where}, over ${island.gzip}`);
}

const FRAME_HTML_BUDGET = 6_000;
const frameHtml = pages.find((item) => item.where === '/panel-frame.html');
if (frameHtml === undefined) fail('budget', 'dist/client/panel-frame.html is missing');
else {
  const bytes = Buffer.byteLength(frameHtml.html);
  frameSizes.push(`panel-frame.html ${bytes} B`);
  if (bytes > FRAME_HTML_BUDGET) fail('budget', `panel-frame.html is ${bytes} B, over ${FRAME_HTML_BUDGET}`);
}

// ---------- 5. the Control Panel ----------

// Glue drift: each needle (white space squashed) is in the app's page and in the site's glue.
const squashSpace = (text) => {
  let out = '';
  let gap = false;
  for (const ch of text) {
    if (isSpace(ch)) gap = out !== '';
    else {
      if (gap) out += ' ';
      gap = false;
      out += ch;
    }
  }
  return out;
};
const GLUE = [
  {
    app: 'packages/dashboard/ui/src/pages/metrics.tsx',
    glue: 'website/src/portato/cp/MetricsView.tsx',
    needles: [
      'title="Metrics"',
      'description="Throughput, latency and token use from recorded turns."',
      'sticky',
      '<Select label="Model"',
      "label: 'All models'",
      'label="Range" options={width < 640 ? RANGE_OPTIONS_SHORT : RANGE_OPTIONS}',
      'label="Refresh data"',
      'useChartSize(sizer, 1180)',
      '<div ref={sizer} className="min-w-0">',
      '<TabsList aria-label="Metrics views">',
      '<MetricsScopeContext.Provider value={scope}>',
      "case 'summary': return <SummaryTab />;",
      "case 'speed': return <SpeedTab />;",
      "case 'speculation': return <SpeculationTab />;",
      '<TabsContent key={item.value} value={item.value}> {item.value === tab ? <TabBody tab={tab} /> : null} </TabsContent>',
    ],
  },
  {
    app: 'packages/dashboard/ui/src/pages/session-detail.tsx',
    glue: 'website/src/portato/cp/SessionView.tsx',
    needles: [
      "label: 'Directory'",
      "label: 'Branch'",
      "label: 'Models'",
      "label: 'Created'",
      "label: 'Last active'",
      'label: AGENT_MESSAGES',
      "label: 'Commit'",
      "label: 'Remotes'",
      "label: 'Reasoning'",
      'maxChars={DIRECTORY_CHARS}',
      'DIRECTORY_CHARS = 17',
      '<ModelBadge',
      'size="sm" maxChars={24}',
      '<Panel ariaLabel="Session details">',
      '<KeyValue ariaLabel="Session details"',
      '<TabsList aria-label="Session views">',
      '<TabsTrigger value="activity">Activity</TabsTrigger>',
      '<TabsTrigger value="transcript" title={TRANSCRIPT_ROWS_TIP}>',
      '{CHAT.commands.openInChat}',
      'label="Refresh"',
      '<Activity',
    ],
  },
  {
    app: 'packages/dashboard/ui/src/pages/models.tsx',
    glue: 'website/src/portato/cp/ModelsView.tsx',
    functions: ['loadedNow'],
    ordered: true,
    needles: [
      "? 'including companions'",
      "hint: used < localModels.length ? `${formatCount(localModels.length - used)} not used` : 'all in use',",
      'title="Models"',
      'description="Checkpoints on this Mac and the recommended list."',
      '<StatGroup label="Models summary">',
      'label="Installed"',
      'hint={companions.length > 0 ? `${formatCount(companions.length)} companion weights` : undefined}',
      'label="On disk"',
      'label="Used in 30 days"',
      '<StatTile label="Loaded now" value={loaded.value} hint={loaded.hint} to="/engine" />',
      '<LocalModels',
      '<div id="recommended-models" className="min-w-0">',
      'title="Recommended models"',
      'description="Curated checkpoints. Install downloads into the models directory."',
      '{`${formatCount(present)} of ${formatCount(chatCatalogItems.length)} installed`}',
      'Check for updates',
      '<CatalogEntryCard',
      '<div id="system-one-models" className="min-w-0">',
      'title="System One models"',
      'description="Clairic & CLEF checkpoints for structured extraction, forecasting, and calibrated decisions."',
      '{`${formatCount(systemOnePresent)} of ${formatCount(systemOneCatalogItems.length)} installed`}',
      '<Link className="link text-body" to="/system-one"> Open System One </Link>',
      'systemOne',
    ],
  },
  {
    app: 'packages/dashboard/ui/src/pages/engine.tsx',
    glue: 'website/src/portato/cp/EngineView.tsx',
    ordered: true,
    needles: [
      'label="History range"',
      'title="Engine"',
      'description="The inference process, live."',
      'meta={<StatusBadge status={live?.status} change={change} />}',
      '<StatusAlert live={live} process={process} />',
      '<NowTicker live={live} process={process} history={history} />',
      '<RateAndMemory live={live} process={process} history={history} series={series.data} />',
      '<FlightSection process={process} now={live.now} />',
      '<ModelsSection',
      '<PoolSection',
      '<HistorySection',
      '{live?.supervisor == null ? null : <SupervisorPanel supervisor={live.supervisor} />}',
    ],
  },
  {
    // The shell's motion: the page swap, the sidebar's width.
    app: 'packages/dashboard/ui/src/shell/app-shell.tsx',
    glue: 'website/src/portato/cp/PanelWindow.tsx',
    needles: [
      'const EXPANDED_WIDTH_PX = 208;',
      'const RAIL_WIDTH_PX = 52;',
      'const controls = animate(width, target, motionX.spring.glide);',
      'const { in: enter, out } = motionX.page;',
      '<AnimatePresence mode="wait" initial={false}',
      'seconds={out.duration}>',
      'initial={{ opacity: 0, y: enter.y }}',
      'animate={{ opacity: 1, y: 0 }}',
      'filter: `blur(${out.blur}px)`,',
      'transition: { duration: out.duration, ease: [...out.ease] },',
      'transition={{ duration: enter.duration, ease: [...enter.ease] }}',
    ],
  },
];
/** The text of `function name(` up to its closing brace at the start of a line, white space squashed. */
const functionText = (text, name) => {
  const start = text.indexOf(`function ${name}(`);
  if (start < 0) return null;
  const end = text.indexOf('\n}', start);
  return end < 0 ? null : squashSpace(text.slice(start, end + 2));
};
let needleCount = 0;
for (const { app, glue, needles, ordered = false, functions = [] } of GLUE) {
  const appRaw = withoutComments(readFileSync(join(REPO, app), 'utf8'));
  const glueRaw = withoutComments(readFileSync(join(REPO, glue), 'utf8'));
  const appText = squashSpace(appRaw);
  const glueText = squashSpace(glueRaw);
  let appAt = -1;
  let glueAt = -1;
  for (const needle of needles) {
    needleCount++;
    if (!appText.includes(needle)) fail('glue', `${app} no longer holds ${needle}: update ${glue}`);
    if (!glueText.includes(needle)) fail('glue', `${glue} does not hold ${needle}, which ${app} holds`);
    if (!ordered) continue;
    // In order: each needle after the one before it, in both files (the page's sections in the app's order).
    const nextApp = appText.indexOf(needle, appAt + 1);
    const nextGlue = glueText.indexOf(needle, glueAt + 1);
    if (nextApp < 0 || nextGlue < 0) fail('glue', `${needle} is out of the app's order in ${glue}`);
    else {
      appAt = nextApp;
      glueAt = nextGlue;
    }
  }
  for (const name of functions) {
    needleCount++;
    const appFn = functionText(appRaw, name);
    if (appFn === null || appFn !== functionText(glueRaw, name))
      fail('glue', `${glue}: function ${name} is not the same as ${app}'s copy`);
  }
}
/** The `key: '` entries of the app's facts(): the glue draws them for this session. */
const SESSION_FACTS = 13;
{
  const app = withoutComments(readFileSync(join(REPO, GLUE[1].app), 'utf8'));
  const start = app.indexOf('function facts(');
  const end = app.indexOf('\nfunction ', start + 1) < 0 ? app.length : app.indexOf('\nfunction ', start + 1);
  const body =
    start < 0
      ? ''
      : app.slice(start, app.indexOf('\nexport ', start) < 0 ? end : Math.min(end, app.indexOf('\nexport ', start)));
  let keys = 0;
  for (let at = body.indexOf("key: '"); at >= 0; at = body.indexOf("key: '", at + 1)) keys++;
  if (keys !== SESSION_FACTS)
    fail('glue', `facts() of ${GLUE[1].app} has ${keys} facts, not ${SESSION_FACTS}: update SessionView.tsx`);
}

// What the frame turns off is named by the app's own labels: each is still in the app's source.
const limits = await import('../src/portato/cp/limits.ts');
for (const off of [...limits.OFF_BUTTONS, ...limits.OFF_GROUPS]) {
  needleCount++;
  const app = `packages/dashboard/ui/src/${off.app}`;
  const text = squashSpace(withoutComments(readFileSync(join(REPO, app), 'utf8')));
  if (!text.includes(off.proof))
    fail('glue', `${app} no longer holds ${off.proof}: the label "${off.label}" of limits.ts may be off no more`);
  if (!off.proof.includes(off.label.trim()))
    fail('glue', `limits.ts: the proof of "${off.label}" does not show the label`);
}

// Models: only the two the pictures use (design 3.1).
const CP_MODELS = [
  { id: 'Qwen3.8-27B-UD-Q4_K_XL', label: 'Qwen3.8-27B', type: 'qwen3_5' },
  { id: 'Inkling-2-Mini-UD-Q4_K_M', label: 'Inkling-2-Mini', type: 'inkling2' },
];
const cpTypes = new Set(CP_MODELS.map((model) => model.type));
/** Keys that hold an architecture family (the app's `modelType`), not a model name. */
const TYPE_KEYS = new Set(['modelType', 'restoreFamilies']);
const cpIds = new Set(CP_MODELS.map((model) => model.id));
if (JSON.stringify(cp.meta.models.map((model) => model.id)) !== JSON.stringify([...cpIds]))
  fail('models', `control-panel.json: meta.models is not ${[...cpIds].join(', ')}`);
const OTHER_MODELS = [
  'Hy4',
  'Flash-Next',
  'Gemma',
  'Nemotron',
  'DeepSeek',
  'LFM',
  'Muse',
  'K2-',
  'Qwen3.5',
  'qwen3.5',
  'Qwen3.6',
];
// The Models page's recommended list names the app's whole catalog; it is checked on its own below.
const cpText = JSON.stringify({ ...cp, catalog: null });
for (const word of OTHER_MODELS) if (cpText.includes(word)) fail('models', `control-panel.json holds "${word}"`);
/** Words that start a model name; a string with one must name one of the two models (an id, a label, a folder). */
const FAMILY_WORDS = [
  'qwen',
  'inkling',
  'gemma',
  'nemotron',
  'deepseek',
  'hy4',
  'hy_v4',
  'lfm',
  'muse',
  'glimmer',
  'llama',
  'mistral',
  'kimi',
  'glm',
  'gpt-',
  'phi-',
  'harrier',
  'paddle',
  'flash',
];
const ID_KEYS = new Set(['model', 'modelId']);
let modelStrings = 0;
const scanModels = (value, where, key) => {
  if (typeof value === 'string') {
    if (TYPE_KEYS.has(key)) {
      modelStrings++;
      if (!cpTypes.has(value)) fail('models', `${where} is the family "${value}", not one of the two models`);
      return;
    }
    // "*" is the app's one series of all models (groupBy=none).
    const allModels =
      value === '*' &&
      (where.startsWith('control-panel.json.dailyAll.points[') ||
        where.startsWith('control-panel.json.distributions7d.series['));
    if ((ID_KEYS.has(key) || key === 'servedIds' || key === 'processModel') && !allModels) {
      modelStrings++;
      if (!cpIds.has(value)) fail('models', `${where} is "${value}", not one of the two models`);
    }
    const lower = value.toLowerCase();
    if (FAMILY_WORDS.some((word) => lower.includes(word))) {
      modelStrings++;
      if (!CP_MODELS.some((model) => lower.includes(model.label.toLowerCase())))
        fail('models', `${where} names a model outside the two: ${JSON.stringify(value.slice(0, 60))}`);
    }
  } else if (Array.isArray(value)) value.forEach((item, index) => scanModels(item, `${where}[${index}]`, key));
  else if (value !== null && typeof value === 'object')
    for (const [name, item] of Object.entries(value)) scanModels(item, `${where}.${name}`, name);
};
scanModels({ ...cp, catalog: null }, 'control-panel.json', '');
// The catalog: the app's MODEL_CATALOG, in its order, with only the two builds (and their drafts) on this Mac.
{
  const catalogFile = 'packages/agent/src/catalog.ts';
  const source = withoutComments(readFileSync(join(REPO, catalogFile), 'utf8'));
  const start = source.indexOf('export const MODEL_CATALOG');
  const labels = [];
  const marker = "\n    label: '";
  for (let at = source.indexOf(marker, start); start >= 0 && at >= 0; at = source.indexOf(marker, at + 1)) {
    const from = at + marker.length;
    labels.push(source.slice(from, source.indexOf("'", from)));
  }
  const items = cp.catalog.items;
  if (JSON.stringify(items.map((item) => item.label)) !== JSON.stringify(labels))
    fail('models', `catalog labels are not ${catalogFile}'s MODEL_CATALOG (${labels.join(', ')})`);
  let installed = 0;
  for (const item of items) {
    for (const build of item.builds) {
      const mine = cpIds.has(`${item.label}-${build.id}`);
      if (build.present || build.installed || build.listed) {
        installed++;
        if (!mine) fail('models', `catalog: ${item.label} ${build.id} is on this Mac, not one of the two models`);
      } else if (mine) fail('models', `catalog: ${item.label} ${build.id} is not marked installed`);
    }
    const mineItem = CP_MODELS.some((model) => model.label === item.label);
    if (item.draft !== undefined && (item.draft.present || item.draft.installed) !== mineItem)
      fail('models', `catalog: the draft of ${item.label} is ${mineItem ? 'not ' : ''}on this Mac`);
  }
  if (installed !== CP_MODELS.length)
    fail('models', `catalog: ${installed} builds on this Mac, not ${CP_MODELS.length}`);
}
for (const process of cp.live.processes)
  for (const model of process.models) scanModels(model.name, 'control-panel.json live model', 'processModel');

// Numbers agree (design 5 F). All from the file; none from the generator.
const DAY = 86_400_000;
const NOW = Date.UTC(2026, 10, 30, 21, 30);
const sumOf = (list, pick) => list.reduce((total, item) => total + pick(item), 0);
const numbers = (check, ok, message) => {
  if (!ok) fail(`numbers ${check}`, message);
};
const PHASES = [
  'queue',
  'loadWait',
  'resolve',
  'wait',
  'slot',
  'prepare',
  'firstToken',
  'setup',
  'prefill',
  'decode',
  'other',
];
for (const [name, summary, series] of [
  ['24 h', cp.summary24h, [cp.hourlyByModel]],
  ['7 d', cp.summary7d, [cp.dailyAll, cp.dailyByModel]],
]) {
  const t = summary.totals;
  for (const field of ['turns', 'outputTokens']) {
    for (const each of series)
      numbers(
        name,
        sumOf(each.points, (point) => point.totals[field]) === t[field],
        `${field}: a series does not add up`,
      );
    numbers(name, sumOf(summary.byModel, (row) => row.totals[field]) === t[field], `${field}: byModel does not add up`);
  }
  numbers(name, t.ok + t.error + t.cancelled === t.turns, 'ok + error + cancelled is not turns');
  numbers(name, t.error === 0, `${t.error} failed turns`);
  const phases = sumOf(PHASES, (phase) => t[`${phase}WallMs`]);
  numbers(name, Math.abs(phases - t.totalWallMs) <= 1000, `the phases sum to ${phases} ms of ${t.totalWallMs}`);
}
const activity = cp.tokenActivity;
const dayIndex = new Map(activity.days.map((day) => [day.day, day]));
for (const point of cp.dailyAll.points) {
  const day = new Date(point.t).toISOString().slice(0, 10);
  numbers('year', dayIndex.get(day)?.turns === point.totals.turns, `${day}: the year and the 7 days count other turns`);
}
for (const day of activity.days)
  numbers(
    'year',
    day.tokens === day.cached + day.input + day.output,
    `${day.day}: tokens is not cached + input + output`,
  );
numbers(
  'year',
  activity.stats.lifetime.tokens === activity.before + sumOf(activity.days, (day) => day.tokens),
  'lifetime tokens is not before + the days',
);
numbers(
  'year',
  activity.today === cp.meta.today && activity.days.at(-1)?.day === cp.meta.today,
  'the year ends before today',
);

const session = cp.session;
const turnEnds = session.transcript.filter((entry) => entry.kind === 'turn-end');
numbers('session', turnEnds.length === 7 && session.turns.length === 7, 'not seven turns');
// The recorded session, unchanged but for the time form the site shifts (24-character ISO).
{
  const iso = (text) => new Date(Date.parse(text)).toISOString();
  const recordedPage = workSession.detail;
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  numbers('session', same(session.transcript, recordedPage.transcript), 'the transcript is not the recorded one');
  numbers('session', same(session.turns, recordedPage.turns), 'the turns are not the recorded ones');
  numbers(
    'session',
    same(session.session, {
      ...recordedPage.session,
      createdAt: iso(recordedPage.session.createdAt),
      lastActiveAt: iso(recordedPage.session.lastActiveAt),
    }),
    'the session facts are not the recorded ones',
  );
  numbers(
    'timeline',
    same({ ...cp.timeline, asOfMs: undefined }, { ...workSession.timeline, asOfMs: undefined }),
    'the timeline is not the recorded one',
  );
  numbers(
    'timeline',
    cp.meta.timelineTurn === workSession.timelineTurn && cp.timeline.turn === workSession.timelineTurn,
    'the timeline turn is not the recorded one',
  );
}
// No subagent is drawn: the session spawned none.
numbers(
  'session',
  session.session.subagentCount === 0 &&
    session.session.subagents.length === 0 &&
    !session.transcript.some((entry) => entry.kind === 'subagent'),
  'the session holds a subagent',
);
for (const [field, metric] of [
  ['input', 'inputTokens'],
  ['output', 'outputTokens'],
  ['cached', 'cachedTokens'],
]) {
  numbers(
    'session',
    session.session.tokens[field] === sumOf(session.turns, (turn) => turn[metric]),
    `${field}: the turns do not add up`,
  );
}
session.turns.forEach((turn, index) => {
  const at = `turn ${index + 1}`;
  numbers('session', turn.cachedTokens <= turn.inputTokens, `${at}: more cached than prompt tokens`);
  const busy = turn.ttftMs + ((turn.outputTokens - turn.modelCalls) * 1000) / turn.decodeTps;
  numbers('session', busy <= turn.elapsedMs, `${at}: first token and decode take longer than the turn`);
  numbers('session', turn.prefillMs === null, `${at}: a prefill the app cannot read from a Work session file`);
});

// The engine scale (scripts/engine-scale.ts, PR #456), redone from the recorded figures: shown = rule(recorded).
{
  const capOf = (tokens) => 150 * (1 - (0.24 * Math.min(Math.max(tokens - 3_600, 0), 116_400)) / 116_400);
  const ratioOf = (tokens) =>
    tokens <= 3_600
      ? 2.19
      : tokens >= 42_800
        ? 1.36
        : 2.19 + ((1.36 - 2.19) * Math.log(tokens / 3_600)) / Math.log(42_800 / 3_600);
  const r3 = (value) => Math.round(value * 1000) / 1000;
  const decodeMs = (output, tps) => (Math.max(output - 1, 0) * 1000) / tps;
  const scaled = workSession.calls.map(({ recorded: r, shown }, index) => {
    const prefillMs = r.prefillMs / ratioOf(r.promptTokens);
    const tps = Math.min(r.decodeTps * 1.62, capOf(r.promptTokens));
    const saved = r.prefillMs - prefillMs;
    const decodeSaved = decodeMs(r.outputTokens, r.decodeTps) - decodeMs(r.outputTokens, tps);
    const want = {
      prefillMs: r3(prefillMs),
      ttftMs: r3(r.ttftMs - saved),
      decodeTps: r3(tps),
      durationMs: r3(r.durationMs - saved - decodeSaved),
    };
    for (const key of Object.keys(want))
      numbers(
        'engine scale',
        shown[key] === want[key],
        `call ${index + 1}: ${key} ${shown[key]}, the rule gives ${want[key]}`,
      );
    numbers('engine scale', tps <= 150, `call ${index + 1}: ${tps} tok/s, over the cap`);
    return {
      turn: workSession.calls[index].turn,
      output: r.outputTokens,
      tps,
      saved,
      decodeSaved,
      recordedTps: r.decodeTps,
    };
  });
  workSession.turnsRecorded.forEach((recordedTurn, index) => {
    const at = `turn ${index + 1}`;
    const mine = scaled.filter((call) => call.turn === index + 1);
    const shown = session.turns[index];
    numbers('engine scale', mine.length === recordedTurn.modelCalls, `${at}: ${mine.length} calls`);
    const rate = (list, key) =>
      (sumOf(list, (call) => Math.max(call.output - 1, 0)) * 1000) /
      sumOf(list, (call) => decodeMs(call.output, call[key]));
    numbers(
      'engine scale',
      Math.abs(rate(mine, 'recordedTps') - recordedTurn.decodeTps) < 0.01,
      `${at}: the recorded calls do not give the recorded decode speed`,
    );
    numbers(
      'engine scale',
      Math.abs(rate(mine, 'tps') - shown.decodeTps) < 1e-9,
      `${at}: decode ${shown.decodeTps}, the rule gives ${rate(mine, 'tps')}`,
    );
    numbers(
      'engine scale',
      shown.ttftMs === r3(recordedTurn.ttftMs - mine[0].saved),
      `${at}: first token ${shown.ttftMs}`,
    );
    // The turn ends sooner by at most what its calls saved; tool time and the time between calls stay.
    const cut = recordedTurn.elapsedMs - shown.elapsedMs;
    const most = sumOf(mine, (call) => call.saved + call.decodeSaved);
    numbers('engine scale', cut > 0 && cut <= most + 1, `${at}: ${cut} ms shorter, its calls save ${most.toFixed(0)}`);
    for (const key of [
      'inputTokens',
      'outputTokens',
      'cachedTokens',
      'reasoningTokens',
      'modelCalls',
      'prefillMs',
      'promptId',
      'model',
    ])
      numbers('engine scale', shown[key] === recordedTurn[key], `${at}: ${key} is not the recorded one`);
  });
}

const timeline = cp.timeline;
const laneIds = new Set(timeline.lanes.map((lane) => lane.id));
const spanEnd = timeline.range.endMs - timeline.range.startMs;
numbers('timeline', timeline.lanes.length === 1, `${timeline.lanes.length} lanes, not the main agent's alone`);
for (const span of timeline.spans) {
  numbers('timeline', laneIds.has(span.lane), `span ${span.id} has no lane`);
  numbers(
    'timeline',
    span.startMs >= 0 && span.startMs <= span.endMs && span.endMs <= spanEnd,
    `span ${span.id} is out of the range`,
  );
}
const timelineTurn = session.turns[timeline.turn - 1];
const mainLane = timeline.lanes.find((lane) => lane.role === 'main');
numbers(
  'timeline',
  sumOf(mainLane.tokenReports, (report) => report.tokens) === timelineTurn.inputTokens + timelineTurn.outputTokens,
  "the main lane's tokens are not its turn's",
);
numbers(
  'timeline',
  spanEnd === timelineTurn.elapsedMs || Math.abs(spanEnd - timelineTurn.elapsedMs) <= 100,
  `the timeline spans ${spanEnd} ms, its turn ${timelineTurn.elapsedMs}`,
);

const engine = cp.live.processes[0];
const liveTurn = engine.turns[0];
numbers(
  'live',
  Math.abs(liveTurn.generatedTokens - (liveTurn.decodeElapsedMs * engine.rates.outputTps) / 1000) <= 2,
  'the live turn did not write its tokens at its rate',
);
numbers('live', engine.mem.active < engine.mem.wiredLimit, 'active memory is over the wired limit');

numbers('clock', cp.meta.now === NOW, 'meta.now is not 2026-11-30 21:30');
const { WALL_NOW } = await import('../src/portato/cp/clock.ts');
numbers('clock', WALL_NOW === cp.meta.now, 'src/portato/cp/clock.ts WALL_NOW is not meta.now');
const FIRST = Date.UTC(2026, 3, 13);
const walkTimes = (value, where) => {
  if (typeof value === 'number') {
    if (value > 1.5e12 && value < 2e12)
      numbers('clock', value >= FIRST && value <= NOW + DAY, `${where} = ${value} is not a time near the clock`);
  } else if (Array.isArray(value)) value.forEach((item, index) => walkTimes(item, `${where}[${index}]`));
  else if (value !== null && typeof value === 'object')
    for (const [key, item] of Object.entries(value)) walkTimes(item, `${where}.${key}`);
};
walkTimes(cp, 'control-panel.json');

/** Per-turn decode bands of design 3.2, and the bands of each model's 7-day decode. */
const BANDS = {
  'Qwen3.8-27B-UD-Q4_K_XL': { turn: [20, 99], week: [60, 90] },
  'Inkling-2-Mini-UD-Q4_K_M': { turn: [70, 152], week: [110, 145] },
};
/** A model outside BANDS has no band, so its speed fails here too. */
const inBand = (value, band) => band !== undefined && typeof value === 'number' && value >= band[0] && value <= band[1];
let speedCount = 0;
for (const row of cp.latestTurns.rows) {
  speedCount++;
  numbers(
    'speeds',
    inBand(row.decodeTps, BANDS[row.model]?.turn),
    `a latest turn of ${row.model} at ${row.decodeTps} tok/s`,
  );
}
for (const turn of session.turns) {
  speedCount++;
  numbers('speeds', inBand(turn.decodeTps, BANDS[turn.model]?.turn), `a session turn at ${turn.decodeTps} tok/s`);
}
speedCount++;
numbers(
  'speeds',
  inBand(engine.rates.outputTps, BANDS[liveTurn.model]?.turn),
  `the live rate ${engine.rates.outputTps} tok/s`,
);
for (const row of cp.summary7d.byModel) {
  speedCount++;
  const tps = (row.totals.decodeRatedTokens * 1000) / row.totals.decodeRatedMs;
  numbers('speeds', inBand(tps, BANDS[row.model]?.week), `${row.model}: ${tps.toFixed(1)} tok/s over 7 days`);
}

// Speculation (the Speculation tab, 7 days): DFlash2 figures that agree with each other and with the turns.
const PREFILL_BANDS = {
  'Qwen3.8-27B-UD-Q4_K_XL': [640, 810],
  'Inkling-2-Mini-UD-Q4_K_M': [2_200, 2_900],
};
const near = (a, b, share) => Math.abs(a - b) <= Math.abs(b) * share;
for (const row of cp.speculative7d.models) {
  const at = `speculative7d ${row.model}`;
  const week = cp.summary7d.byModel.find((item) => item.model === row.model);
  numbers('speculation', week !== undefined && row.turns === week.totals.turns, `${at}: ${row.turns} turns, not 7d's`);
  numbers('speculation', row.mtpTurns <= row.turns, `${at}: more speculative turns than turns`);
  numbers('speculation', near(row.meanAccepted, row.meanDrafts + 1, 1e-9), `${at}: tokens per cycle is not drafts + 1`);
  const rates = row.acceptByPos.map((item) => item.rate);
  numbers('speculation', rates.length === row.meanDepth, `${at}: ${rates.length} positions, depth ${row.meanDepth}`);
  numbers(
    'speculation',
    rates.every((rate, index) => rate > 0 && rate < 1 && (index === 0 || rate <= rates[index - 1])),
    `${at}: position shares are not falling inside 0..1`,
  );
  numbers(
    'speculation',
    near(
      sumOf(rates, (rate) => rate),
      row.meanDrafts,
      0.01,
    ),
    `${at}: position shares sum to ${sumOf(rates, (rate) => rate).toFixed(3)}, drafts per cycle ${row.meanDrafts}`,
  );
  // Each cycle writes the anchor and its kept drafts: cycles x tokens per cycle is the speculative turns' output.
  numbers(
    'speculation',
    near(row.cycles * row.meanAccepted, row.decodeWith.tokens, 0.01),
    `${at}: ${row.cycles} cycles x ${row.meanAccepted.toFixed(2)} is not ${row.decodeWith.tokens} tokens`,
  );
  speedCount++;
  const tps = (row.decodeWith.tokens * 1000) / row.decodeWith.ms;
  numbers('speeds', inBand(tps, BANDS[row.model]?.week), `${at}: ${tps.toFixed(1)} tok/s with speculation`);
}
for (const summary of ['summary7d', 'summary30d']) {
  for (const row of cp[summary].byModel) {
    speedCount += 2;
    const decode = (row.totals.decodeRatedTokens * 1000) / row.totals.decodeRatedMs;
    numbers('speeds', inBand(decode, BANDS[row.model]?.week), `${summary} ${row.model}: ${decode.toFixed(1)} tok/s`);
    const prefill = (row.totals.prefillRatedTokens * 1000) / row.totals.prefillRatedMs;
    numbers(
      'speeds',
      inBand(prefill, PREFILL_BANDS[row.model]),
      `${summary} ${row.model}: prefill ${prefill.toFixed(0)} tok/s`,
    );
  }
}

// Speed tab: the newest 1,000 completed turns of the 7 days.
numbers('speed tab', cp.scatter7d.total === cp.summary7d.totals.ok, 'scatter total is not the 7 days completed turns');
numbers(
  'speed tab',
  cp.scatter7d.rows.length === Math.min(1_000, cp.scatter7d.total),
  `scatter holds ${cp.scatter7d.rows.length} rows of ${cp.scatter7d.total}`,
);

// Models: 30 days of use per model, the sizes on disk.
for (const row of cp.summary30d.byModel) {
  const days = cp.dailyByModel30d.points.filter((point) => point.model === row.model);
  numbers(
    'models',
    sumOf(days, (point) => point.totals.turns) === row.totals.turns,
    `dailyByModel30d ${row.model} does not add up to summary30d's ${row.totals.turns} turns`,
  );
}

// Engine: memory of both models on a 128 GB Mac, its pool, its hour of runtime records, its uptime.
const series = cp.runtimeSeries;
const onDisk = sumOf(cp.models.models, (model) => model.sizeBytes);
const proc = series.procs[0];
numbers('engine', series.procs.length === 1 && proc.startedAt === engine.startedAt, 'not the live process history');
numbers(
  'engine',
  cp.host.totalMemBytes === 128 * 2 ** 30 && proc.totalMemBytes === cp.host.totalMemBytes,
  'not 128 GB',
);
numbers('engine', proc.wiredLimitBytes === engine.mem.wiredLimit, 'the series wired limit is not the live one');
numbers('engine', engine.mem.active >= onDisk, `active memory ${engine.mem.active} is below the weights ${onDisk}`);
numbers('engine', engine.mem.peak >= engine.mem.active, 'peak memory is below active memory');
numbers('engine', engine.mem.rss < engine.mem.active, 'process RSS is over MLX active memory');
numbers('engine', cp.live.now === NOW && NOW - engine.ts < 1_000, 'the live snapshot is not at the clock');
numbers('engine', engine.startedAt < NOW - 12 * 3_600_000, 'the process started under 12 hours ago');
numbers(
  'engine',
  engine.turns.length === 1 && liveTurn.phase === 'decode',
  'the live process does not run exactly one decoding turn',
);
for (const model of engine.models) {
  numbers('engine', model.loadedAt > engine.startedAt && model.loadedAt < NOW, `${model.name} loaded outside the run`);
  const load = series.loads.find((item) => item.model === model.name);
  if (load !== undefined)
    numbers(
      'engine',
      load.ok && load.ts === model.loadedAt && load.ms === model.loadMs,
      `${model.name}: its load record is not its live load`,
    );
  if (model.pool === null) continue;
  const pool = model.pool;
  numbers(
    'engine',
    pool.allocatedBlocks + pool.freeBlocks === pool.blockCapacity && pool.reclaimableBlocks <= pool.allocatedBlocks,
    `${model.name}: the pool's blocks do not add up`,
  );
  const sched = series.sched.find((item) => item.model === model.name);
  numbers(
    'engine',
    sched !== undefined && sched.latest.ts === pool.at && sched.latest.allocatedBlocks === pool.allocatedBlocks,
    `${model.name}: the live pool is not the last pool record`,
  );
}
numbers(
  'engine',
  series.bucketMs === 60_000 && series.points.length === 60 && series.range.to <= NOW + 60_000,
  'the runtime series is not the last hour by minute',
);
numbers(
  'engine',
  series.points.every((point) => point.samples === 0 || point.memActiveMax < proc.wiredLimitBytes),
  'a minute of the runtime series is over the wired limit',
);

// The live replay: one loop of snapshots, a second apart, from the frozen snapshot back to it.
{
  const feed = cp.liveFeed;
  const frames = feed.frames;
  numbers(
    'feed',
    frames.length === feed.seconds && feed.seconds >= 30,
    `${frames.length} frames for ${feed.seconds} s`,
  );
  const first = frames[0];
  const now = first.turns[0];
  numbers(
    'feed',
    first.turns.length === 1 &&
      now.turn === 0 &&
      now.loop === 0 &&
      now.phase === liveTurn.phase &&
      now.generatedTokens === liveTurn.generatedTokens &&
      now.decodeElapsedMs === liveTurn.decodeElapsedMs &&
      now.prefillDone === liveTurn.prefillDone &&
      first.outputTps === engine.rates.outputTps &&
      first.ok === 0 &&
      first.outputTokens === 0 &&
      first.work.decode === 0 &&
      feed.turns[0].traceId === liveTurn.traceId &&
      feed.turns[0].startedAt === liveTurn.startedAt &&
      feed.turns[0].promptTokens === liveTurn.promptTokens &&
      feed.sessions[0] === liveTurn.clientSession,
    'the first frame is not the frozen snapshot',
  );
  // The seam: the answer in flight at the clock is under way again at the loop's end, a second short of where the
  // first frame has it.
  const last = frames.at(-1);
  const again = last.turns.find((turn) => turn.turn === 0 && turn.loop === 1);
  numbers(
    'feed',
    again !== undefined &&
      last.turns.length === 1 &&
      again.decodeElapsedMs === now.decodeElapsedMs - 1000 &&
      again.generatedTokens < now.generatedTokens &&
      last.ok === feed.turns.length &&
      feed.loop.ok === feed.turns.length &&
      feed.loop.outputTokens === sumOf(feed.turns, (turn) => turn.outputTokens) &&
      last.outputTokens === feed.loop.outputTokens,
    'the last frame does not lead into the first',
  );
  const lane = { prepare: 0, prefill: 0, decode: 0 };
  let ended = 0;
  const out = new Map();
  for (const [second, frame] of frames.entries()) {
    const where = `second ${second}`;
    numbers('feed', frame.ok >= ended && frame.ok - ended <= 1, `${where}: ${frame.ok} answers ended after ${ended}`);
    ended = frame.ok;
    for (const key of ['prepare', 'prefill', 'decode']) {
      const grew = frame.work[key] - lane[key];
      // One lane at a time: a second holds at most a second of each phase.
      numbers('feed', grew >= 0 && grew <= 1000, `${where}: ${grew} ms of ${key} in one second`);
      lane[key] = frame.work[key];
    }
    numbers('feed', frame.turns.length <= 1, `${where}: ${frame.turns.length} answers at once`);
    numbers(
      'feed',
      frame.outputTps === null || inBand(frame.outputTps, BANDS[liveTurn.model]?.turn),
      `${where}: ${frame.outputTps} tok/s`,
    );
    for (const turn of frame.turns) {
      const of = feed.turns[turn.turn];
      const key = `${turn.turn}-${turn.loop}`;
      const tokens = turn.generatedTokens ?? 0;
      numbers('feed', tokens >= (out.get(key) ?? 0), `${where}: answer ${key} lost tokens`);
      numbers('feed', tokens < of.outputTokens, `${where}: answer ${key} is past its ${of.outputTokens} tokens`);
      numbers(
        'feed',
        turn.prefillDone <= of.promptTokens - of.cachedTokens &&
          (turn.phase === 'decode') === (turn.decodeElapsedMs !== null),
        `${where}: answer ${key} is not in one phase`,
      );
      out.set(key, tokens);
    }
  }
  numbers('feed', feed.loop.work.decode - lane.decode <= 1000, 'the loop decodes more than its frames show');
  // Every answer the replay ends is a row of the turn list, made by the app's handler: the same call, in order, after
  // the clock and inside the first loop.
  numbers('feed', feed.rows.length === feed.turns.length, `${feed.rows.length} rows for ${feed.turns.length} answers`);
  for (const [index, row] of feed.rows.entries()) {
    const of = feed.turns[index];
    numbers(
      'feed',
      row.traceId === of.traceId &&
        row.outcome === 'ok' &&
        row.model === liveTurn.model &&
        row.promptTokens === of.promptTokens &&
        row.cachedTokens === of.cachedTokens &&
        row.outputTokens === of.outputTokens &&
        row.ts > NOW &&
        row.ts < NOW + feed.seconds * 1000 &&
        (index === 0 || row.ts > feed.rows[index - 1].ts) &&
        inBand(row.decodeTps, BANDS[row.model]?.turn),
      `row ${index} is not answer ${index} of the feed`,
    );
    speedCount++;
  }
  // The loop is one conversation after the other: each answer holds what the one before left, and the fourth is the
  // prompt of the answer in flight.
  const held = (turn) => turn.promptTokens + turn.outputTokens;
  numbers(
    'feed',
    feed.turns[1].dispatch === 'start' &&
      feed.turns.slice(2).every((turn, index) => turn.promptTokens > held(feed.turns[index + 1])) &&
      feed.turns[0].cachedTokens <= held(feed.turns.at(-1)) &&
      feed.turns[0].promptTokens > held(feed.turns.at(-1)),
    'the answers of the loop are not one conversation',
  );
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
  `check-portato-mock: mocks draw ${[...picturesDrawn].join(', ')}, the only pictures allowed; ${FULL_PICTURES.join(', ')} loads on demand`,
);
for (const line of frameSizes) console.log(`check-portato-mock: frame ${line}`);
for (const line of pictureSizes) console.log(`check-portato-mock: picture island on ${line}`);
if (bentoSize !== '') console.log(`check-portato-mock: bento island on /index.html ${bentoSize}`);
if (tourSize !== '') console.log(`check-portato-mock: tour island on /index.html ${tourSize}`);
for (const line of demoSizes) console.log(`check-portato-mock: demo island ${line}`);
console.log(
  `check-portato-mock: control panel: ${needleCount} glue labels and ${SESSION_FACTS} session facts equal to the ` +
    `app's; ${modelStrings} model strings name only the two models; ${speedCount} speeds in their bands`,
);
console.log(
  `check-portato-mock: main CSS ${cssRaw} B (${kB(cssGzip)} gzip), budget ${CSS_TODAY.raw + CSS_BUDGET.raw} B ` +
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
