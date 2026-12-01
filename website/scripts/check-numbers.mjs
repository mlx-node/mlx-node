// J5: every measured number on the site comes from src/data/benchmarks.json.
//
//   node scripts/check-numbers.mjs        (in website/, after `vp run build`)
//
// 1. Every number and date in benchmarks.json appears on the built /docs/performance page, and every table and bar
//    chart there equals its own rows of benchmarks.json, cell by cell (label, numbers in order, bar length). Every
//    sentence of its prose that holds a figure has a spec here, found by fixed words, and its figures in order equal
//    their own fields of benchmarks.json (a figure from another record is listed with the reason it is not checked).
// 2. Every number in the landing's Measured block (stats and source lines), in the FAQ answers that quote a measured
//    figure, and in the README section "Measured on one M5 Max" is in benchmarks.json, as a value or inside one of its
//    texts (setup, model, machine, source). The README section and those FAQ answers are also checked sentence by
//    sentence, as in rule 1.
// 3. 55.38 (the two-chat baseline) never shares a bar chart with 98.12 or 115.03.
// 4. No tok/s figure from the recorded run the Portato mocks draw (run.speeds in portato-run.ts) or from the example
//    data of the Control Panel pictures (meta.speedsInPictures in control-panel.json: decode and prefill speeds)
//    appears with "tok/s" in any text outside a mock. Page text is
//    read with every [data-portato-mock] subtree removed, so a mock may print a speed of its own recorded reply and
//    nothing else may.
//
// Hand parsers only, no regular expressions. Exit 1 on any failure.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SITE = dirname(dirname(fileURLToPath(import.meta.url)));
const REPO = dirname(SITE);
const DIST = join(SITE, 'dist', 'client');

if (!existsSync(join(DIST, 'index.html'))) {
  console.error('check-numbers: dist/client is missing. Run `vp run build` in website/ first.');
  process.exit(1);
}

const bench = JSON.parse(readFileSync(join(SITE, 'src/data/benchmarks.json'), 'utf8'));
const { faq } = await import('../src/data/faq.ts');
const { run } = await import('../src/data/portato-run.ts');
const controlPanel = JSON.parse(readFileSync(join(SITE, 'src/data/control-panel.json'), 'utf8'));

const failures = [];
const fail = (check, message) => failures.push(`${check}: ${message}`);

// ---------- text helpers ----------

const isDigit = (ch) => ch !== undefined && ch >= '0' && ch <= '9';
const isLetter = (ch) => ch !== undefined && ch.toLowerCase() !== ch.toUpperCase();

const NAMED = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', middot: '·', times: '×' };

function decodeEntities(text) {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    if (text[i] !== '&') {
      out += text[i];
      continue;
    }
    const end = text.indexOf(';', i);
    if (end < 0 || end - i > 10) {
      out += '&';
      continue;
    }
    const name = text.slice(i + 1, end);
    let ch = null;
    if (name.startsWith('#x') || name.startsWith('#X')) ch = String.fromCodePoint(Number.parseInt(name.slice(2), 16));
    else if (name.startsWith('#')) ch = String.fromCodePoint(Number.parseInt(name.slice(1), 10));
    else if (Object.hasOwn(NAMED, name)) ch = NAMED[name];
    if (ch === null) out += '&';
    else {
      out += ch;
      i = end;
    }
  }
  return out;
}

/** The visible text of an HTML fragment: tags dropped (each one leaves a space), scripts and styles skipped. */
function htmlText(html) {
  let out = '';
  let i = 0;
  while (i < html.length) {
    if (html.startsWith('<!--', i)) {
      const end = html.indexOf('-->', i + 4);
      i = end < 0 ? html.length : end + 3;
      continue;
    }
    if (html[i] === '<') {
      const close = html.indexOf('>', i);
      if (close < 0) break;
      const tag = html
        .slice(i + 1, close)
        .trim()
        .toLowerCase();
      for (const raw of ['script', 'style']) {
        if (tag === raw || tag.startsWith(raw + ' ')) {
          const end = html.indexOf(`</${raw}`, close);
          i = end < 0 ? html.length : end;
          break;
        }
      }
      if (html[i] === '<') {
        out += ' ';
        i = html.indexOf('>', i) + 1;
      }
      continue;
    }
    const next = html.indexOf('<', i);
    const end = next < 0 ? html.length : next;
    out += html.slice(i, end);
    i = end;
  }
  return decodeEntities(out);
}

const MOCK_ATTRIBUTE = 'data-portato-mock';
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
const isNameChar = (ch) =>
  ch !== undefined && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch === '-');
const isSpace = (ch) => ch === ' ' || ch === '\n' || ch === '\t' || ch === '\r' || ch === '\f';

/** The tag that starts at `open` (a "<"): name, closing or not, the attribute names, and the index after its ">". */
function tagAt(html, open) {
  let i = open + 1;
  const closing = html[i] === '/';
  if (closing) i++;
  let name = '';
  while (isNameChar(html[i])) name += html[i++];
  const names = [];
  let selfClosing = false;
  while (i < html.length && html[i] !== '>') {
    if (isSpace(html[i])) {
      i++;
      continue;
    }
    if (html[i] === '/') {
      selfClosing = html[i + 1] === '>';
      i++;
      continue;
    }
    let attribute = '';
    while (i < html.length && !isSpace(html[i]) && html[i] !== '=' && html[i] !== '>' && html[i] !== '/') {
      attribute += html[i++];
    }
    if (attribute) names.push(attribute.toLowerCase());
    if (html[i] === '=') {
      i++;
      const quote = html[i];
      if (quote === '"' || quote === "'") i = html.indexOf(quote, i + 1) + 1;
      else while (i < html.length && !isSpace(html[i]) && html[i] !== '>') i++;
    }
  }
  return { name: name.toLowerCase(), closing, selfClosing, names, end: i + 1 };
}

/** The HTML with every element that carries data-portato-mock removed, its whole subtree with it (a tag scanner). */
function withoutMocks(html) {
  let out = '';
  let i = 0;
  while (i < html.length) {
    const open = html.indexOf('<', i);
    if (open < 0) {
      out += html.slice(i);
      break;
    }
    out += html.slice(i, open);
    if (!isNameChar(html[open + 1])) {
      out += '<';
      i = open + 1;
      continue;
    }
    const tag = tagAt(html, open);
    if (!tag.names.includes(MOCK_ATTRIBUTE)) {
      out += html.slice(open, tag.end);
      i = tag.end;
      continue;
    }
    let depth = 1;
    let at = tag.end;
    while (depth > 0) {
      const next = html.indexOf('<', at);
      if (next < 0) throw new Error(`check-numbers: a ${tag.name} mock is never closed`);
      if (html.startsWith('<!--', next)) {
        at = html.indexOf('-->', next + 4) + 3;
        continue;
      }
      if (html[next + 1] !== '/' && !isNameChar(html[next + 1])) {
        at = next + 1;
        continue;
      }
      const inner = tagAt(html, next);
      if (inner.closing) depth--;
      else if (!inner.selfClosing && !VOID_TAGS.has(inner.name)) depth++;
      at = inner.end;
    }
    out += ' ';
    i = at;
  }
  return out;
}

/** The inner HTML of the first element whose opening tag carries `id="<id>"`, matched by counting its tag name. */
function elementById(html, id) {
  const at = html.indexOf(`id="${id}"`);
  if (at < 0) return null;
  const open = html.lastIndexOf('<', at);
  let nameEnd = open + 1;
  while (nameEnd < html.length && html[nameEnd] !== ' ' && html[nameEnd] !== '>') nameEnd++;
  const name = html.slice(open + 1, nameEnd);
  let depth = 0;
  let i = open;
  while (i < html.length) {
    if (html.startsWith(`<${name}`, i) && (html[i + name.length + 1] === ' ' || html[i + name.length + 1] === '>')) {
      depth++;
      i += name.length + 1;
    } else if (html.startsWith(`</${name}>`, i)) {
      depth--;
      if (depth === 0) return html.slice(open, i);
      i += name.length + 3;
    } else i++;
  }
  return null;
}

/** Every number written in a text: digits with inner "." or "," before another digit ("1,153.2", "0.921"). */
function numbersIn(text) {
  const out = [];
  let current = '';
  for (let i = 0; i <= text.length; i++) {
    const ch = text[i];
    const inner = (ch === '.' || ch === ',') && current && isDigit(text[i + 1]);
    if (isDigit(ch) || inner) current += ch;
    else {
      if (current) out.push(current);
      current = '';
    }
  }
  return out;
}

/** True when `token` is in `text` as a whole number (no digit, and no "." or "," plus digit, on either side). */
function hasNumber(text, token, from = 0) {
  return numberAt(text, token, from) >= 0;
}

function numberAt(text, token, from = 0) {
  let at = from;
  while (true) {
    const i = text.indexOf(token, at);
    if (i < 0) return -1;
    const before = text[i - 1];
    const after = text[i + token.length];
    const okBefore = !(isDigit(before) || ((before === '.' || before === ',') && isDigit(text[i - 2])));
    const okAfter = !(isDigit(after) || ((after === '.' || after === ',') && isDigit(text[i + token.length + 1])));
    if (okBefore && okAfter) return i;
    at = i + 1;
  }
}

/** The ways a JSON number can be printed: as is, with thousands separators, and with 1 to 3 fixed decimals. */
function forms(n) {
  const out = new Set([String(n), n.toLocaleString('en-US')]);
  for (let digits = 1; digits <= 3; digits++) {
    out.add(n.toFixed(digits));
    out.add(n.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }));
  }
  return [...out];
}

/** Markdown with the link targets cut: "[issue #142](https://...)" becomes "[issue #142]". */
function withoutLinkTargets(markdown) {
  let out = '';
  let i = 0;
  while (i < markdown.length) {
    if (markdown.startsWith('](', i)) {
      const close = markdown.indexOf(')', i + 2);
      out += ']';
      i = close < 0 ? markdown.length : close + 1;
      continue;
    }
    out += markdown[i];
    i++;
  }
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

// ---------- the values of benchmarks.json ----------

const numberLeaves = [];
const dateLeaves = [];
const allowed = new Set();
(function walk(value, path) {
  if (typeof value === 'number') {
    numberLeaves.push({ path, n: value });
    for (const form of forms(value)) allowed.add(form);
  } else if (typeof value === 'string') {
    if (path.endsWith('.date')) dateLeaves.push({ path, text: value });
    for (const token of numbersIn(value)) allowed.add(token);
  } else if (Array.isArray(value)) value.forEach((item, index) => walk(item, `${path}[${index}]`));
  else if (value && typeof value === 'object') {
    for (const [key, item] of Object.entries(value)) walk(item, path ? `${path}.${key}` : key);
  }
})(bench, '');

// ---------- 1. benchmarks.json -> /docs/performance ----------

const perfHtml = readFileSync(join(DIST, 'docs/performance.html'), 'utf8');
const perfText = htmlText(perfHtml);
for (const { path, n } of numberLeaves) {
  if (!forms(n).some((form) => hasNumber(perfText, form))) fail('performance page', `${path} = ${n} is not printed`);
}
for (const { path, text } of dateLeaves) {
  if (!perfText.includes(text)) fail('performance page', `${path} = ${text} is not printed`);
}

// ---------- 1b. every table and chart on /docs/performance, cell by cell ----------
//
// Each table is found by the heading above it and its caption, and each body cell is compared with its own row of
// benchmarks.json: its label (prompt length, runtime, case) and its numbers in order. A bar's length (`--v`) must equal
// the value beside it. A table on the page without a spec here fails, so a new table is never left unchecked.

const squash = (text) =>
  text
    .split('\n')
    .join(' ')
    .split(' ')
    .filter((word) => word !== '')
    .join(' ');

/** The tags `name` of a fragment, each with its inner HTML, read by counting `<name` / `</name>` (no nesting here). */
function elements(html, name) {
  const out = [];
  let at = 0;
  while (true) {
    let open = html.indexOf(`<${name}`, at);
    while (open >= 0 && html[open + name.length + 1] !== ' ' && html[open + name.length + 1] !== '>') {
      open = html.indexOf(`<${name}`, open + 1);
    }
    if (open < 0) return out;
    const tagEnd = html.indexOf('>', open);
    const close = html.indexOf(`</${name}>`, tagEnd);
    if (close < 0) return out;
    out.push({ tag: html.slice(open, tagEnd + 1), inner: html.slice(tagEnd + 1, close), at: open });
    at = close + name.length + 3;
  }
}

/** The cells of a row in order (th and td), each as its text and, for a bar cell, the bar's `--v` value. */
function cellsOf(rowHtml) {
  const cells = [];
  let at = 0;
  while (true) {
    const th = rowHtml.indexOf('<th', at);
    const td = rowHtml.indexOf('<td', at);
    const open = th < 0 ? td : td < 0 ? th : Math.min(th, td);
    if (open < 0) return cells;
    const name = rowHtml.slice(open + 1, open + 3);
    const tagEnd = rowHtml.indexOf('>', open);
    const close = rowHtml.indexOf(`</${name}>`, tagEnd);
    const inner = rowHtml.slice(tagEnd + 1, close);
    const text = squash(htmlText(inner));
    const v = inner.indexOf('--v:');
    let bar;
    if (text === '' && v >= 0) {
      let end = v + 4;
      while (inner[end] === ' ') end++;
      let digits = '';
      while (isDigit(inner[end]) || inner[end] === '.') digits += inner[end++];
      bar = Number(digits);
    }
    cells.push({ text, bar });
    at = close + name.length + 3;
  }
}

/** Every table of a page: the id of the heading above it, its caption, its head cells and its body rows. */
function tablesOf(html) {
  return elements(html, 'table').map(({ tag, inner, at }) => {
    const above = Math.max(html.lastIndexOf('<h2 ', at), html.lastIndexOf('<h3 ', at));
    const headingTag = above < 0 ? '' : html.slice(above, html.indexOf('>', above));
    const idAt = headingTag.indexOf('id="');
    const section = idAt < 0 ? '' : headingTag.slice(idAt + 4, headingTag.indexOf('"', idAt + 4));
    const caption = elements(inner, 'caption')[0];
    const head = elements(inner, 'thead')[0];
    return {
      measure: tag.includes('measure'),
      section,
      caption: caption ? squash(htmlText(caption.inner)) : '',
      head: head ? cellsOf(elements(head.inner, 'tr')[0]?.inner ?? '').map((cell) => cell.text) : [],
      rows: elements(inner, 'tbody').flatMap((body) => elements(body.inner, 'tr').map((row) => cellsOf(row.inner))),
    };
  });
}

const N = (...numbers) => ({ numbers });
const T = (text) => ({ text });
const asNumber = (token) => Number(token.split(',').join(''));

function cellMatches(cell, want) {
  if ('text' in want) return cell.text === want.text;
  const got = cell.bar !== undefined ? [cell.bar] : numbersIn(cell.text).map(asNumber);
  return got.length === want.numbers.length && got.every((n, i) => Math.abs(n - want.numbers[i]) < 1e-9);
}

const showCell = (cell) => (cell.bar !== undefined ? `bar --v: ${cell.bar}` : `"${cell.text}"`);
const showWant = (want) => ('text' in want ? `"${want.text}"` : want.numbers.join(' and '));

const BARS = 'Prefill in tokens per second. Bars start at zero and share one scale.';
const BAR_HEAD = ['Prompt tokens', 'Runtime', 'Prefill', ''];
const SPEED_HEAD = [
  'Prompt tokens',
  'mlx-node prefill',
  'llama.cpp prefill',
  'Ratio',
  'mlx-node decode',
  'llama.cpp decode',
  'Ratio',
];

const barRows = (rows) =>
  rows.flatMap((row) => [
    [N(row.promptTokens), T('mlx-node'), N(row.prefill[0]), N(row.prefill[0])],
    [T('llama.cpp'), N(row.prefill[1]), N(row.prefill[1])],
  ]);
const speedRows = (rows) =>
  rows.map((row) => [
    N(row.promptTokens),
    N(row.prefill[0]),
    N(row.prefill[1]),
    N(row.prefillRatio),
    N(row.decode[0]),
    N(row.decode[1]),
    N(row.decodeRatio),
  ]);

const { llamacppQwen: qwen, llamacppGemma: gemma, chats, deepseek } = bench;
const TABLES = [
  { section: 'qwen38-27b', caption: BARS, head: BAR_HEAD, rows: barRows(qwen.rows) },
  {
    section: 'qwen38-27b',
    caption: 'Qwen3.8-27B against llama.cpp, tokens per second',
    head: SPEED_HEAD,
    rows: speedRows(qwen.rows),
  },
  {
    section: 'qwen38-27b',
    caption: 'Qwen3.8-27B prefill ranges over the three runs, tokens per second',
    head: ['Prompt tokens', 'mlx-node', 'llama.cpp'],
    rows: qwen.rows.map((row) => [N(row.promptTokens), N(...row.prefillRange[0]), N(...row.prefillRange[1])]),
  },
  { section: 'gemma-4-12b', caption: BARS, head: BAR_HEAD, rows: barRows(gemma.rows) },
  {
    section: 'gemma-4-12b',
    caption: 'Gemma 4 12B against llama.cpp, tokens per second',
    head: SPEED_HEAD,
    rows: speedRows(gemma.rows),
  },
  {
    section: 'many-chats-on-one-model',
    caption: `Total output of several chats on one model, ${chats.date}`,
    head: ['Chats at once', 'Total output', 'Against one chat alone'],
    rows: chats.rows.map((row) => [N(row.chats), N(row.sumTokPerSec), N(row.ratio)]),
  },
  {
    section: 'many-chats-on-one-model',
    caption: `Per-step ratio of the second run, ${chats.secondRun.date}`,
    head: ['Case', 'Per-step ratio'],
    rows: chats.secondRun.rows.map((row) => [
      T(row.case),
      row.about === undefined ? N(...row.stepRatio) : N(row.about, ...row.stepRatio),
    ]),
  },
  {
    section: 'a-500-gb-model-on-a-128-gb-mac',
    caption: 'DeepSeek V4.1 Flash on a 128 GB Mac',
    head: ['Prompt', 'Time to first token', 'Decode', 'Peak memory'],
    rows: deepseek.rows.map((row) => [T(row.prompt), N(row.ttftSec), N(row.decodeTokPerSec), N(row.peakGiB)]),
  },
];

let cellsChecked = 0;
const perfTables = tablesOf(perfHtml);
const used = new Set();
for (const spec of TABLES) {
  const where = `performance table "${spec.caption}" under #${spec.section}`;
  const index = perfTables.findIndex(
    (table, i) => !used.has(i) && table.section === spec.section && table.caption === spec.caption,
  );
  if (index < 0) {
    fail('performance table', `${where} is not on the page`);
    continue;
  }
  used.add(index);
  const table = perfTables[index];
  if (table.head.join(' | ') !== spec.head.join(' | ')) {
    fail('performance table', `${where}: head is "${table.head.join(' | ')}", expected "${spec.head.join(' | ')}"`);
  }
  if (table.rows.length !== spec.rows.length) {
    fail('performance table', `${where}: ${table.rows.length} rows, expected ${spec.rows.length}`);
  }
  spec.rows.forEach((wantRow, r) => {
    const row = table.rows[r] ?? [];
    if (row.length !== wantRow.length) {
      fail('performance table', `${where}, row ${r + 1}: ${row.length} cells, expected ${wantRow.length}`);
      return;
    }
    wantRow.forEach((want, c) => {
      cellsChecked++;
      if (!cellMatches(row[c], want)) {
        const column = table.measure ? `cell ${c + 1}` : `"${spec.head[c]}"`;
        fail('performance table', `${where}, row ${r + 1}, ${column}: ${showCell(row[c])}, expected ${showWant(want)}`);
      }
    });
  });
}
perfTables.forEach((table, i) => {
  if (!used.has(i)) fail('performance table', `"${table.caption}" under #${table.section} has no spec in this script`);
});

// ---------- 1c. every figure in the prose of /docs/performance, in its own sentence ----------
//
// A sentence is found by fixed words (`has`, matched on the sentence as printed) and its figures, read in order, must
// equal `want`. A figure is a number that stands alone: one glued to a letter, `_` or `#` is part of a name or an id
// (Qwen3.8-27B, Q4_K_XL, M5, #142, bf16), except a ratio's `x`; a date is one figure. Every sentence that holds a
// figure needs exactly one spec, so a new figure is never left unchecked; a spec must find exactly one sentence.

/** Names with a figure that stands alone, cut before figures are read. */
const NAMES = ['Gemma 4'];

/** The standalone figures of a sentence, in order, as printed ("2,048", "1.90", "2026-11-17", "26.6.2"). */
function figuresIn(sentence) {
  let text = sentence;
  for (const name of NAMES) text = text.split(name).join('Name');
  const out = [];
  let i = 0;
  while (i < text.length) {
    if (!isDigit(text[i])) {
      i++;
      continue;
    }
    const begin = i;
    let token = '';
    while (isDigit(text[i]) || ((text[i] === '.' || text[i] === ',') && token && isDigit(text[i + 1]))) {
      token += text[i++];
    }
    const isDate =
      token.length === 4 &&
      text[i] === '-' &&
      isDigit(text[i + 1]) &&
      isDigit(text[i + 2]) &&
      text[i + 3] === '-' &&
      isDigit(text[i + 4]) &&
      isDigit(text[i + 5]);
    if (isDate) {
      token += text.slice(i, i + 6);
      i += 6;
    }
    const before = text[begin - 1];
    const after = text[i];
    const ratio = after === 'x' && !isLetter(text[i + 1]);
    const glued = isLetter(before) || before === '_' || before === '#' || after === '_' || (isLetter(after) && !ratio);
    if (!glued) out.push(token);
  }
  return out;
}

/** Sentences of a text: each ends at ".", "?" or "!" before a space or the end. */
function sentencesOf(text) {
  const out = [];
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if ((ch === '.' || ch === '?' || ch === '!') && (i + 1 === text.length || text[i + 1] === ' ')) {
      out.push(text.slice(start, i + 1).trim());
      start = i + 1;
    }
  }
  if (text.slice(start).trim() !== '') out.push(text.slice(start).trim());
  return out;
}

const isPlainNumber = (token) => {
  let dots = 0;
  for (const ch of token) {
    if (ch === '.') dots++;
    else if (!isDigit(ch) && ch !== ',') return false;
  }
  return dots <= 1;
};

function figureEquals(token, want) {
  if (typeof want === 'number') return isPlainNumber(token) && Math.abs(asNumber(token) - want) < 1e-9;
  if (isPlainNumber(token) && isPlainNumber(want)) return Math.abs(asNumber(token) - asNumber(want)) < 1e-9;
  return token === want;
}

/** The figure written right before `suffix` in a text of benchmarks.json ("matched 2,048-token" -> "2,048"). */
function figureBefore(text, suffix) {
  const at = text.indexOf(suffix);
  let begin = at;
  while (begin > 0 && (isDigit(text[begin - 1]) || text[begin - 1] === ',' || text[begin - 1] === '.')) begin--;
  if (at < 0 || begin === at) {
    fail('prose spec', `no figure before "${suffix}" in "${text}"`);
    return 'missing';
  }
  return text.slice(begin, at);
}

/** The figure written right after `prefix` in a text of benchmarks.json ("temperature 1.0" -> "1.0"). */
function figureAfter(text, prefix) {
  const at = text.indexOf(prefix);
  let end = at + prefix.length;
  while (
    end < text.length &&
    (isDigit(text[end]) || ((text[end] === ',' || text[end] === '.') && isDigit(text[end + 1])))
  ) {
    end++;
  }
  if (at < 0 || end === at + prefix.length) {
    fail('prose spec', `no figure after "${prefix}" in "${text}"`);
    return 'missing';
  }
  return text.slice(at + prefix.length, end);
}

let sentencesChecked = 0;
function checkSentences(where, sentences, specs) {
  for (const spec of specs) {
    const found = sentences.filter((sentence) => sentence.includes(spec.has));
    if (found.length !== 1) {
      fail(where, `${found.length} sentences hold "${spec.has}", expected 1`);
      continue;
    }
    if (spec.unchecked !== undefined) continue;
    sentencesChecked++;
    const got = figuresIn(found[0]);
    const same = got.length === spec.want.length && got.every((token, i) => figureEquals(token, spec.want[i]));
    if (!same) fail(where, `"${found[0]}" has ${got.join(', ') || 'no figure'}, expected ${spec.want.join(', ')}`);
  }
  for (const sentence of sentences) {
    if (figuresIn(sentence).length === 0) continue;
    const specsFor = specs.filter((spec) => sentence.includes(spec.has));
    if (specsFor.length === 0) fail(where, `"${sentence}" holds a figure but no spec in this script`);
    else if (specsFor.length > 1) fail(where, `"${sentence}" is found by ${specsFor.length} specs`);
  }
}

const two = chats.rows.find((row) => row.chats === 2);
const fourChats = chats.rows.find((row) => row.chats === 4);
const { restart, secondRun } = chats;
const qwenNoted = qwen.rows.find((row) => row.note !== undefined);
const peaks = deepseek.rows.map((row) => row.peakGiB);
const deepseekDecodes = deepseek.rows.map((row) => row.decodeTokPerSec);
const MACHINE_GB = figureBefore(bench.machine, ' GB');
const DEEPSEEK_GB = figureBefore(deepseek.model, ' GB');
const OTHER_RECORD = 'from a record that benchmarks.json does not hold';

const PERF_PROSE = [
  { has: 'All runs below used one machine', want: [figureBefore(bench.machine, ' GPU cores'), MACHINE_GB] },
  { has: 'Qwen3.8-27B UD-Q4_K_XL, ', want: [qwen.date] },
  { has: 'on AC power', want: [figureAfter(qwen.os, 'macOS ')] },
  { has: 'new tokens per run', want: [figureBefore(qwen.setup, ' new tokens')] },
  { has: 'Matched ', want: [figureBefore(qwen.setup, '-token prefill chunks')] },
  { has: 'seconds apart', unchecked: 'the spacing of the runs in issue #142' },
  { has: 'row allowed background desktop graphics', want: [qwenNoted.promptTokens] },
  { has: 'Gemma 4 12B IT QAT Q4_0, ', want: [gemma.date] },
  {
    has: 'normal desktop apps running',
    want: [figureBefore(gemma.setup, ' new tokens'), figureBefore(gemma.setup, '-token prefill chunks')],
  },
  { has: 'Muse-Glimmer 30B Q4_K_XL, ', unchecked: OTHER_RECORD },
  { has: 'Decode was within', unchecked: OTHER_RECORD },
  { has: 'With its DFlash draft', unchecked: OTHER_RECORD },
  {
    has: 'Requests had the shape Portato sends',
    want: [figureBefore(chats.setup, ' tools'), figureAfter(chats.setup, 'temperature ')],
  },
  { has: 'One trial per case, ', want: [chats.date] },
  { has: 'The two-chat row is', want: [two.sumTokPerSec, two.baselineTokPerSec] },
  {
    has: 'so do not divide',
    want: [figureBefore(chats.baselineNote, '-token replies'), fourChats.sumTokPerSec, two.baselineTokPerSec],
  },
  { has: 'A second run on', want: [secondRun.date, secondRun.tools] },
  { has: 'Sharing has a cost', want: [secondRun.plainBesideDraftRatio] },
  { has: 'Same model and machine, ', want: [chats.date] },
  { has: '-token conversation was reopened', want: [restart.conversationTokens] },
  { has: 'came back from the disk cache, and prefill took', want: [restart.cachedTokens, restart.prefillMs] },
  { has: 'On the first start it took', want: [restart.firstStartPrefillMs] },
  { has: 'GB model on a', want: [DEEPSEEK_GB, MACHINE_GB] },
  { has: 'GGUF of about', want: [figureBefore(deepseek.model, '-file'), DEEPSEEK_GB] },
  {
    has: 'each prompt cold in a fresh process',
    want: [deepseek.date, figureBefore(deepseek.setup, ' new tokens'), figureBefore(deepseek.setup, ' GiB')],
  },
  {
    has: 'of expert cache',
    want: [...deepseek.withLargerCache.cacheGiB, ...deepseek.withLargerCache.decodeTokPerSec],
  },
  { has: 'The DFlash2 draft for Qwen3.8-27B takes', unchecked: OTHER_RECORD },
  { has: 'The privacy filter ran on', unchecked: OTHER_RECORD },
  { has: 'In bf16 it ran at', unchecked: OTHER_RECORD },
  { has: 'in the 4-bit modes against', unchecked: OTHER_RECORD },
];

/** The sentences of the article's prose (paragraphs, list items, headings), tables left out. */
function proseSentences(html) {
  const open = html.indexOf('<article');
  const close = html.indexOf('</article>', open);
  if (open < 0 || close < 0) {
    fail('performance prose', 'no <article> on the page');
    return [];
  }
  const article = html.slice(open, close);
  const blocks = ['p', 'li', 'h1', 'h2', 'h3', 'h4'].flatMap((name) => elements(article, name));
  blocks.sort((a, b) => a.at - b.at);
  return blocks.flatMap((block) => {
    let text = squash(htmlText(block.inner));
    if (text.startsWith('# ')) text = text.slice(2);
    return sentencesOf(text);
  });
}

checkSentences('performance prose', proseSentences(perfHtml), PERF_PROSE);

// ---------- 2. figures on the landing, in the FAQ and in the README -> benchmarks.json ----------

function checkFigures(where, text) {
  const missing = [...new Set(numbersIn(text).filter((token) => !allowed.has(token)))];
  if (missing.length) fail(where, `not in benchmarks.json: ${missing.join(' ')}`);
}

const indexHtml = readFileSync(join(DIST, 'index.html'), 'utf8');
const measured = elementById(indexHtml, 'measured');
if (!measured) fail('landing', 'no element with id="measured"');
else checkFigures('landing Measured block', htmlText(measured));

/** An answer quotes a measured figure when it has a speed or a ratio such as "0.921x". */
function quotesMeasure(answer) {
  if (answer.includes('tok/s') || answer.includes('tokens per second')) return true;
  for (const token of numbersIn(answer)) {
    let at = numberAt(answer, token);
    while (at >= 0) {
      const after = answer[at + token.length];
      if (after === 'x' && !isLetter(answer[at + token.length + 1])) return true;
      at = numberAt(answer, token, at + 1);
    }
  }
  return false;
}
const measuredAnswers = faq.filter((item) => quotesMeasure(item.answer));
if (measuredAnswers.length === 0) fail('FAQ', 'no answer quotes a measured figure; the check would be empty');
for (const item of measuredAnswers) checkFigures(`FAQ "${item.question}"`, item.answer);

const readme = readFileSync(join(REPO, 'README.md'), 'utf8');
const HEADING = '## Measured on one M5 Max';
const start = readme.indexOf(HEADING);
if (start < 0) fail('README', `no section "${HEADING}"`);
else {
  const end = readme.indexOf('\n## ', start + HEADING.length);
  checkFigures('README Measured section', withoutLinkTargets(readme.slice(start, end < 0 ? readme.length : end)));
}

// ---------- 2b. the README section and the measured FAQ answers, sentence by sentence ----------

const low = (values) => Math.min(...values);
const high = (values) => Math.max(...values);
const qwenPrefill = qwen.rows.map((row) => row.prefillRatio);
const qwenDecode = qwen.rows.map((row) => row.decodeRatio);

const README_PROSE = [
  { has: 'Measured on one M5 Max', want: [MACHINE_GB] },
  {
    has: 'the speed of llama.cpp at',
    want: [...qwenPrefill, ...qwen.rows.map((row) => row.promptTokens)],
  },
  { has: 'Decode was ', want: qwenDecode },
  { has: 'Median of ', want: [figureAfter(qwen.runs, 'median of '), qwen.date] },
  {
    has: 'Gemma 4 12B prefill ran at',
    want: [
      gemma.rows[0].prefillRatio,
      gemma.rows[0].promptTokens,
      ...gemma.rows.slice(1).map((row) => row.prefillRatio),
    ],
  },
  { has: '[same issue]', want: [gemma.date] },
  { has: 'which the record gives as', want: [fourChats.sumTokPerSec, fourChats.ratio] },
  { has: 'One trial, ', want: [chats.date] },
  {
    has: 'came back from the disk cache',
    want: [restart.cachedTokens, restart.conversationTokens, restart.prefillMs, restart.firstStartPrefillMs],
  },
  {
    has: 'a GGUF of about',
    want: [DEEPSEEK_GB, low(peaks), high(peaks), low(deepseekDecodes), high(deepseekDecodes)],
  },
  { has: '[docs/models.md]', want: [deepseek.date] },
];

/** The README section as sentences: link targets and bold marks cut, one block per line. */
function markdownSentences(markdown) {
  return withoutLinkTargets(markdown)
    .split('**')
    .join('')
    .split('\n')
    .flatMap((line) => {
      let text = squash(line);
      while (text.startsWith('#')) text = text.slice(1);
      if (text.startsWith('- ')) text = text.slice(2);
      return sentencesOf(text.trim());
    });
}

if (start >= 0) {
  const end = readme.indexOf('\n## ', start + HEADING.length);
  checkSentences(
    'README Measured section',
    markdownSentences(readme.slice(start, end < 0 ? readme.length : end)),
    README_PROSE,
  );
}

const FAQ_PROSE = [
  {
    has: 'the speed of llama.cpp and decode at',
    want: [qwen.date.slice(0, 4), low(qwenPrefill), high(qwenPrefill), low(qwenDecode), high(qwenDecode)],
  },
  { has: 'prefill was slower at a short prompt', want: [gemma.rows[0].prefillRatio, gemma.rows[0].promptTokens] },
  {
    has: 'tokens per second on an M5 Max',
    want: [DEEPSEEK_GB, low(deepseekDecodes), high(deepseekDecodes), MACHINE_GB, deepseek.date],
  },
];
checkSentences(
  'FAQ answers with figures',
  measuredAnswers.flatMap((item) => sentencesOf(item.answer)),
  FAQ_PROSE,
);

// ---------- 3. the two-chat baseline never shares a chart with the 3- and 4-chat totals ----------

const pages = htmlFiles(DIST).map((path) => ({ path, html: readFileSync(path, 'utf8') }));
for (const { path, html } of pages) {
  let at = 0;
  while (true) {
    const open = html.indexOf('<table', at);
    if (open < 0) break;
    const close = html.indexOf('</table>', open);
    const tag = html.slice(open, html.indexOf('>', open));
    const text = htmlText(html.slice(open, close));
    if (
      tag.includes('measure') &&
      hasNumber(text, '55.38') &&
      (hasNumber(text, '98.12') || hasNumber(text, '115.03'))
    ) {
      fail('charts', `${path.slice(DIST.length)} has 55.38 in one chart with 98.12 or 115.03`);
    }
    at = close;
  }
}

// ---------- 4. no speed from a picture in any text outside a mock ----------

const pictureSpeeds = [...run.speeds, ...controlPanel.meta.speedsInPictures];
if (controlPanel.meta.speedsInPictures.length === 0) fail('picture speeds', 'control-panel.json lists no speeds');
let mocksRemoved = 0;
const texts = [
  ...pages.map(({ path, html }) => {
    const text = withoutMocks(html);
    if (text.length !== html.length) mocksRemoved++;
    return { where: path.slice(DIST.length), text: htmlText(text) };
  }),
  { where: 'README.md', text: readme },
  { where: 'docs/cuda.md', text: readFileSync(join(REPO, 'docs/cuda.md'), 'utf8') },
];
for (const { where, text } of texts) {
  for (const figure of pictureSpeeds) {
    let at = numberAt(text, figure);
    while (at >= 0) {
      let next = at + figure.length;
      while (text[next] === ' ') next++;
      if (text.startsWith('tok/s', next) || text.startsWith('tokens per second', next)) {
        fail('picture speeds', `${where} prints ${figure} tok/s outside a mock, a speed from a picture`);
      }
      at = numberAt(text, figure, at + 1);
    }
  }
}

// ---------- report ----------

console.log(
  `check-numbers: ${numberLeaves.length} numbers and ${dateLeaves.length} dates in benchmarks.json, ` +
    `${perfTables.length} performance tables (${cellsChecked} cells), ${sentencesChecked} sentences with figures, ` +
    `${measuredAnswers.length} FAQ answers with figures, ${pages.length} pages, ` +
    `${pictureSpeeds.length} picture speeds (${mocksRemoved} pages with mocks)`,
);
if (failures.length) {
  for (const line of failures) console.error(`  ${line}`);
  console.error(`check-numbers: ${failures.length} failure(s)`);
  process.exit(1);
}
console.log('check-numbers: ok');
