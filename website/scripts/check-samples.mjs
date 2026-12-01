// Checks every code sample of the site against src/data/samples.ts, the one place a sample is written.
//
//   1 types    each TypeScript sample typechecks against the package sources of this repository, resolved
//              through the real export maps (`@mlx-node/source` condition), so a renamed export fails here
//   2 install  every package a sample imports is in its `install` list, and every place that shows the sample
//              names each one in its install line: the landing tab (packages.ts), the nearest `npm install`
//              fence above the sample on a docs page, and the <summary> line of its README block
//   3 format   every fence after a `<!-- sample: <id> -->` marker, and every README package block, equals
//              samples.ts; the repo formatter leaves README.md and the docs pages unchanged; a bash sample
//              holds no `#` comment and no `//` outside quotes (Arc code-block lexes every language as JavaScript)
//   4 coverage every ts, typescript or js fence in the docs pages and the README is a sample (a marker above it, or
//              the fence of a README package block), or sits right after `<!-- not runnable: <reason> -->`; the
//              language is read as the site reads it, so `TS`, `ts{2}` and `ts:line-numbers` count too
//
// Run from website/ after the root install: node scripts/check-samples.mjs
// Check 4 of the spec (running samples on a model) is done by hand; nothing here loads a model.
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const site = fileURLToPath(new URL('..', import.meta.url));
const repo = join(site, '..');
const docsDir = join(site, 'pages/docs');
const readmePath = join(repo, 'README.md');

const { samples } = await import(new URL('../src/data/samples.ts', import.meta.url).href);
const { packages } = await import(new URL('../src/data/packages.ts', import.meta.url).href);

const problems = [];
const fail = (where, message) => problems.push(`${where}: ${message}`);
const all = Object.values(samples);

// ── Small hand parsers ──────────────────────────────────────────────────────────────────────────────────────────

/** The packages an `npm install` line names (flags dropped). Empty when the line is not an install line. */
function installedBy(line) {
  const words = line
    .trim()
    .split(' ')
    .filter((word) => word !== '');
  if (words[0] !== 'npm' || words[1] !== 'install') return [];
  return words.slice(2).filter((word) => !word.startsWith('-'));
}

/** The module specifiers of the import statements of a TypeScript sample, read statement by statement. */
function importSpecifiers(code) {
  const specs = [];
  let inImport = false;
  for (const raw of code.split('\n')) {
    const line = raw.trim();
    if (!inImport && !line.startsWith('import ') && !line.startsWith('import{')) continue;
    inImport = true;
    const at = line.indexOf(' from ');
    let quoteAt = at === -1 ? -1 : at + ' from '.length;
    if (at === -1 && line.startsWith('import ') && (line[7] === "'" || line[7] === '"')) quoteAt = 7;
    if (quoteAt === -1) continue;
    const quote = line[quoteAt];
    const end = line.indexOf(quote, quoteAt + 1);
    if ((quote === "'" || quote === '"') && end !== -1) specs.push(line.slice(quoteAt + 1, end));
    inImport = false;
  }
  return specs;
}

/** `@scope/name/sub` -> `@scope/name`; `name/sub` -> `name`. */
function packageOf(spec) {
  const parts = spec.split('/');
  return spec.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0];
}

/** Where a bash sample breaks Arc code-block: a `#` that starts a word, or `//`, outside quotes. */
function bashProblems(code) {
  const found = [];
  let quote = '';
  let line = 1;
  let prev = '\n';
  for (let i = 0; i < code.length; i++) {
    const c = code[i];
    if (c === '\n') line++;
    if (quote !== '') {
      if (c === '\\' && quote === '"') i++;
      else if (c === quote) quote = '';
      prev = c;
      continue;
    }
    if (c === "'" || c === '"') quote = c;
    else if (c === '\\') i++;
    else if (c === '#' && (prev === '\n' || prev === ' ' || prev === '\t')) found.push(`line ${line}: a # comment`);
    else if (c === '/' && code[i + 1] === '/') {
      found.push(`line ${line}: // outside quotes`);
      i++;
    }
    prev = c;
  }
  if (quote !== '') found.push('a quote is never closed');
  return found;
}

/** A bash line without its trailing `#` comment (a `#` that starts a word, outside quotes), right-trimmed. */
function withoutComment(line) {
  let quote = '';
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (quote !== '') {
      if (c === quote) quote = '';
      continue;
    }
    if (c === "'" || c === '"') quote = c;
    else if (c === '#' && (i === 0 || line[i - 1] === ' ' || line[i - 1] === '\t')) return line.slice(0, i).trimEnd();
  }
  return line.trimEnd();
}

function fenceOpen(line) {
  let i = 0;
  while (line[i] === ' ') i++;
  const char = line[i];
  if (char !== '`' && char !== '~') return undefined;
  let n = 0;
  while (line[i + n] === char) n++;
  if (n < 3) return undefined;
  const info = line.slice(i + n).trim();
  if (char === '`' && info.includes('`')) return undefined;
  return { char, n, info };
}

function fenceCloses(line, open) {
  let i = 0;
  while (line[i] === ' ') i++;
  let n = 0;
  while (line[i + n] === open.char) n++;
  return n >= open.n && line.slice(i + n).trim() === '';
}

function markerId(line) {
  const text = line.trim();
  const head = '<!-- sample: ';
  if (!text.startsWith(head) || !text.endsWith(' -->')) return undefined;
  return text.slice(head.length, -' -->'.length).trim();
}

/** The reason of a `<!-- not runnable: <reason> -->` line, or undefined. An empty reason is an empty string. */
function notRunnableReason(line) {
  const text = line.trim();
  const head = '<!-- not runnable:';
  if (!text.startsWith(head) || !text.endsWith('-->')) return undefined;
  return text.slice(head.length, -'-->'.length).trim();
}

/** Fence languages that hold code a reader would run with node. */
const CODE_LANGUAGES = ['ts', 'typescript', 'tsx', 'mts', 'cts', 'js', 'javascript', 'jsx', 'mjs', 'cjs'];

const isLangChar = (c) =>
  (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '-' || c === '_';

/**
 * The language the site shows for a fence info string, read as @void/md reads it (`extractLang`: the leading run of
 * letters, digits, `-` and `_`, then a `-vue` end cut), lowercased as the highlighter looks it up. So `TS`, `ts{2}`,
 * `ts:line-numbers` and `Typescript title="a.ts"` are all TypeScript here.
 */
function shownLanguage(info) {
  let end = 0;
  while (end < info.length && isLangChar(info[end])) end++;
  const word = info.slice(0, end).toLowerCase();
  return word.endsWith('-vue') ? word.slice(0, -'-vue'.length) : word;
}

/** The index of the first block after `i` that is not a blank line. */
function nextBlock(blocks, i) {
  let next = i + 1;
  while (next < blocks.length && blocks[next].kind === 'text' && blocks[next].text.trim() === '') next++;
  return next;
}

/**
 * Check 4: every code fence of a file is tied to a sample (`tied` holds their line numbers) or follows a not-runnable
 * marker with a reason.
 */
function checkCoverage(file, blocks, tied) {
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i];
    if (block.kind === 'not-runnable') {
      const fence = blocks[nextBlock(blocks, i)];
      if (block.reason === '') fail(`${file}:${block.line}`, 'a not-runnable marker needs a reason');
      if (!fence || fence.kind !== 'fence')
        fail(`${file}:${block.line}`, 'a not-runnable marker is not followed by a fence');
      else tied.add(fence.line);
      continue;
    }
    if (block.kind !== 'fence' || !CODE_LANGUAGES.includes(shownLanguage(block.fullInfo)) || tied.has(block.line)) {
      continue;
    }
    fail(
      `${file}:${block.line}`,
      `a ${block.fullInfo} fence that is not a sample: put it in samples.ts with a marker, or mark it <!-- not runnable: <reason> -->`,
    );
  }
}

/** A markdown file as a list of fences, sample markers and other lines, in order. */
function readMarkdown(path) {
  const lines = readFileSync(path, 'utf8').split('\n');
  const blocks = [];
  for (let i = 0; i < lines.length; i++) {
    const open = fenceOpen(lines[i]);
    if (open) {
      const body = [];
      let j = i + 1;
      while (j < lines.length && !fenceCloses(lines[j], open)) body.push(lines[j++]);
      if (j === lines.length) fail(`${relative(repo, path)}:${i + 1}`, 'a fence is never closed');
      blocks.push({
        kind: 'fence',
        info: open.info.split(' ')[0],
        fullInfo: open.info,
        code: body.join('\n'),
        line: i + 1,
      });
      i = j;
      continue;
    }
    const id = markerId(lines[i]);
    const reason = notRunnableReason(lines[i]);
    if (id !== undefined) blocks.push({ kind: 'marker', id, line: i + 1 });
    else if (reason !== undefined) blocks.push({ kind: 'not-runnable', reason, line: i + 1 });
    else blocks.push({ kind: 'text', text: lines[i], line: i + 1 });
  }
  return blocks;
}

/** The text of every `<code>...</code>` on a line, in order. */
function codeSpans(line) {
  const spans = [];
  let at = line.indexOf('<code>');
  while (at !== -1) {
    const end = line.indexOf('</code>', at);
    if (end === -1) break;
    spans.push(line.slice(at + '<code>'.length, end));
    at = line.indexOf('<code>', end);
  }
  return spans;
}

const languageMatches = (sample, info) =>
  sample.language === 'ts' ? info === 'ts' || info === 'typescript' : info === 'bash' || info === 'sh';

function missingFrom(sample, named) {
  return sample.install.filter((pkg) => !named.includes(pkg));
}

// ── Check 2, part 1: each sample against its own install list ─────────────────────────────────────────────────

for (const sample of all) {
  const where = `samples.ts ${sample.id}`;
  if (sample.continues !== undefined && samples[sample.continues] === undefined) {
    fail(where, `continues ${sample.continues}, which does not exist`);
  }
  if (sample.language === 'bash') {
    for (const problem of bashProblems(sample.code)) fail(where, problem);
    const runsMlx = sample.code.split('\n').some((line) => line.trim().startsWith('mlx '));
    if (runsMlx && !sample.install.includes('@mlx-node/cli')) fail(where, 'runs mlx but does not list @mlx-node/cli');
    continue;
  }
  const own = importSpecifiers(sample.code);
  const inherited = sample.continues ? importSpecifiers(samples[sample.continues]?.code ?? '') : [];
  const imported = new Set();
  for (const spec of [...own, ...inherited]) {
    if (spec.startsWith('node:')) continue;
    if (spec.startsWith('.')) {
      fail(where, `imports a relative path (${spec})`);
      continue;
    }
    const pkg = packageOf(spec);
    if (!pkg.startsWith('@mlx-node/')) {
      fail(where, `imports ${spec}: a built-in needs the node: prefix, and no other package is allowed`);
    }
    imported.add(pkg);
  }
  for (const pkg of imported) {
    if (!sample.install.includes(pkg)) fail(where, `imports ${pkg}, which is not in its install list`);
  }
  for (const pkg of sample.install) {
    if (!imported.has(pkg)) fail(where, `lists ${pkg} but never imports it`);
  }
}

// ── Check 2, part 2: the landing tabs ───────────────────────────────────────────────────────────────────────────

for (const row of packages) {
  const sample = samples[row.sample];
  const where = `packages.ts ${row.short}`;
  if (!sample) {
    fail(where, `names sample ${row.sample}, which does not exist`);
    continue;
  }
  const named = installedBy(row.install);
  if (named.length === 0) fail(where, `the install line is not an npm install line: ${row.install}`);
  for (const pkg of missingFrom(sample, named)) {
    fail(where, `the install line does not name ${pkg}, which ${sample.id} imports`);
  }
}

// ── Checks 2 and 3 on the docs pages ────────────────────────────────────────────────────────────────────────────

const shownInMarkdown = new Set();
let markers = 0;
for (const file of readdirSync(docsDir).sort()) {
  if (!file.endsWith('.md')) continue;
  const path = join(docsDir, file);
  const blocks = readMarkdown(path);
  const tied = new Set();
  let install;
  for (let i = 0; i < blocks.length; i++) {
    const block = blocks[i];
    if (block.kind === 'fence') {
      const named = block.code.split('\n').flatMap(installedBy);
      if (named.length > 0) install = { named, line: block.line };
      continue;
    }
    if (block.kind !== 'marker') continue;
    markers++;
    const where = `${relative(repo, path)}:${block.line}`;
    const sample = samples[block.id];
    if (!sample) {
      fail(where, `marker names ${block.id}, which is not in samples.ts`);
      continue;
    }
    const fence = blocks[nextBlock(blocks, i)];
    if (!fence || fence.kind !== 'fence') {
      fail(where, `marker ${block.id} is not followed by a fence`);
      continue;
    }
    tied.add(fence.line);
    shownInMarkdown.add(sample.id);
    if (!languageMatches(sample, fence.info)) {
      fail(where, `fence language ${fence.info} for a ${sample.language} sample`);
    }
    if (fence.code !== sample.code) fail(where, `the fence differs from samples.ts ${sample.id}`);
    if (!install) {
      fail(where, `no npm install line above ${sample.id} on this page`);
      continue;
    }
    for (const pkg of missingFrom(sample, install.named)) {
      fail(where, `the install line at line ${install.line} does not name ${pkg}`);
    }
  }
  checkCoverage(relative(repo, path), blocks, tied);
}

// ── Checks 2 and 3 on the README ────────────────────────────────────────────────────────────────────────────────

const readme = readMarkdown(readmePath);
const readmeTied = new Set();
const blocksFor = new Map();
for (let i = 0; i < readme.length; i++) {
  const block = readme[i];
  if (block.kind !== 'text' || !block.text.trim().startsWith('<details>')) continue;
  const where = `README.md:${block.line}`;
  let summary;
  let fence;
  let j = i + 1;
  for (; j < readme.length; j++) {
    const inner = readme[j];
    if (inner.kind === 'text' && inner.text.trim().startsWith('</details>')) break;
    if (inner.kind === 'text' && summary === undefined && inner.text.trim().startsWith('<summary>')) {
      summary = inner.text;
    }
    if (inner.kind === 'fence' && fence === undefined) fence = inner;
  }
  i = j;
  if (summary === undefined || fence === undefined) {
    fail(where, 'a <details> block without a <summary> line or a fence');
    continue;
  }
  const spans = codeSpans(summary);
  const name = spans.find((span) => span.startsWith('@mlx-node/'));
  const installLine = spans.find((span) => installedBy(span).length > 0);
  const row = packages.find((candidate) => candidate.name === name);
  if (!row) {
    fail(where, `the <summary> names no package of packages.ts (${name ?? 'none'})`);
    continue;
  }
  blocksFor.set(row.name, (blocksFor.get(row.name) ?? 0) + 1);
  const sample = samples[row.sample];
  if (!sample) continue;
  if (!languageMatches(sample, fence.info)) fail(where, `fence language ${fence.info} for a ${sample.language} sample`);
  readmeTied.add(fence.line);
  if (sample.language === 'ts') {
    shownInMarkdown.add(sample.id);
    if (fence.code !== sample.code) fail(where, `the ${row.short} fence differs from samples.ts ${sample.id}`);
  } else {
    // The README is rendered by GitHub with a real shell grammar, so its command lines may carry comments.
    const commands = fence.code.split('\n').map(withoutComment).join('\n');
    if (commands !== sample.code) fail(where, `the ${row.short} commands differ from samples.ts ${sample.id}`);
  }
  if (installLine === undefined) {
    fail(where, `the ${row.short} <summary> has no install line`);
    continue;
  }
  for (const pkg of missingFrom(sample, installedBy(installLine))) {
    fail(where, `the ${row.short} <summary> does not name ${pkg}`);
  }
  if (installLine !== row.install) {
    fail(where, `the ${row.short} install line differs from packages.ts: ${installLine}`);
  }
}
for (const row of packages) {
  const count = blocksFor.get(row.name) ?? 0;
  if (count !== 1) fail('README.md', `${count} package blocks for ${row.name}, expected 1`);
}
checkCoverage('README.md', readme, readmeTied);

for (const sample of all) {
  if (sample.language === 'ts' && !shownInMarkdown.has(sample.id)) {
    fail(`samples.ts ${sample.id}`, 'shown in no markdown file, so the format check does not cover it');
  }
}

// ── Check 3: the repo formatter ─────────────────────────────────────────────────────────────────────────────────

const fmt = spawnSync('vp', ['fmt', '--check', 'README.md', 'website/pages'], { cwd: repo, encoding: 'utf8' });
if (fmt.error) {
  fail('vp fmt', `could not run vp (${fmt.error.message})`);
} else if (fmt.status !== 0) {
  fail('vp fmt --check README.md website/pages', `exit ${fmt.status}\n${fmt.stdout}${fmt.stderr}`);
}

// ── Check 1: types ──────────────────────────────────────────────────────────────────────────────────────────────

const tsc = join(site, 'node_modules/typescript/bin/tsc');
const typed = all.filter((sample) => sample.language === 'ts');
if (!existsSync(join(repo, 'node_modules/@mlx-node/lm/package.json'))) {
  fail('types', 'the root install is missing (node_modules/@mlx-node/lm); run it before this check');
} else if (!existsSync(tsc)) {
  fail('types', 'typescript is not installed in website/node_modules; run the root yarn install');
} else {
  // Inside website/node_modules so `@mlx-node/*` resolves through the root install, as a reader's project would.
  const dir = join(site, 'node_modules/.cache/check-samples');
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const files = [];
  for (const sample of typed) {
    const before = sample.continues ? `${samples[sample.continues].code}\n` : '';
    writeFileSync(join(dir, `${sample.id}.ts`), `${before}${sample.code}\nexport {};\n`);
    files.push(`${sample.id}.ts`);
  }
  const compilerOptions = {
    strict: true,
    noEmit: true,
    skipLibCheck: true,
    module: 'esnext',
    moduleResolution: 'bundler',
    target: 'es2022',
    customConditions: ['@mlx-node/source'],
    allowImportingTsExtensions: true,
    types: ['node'],
  };
  writeFileSync(join(dir, 'tsconfig.json'), JSON.stringify({ compilerOptions, files }, null, 2));
  const run = spawnSync(process.execPath, [tsc, '-p', join(dir, 'tsconfig.json')], { cwd: dir, encoding: 'utf8' });
  if (run.status !== 0) fail('types', `tsc exit ${run.status}\n${run.stdout}${run.stderr}`);
}

// ── Report ──────────────────────────────────────────────────────────────────────────────────────────────────────

const bash = all.length - typed.length;
console.log(
  `check-samples: ${all.length} samples (${typed.length} ts, ${bash} bash), ${markers} docs markers, ${packages.length} tabs, ${blocksFor.size} README blocks`,
);
if (problems.length > 0) {
  for (const problem of problems) console.error(`  ${problem}`);
  console.error(`check-samples: ${problems.length} problem(s)`);
  process.exit(1);
}
console.log('check-samples: types, install lines and fences all match');
