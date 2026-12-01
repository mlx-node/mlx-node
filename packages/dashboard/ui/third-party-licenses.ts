/**
 * Writes `third-party-licenses.json` (read by Settings, Licenses) and `third-party-notices.txt` at the web root: the
 * license of every npm package whose code or font the UI build ships, of every syntax grammar the highlighter's worker
 * bundles, and of the manual entries in `third-party-sources.ts`. Problems are gathered and fail the build together.
 */

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

import type { Plugin } from 'vite-plus';

import {
  GROUP_IDS,
  isHttpsUrl,
  LICENSES_FILE,
  NOTICES_FILE,
  type GroupId,
  type LicenseData,
  type LicenseEntry,
} from './src/lib/licenses';

export interface ManualEntry {
  group: Exclude<GroupId, 'interface' | 'grammars'>;
  name: string;
  version?: string;
  license: string;
  homepage?: string;
  source?: string;
  terms?: string;
  note?: string;
  /** Absolute paths of its license texts, in order. Empty only for an entry that links its terms instead. */
  files: string[];
  /** A notices file shipped in the app instead of inline text. */
  file?: string;
  /** Its `license` is not on the allow list and was reviewed for this entry alone. */
  licenseReviewed?: true;
}

/** A hand-kept text for a shipped package that publishes none. */
export interface PackageOverride {
  name: string;
  license: string;
  /** Absolute path of the text. */
  text: string;
  note: string;
}

/** A hand-kept text for a grammar `tm-grammars/NOTICE` has no block for. */
export interface GrammarOverride {
  name: string;
  license: string;
  text: string;
  note?: string;
  /** Its `license` is not on the allow list and was reviewed for this grammar alone. */
  licenseReviewed?: true;
}

export interface LicenseSources {
  app: { name: string; version: string };
  manual: ManualEntry[];
  overrides: PackageOverride[];
  grammarOverrides: GrammarOverride[];
  /** Package folders that ship without being a bundled module. */
  extraPackages: string[];
  /** The package whose runtime modules (`\0vite/…`, `\0rolldown/…`) the build compiles in. */
  bundlerPackage: string;
  /** The `tm-grammars` folder: its `NOTICE`, `index.js` and `grammars/<name>.json`. */
  grammarsDir: string;
  allowed: readonly string[];
  /** The first paragraph of the text file. */
  preface: string;
}

/** What the main and the worker builds put in the bundle. */
export interface BundleScan {
  /** Package folder -> the files it gave to the bundle. */
  packages: Map<string, Set<string>>;
  /** `@shikijs/langs` grammar names. */
  grammars: Set<string>;
  /** Virtual modules the bundler wrote into the bundle, such as `vite/modulepreload-polyfill.js`. */
  bundlerRuntime: Set<string>;
  /** `.js` assets of the main build: the worker chunks. */
  workerAssets: string[];
  workerScanned: boolean;
}

export function emptyScan(): BundleScan {
  return {
    packages: new Map(),
    grammars: new Set(),
    bundlerRuntime: new Set(),
    workerAssets: [],
    workerScanned: false,
  };
}

const NM = 'node_modules/';
const LANGS_DIST = 'node_modules/@shikijs/langs/dist/';
const FONT_ENDINGS = ['.woff2', '.woff', '.ttf'];
const LICENSE_STEMS = new Set(['license', 'licence', 'copying', 'unlicense']);
const BUNDLER_RUNTIME_PREFIXES = ['vite/', 'rolldown/'];
const RULE = '-'.repeat(72);
const HOST_PREFIXES: ReadonlyArray<readonly [string, string]> = [
  ['github:', 'https://github.com/'],
  ['gitlab:', 'https://gitlab.com/'],
  ['bitbucket:', 'https://bitbucket.org/'],
  ['git@github.com:', 'https://github.com/'],
  ['ssh://git@github.com/', 'https://github.com/'],
];

/** The package folder a bundled file comes from, or null for a file outside node_modules. */
export function packageRoot(file: string): string | null {
  const at = file.lastIndexOf(NM);
  if (at < 0) return null;
  const parts = file.slice(at + NM.length).split('/');
  const first = parts[0] ?? '';
  if (first.length === 0) return null;
  const name = first.startsWith('@') ? `${first}/${parts[1] ?? ''}` : first;
  return file.slice(0, at + NM.length) + name;
}

/** The grammar name of a `@shikijs/langs/dist/<name>.mjs` module, or null. */
export function grammarOf(file: string): string | null {
  const at = file.lastIndexOf(LANGS_DIST);
  if (at < 0) return null;
  const rest = file.slice(at + LANGS_DIST.length);
  if (!rest.endsWith('.mjs') || rest.includes('/') || rest === 'index.mjs') return null;
  return rest.slice(0, rest.length - '.mjs'.length);
}

interface BundleItem {
  type: 'chunk' | 'asset';
  fileName: string;
  modules?: Record<string, unknown>;
  originalFileNames?: readonly string[];
}

function forwardSlashes(path: string): string {
  return path.split('\\').join('/');
}

/**
 * Adds the package files and grammars of one build's output to `scan`. Paths are compared with forward slashes, as
 * Windows ids and `resolvePath` results may use backslashes.
 */
export function addBundle(
  scan: BundleScan,
  items: Iterable<BundleItem>,
  root: string,
  isMain: boolean,
  resolvePath: (root: string, name: string) => string = resolve,
): void {
  for (const item of items) {
    const files: string[] = [];
    if (item.type === 'chunk') {
      for (const id of Object.keys(item.modules ?? {})) {
        const plain = id.split('?')[0] ?? '';
        if (!plain.startsWith('\0')) {
          files.push(forwardSlashes(plain));
          continue;
        }
        const virtual = plain.slice(1);
        if (BUNDLER_RUNTIME_PREFIXES.some((prefix) => virtual.startsWith(prefix))) scan.bundlerRuntime.add(virtual);
        else files.push(forwardSlashes(virtual));
      }
    } else {
      for (const name of item.originalFileNames ?? []) files.push(forwardSlashes(resolvePath(root, name)));
      if (isMain && item.fileName.endsWith('.js')) scan.workerAssets.push(item.fileName);
    }
    for (const file of files) {
      const dir = packageRoot(file);
      if (dir === null) continue;
      const set = scan.packages.get(dir) ?? new Set<string>();
      set.add(file);
      scan.packages.set(dir, set);
      const grammar = grammarOf(file);
      if (grammar !== null) scan.grammars.add(grammar);
    }
  }
}

function stem(name: string): string {
  let end = name.length;
  for (const mark of ['.', '-', '_']) {
    const at = name.indexOf(mark);
    if (at > 0 && at < end) end = at;
  }
  return name.slice(0, end).toLowerCase();
}

/** The root files of a package that hold its license texts, then its notices, each in name order. */
export function licenseFiles(dir: string): string[] {
  const licenses: string[] = [];
  const notices: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const kind = stem(entry.name);
    if (LICENSE_STEMS.has(kind)) licenses.push(entry.name);
    else if (kind === 'notice') notices.push(entry.name);
  }
  licenses.sort();
  notices.sort();
  return licenses.length === 0 ? [] : [...licenses, ...notices];
}

function withoutOuterParens(text: string): string {
  return text.startsWith('(') && text.endsWith(')') ? text.slice(1, -1).trim() : text;
}

function licenseName(value: unknown): string | null {
  if (typeof value === 'string') return value.trim().length > 0 ? withoutOuterParens(value.trim()) : null;
  if (typeof value === 'object' && value !== null && typeof (value as { type?: unknown }).type === 'string') {
    return licenseName((value as { type: string }).type);
  }
  return null;
}

/** The `license` of a `package.json`: a string, the legacy `{ type }` object, or the legacy `licenses` array. */
export function declaredLicense(pkg: Record<string, unknown>): string | null {
  const direct = licenseName(pkg.license);
  if (direct !== null) return direct;
  if (Array.isArray(pkg.licenses)) {
    const names = pkg.licenses.map(licenseName).filter((name): name is string => name !== null);
    if (names.length === 1) return names[0] ?? null;
    if (names.length > 1) return names.join(' OR ');
  }
  return null;
}

/** An `https:` URL from a `homepage` or `repository` value, or undefined. */
export function cleanLink(value: unknown): string | undefined {
  let text: string;
  if (typeof value === 'string') text = value;
  else if (typeof value === 'object' && value !== null && typeof (value as { url?: unknown }).url === 'string') {
    text = (value as { url: string }).url;
  } else return undefined;
  text = text.trim();
  if (text.startsWith('git+')) text = text.slice('git+'.length);
  for (const [prefix, host] of HOST_PREFIXES) {
    if (text.startsWith(prefix)) text = `${host}${text.slice(prefix.length)}`;
  }
  // npm's `owner/repo` shorthand names a GitHub repository.
  if (!text.includes(':') && !text.startsWith('.') && !text.startsWith('/') && text.split('/').length === 2) {
    text = `https://github.com/${text}`;
  }
  if (text.endsWith('.git')) text = text.slice(0, -'.git'.length);
  if (text.endsWith('/')) text = text.slice(0, -1);
  return isHttpsUrl(text) ? text : undefined;
}

export type LicenseNode =
  | { kind: 'license'; id: string; exception?: string }
  | { kind: 'and' | 'or'; left: LicenseNode; right: LicenseNode };

const OPERATORS = new Set(['AND', 'OR', 'WITH']);

function expressionTokens(text: string): string[] {
  const out: string[] = [];
  let word = '';
  const flush = (): void => {
    if (word.length > 0) out.push(word);
    word = '';
  };
  for (const char of text) {
    if (char === '(' || char === ')') {
      flush();
      out.push(char);
    } else if (char === ' ' || char === '\t' || char === '\n' || char === '\r') flush();
    else word += char;
  }
  flush();
  return out;
}

function isIdChar(char: string): boolean {
  return (
    (char >= 'a' && char <= 'z') ||
    (char >= 'A' && char <= 'Z') ||
    (char >= '0' && char <= '9') ||
    char === '.' ||
    char === '-'
  );
}

/** An SPDX id: letters, digits, `.` and `-`, with an optional `+` at the end; never an operator. */
function isLicenseId(token: string): boolean {
  if (OPERATORS.has(token)) return false;
  const body = token.endsWith('+') ? token.slice(0, -1) : token;
  if (body.length === 0) return false;
  for (const char of body) if (!isIdChar(char)) return false;
  return true;
}

/** The tree of an SPDX license expression (OR binds looser than AND, WITH tightest), or null when it is not one. */
export function parseLicenseExpression(text: string): LicenseNode | null {
  const tokens = expressionTokens(text);
  let at = 0;
  const simple = (): LicenseNode | null => {
    const token = tokens[at];
    if (token === '(') {
      at += 1;
      const inner = anyOf();
      if (inner === null || tokens[at] !== ')') return null;
      at += 1;
      return inner;
    }
    if (token === undefined || !isLicenseId(token)) return null;
    at += 1;
    if (tokens[at] !== 'WITH') return { kind: 'license', id: token };
    const exception = tokens[at + 1];
    if (exception === undefined || !isLicenseId(exception) || exception.endsWith('+')) return null;
    at += 2;
    return { kind: 'license', id: token, exception };
  };
  const joined = (operator: 'AND' | 'OR', part: () => LicenseNode | null): LicenseNode | null => {
    let left = part();
    while (left !== null && tokens[at] === operator) {
      at += 1;
      const right = part();
      left = right === null ? null : { kind: operator === 'AND' ? 'and' : 'or', left, right };
    }
    return left;
  };
  const allOf = (): LicenseNode | null => joined('AND', simple);
  const anyOf = (): LicenseNode | null => joined('OR', allOf);
  const tree = anyOf();
  return tree !== null && at === tokens.length ? tree : null;
}

/**
 * True when the SPDX expression parses and some choice of its OR branches leaves only allowed licenses. A license
 * with an exception is allowed only as the whole `<id> WITH <exception>` string.
 */
export function isAllowed(expression: string, allowed: readonly string[]): boolean {
  const tree = parseLicenseExpression(expression);
  if (tree === null) return false;
  const set = new Set(allowed);
  const holds = (node: LicenseNode): boolean => {
    if (node.kind === 'license') {
      return set.has(node.exception === undefined ? node.id : `${node.id} WITH ${node.exception}`);
    }
    return node.kind === 'or' ? holds(node.left) || holds(node.right) : holds(node.left) && holds(node.right);
  };
  return holds(tree);
}

/** The text with Windows line ends made plain and blank lines cut from both ends. */
export function cleanText(raw: string): string {
  const lines = raw.split('\r\n').join('\n').split('\n');
  let start = 0;
  let end = lines.length;
  while (start < end && (lines[start] ?? '').trim().length === 0) start += 1;
  while (end > start && (lines[end - 1] ?? '').trim().length === 0) end -= 1;
  return lines
    .slice(start, end)
    .map((line) => line.trimEnd())
    .join('\n');
}

function readText(path: string): string | null {
  if (!existsSync(path) || !statSync(path).isFile()) return null;
  const text = cleanText(readFileSync(path, 'utf8'));
  return text.length === 0 ? null : text;
}

function isRuleOf(line: string, mark: string): boolean {
  const trimmed = line.trim();
  if (trimmed.length < 10) return false;
  for (const char of trimmed) if (char !== mark) return false;
  return true;
}

export interface GrammarNotice {
  spdx: string;
  text: string;
}

/**
 * The blocks of `tm-grammars/NOTICE` by grammar name. A block is a `Files:` line naming one or more `.json` files, an
 * `SPDX:` line, a rule of `-`, then the text up to the next rule of `=`.
 */
export function parseGrammarNotice(notice: string): Map<string, GrammarNotice> {
  const out = new Map<string, GrammarNotice>();
  const lines = notice.split('\r\n').join('\n').split('\n');
  let names: string[] = [];
  let spdx = '';
  let body: string[] | null = null;
  const flush = (): void => {
    if (body !== null && names.length > 0) {
      const text = cleanText(body.join('\n'));
      for (const name of names) out.set(name, { spdx, text });
    }
    names = [];
    spdx = '';
    body = null;
  };
  for (const line of lines) {
    if (body !== null) {
      if (isRuleOf(line, '=')) flush();
      else body.push(line);
      continue;
    }
    if (line.startsWith('Files:')) {
      names = line
        .slice('Files:'.length)
        .split(',')
        .map((part) => part.trim())
        .filter((part) => part.endsWith('.json'))
        .map((part) => part.slice(0, -'.json'.length));
    } else if (line.startsWith('SPDX:')) {
      spdx = line.slice('SPDX:'.length).trim();
    } else if (names.length > 0 && isRuleOf(line, '-')) {
      body = [];
    }
  }
  flush();
  return out;
}

interface Draft {
  group: GroupId;
  entry: Omit<LicenseEntry, 'texts'>;
  texts: string[];
}

function readJson(path: string): Record<string, unknown> {
  return JSON.parse(readFileSync(path, 'utf8')) as Record<string, unknown>;
}

function isFontOnly(files: ReadonlySet<string>): boolean {
  if (files.size === 0) return false;
  for (const file of files) if (!FONT_ENDINGS.some((ending) => file.endsWith(ending))) return false;
  return true;
}

function grammarDisplayName(grammarsDir: string, name: string): string {
  const path = join(grammarsDir, 'grammars', `${name}.json`);
  if (!existsSync(path)) return name;
  const display = readJson(path).displayName;
  return typeof display === 'string' && display.length > 0 ? display : name;
}

function compareDrafts(a: Draft, b: Draft): number {
  const left = a.entry.name.toLowerCase();
  const right = b.entry.name.toLowerCase();
  if (left !== right) return left < right ? -1 : 1;
  const leftVersion = a.entry.version ?? '';
  const rightVersion = b.entry.version ?? '';
  if (leftVersion !== rightVersion) return leftVersion < rightVersion ? -1 : 1;
  return 0;
}

function packageDraft(
  dir: string,
  group: GroupId,
  override: PackageOverride | undefined,
  sources: LicenseSources,
  problems: string[],
): Draft {
  const pkg = readJson(join(dir, 'package.json'));
  const name = typeof pkg.name === 'string' ? pkg.name : dir;
  const version = typeof pkg.version === 'string' ? pkg.version : undefined;
  const label = `${name}${version === undefined ? '' : ` ${version}`}`;
  const files = licenseFiles(dir);
  const texts: string[] = [];
  if (files.length > 0) {
    if (override !== undefined) {
      problems.push(`override for ${name} is stale: the package now ships ${files.join(', ')} (${dir})`);
    }
    let hasLicenseText = false;
    for (const file of files) {
      const text = readText(join(dir, file));
      if (text === null) continue;
      texts.push(text);
      if (LICENSE_STEMS.has(stem(file))) hasLicenseText = true;
    }
    if (!hasLicenseText) {
      const empty = files.filter((file) => LICENSE_STEMS.has(stem(file)));
      problems.push(`${label} ships in the app and its license file is empty: ${empty.join(', ')} (${dir})`);
    }
  } else if (override !== undefined) {
    const text = readText(override.text);
    if (text === null) problems.push(`override text for ${name} is missing or empty: ${override.text}`);
    else texts.push(text);
  } else {
    problems.push(`${label} ships in the app and has no license file and no override (${dir})`);
  }

  const declared = declaredLicense(pkg);
  if (override !== undefined && declared !== null && declared !== override.license) {
    problems.push(`override for ${name} says ${override.license}, its package.json says ${declared}`);
  }
  const license = declared ?? override?.license;
  if (license === undefined) problems.push(`${label} has no readable license field and no override`);
  else if (!isAllowed(license, sources.allowed))
    problems.push(`${label} uses ${license}, which is not on the allow list`);

  const entry: Draft['entry'] = { name, license: license ?? 'Unknown' };
  if (version !== undefined) entry.version = version;
  const homepage = cleanLink(pkg.homepage);
  const source = cleanLink(pkg.repository);
  if (homepage !== undefined) entry.homepage = homepage;
  if (source !== undefined && source !== homepage) entry.source = source;
  if (override !== undefined && files.length === 0) entry.note = override.note;
  return { group, entry, texts };
}

/** The license list for what `scan` holds, and every problem found on the way. */
export function collectLicenses(
  scan: BundleScan,
  sources: LicenseSources,
  grammarSources: ReadonlyMap<string, string> = new Map(),
): { data: LicenseData; problems: string[] } {
  const problems: string[] = [];
  const drafts: Draft[] = [];

  if (scan.workerAssets.length > 0 && !scan.workerScanned) {
    problems.push(
      `worker modules were not collected: the bundle holds ${scan.workerAssets.join(', ')} but the worker plugin never ran (add licenses.worker to worker.plugins)`,
    );
  }

  const overrides = new Map(sources.overrides.map((override) => [override.name, override]));
  const shippedNames = new Set<string>();
  const dirs = [...scan.packages.keys()].sort();
  for (const dir of dirs) {
    const name = readJson(join(dir, 'package.json')).name;
    if (typeof name === 'string') shippedNames.add(name);
    const files = scan.packages.get(dir) ?? new Set<string>();
    const group: GroupId = isFontOnly(files) ? 'fonts' : 'interface';
    drafts.push(
      packageDraft(dir, group, typeof name === 'string' ? overrides.get(name) : undefined, sources, problems),
    );
  }
  for (const dir of sources.extraPackages) {
    if (scan.packages.has(dir)) continue;
    const name = readJson(join(dir, 'package.json')).name;
    if (typeof name === 'string') shippedNames.add(name);
    drafts.push(
      packageDraft(dir, 'interface', typeof name === 'string' ? overrides.get(name) : undefined, sources, problems),
    );
  }
  if (scan.bundlerRuntime.size > 0 && !scan.packages.has(sources.bundlerPackage)) {
    const dir = sources.bundlerPackage;
    const name = readJson(join(dir, 'package.json')).name;
    if (typeof name === 'string') shippedNames.add(name);
    const draft = packageDraft(
      dir,
      'interface',
      typeof name === 'string' ? overrides.get(name) : undefined,
      sources,
      problems,
    );
    draft.entry.note = `Bundler code compiled into the app: ${[...scan.bundlerRuntime].sort().join(', ')}.`;
    drafts.push(draft);
  }
  for (const override of sources.overrides) {
    if (!shippedNames.has(override.name))
      problems.push(`override for ${override.name} is stale: it is not in the bundle`);
  }

  const noticePath = join(sources.grammarsDir, 'NOTICE');
  const notices = existsSync(noticePath) ? parseGrammarNotice(readFileSync(noticePath, 'utf8')) : new Map();
  if (scan.grammars.size > 0 && !existsSync(noticePath)) problems.push(`grammar notices are missing: ${noticePath}`);
  const grammarOverrides = new Map(sources.grammarOverrides.map((override) => [override.name, override]));
  for (const grammar of [...scan.grammars].sort()) {
    const notice = notices.get(grammar);
    const override = grammarOverrides.get(grammar);
    if (notice !== undefined && override !== undefined) {
      problems.push(`grammar override for ${grammar} is stale: tm-grammars/NOTICE now has its block`);
    }
    let license: string | undefined;
    let text: string | null = null;
    if (notice !== undefined) {
      license = notice.spdx;
      text = notice.text.length > 0 ? notice.text : null;
      if (text === null) problems.push(`grammar ${grammar}: its tm-grammars/NOTICE block has no text`);
    } else if (override !== undefined) {
      license = override.license;
      text = readText(override.text);
      if (text === null) problems.push(`grammar override text for ${grammar} is missing or empty: ${override.text}`);
    } else {
      problems.push(`grammar ${grammar} has no block in tm-grammars/NOTICE and no override`);
    }
    const reviewed = notice === undefined && override?.licenseReviewed === true;
    if (license !== undefined && !reviewed && !isAllowed(license, sources.allowed)) {
      problems.push(`grammar ${grammar} uses ${license}, which is not on the allow list`);
    }
    const entry: Draft['entry'] = {
      name: `${grammarDisplayName(sources.grammarsDir, grammar)} grammar`,
      license: license ?? 'Unknown',
    };
    const source = grammarSources.get(grammar);
    if (source !== undefined && isHttpsUrl(source)) entry.source = source;
    if (notice === undefined && override?.note !== undefined) entry.note = override.note;
    drafts.push({ group: 'grammars', entry, texts: text === null ? [] : [text] });
  }
  for (const override of sources.grammarOverrides) {
    if (!scan.grammars.has(override.name)) {
      problems.push(`grammar override for ${override.name} is stale: the grammar is not in the bundle`);
    }
  }

  for (const manual of sources.manual) {
    const texts: string[] = [];
    for (const file of manual.files) {
      const text = readText(file);
      if (text === null) problems.push(`${manual.name}: license file is missing or empty: ${file}`);
      else texts.push(text);
    }
    if (manual.files.length === 0 && manual.terms === undefined && manual.file === undefined) {
      problems.push(`${manual.name}: no license text, terms link or notices file`);
    }
    if (manual.licenseReviewed !== true && !isAllowed(manual.license, sources.allowed)) {
      problems.push(`${manual.name} uses ${manual.license}, which is not on the allow list`);
    }
    for (const link of [manual.homepage, manual.source, manual.terms]) {
      if (link !== undefined && !isHttpsUrl(link)) problems.push(`${manual.name}: link is not https: ${link}`);
    }
    const { group, files: _files, licenseReviewed: _reviewed, ...entry } = manual;
    drafts.push({ group, entry, texts });
  }

  const texts: string[] = [];
  const indexOf = new Map<string, number>();
  const groups: LicenseData['groups'] = [];
  for (const id of GROUP_IDS) {
    const members = drafts.filter((draft) => draft.group === id).sort(compareDrafts);
    if (members.length === 0) continue;
    const entries = members.map((draft): LicenseEntry => {
      const indexes = draft.texts.map((text) => {
        const known = indexOf.get(text);
        if (known !== undefined) return known;
        indexOf.set(text, texts.length);
        texts.push(text);
        return texts.length - 1;
      });
      return { ...draft.entry, texts: indexes };
    });
    groups.push({ id, entries });
  }

  return { data: { schema: 1, app: sources.app, groups, texts }, problems };
}

function entryLine(entry: LicenseEntry): string {
  return `${entry.name}${entry.version === undefined ? '' : ` ${entry.version}`} (${entry.license})`;
}

/** The plain-text twin: the preface, then each distinct text under the names that carry it. */
export function noticesText(data: LicenseData, preface: string): string {
  const namesByText = data.texts.map((): string[] => []);
  const textless: string[] = [];
  for (const group of data.groups) {
    for (const entry of group.entries) {
      for (const index of entry.texts) namesByText[index]?.push(entryLine(entry));
      if (entry.texts.length === 0) {
        const lines = [entryLine(entry)];
        if (entry.note !== undefined) lines.push('', entry.note);
        if (entry.file !== undefined) lines.push('', `Notices: ${entry.file}`);
        for (const link of [entry.terms, entry.homepage, entry.source]) if (link !== undefined) lines.push(link);
        textless.push(lines.join('\n'));
      }
    }
  }
  const sections = data.texts.map((text, index) => `${(namesByText[index] ?? []).join('\n')}\n\n${text}`);
  return `${[preface, ...sections, ...textless].join(`\n\n${RULE}\n\n`)}\n`;
}

/** Problems as one error message. */
export function problemReport(problems: readonly string[]): string {
  return `third-party licenses: ${problems.length} problem${problems.length === 1 ? '' : 's'}\n${problems.map((problem) => `  - ${problem}`).join('\n')}`;
}

/** `name -> source URL` of each grammar in `tm-grammars/index.js`. */
async function grammarSourceLinks(grammarsDir: string): Promise<Map<string, string>> {
  const index = join(grammarsDir, 'index.js');
  if (!existsSync(index)) return new Map();
  const module = (await import(pathToFileURL(index).href)) as {
    grammars?: Array<{ name?: unknown; source?: unknown }>;
  };
  const out = new Map<string, string>();
  for (const grammar of module.grammars ?? []) {
    if (typeof grammar.name === 'string' && typeof grammar.source === 'string') out.set(grammar.name, grammar.source);
  }
  return out;
}

/**
 * Two plugins over one scan. The highlighter's worker is bundled by its own build: the main build sees it as one
 * asset, not its modules, so `worker` must be in `worker.plugins` too. `main` writes the files.
 */
export function thirdPartyLicenses(sources: LicenseSources): { main: Plugin; worker: Plugin } {
  let scan = emptyScan();
  let mainRoot = '';
  let workerRoot = '';
  let outDir = '';
  let grammarSources = new Map<string, string>();

  const worker: Plugin = {
    name: 'mlx-node-third-party-licenses-worker',
    configResolved(config) {
      workerRoot = config.root;
    },
    generateBundle(_options, bundle) {
      scan.workerScanned = true;
      addBundle(scan, Object.values(bundle), workerRoot, false);
    },
  };

  const main: Plugin = {
    name: 'mlx-node-third-party-licenses',
    configResolved(config) {
      mainRoot = config.root;
      outDir = resolve(config.root, config.build.outDir);
    },
    async buildStart() {
      scan = emptyScan();
      grammarSources = await grammarSourceLinks(sources.grammarsDir);
    },
    // `generateBundle` does not run in dev: serve the files of the last build, or a 404 the page shows as its error.
    configureServer(server) {
      const served = new Map([
        [`/${LICENSES_FILE}`, 'application/json'],
        [`/${NOTICES_FILE}`, 'text/plain; charset=utf-8'],
      ]);
      server.middlewares.use((request, response, next) => {
        const url = request.url ?? '';
        const end = url.indexOf('?');
        const path = end === -1 ? url : url.slice(0, end);
        const type = served.get(path);
        if (request.method !== 'GET' || type === undefined) {
          next();
          return;
        }
        const file = join(outDir, path.slice(1));
        if (!existsSync(file)) {
          response.statusCode = 404;
          response.end();
          return;
        }
        response.statusCode = 200;
        response.setHeader('Content-Type', type);
        response.end(readFileSync(file));
      });
    },
    generateBundle(_options, bundle) {
      addBundle(scan, Object.values(bundle), mainRoot, true);
      const { data, problems } = collectLicenses(scan, sources, grammarSources);
      if (problems.length > 0) this.error(problemReport(problems));
      this.emitFile({ type: 'asset', fileName: LICENSES_FILE, source: JSON.stringify(data) });
      this.emitFile({ type: 'asset', fileName: NOTICES_FILE, source: noticesText(data, sources.preface) });
    },
  };

  return { main, worker };
}
