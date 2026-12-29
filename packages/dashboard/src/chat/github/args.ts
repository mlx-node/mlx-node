/**
 * The tools of `mlx_github` and their arguments: strings and numbers only, which small local models write best. The
 * server and the host read a call with the same function, so a call is checked again where it counts. A value that
 * does not fit is answered with the call as it should look, never guessed.
 */

import { isItemNumber, readTarget, targetText } from './names.js';

export const GITHUB_TOOL_NAMES = ['github_inbox', 'github_search', 'github_read', 'github_checks'] as const;
export type GithubToolName = (typeof GITHUB_TOOL_NAMES)[number];

export const DAYS_MAX = 30;
export const SEARCH_ROWS_DEFAULT = 10;
export const SEARCH_ROWS_MAX = 20;
/** GitHub takes 256 characters of search words. */
export const QUERY_MAX = 256;
/** More parts than the longest texts of one issue or pull request make. */
export const PART_MAX = 400;
const ADDRESS_MAX = 500;

/** `item`: an issue or pull request. `repo`: a repository. `target`: one of them, or a branch. */
type AddressType = 'item' | 'repo' | 'target';

interface ArgSpec {
  type: 'text' | 'number' | AddressType;
  description: string;
  /** Characters of a text; the largest value of a number. */
  max: number;
  /** The smallest value of a number. */
  min?: number;
  required?: true;
}

interface ToolSpec {
  description: string;
  /** The arguments of a good call, for the sentence of a refusal. */
  example: string;
  args: Readonly<Record<string, ArgSpec>>;
  /** Other names that can mean only one argument. */
  aliases: Readonly<Record<string, string>>;
  /** The argument an address in several fields (`owner`, `repo`, `issue_number`, `branch`) goes into. */
  address?: string;
}

const count = (max: number, description: string): ArgSpec => ({ type: 'number', min: 1, max, description });
const address = (type: AddressType, description: string): ArgSpec => ({ type, max: ADDRESS_MAX, description });

export const TOOL_SPECS: Readonly<Record<GithubToolName, ToolSpec>> = {
  github_inbox: {
    description:
      'What waits for the user on GitHub: reviews asked of them, their open pull requests, issues assigned to them, and notifications.',
    example: '{}',
    args: { days: count(DAYS_MAX, 'Notifications of the last days too, also read ones. Leave it out for unread ones') },
    aliases: {},
  },
  github_search: {
    description:
      'Find issues and pull requests. Words and GitHub filters work, such as is:open is:pr is:issue label:bug author:name.',
    example: '{"query": "is:open is:issue crash", "repo": "nodejs/node"}',
    args: {
      query: { type: 'text', required: true, max: QUERY_MAX, description: 'Words and filters' },
      repo: address('repo', 'Search only this repository, written owner/repo'),
      max: count(SEARCH_ROWS_MAX, `How many results. Default ${String(SEARCH_ROWS_DEFAULT)}`),
    },
    aliases: { q: 'query', words: 'query', repository: 'repo', limit: 'max', per_page: 'max' },
    address: 'repo',
  },
  github_read: {
    description:
      'Read one issue or pull request: its text and last comments, and for a pull request its reviews and checks.',
    example: '{"ref": "nodejs/node#12"}',
    args: {
      ref: { ...address('item', 'owner/repo#12 or a github.com link'), required: true },
      part: count(PART_MAX, 'The part of a long text'),
    },
    aliases: { url: 'ref', link: 'ref', id: 'ref', target: 'ref', page: 'part' },
    address: 'ref',
  },
  github_checks: {
    description: 'See the checks (CI) of a pull request or a branch, failed ones first.',
    example: '{"target": "nodejs/node#12"}',
    args: {
      target: {
        ...address('target', 'owner/repo#12 (a pull request), owner/repo (its main branch) or owner/repo@branch'),
        required: true,
      },
    },
    aliases: { ref: 'target', url: 'target', link: 'target', id: 'target' },
    address: 'target',
  },
};

/** What a right address looks like, in the sentence of a refusal. */
const ADDRESS_FORMS: Readonly<Record<AddressType, string>> = {
  item: 'owner/repo#12 or https://github.com/owner/repo/pull/12',
  repo: 'owner/repo',
  target: 'owner/repo#12, owner/repo or owner/repo@branch',
};

export type GithubArgs = Record<string, string | number>;
export type ArgsRead = { ok: true; args: GithubArgs } | { ok: false; sentence: string };

export function isGithubTool(name: string): name is GithubToolName {
  return (GITHUB_TOOL_NAMES as readonly string[]).includes(name);
}

/** What small models write for "I leave this out". */
const LEFT_OUT = ['none', 'null', 'n/a', 'undefined', '-'];

/** The value as text: a number or a yes-or-no written as itself; null for anything else. */
function asText(value: unknown): string | null {
  if (typeof value === 'string') return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  return typeof value === 'boolean' ? String(value) : null;
}

/** A field a call left out, in the ways small models write that. */
function given(value: unknown): string | null {
  const text = asText(value);
  return text === null || text === '' || LEFT_OUT.includes(text.toLowerCase()) ? null : text;
}

const OWNER_FIELDS = ['owner', 'org'];
const REPO_FIELDS = ['repo', 'repository', 'repo_name'];
const NUMBER_FIELDS = [
  'number',
  'issue_number',
  'issueNumber',
  'pull_number',
  'pullNumber',
  'pr_number',
  'issue',
  'pull',
  'pull_request',
  'pr',
];
const BRANCH_FIELDS = ['branch', 'ref'];

/** The first of `names` that has a value, taken out of the call. A second value stays, and is refused as a wrong name. */
function take(call: Record<string, unknown>, names: readonly string[]): string | null {
  let found: string | null = null;
  for (const name of names) {
    if (!Object.hasOwn(call, name)) continue;
    const value = given(call[name]);
    if (value !== null && found !== null) continue;
    delete call[name];
    found ??= value;
  }
  return found;
}

function withoutHash(number: string): string {
  return number.startsWith('#') ? number.slice(1) : number;
}

/**
 * The call with an address in several fields (`{"owner": "o", "repo": "r", "issue_number": 12}`, as other GitHub tools
 * take it) as the one argument of this tool. A call that has that argument already stays as it is.
 */
function joined({ address: into, args, aliases }: ToolSpec, raw: Record<string, unknown>): Record<string, unknown> {
  if (into === undefined) return raw;
  const { type } = args[into]!;
  const call = { ...raw };
  const repo = take(call, REPO_FIELDS);
  let number = type === 'repo' ? null : take(call, NUMBER_FIELDS);
  if (repo === null && number === null) return raw;
  const owner = repo === null ? null : take(call, OWNER_FIELDS);
  const branch = repo === null || type !== 'target' ? null : take(call, BRANCH_FIELDS);
  if (type !== 'repo') {
    const own = take(call, [into, ...Object.keys(aliases).filter((name) => aliases[name] === into)]);
    if (own !== null && (repo === null || number !== null || !isItemNumber(withoutHash(own)))) return raw;
    number ??= own;
  }
  const base = owner === null || repo === null || repo.includes('/') ? repo : `${owner}/${repo}`;
  if (base === null) call[into] = number;
  else if (number !== null) call[into] = `${base}#${withoutHash(number)}`;
  else call[into] = branch === null ? base : `${base}@${branch}`;
  return call;
}

/** The argument a name of a call means: its own, or the one of an alias that the call does not have as well. */
function argName({ args, aliases }: ToolSpec, name: string, call: object): string | null {
  if (Object.hasOwn(args, name)) return name;
  const other = Object.hasOwn(aliases, name) ? aliases[name]! : null;
  return other === null || Object.hasOwn(call, other) ? null : other;
}

/** A name can be a sentence of a page: only one that looks like an argument is repeated to the model. */
function isPlainName(name: string): boolean {
  if (name.length > 24) return false;
  for (const char of name.toLowerCase()) if (char !== '_' && !(char >= 'a' && char <= 'z')) return false;
  return true;
}

function listed(words: readonly string[]): string {
  return words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} or ${words[words.length - 1]!}`;
}

/** What is wrong with a call, and how a good one looks. */
export function callAgain(tool: GithubToolName, what: string): string {
  return `${what} Call ${tool} again, for example with ${TOOL_SPECS[tool].example}`;
}

/** An address in its one form, or what is wrong with it. */
function readAddress(type: AddressType, text: string): { value: string } | { wrong: string } {
  const read = readTarget(text);
  const form = `Write ${ADDRESS_FORMS[type]}.`;
  if (read === 'other-host') return { wrong: `Only github.com works here. ${form}` };
  if (read === 'example') return { wrong: 'Write the real names in place of owner and repo.' };
  if (read === null) return { wrong: `That does not name anything on GitHub. ${form}` };
  if (type === 'item' && read.kind !== 'item') return { wrong: `The number is missing. ${form}` };
  if (type === 'repo') return { value: `${read.owner}/${read.repo}` };
  return { value: targetText(read) };
}

/** The arguments of a call as the tool takes them, or a refusal that shows the right call. */
export function readArgs(tool: GithubToolName, raw: unknown): ArgsRead {
  const spec = TOOL_SPECS[tool];
  const refuse = (what: string): ArgsRead => ({ ok: false, sentence: callAgain(tool, what) });
  if (raw !== undefined && raw !== null && (typeof raw !== 'object' || Array.isArray(raw))) {
    return refuse('The input must be one object.');
  }
  const args: GithubArgs = {};
  const call = joined(spec, (raw ?? {}) as Record<string, unknown>);
  for (const [key, value] of Object.entries(call)) {
    const name = argName(spec, key, call);
    if (name === null) {
      const what = isPlainName(key) ? `There is no "${key}".` : 'There is a wrong name.';
      return refuse(`${what} It takes ${listed(Object.keys(spec.args))}.`);
    }
    const arg = spec.args[name]!;
    if (value === null || value === undefined) continue;
    if (asText(value) === null) return refuse(`"${name}" must be ${arg.type === 'number' ? 'a number' : 'text'}.`);
    const text = given(value);
    if (text === null) continue;
    if (arg.type === 'number') {
      const n = Number(text);
      if (!Number.isFinite(n)) return refuse(`"${name}" must be a number.`);
      // A 0 in a field that starts at 1 is a field the model filled for form's sake.
      if (Math.round(n) >= (arg.min ?? 0)) args[name] = Math.min(arg.max, Math.round(n));
    } else if (text.length > arg.max) {
      return refuse(`"${name}" can have ${String(arg.max)} characters. Make it shorter.`);
    } else if (arg.type === 'text') {
      args[name] = text;
    } else {
      const read = readAddress(arg.type, text);
      if ('wrong' in read) return refuse(read.wrong);
      args[name] = read.value;
    }
  }
  for (const [name, arg] of Object.entries(spec.args)) {
    if (arg.required === true && args[name] === undefined) return refuse(`"${name}" is missing.`);
  }
  return { ok: true, args };
}

function schemaOf(spec: ToolSpec): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  for (const [name, arg] of Object.entries(spec.args)) {
    properties[name] =
      arg.type === 'number'
        ? { type: 'integer', minimum: arg.min ?? 0, maximum: arg.max, description: arg.description }
        : { type: 'string', maxLength: arg.max, description: arg.description };
  }
  return {
    type: 'object',
    additionalProperties: false,
    required: Object.keys(spec.args).filter((name) => spec.args[name]!.required === true),
    properties,
  };
}

/** The `tools/list` entries. */
export function toolDefinitions(): Array<Record<string, unknown>> {
  return GITHUB_TOOL_NAMES.map((name) => ({
    name,
    description: TOOL_SPECS[name].description,
    inputSchema: schemaOf(TOOL_SPECS[name]),
  }));
}
