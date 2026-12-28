/**
 * The one GraphQL request of a batch: an alias `r{i}` per lookup, every owner, repository, number, commit id and tag a
 * variable (the query text is fixed), and only the fragments the aliases use (GitHub refuses an unused one).
 */

import { isObject, LABELS_MAX, readCommit, readRelease, readThread } from './parse.js';
import type { GhRefParts } from './ref.js';
import type { GhRefResult } from './types.js';

export type GraphLookup = Extract<GhRefParts, { kind: 'number' | 'commit' | 'release' }>;

const THREAD_FRAGMENTS =
  'fragment P on PullRequest { title state isDraft merged mergedAt closedAt createdAt author { __typename login } ' +
  `labels(first: ${LABELS_MAX}) { nodes { name color } } body additions deletions }\n` +
  'fragment I on Issue { title state stateReason createdAt closedAt author { __typename login } ' +
  `labels(first: ${LABELS_MAX}) { nodes { name color } } body }\n`;
const COMMIT_FRAGMENT =
  'fragment C on Commit { message committedDate additions deletions author { name user { login } } }\n';
const RELEASE_FRAGMENT =
  'fragment R on Release { name tagName isDraft isPrerelease isLatest createdAt publishedAt ' +
  'author { __typename login } description }\n';

export interface GraphRequest {
  query: string;
  variables: Record<string, string | number>;
}

export function aliasOf(index: number): string {
  return `r${String(index)}`;
}

export function buildQuery(lookups: readonly GraphLookup[]): GraphRequest {
  const declared: string[] = [];
  const selected: string[] = [];
  const variables: Record<string, string | number> = {};
  let threads = false;
  let commits = false;
  let releases = false;
  lookups.forEach((parts, index) => {
    const n = String(index);
    declared.push(`$o${n}: String!`, `$n${n}: String!`);
    variables[`o${n}`] = parts.owner;
    variables[`n${n}`] = parts.repo;
    const repo = `${aliasOf(index)}: repository(owner: $o${n}, name: $n${n})`;
    if (parts.kind === 'number') {
      threads = true;
      declared.push(`$k${n}: Int!`);
      variables[`k${n}`] = Number(parts.number);
      selected.push(`${repo} { issueOrPullRequest(number: $k${n}) { __typename ...P ...I } }`);
    } else if (parts.kind === 'release') {
      releases = true;
      declared.push(`$t${n}: String!`);
      variables[`t${n}`] = parts.tag;
      selected.push(`${repo} { release(tagName: $t${n}) { __typename ...R } }`);
    } else {
      commits = true;
      declared.push(`$s${n}: String!`);
      variables[`s${n}`] = parts.sha;
      selected.push(`${repo} { object(expression: $s${n}) { __typename ...C } }`);
    }
  });
  const query =
    `query(${declared.join(', ')}) {\n  ${selected.join('\n  ')}\n}\n` +
    (threads ? THREAD_FRAGMENTS : '') +
    (commits ? COMMIT_FRAGMENT : '') +
    (releases ? RELEASE_FRAGMENT : '');
  return { query, variables };
}

/** The field of a lookup's `repository` that holds its node. */
const NODE_FIELD = { number: 'issueOrPullRequest', commit: 'object', release: 'release' } as const;
const READ_NODE = { number: readThread, commit: readCommit, release: readRelease } as const;

const FAILED: GhRefResult = { status: 'failed' };
const MISSING: GhRefResult = { status: 'missing' };

function fromErrorType(type: unknown, resetAt: number | null): GhRefResult {
  if (type === 'NOT_FOUND') return MISSING;
  if (type === 'FORBIDDEN') return { status: 'refused', resetAt: null };
  if (type === 'RATE_LIMITED') return { status: 'refused', resetAt };
  return FAILED;
}

/**
 * The result of each lookup, in order, from an HTTP 200 answer. No `data` fails the whole batch (refused when every
 * error is a rate limit). An error names its alias by `path[0]`; a node that reads wins over an error under it. A
 * commit id or a tag GitHub does not know is a null node with no error.
 */
export function readBatch(body: unknown, lookups: readonly GraphLookup[], resetAt: number | null): GhRefResult[] {
  const errors: unknown[] = isObject(body) && Array.isArray(body.errors) ? body.errors : [];
  if (!isObject(body) || !isObject(body.data)) {
    const limited = errors.length > 0 && errors.every((error) => isObject(error) && error.type === 'RATE_LIMITED');
    return lookups.map(() => (limited ? { status: 'refused', resetAt } : FAILED));
  }
  const data = body.data;
  const byAlias = new Map<string, unknown>();
  for (const error of errors) {
    if (!isObject(error) || !Array.isArray(error.path)) continue;
    const alias: unknown = error.path[0];
    if (typeof alias === 'string' && !byAlias.has(alias)) byAlias.set(alias, error.type);
  }
  return lookups.map((parts, index) => {
    const alias = aliasOf(index);
    const repo = data[alias];
    const node = isObject(repo) ? repo[NODE_FIELD[parts.kind]] : null;
    if (isObject(node)) {
      if (parts.kind === 'commit' && node.__typename !== 'Commit') return MISSING;
      const info = READ_NODE[parts.kind](node);
      return info === null ? FAILED : { status: 'rich', info };
    }
    if (byAlias.has(alias)) return fromErrorType(byAlias.get(alias), resetAt);
    return isObject(repo) ? MISSING : FAILED;
  });
}
