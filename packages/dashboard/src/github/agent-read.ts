/**
 * Readers of GitHub's answers for the tools of `mlx_github`. Every field is checked by hand, and every word another
 * person wrote loses its hidden and direction characters, as web text does (`chat/web/normalize.ts`). The one-line
 * cleaners of `parse.ts` keep those characters: they are for the page, which shows a text and follows nothing in it.
 */

import { isItemNumber, isOwnerName, isRepoName, type GithubTarget } from '../chat/github/names.js';
import type {
  GithubBlock,
  GithubCheck,
  GithubChecks,
  GithubChecksState,
  GithubCheckState,
  GithubCounts,
  GithubErrorCode,
  GithubInbox,
  GithubItem,
  GithubItemState,
  GithubNotification,
  GithubReview,
  GithubReviewState,
  GithubRow,
  GithubSection,
} from '../chat/github/result-text.js';
import { capChars, cleanText, collapseBlankLines, oneLineField } from '../chat/web/normalize.js';
import {
  CHECK_PAGES_MAX,
  CHECK_PAGES_MS,
  checksRequest,
  inboxRequest,
  itemRequest,
  notificationsRequest,
  searchRequest,
} from './agent-queries.js';
import { cleanLogin, cleanTime, isObject, LABEL_MAX, TITLE_MAX } from './parse.js';
import type { GhReply, GhRequest } from './service.js';

const NAME_MAX = 120;
const ABOUT_MAX = 200;
const LINK_MAX = 500;
const REASON_MAX = 40;
const COMMIT_CHARS = 7;

export type GhAsk = (request: GhRequest, signal: AbortSignal) => Promise<GhReply>;

/** Why there is no answer. `resetAt`: when a rate limit ends, when GitHub says so. */
export interface GhRefusal {
  ok: false;
  code: GithubErrorCode;
  resetAt: number | null;
}

/** `hidden`: a row the answer was made from is in a private repository, or in one GitHub said nothing of. */
export type GhRead<T> = { ok: true; value: T; hidden: boolean } | GhRefusal;

type Fields = Record<string, unknown>;

const refusal = (code: GithubErrorCode, resetAt: number | null = null): GhRefusal => ({ ok: false, code, resetAt });

/** One line without hidden characters, or null when nothing is left. */
function lineOf(value: unknown, max: number): string | null {
  if (typeof value !== 'string') return null;
  const line = capChars(oneLineField(value), max).trimEnd();
  return line === '' ? null : line;
}

function textOf(value: unknown): string {
  return typeof value === 'string' ? collapseBlankLines(cleanText(value)).trim() : '';
}

function countOf(value: unknown): number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : 0;
}

const two = (value: number): string => String(value).padStart(2, '0');

/** `YYYY-MM-DDTHH:MM` in the zone of this computer. */
export function localMinute(at: number): string {
  const d = new Date(at);
  const day = `${String(d.getFullYear())}-${two(d.getMonth() + 1)}-${two(d.getDate())}`;
  return `${day}T${two(d.getHours())}:${two(d.getMinutes())}`;
}

function minuteOf(value: unknown): string | null {
  const at = cleanTime(value);
  return at === null ? null : localMinute(at);
}

/** GraphQL names an app without the `[bot]` its login has everywhere else. */
function authorOf(value: unknown): string | null {
  if (!isObject(value)) return null;
  const login = cleanLogin(value.login);
  return login !== null && value.__typename === 'Bot' && !login.endsWith('[bot]') ? `${login}[bot]` : login;
}

function nodesOf(value: unknown): Fields[] {
  return isObject(value) && Array.isArray(value.nodes) ? (value.nodes as unknown[]).filter(isObject) : [];
}

/** `owner/repo` when it reads as one, and whether it is private. Only a plain `false` makes it public. */
function repositoryOf(name: unknown, isPrivate: unknown): { name: string; hidden: boolean } | null {
  if (typeof name !== 'string') return null;
  const slash = name.indexOf('/');
  if (slash === -1 || !isOwnerName(name.slice(0, slash)) || !isRepoName(name.slice(slash + 1))) return null;
  return { name, hidden: isPrivate !== false };
}

// ---- The words of a closed set ------------------------------------------------------------------------------------

function pullState(node: Fields): GithubItemState | null {
  if (node.state === 'OPEN') return node.isDraft === true ? 'draft' : 'open';
  return node.state === 'MERGED' ? 'merged' : node.state === 'CLOSED' ? 'closed' : null;
}

function issueState(node: Fields): GithubItemState | null {
  if (node.issueState === 'OPEN') return 'open';
  if (node.issueState !== 'CLOSED') return null;
  return node.stateReason === 'NOT_PLANNED' || node.stateReason === 'DUPLICATE' ? 'not-planned' : 'completed';
}

function reviewOf(value: unknown): GithubReview | null {
  if (value === 'APPROVED') return 'approved';
  if (value === 'CHANGES_REQUESTED') return 'changes-requested';
  return value === 'REVIEW_REQUIRED' ? 'review-needed' : null;
}

const REVIEW_STATES: Readonly<Record<string, GithubReviewState>> = {
  APPROVED: 'approved',
  CHANGES_REQUESTED: 'changes-requested',
  COMMENTED: 'commented',
  DISMISSED: 'dismissed',
};

/** The `StatusState` of a commit status, or of all checks of a commit together. */
function statusState(value: unknown): Exclude<GithubCheckState, 'skipped'> | null {
  if (value === 'SUCCESS') return 'passed';
  if (value === 'FAILURE' || value === 'ERROR') return 'failed';
  return value === 'PENDING' || value === 'EXPECTED' ? 'running' : null;
}

/** What a finished check run ended with. */
const CONCLUSIONS: Readonly<Record<string, GithubCheckState>> = {
  SUCCESS: 'passed',
  FAILURE: 'failed',
  TIMED_OUT: 'failed',
  STARTUP_FAILURE: 'failed',
  ACTION_REQUIRED: 'failed',
  CANCELLED: 'failed',
  NEUTRAL: 'skipped',
  SKIPPED: 'skipped',
  STALE: 'skipped',
};

/** Of a check run by its conclusion or, in the counts, by its `CheckRunState`. One that has not ended is running. */
function runState(value: unknown): GithubCheckState {
  return typeof value === 'string' && Object.hasOwn(CONCLUSIONS, value) ? CONCLUSIONS[value]! : 'running';
}

// ---- The answer of a request --------------------------------------------------------------------------------------

/** GitHub names a secondary limit in its message alone when it sends no time to wait. */
function saysRateLimit(body: unknown): boolean {
  return isObject(body) && typeof body.message === 'string' && body.message.toLowerCase().includes('rate limit');
}

function refusalOf(reply: GhReply): GhRefusal | null {
  if (reply.kind === 'failed') return refusal('failed');
  if (reply.kind === 'unsigned') return refusal(reply.auth === 'error' ? 'failed' : 'signed-out');
  if (reply.status === 200) return null;
  if (reply.status === 429 || (reply.status === 403 && (reply.resetAt !== null || saysRateLimit(reply.body)))) {
    return refusal('rate-limited', reply.resetAt);
  }
  if (reply.status === 403) return refusal('no-access');
  return refusal(reply.status === 404 ? 'not-found' : 'failed');
}

/** The way to a part of `data`: field names as the query writes them, and places in a list. */
type Path = readonly (string | number)[];

/**
 * Why GitHub kept back the part at `path`, for a part that is null; null when no error is about it. Null alone is an
 * answer ("there are no checks"), null with an error is none: to mix them up tells the user that nothing failed.
 */
type KeptBack = (path: Path) => GhRefusal | null;

/**
 * An error names the field that failed, and GraphQL then clears the nearest part around it that may be null: so an
 * error is about each part on its way. One that names no field can be about any part.
 */
function isAbout(error: Fields, path: Path): boolean {
  const named: unknown[] = Array.isArray(error.path) ? error.path : [];
  return path.every((step, index) => index >= named.length || named[index] === step);
}

interface GraphData {
  ok: true;
  data: Fields;
  /** For a part the whole answer hangs on: the first error with a type. */
  fault: GhRefusal;
  keptBack: KeptBack;
}

/** The `data` of a GraphQL answer. An answer may hold data and errors. */
async function askGraph(ask: GhAsk, request: GhRequest, signal: AbortSignal): Promise<GraphData | GhRefusal> {
  const reply = await ask(request, signal);
  const refused = refusalOf(reply);
  if (refused !== null) return refused;
  if (reply.kind !== 'answer' || !isObject(reply.body)) return refusal('failed');
  const { data, errors: given } = reply.body;
  const errors = (Array.isArray(given) ? (given as unknown[]) : []).filter(isObject);
  const why = (error: Fields | undefined): GhRefusal => {
    const type = typeof error?.type === 'string' ? error.type : '';
    // GitHub writes both RATE_LIMIT and RATE_LIMITED.
    if (type.startsWith('RATE_LIMIT')) return refusal('rate-limited', reply.resetAt);
    if (type === 'NOT_FOUND') return refusal('not-found');
    return refusal(type === 'FORBIDDEN' ? 'no-access' : 'failed');
  };
  const fault = why(errors.find((error) => typeof error.type === 'string'));
  if (!isObject(data)) return fault;
  const keptBack: KeptBack = (path) => {
    const error = errors.find((item) => isAbout(item, path));
    return error === undefined ? null : why(error);
  };
  return { ok: true, data, fault, keptBack };
}

// ---- Lists -------------------------------------------------------------------------------------------------------

/** `path`: of this row in the answer. */
function readRow(node: Fields, path: Path, keptBack: KeptBack): GithubRow | null {
  const repository = isObject(node.repository) ? node.repository : {};
  const repo = repositoryOf(repository.nameWithOwner, repository.isPrivate);
  const number = String(node.number);
  const pull = node.__typename === 'PullRequest';
  const state = pull ? pullState(node) : node.__typename === 'Issue' ? issueState(node) : null;
  if (repo === null || state === null || !isItemNumber(number)) return null;
  let checks: GithubRow['checks'] = null;
  if (pull && isObject(node.statusCheckRollup)) checks = statusState(node.statusCheckRollup.state);
  else if (pull && keptBack([...path, 'statusCheckRollup']) !== null) checks = 'not-available';
  return {
    ref: `${repo.name}#${number}`,
    type: pull ? 'pull' : 'issue',
    state,
    private: repo.hidden,
    by: authorOf(node.author),
    updated: minuteOf(node.updatedAt),
    review: pull ? reviewOf(node.reviewDecision) : null,
    checks,
    title: lineOf(node.title, TITLE_MAX) ?? '(no title)',
  };
}

/** The search the query calls `name`. */
function readSearch({ data, keptBack }: GraphData, name: string): GithubSection<GithubRow> | null {
  const value = data[name];
  if (!isObject(value) || !Array.isArray(value.nodes)) return null;
  const rows = (value.nodes as unknown[])
    .map((node, index) => (isObject(node) ? readRow(node, [name, 'nodes', index], keptBack) : null))
    .filter((row) => row !== null);
  return { total: Math.max(rows.length, countOf(value.issueCount)), rows };
}

const SUBJECT_TYPES: Readonly<Record<string, string>> = {
  PullRequest: 'pull',
  Issue: 'issue',
  Release: 'release',
  Discussion: 'discussion',
  Commit: 'commit',
  CheckSuite: 'checks',
  WorkflowRun: 'checks',
  RepositoryVulnerabilityAlert: 'alert',
  RepositoryDependabotAlertsThread: 'alert',
};

/** The number at the end of `https://api.github.com/repos/o/r/issues/12` or `…/pulls/12`. */
function subjectNumber(url: unknown): string | null {
  if (typeof url !== 'string') return null;
  const parts = url.split('/');
  const number = parts.pop() ?? '';
  const kind = parts.pop();
  return (kind === 'issues' || kind === 'pulls') && isItemNumber(number) ? number : null;
}

/** GitHub's word of why, such as `review_requested`, with hyphens. */
function reasonOf(value: unknown): string {
  if (typeof value !== 'string' || value === '' || value.length > REASON_MAX) return 'other';
  for (const char of value) if (char !== '_' && !(char >= 'a' && char <= 'z')) return 'other';
  return value.replaceAll('_', '-');
}

function readNotification(item: unknown): GithubNotification | null {
  if (!isObject(item) || !isObject(item.repository) || !isObject(item.subject)) return null;
  const repo = repositoryOf(item.repository.full_name, item.repository.private);
  if (repo === null) return null;
  const { subject } = item;
  const type =
    typeof subject.type === 'string' && Object.hasOwn(SUBJECT_TYPES, subject.type)
      ? SUBJECT_TYPES[subject.type]!
      : 'other';
  const number = subjectNumber(subject.url);
  return {
    ref: number === null ? repo.name : `${repo.name}#${number}`,
    type,
    // A security alert of a public repository is for its maintainers alone, and an unknown type can be one.
    private: repo.hidden || type === 'alert' || type === 'other',
    reason: reasonOf(item.reason),
    unread: item.unread === true,
    updated: minuteOf(item.updated_at),
    title: lineOf(subject.title, TITLE_MAX) ?? '(no title)',
  };
}

function isHidden(section: GithubSection<{ private: boolean }> | null): boolean {
  return section !== null && section.rows.some((row) => row.private);
}

/**
 * Three searches and the notifications. A sign-in that lacks the right to read notifications (403, 404), or one that
 * fails to load them, loses only that part.
 */
export async function readInbox(
  ask: GhAsk,
  days: number | null,
  now: number,
  signal: AbortSignal,
): Promise<GhRead<GithubInbox>> {
  const [searches, bell] = await Promise.all([
    askGraph(ask, inboxRequest(), signal),
    ask(notificationsRequest(days, now), signal),
  ]);
  if (!searches.ok) return searches;
  const reviews = readSearch(searches, 'reviews');
  const pulls = readSearch(searches, 'pulls');
  const issues = readSearch(searches, 'issues');
  if (reviews === null && pulls === null && issues === null) return searches.fault;
  let notifications: GithubInbox['notifications'] = null;
  if (bell.kind === 'answer' && bell.status === 200 && Array.isArray(bell.body)) {
    const rows = (bell.body as unknown[]).map(readNotification).filter((row) => row !== null);
    notifications = { total: rows.length, rows };
  }
  const value = { reviews, pulls, issues, notifications };
  return { ok: true, value, hidden: Object.values(value).some(isHidden) };
}

export async function readFound(
  ask: GhAsk,
  search: { query: string; repo: string | null; max: number },
  signal: AbortSignal,
): Promise<GhRead<GithubSection<GithubRow>>> {
  const answer = await askGraph(ask, searchRequest(search.query, search.repo, search.max), signal);
  if (!answer.ok) return answer;
  const value = readSearch(answer, 'found');
  return value === null ? answer.fault : { ok: true, value, hidden: isHidden(value) };
}

// ---- Checks ------------------------------------------------------------------------------------------------------

const NO_COUNTS: GithubCounts = { failed: 0, running: 0, passed: 0, skipped: 0 };
const ORDER: readonly GithubCheckState[] = ['failed', 'running', 'passed', 'skipped'];
const CHECKS_OF_ITEM: Path = ['repository', 'issueOrPullRequest', 'statusCheckRollup'];
const CHECKS_OF_BRANCH: Path = ['repository', 'branch', 'target', 'statusCheckRollup'];

/** Words for a check run that failed in another way than with an error. */
const FAILED_HOW: Readonly<Record<string, string>> = {
  TIMED_OUT: 'timed out',
  STARTUP_FAILURE: 'could not start',
  ACTION_REQUIRED: 'waits for an action of a person',
  CANCELLED: 'cancelled',
};

function linkOf(value: unknown): string | null {
  const link = typeof value === 'string' ? oneLineField(value) : '';
  return link.startsWith('https://') && link.length <= LINK_MAX && !link.includes(' ') ? link : null;
}

/** A check, and what tells it from another run of the same one. */
function readCheck(node: Fields): { check: GithubCheck; key: string; startedAt: number } | null {
  if (node.__typename === 'StatusContext') {
    const name = lineOf(node.context, NAME_MAX);
    const state = statusState(node.state);
    if (name === null || state === null) return null;
    const failed = state === 'failed';
    return {
      check: {
        state,
        name,
        about: failed ? lineOf(node.description, ABOUT_MAX) : null,
        link: failed ? linkOf(node.targetUrl) : null,
      },
      key: `status ${name}`,
      startedAt: cleanTime(node.createdAt) ?? 0,
    };
  }
  const own = node.__typename === 'CheckRun' ? lineOf(node.name, NAME_MAX) : null;
  if (own === null) return null;
  const suite = isObject(node.checkSuite) ? node.checkSuite : {};
  const run = isObject(suite.workflowRun) ? suite.workflowRun : {};
  const workflow = isObject(run.workflow) ? lineOf(run.workflow.name, NAME_MAX) : null;
  // Two apps or two workflow files can have checks of one name.
  const from = [suite.app, run.workflow].map((of) => (isObject(of) ? countOf(of.databaseId) : 0)).join(' ');
  const state = node.status === 'COMPLETED' ? runState(node.conclusion) : 'running';
  const how = typeof node.conclusion === 'string' ? node.conclusion : '';
  const failed = state === 'failed';
  return {
    check: {
      state,
      name: workflow === null ? own : `${workflow} / ${own}`,
      about: failed ? (lineOf(node.title, ABOUT_MAX) ?? FAILED_HOW[how] ?? null) : null,
      link: failed ? linkOf(node.detailsUrl) : null,
    },
    key: `run ${from} ${typeof run.event === 'string' ? run.event : ''} ${workflow ?? ''} / ${own}`,
    // A run that waits has no start yet, and it is the newest one.
    startedAt: cleanTime(node.startedAt) ?? (state === 'running' ? Infinity : 0),
  };
}

/** One answer with checks of a commit. */
interface CheckPage {
  ok: true;
  nodes: Fields[];
  /** What GitHub counts for the whole commit, a check that ran again once per run. */
  total: number;
  all: GithubCounts;
  /** The cursor of the next page; null when this is the last one. */
  next: string | null;
}

/** GitHub's own counts of all checks. */
function readAll(contexts: Fields): GithubCounts {
  const counts = { ...NO_COUNTS };
  const add = (list: unknown, stateOf: (state: unknown) => GithubCheckState | null): void => {
    for (const item of Array.isArray(list) ? (list as unknown[]) : []) {
      const state = isObject(item) ? stateOf(item.state) : null;
      if (state !== null) counts[state] += countOf((item as Fields).count);
    }
  };
  add(contexts.checkRunCountsByState, runState);
  add(contexts.statusContextCountsByState, statusState);
  return counts;
}

/**
 * The checks at `path`, or why GitHub kept back any of them: a sign-in may see the commit statuses and not the check
 * runs, and then the ones it sees say nothing about the commit.
 */
function readPage(rollup: unknown, path: Path, keptBack: KeptBack): CheckPage | GhRefusal {
  const none: CheckPage = { ok: true, nodes: [], total: 0, all: NO_COUNTS, next: null };
  if (!isObject(rollup)) return keptBack(path) ?? none;
  const inside = [...path, 'contexts'];
  const { contexts } = rollup;
  if (!isObject(contexts)) return keptBack(inside) ?? none;
  if (!Array.isArray(contexts.nodes)) return keptBack([...inside, 'nodes']) ?? none;
  for (const [index, node] of (contexts.nodes as unknown[]).entries()) {
    const refused = isObject(node) ? null : keptBack([...inside, 'nodes', index]);
    if (refused !== null) return refused;
  }
  const info = isObject(contexts.pageInfo) ? contexts.pageInfo : {};
  return {
    ok: true,
    nodes: nodesOf(contexts),
    total: countOf(contexts.totalCount),
    all: readAll(contexts),
    next: info.hasNextPage === true && typeof info.endCursor === 'string' ? info.endCursor : null,
  };
}

/**
 * The checks of a commit, failed ones first. GitHub lists a check that ran again once per run: the last one counts.
 * `counts` has the ones on no page too; `short`: one of those failed or is running.
 */
function readRollup(pages: readonly CheckPage[]): { rows: GithubCheck[]; counts: GithubCounts; short: boolean } {
  const nodes = pages.flatMap((page) => page.nodes);
  const newest = new Map<string, { check: GithubCheck; startedAt: number }>();
  const seen = { ...NO_COUNTS };
  for (const node of nodes) {
    const read = readCheck(node);
    if (read === null) continue;
    seen[read.check.state] += 1;
    const before = newest.get(read.key);
    if (before === undefined || read.startedAt >= before.startedAt) newest.set(read.key, read);
  }
  const rows = [...newest.values()].map(({ check }) => check);
  rows.sort((a, b) => ORDER.indexOf(a.state) - ORDER.indexOf(b.state));
  const counts = { ...NO_COUNTS };
  for (const row of rows) counts[row.state] += 1;
  const { total, all } = pages[pages.length - 1]!;
  if (total <= nodes.length) return { rows, counts, short: false };
  for (const state of ORDER) counts[state] += Math.max(0, all[state] - seen[state]);
  return { rows, counts, short: all.failed > seen.failed || all.running > seen.running };
}

function stateOf(counts: GithubCounts): GithubChecksState {
  if (counts.failed > 0) return 'failed';
  if (counts.running > 0) return 'running';
  return counts.passed + counts.skipped > 0 ? 'passed' : 'none';
}

interface CheckedCommit {
  /** `owner/repo#12` or `owner/repo@branch`. */
  name: string;
  hidden: boolean;
  title: unknown;
  commit: unknown;
  page: CheckPage;
}

/** `wrong`: the target is there but has no checks of its own, or is not there; the sentence says what to change. */
type Wrong = { wrong: string };

/** The checks of `target` after the cursor `after`, or the first ones. */
async function askChecks(
  ask: GhAsk,
  target: GithubTarget,
  after: string | null,
  signal: AbortSignal,
): Promise<{ ok: true; value: CheckedCommit | Wrong } | GhRefusal> {
  const answer = await askGraph(ask, checksRequest(target, after), signal);
  if (!answer.ok) return answer;
  const { data, fault, keptBack } = answer;
  const repository = isObject(data.repository) ? data.repository : {};
  const repo = repositoryOf(repository.nameWithOwner, repository.isPrivate);
  if (repo === null) return fault;
  const { hidden } = repo;
  if (target.kind === 'item') {
    const item = repository.issueOrPullRequest;
    if (!isObject(item)) return fault;
    if (item.__typename !== 'PullRequest') {
      return { ok: true, value: { wrong: 'That is an issue, and an issue has no checks.' } };
    }
    const page = readPage(item.statusCheckRollup, CHECKS_OF_ITEM, keptBack);
    if (!page.ok) return page;
    const name = `${repo.name}#${String(target.number)}`;
    return { ok: true, value: { name, hidden, title: item.title, commit: item.headRefOid, page } };
  }
  const { branch } = repository;
  if (!isObject(branch) || !isObject(branch.target)) {
    const refused = keptBack(['repository', 'branch']);
    if (refused !== null) return refused;
    const wrong =
      target.kind === 'branch' ? 'The repository has no branch with that name.' : 'The repository is empty.';
    return { ok: true, value: { wrong } };
  }
  const branchName = lineOf(branch.name, TITLE_MAX);
  if (branchName === null) return refusal('failed');
  const { statusCheckRollup, messageHeadline: title, oid: commit } = branch.target;
  const page = readPage(statusCheckRollup, CHECKS_OF_BRANCH, keptBack);
  if (!page.ok) return page;
  return { ok: true, value: { name: `${repo.name}@${branchName}`, hidden, title, commit, page } };
}

/** Reads on while a failed or a running check is on a later page: "failed ones first" is wrong without them. */
export async function readChecks(
  ask: GhAsk,
  target: GithubTarget,
  signal: AbortSignal,
): Promise<GhRead<GithubChecks | Wrong>> {
  const late = AbortSignal.timeout(CHECK_PAGES_MS);
  const first = await askChecks(ask, target, null, signal);
  if (!first.ok) return first;
  if ('wrong' in first.value) return { ok: true, value: first.value, hidden: false };
  const { name, hidden, title, commit, page } = first.value;
  const pages = [page];
  let read = readRollup(pages);
  while (read.short && pages.length < CHECK_PAGES_MAX && !late.aborted) {
    const { next } = pages[pages.length - 1]!;
    if (next === null) break;
    const more = await askChecks(ask, target, next, AbortSignal.any([signal, late]));
    // A page that does not come takes nothing from the ones before, and after a push it is of another commit.
    if (!more.ok || 'wrong' in more.value || more.value.commit !== commit) break;
    pages.push(more.value.page);
    read = readRollup(pages);
  }
  const value: GithubChecks = {
    target: name,
    state: stateOf(read.counts),
    private: hidden,
    counts: read.counts,
    title: lineOf(title, TITLE_MAX) ?? '(no title)',
    commit: lineOf(commit, COMMIT_CHARS),
    rows: read.rows,
  };
  return { ok: true, value, hidden };
}

// ---- One item ----------------------------------------------------------------------------------------------------

function readReviews(value: unknown): GithubBlock[] {
  const blocks: GithubBlock[] = [];
  for (const node of nodesOf(value)) {
    const state =
      typeof node.state === 'string' && Object.hasOwn(REVIEW_STATES, node.state) ? REVIEW_STATES[node.state]! : null;
    const text = textOf(node.bodyText);
    // A comment on a line of code is a review with no text of its own.
    if (state === null || node.isMinimized === true || (state === 'commented' && text === '')) continue;
    blocks.push({
      kind: 'review',
      by: authorOf(node.author),
      at: minuteOf(node.submittedAt),
      state,
      continued: false,
      text,
    });
  }
  return blocks;
}

/** The comments GitHub does not hide (spam, off-topic, outdated). */
function readComments(value: unknown): GithubBlock[] {
  return nodesOf(value)
    .filter((node) => node.isMinimized !== true)
    .map((node) => ({
      kind: 'comment',
      by: authorOf(node.author),
      at: minuteOf(node.createdAt),
      state: null,
      continued: false,
      text: textOf(node.bodyText),
    }));
}

/** The whole item: its texts are cut into parts by the caller. */
export async function readItem(
  ask: GhAsk,
  target: Extract<GithubTarget, { kind: 'item' }>,
  signal: AbortSignal,
): Promise<GhRead<GithubItem>> {
  const answer = await askGraph(ask, itemRequest(target), signal);
  if (!answer.ok) return answer;
  const repository = isObject(answer.data.repository) ? answer.data.repository : {};
  const repo = repositoryOf(repository.nameWithOwner, repository.isPrivate);
  const node = repository.issueOrPullRequest;
  if (repo === null || !isObject(node)) return answer.fault;
  const pull = node.__typename === 'PullRequest';
  const state = pull ? pullState(node) : node.__typename === 'Issue' ? issueState(node) : null;
  if (state === null) return refusal('failed');
  const checks = readPage(node.statusCheckRollup, CHECKS_OF_ITEM, answer.keptBack);
  const text = textOf(node.bodyText);
  const open = state === 'open' || state === 'draft';
  const merge =
    node.mergeable === 'MERGEABLE' ? 'possible' : node.mergeable === 'CONFLICTING' ? 'conflicts' : 'unknown';
  const value: GithubItem = {
    ref: `${repo.name}#${String(target.number)}`,
    type: pull ? 'pull' : 'issue',
    state,
    private: repo.hidden,
    part: 1,
    parts: 1,
    title: lineOf(node.title, TITLE_MAX) ?? '(no title)',
    link: `https://github.com/${repo.name}/${pull ? 'pull' : 'issues'}/${String(target.number)}`,
    by: authorOf(node.author),
    opened: minuteOf(node.createdAt),
    updated: minuteOf(node.updatedAt),
    labels: nodesOf(node.labels)
      .map((label) => lineOf(label.name, LABEL_MAX))
      .filter((label) => label !== null),
    pull: pull
      ? {
          additions: countOf(node.additions),
          deletions: countOf(node.deletions),
          files: countOf(node.changedFiles),
          review: reviewOf(node.reviewDecision),
          merge: open ? merge : null,
          checks: checks.ok ? readRollup([checks]).counts : null,
        }
      : null,
    comments: isObject(node.comments) ? countOf(node.comments.totalCount) : 0,
    blocks: [
      ...(text === ''
        ? []
        : [{ kind: 'text', by: null, at: null, state: null, continued: false, text } satisfies GithubBlock]),
      ...readReviews(node.reviews),
      ...readComments(node.comments),
    ],
  };
  return { ok: true, value, hidden: repo.hidden };
}
