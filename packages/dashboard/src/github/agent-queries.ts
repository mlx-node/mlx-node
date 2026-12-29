/**
 * The requests behind the tools of `mlx_github`. The text of each query is fixed; what a call names (search words, a
 * repository, a number, a branch) is a variable. Every list asks for `isPrivate` of each repository: a row without it
 * counts as private.
 */

import type { GithubTarget } from '../chat/github/names.js';
import { API_HOST, GRAPHQL_URL } from './api.js';
import { LABELS_MAX } from './parse.js';
import type { GhRequest } from './service.js';

export const INBOX_ROWS = 10;
export const COMMENTS_MAX = 10;
export const REVIEWS_MAX = 10;
/** The most checks one answer of GitHub holds. */
export const CONTEXTS_MAX = 100;
/** The most answers read for the checks of one commit, and the time after which no further one is waited for. */
export const CHECK_PAGES_MAX = 5;
/** Half of `HOST_BUDGET_MS`: what was read by then still leaves the host in time. */
export const CHECK_PAGES_MS = 15_000;
export const NOTIFICATIONS_MAX = 50;
const DAY_MS = 86_400_000;

const AUTHOR = 'author { __typename login }';
/** Another name than the `state` of a pull request: one answer field cannot have two types. */
const ISSUE_STATE = 'issueState: state stateReason';
const ROW_FRAGMENTS =
  `fragment RowP on PullRequest { number title state isDraft updatedAt ${AUTHOR} ` +
  'repository { nameWithOwner isPrivate } reviewDecision statusCheckRollup { state } }\n' +
  `fragment RowI on Issue { number title ${ISSUE_STATE} updatedAt ${AUTHOR} ` +
  'repository { nameWithOwner isPrivate } }\n';
/** Each query that uses it declares `$after`: the cursor of the page before, or nothing for the first one. */
const CHECKS_FRAGMENT =
  `fragment Checks on StatusCheckRollup { contexts(first: ${String(CONTEXTS_MAX)}, after: $after) { totalCount ` +
  'pageInfo { hasNextPage endCursor } ' +
  'checkRunCountsByState { state count } statusContextCountsByState { state count } nodes { __typename ' +
  '... on CheckRun { name status conclusion title detailsUrl startedAt ' +
  'checkSuite { app { databaseId } workflowRun { event workflow { databaseId name } } } } ' +
  '... on StatusContext { context state description targetUrl createdAt } } } }\n';
const ITEM_FIELDS =
  `number title createdAt updatedAt ${AUTHOR} labels(first: ${String(LABELS_MAX)}) { nodes { name } } bodyText ` +
  `comments(last: ${String(COMMENTS_MAX)}) { totalCount nodes { ${AUTHOR} bodyText createdAt isMinimized } }`;
const COMMIT_FIELDS = 'target { __typename ... on Commit { oid messageHeadline statusCheckRollup { ...Checks } } }';

function graph(query: string, variables: Record<string, string | number>): GhRequest {
  return { method: 'POST', url: GRAPHQL_URL, body: JSON.stringify({ query, variables }) };
}

const NEWEST_FIRST = 'sort:updated-desc';

/** Three searches in one request: `reviews`, `pulls` and `issues`. */
export function inboxRequest(): GhRequest {
  const search = (name: string): string =>
    `  ${name}: search(type: ISSUE, query: $${name}, first: ${String(INBOX_ROWS)}) ` +
    '{ issueCount nodes { __typename ...RowP ...RowI } }\n';
  return graph(
    'query($reviews: String!, $pulls: String!, $issues: String!) {\n' +
      `${search('reviews')}${search('pulls')}${search('issues')}}\n${ROW_FRAGMENTS}`,
    {
      reviews: `is:open is:pr review-requested:@me ${NEWEST_FIRST}`,
      pulls: `is:open is:pr author:@me ${NEWEST_FIRST}`,
      issues: `is:open is:issue assignee:@me ${NEWEST_FIRST}`,
    },
  );
}

/** Unread notifications; with `days`, those of the last days, read ones too. */
export function notificationsRequest(days: number | null, now: number): GhRequest {
  const url = new URL(`https://${API_HOST}/notifications`);
  url.searchParams.set('participating', 'true');
  url.searchParams.set('per_page', String(NOTIFICATIONS_MAX));
  if (days !== null) {
    url.searchParams.set('all', 'true');
    url.searchParams.set('since', `${new Date(now - days * DAY_MS).toISOString().slice(0, 19)}Z`);
  }
  return { method: 'GET', url: url.href };
}

/** `repo` is `owner/repo` as `readTarget` wrote it. */
export function searchRequest(query: string, repo: string | null, max: number): GhRequest {
  return graph(
    'query($query: String!, $max: Int!) {\n' +
      '  found: search(type: ISSUE, query: $query, first: $max) { issueCount nodes { __typename ...RowP ...RowI } }\n' +
      `}\n${ROW_FRAGMENTS}`,
    { query: repo === null ? query : `${query} repo:${repo}`, max },
  );
}

export function itemRequest(target: Extract<GithubTarget, { kind: 'item' }>): GhRequest {
  return graph(
    'query($owner: String!, $name: String!, $number: Int!, $after: String) {\n' +
      '  repository(owner: $owner, name: $name) { nameWithOwner isPrivate ' +
      'issueOrPullRequest(number: $number) { __typename ...ItemP ...ItemI } }\n}\n' +
      `fragment ItemP on PullRequest { ${ITEM_FIELDS} state isDraft additions deletions changedFiles mergeable ` +
      `reviewDecision reviews(last: ${String(REVIEWS_MAX)}) { nodes { ${AUTHOR} state bodyText submittedAt isMinimized } } ` +
      'statusCheckRollup { ...Checks } }\n' +
      `fragment ItemI on Issue { ${ITEM_FIELDS} ${ISSUE_STATE} }\n${CHECKS_FRAGMENT}`,
    { owner: target.owner, name: target.repo, number: target.number },
  );
}

/** The checks of a pull request, or of the last commit of a branch: the named one, else the main one. */
export function checksRequest(target: GithubTarget, after: string | null = null): GhRequest {
  const { owner, repo: name } = target;
  const page: Record<string, string> = after === null ? {} : { after };
  const repository = '  repository(owner: $owner, name: $name) { nameWithOwner isPrivate ';
  switch (target.kind) {
    case 'item':
      return graph(
        `query($owner: String!, $name: String!, $number: Int!, $after: String) {\n${repository}` +
          'issueOrPullRequest(number: $number) { __typename ' +
          '... on PullRequest { title headRefOid statusCheckRollup { ...Checks } } } }\n}\n' +
          CHECKS_FRAGMENT,
        { owner, name, number: target.number, ...page },
      );
    case 'branch':
      return graph(
        `query($owner: String!, $name: String!, $branch: String!, $after: String) {\n${repository}` +
          `branch: ref(qualifiedName: $branch) { name ${COMMIT_FIELDS} } }\n}\n${CHECKS_FRAGMENT}`,
        { owner, name, branch: `refs/heads/${target.branch}`, ...page },
      );
    case 'repo':
      return graph(
        `query($owner: String!, $name: String!, $after: String) {\n${repository}` +
          `branch: defaultBranchRef { name ${COMMIT_FIELDS} } }\n}\n${CHECKS_FRAGMENT}`,
        { owner, name, ...page },
      );
  }
}
