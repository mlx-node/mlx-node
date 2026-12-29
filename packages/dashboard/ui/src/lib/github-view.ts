/** The words of a GitHub row and where its references lead. */

import { fill } from './chat-strings';
import type { GithubChecks, GithubCounts, GithubInbox, GithubResult } from './github-result-text';
import { GITHUB_THREAD } from './github-strings';

const HOME = 'https://github.com/';

/** `owner/repo` of a reference, and what stands after `#` or `@`. */
function split(ref: string): { repo: string; mark: string; id: string } {
  const slash = ref.indexOf('/');
  for (let i = slash + 1; i < ref.length; i++) {
    const c = ref[i]!;
    if (c === '#' || c === '@') return { repo: ref.slice(0, i), mark: c, id: ref.slice(i + 1) };
  }
  return { repo: ref, mark: '', id: '' };
}

/** The page of `owner/repo#12`, `owner/repo@branch` or `owner/repo`; null for anything else. */
export function githubPage(ref: string, type: string): string | null {
  const { repo, mark, id } = split(ref);
  const names = repo.split('/');
  if (names.length !== 2 || names.some((name) => name === '' || name === '.' || name === '..')) return null;
  const base = `${HOME}${names.map(encodeURIComponent).join('/')}`;
  if (mark === '') return base;
  if (mark === '@') return `${base}/tree/${id.split('/').map(encodeURIComponent).join('/')}`;
  return `${base}/${type === 'pull' ? 'pull' : 'issues'}/${encodeURIComponent(id)}`;
}

export function isGithubPage(link: string | null): link is string {
  return link !== null && link.startsWith(HOME);
}

/** The site of a link that somebody else set on a check: the name of the check can say anything. */
export function hostOf(link: string): string {
  return URL.canParse(link) ? new URL(link).host : link;
}

/** What went wrong, in words for the person. The sentence of the result is written for the model. */
export function githubErrorText(code: string): string {
  const { errors } = GITHUB_THREAD;
  return Object.hasOwn(errors, code) ? errors[code as keyof typeof errors] : GITHUB_THREAD.failed;
}

function count(n: number, one: string, many: string, none: string): string {
  if (n === 0) return none;
  return n === 1 ? one : fill(many, { n });
}

/** Everything the inbox names, also what it did not list. */
export function inboxDetail(inbox: GithubInbox): string {
  const sections = [inbox.reviews, inbox.pulls, inbox.issues, inbox.notifications];
  const total = sections.reduce((sum, section) => sum + (section?.total ?? 0), 0);
  if (total === 0 && sections.includes(null)) return GITHUB_THREAD.partMissing;
  return count(total, GITHUB_THREAD.oneItem, GITHUB_THREAD.items, GITHUB_THREAD.noItems);
}

/** The worst state of the checks, with how many are in it. */
export function checksDetail(counts: GithubCounts | null): string {
  if (counts === null) return GITHUB_THREAD.checkState['not-available'];
  const { failed, running, passed, skipped } = counts;
  if (failed > 0) return fill(GITHUB_THREAD.failedChecks, { n: failed });
  if (running > 0) return fill(GITHUB_THREAD.runningChecks, { n: running });
  if (passed > 0) return fill(GITHUB_THREAD.passedChecks, { n: passed });
  return skipped > 0 ? fill(GITHUB_THREAD.skippedChecks, { n: skipped }) : GITHUB_THREAD.noChecks;
}

/** The failed checks that the list leaves out, or null. */
export function unlistedChecks({ counts, rows }: GithubChecks): string | null {
  const n = counts.failed - rows.filter((row) => row.state === 'failed').length;
  if (n <= 0) return null;
  return n === 1 ? GITHUB_THREAD.unlistedCheck : fill(GITHUB_THREAD.unlistedChecks, { n });
}

export function listDetail({ rows, total }: Extract<GithubResult, { kind: 'list' }>): string {
  if (rows.length < total) return fill(GITHUB_THREAD.shown, { shown: rows.length, n: total });
  return count(total, GITHUB_THREAD.oneResult, GITHUB_THREAD.results, GITHUB_THREAD.noResults);
}
