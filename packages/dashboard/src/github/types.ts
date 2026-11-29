/** Wire shapes of the GitHub CLI routes: the host copy of `ui/src/lib/github-types.ts`, pinned equal by type in a test. */

/** What a github.com address names. For `pull` and `issue` GitHub may answer the other kind. */
export type GhRefKind = 'pull' | 'issue' | 'commit' | 'advisory';

export type GhAuthKind = 'signed-in' | 'signed-out' | 'not-installed' | 'outdated' | 'error';

/** `no-account` and `bad-token` go with 'signed-out'; `timeout`, `failed` and `unreadable` with 'error'. */
export type GhAuthReason = 'no-account' | 'bad-token' | 'timeout' | 'failed' | 'unreadable';

/** `GET /api/github/auth` and `POST /api/github/auth/recheck`. */
export interface GhAuthState {
  kind: GhAuthKind;
  /** null for 'signed-in', 'not-installed' and 'outdated'. */
  reason: GhAuthReason | null;
  /** The active github.com account: set for 'signed-in', and for 'bad-token' and 'error' when gh names one. */
  login: string | null;
  /** The gh that was run; null when none is on PATH. */
  path: string | null;
  /** As `gh --version` prints it, e.g. "2.105.0"; null when unknown. */
  version: string | null;
  /** Epoch ms of the check that produced this state. */
  checkedAt: number;
}

export type GhPullStatus = 'open' | 'draft' | 'merged' | 'closed';
export type GhIssueStatus = 'open' | 'completed' | 'not-planned';
/** A repository security advisory's `state`. */
export type GhAdvisoryStatus = 'triage' | 'draft' | 'published' | 'closed' | 'withdrawn';
export type GhAdvisorySeverity = 'critical' | 'high' | 'medium' | 'low';

/**
 * What GitHub says about one ref. `title` of a commit is the first line of its message, of an advisory its summary.
 * `severity` is null when the advisory has none.
 */
export type GhRefInfo =
  | { kind: 'pull'; status: GhPullStatus; title: string }
  | { kind: 'issue'; status: GhIssueStatus; title: string }
  | { kind: 'commit'; title: string }
  | { kind: 'advisory'; status: GhAdvisoryStatus; severity: GhAdvisorySeverity | null; title: string };

/** The most `ref` values one `GET /api/github/refs` takes. */
export const GH_REFS_MAX = 12;
/** The query parameter, repeated once per key. A key is `owner/repo/kind/id` with `kind` a `GhRefKind`. */
export const GH_REFS_PARAM = 'ref';

/** `GET /api/github/refs?ref=<key>&ref=<key>`. */
export interface GhRefsResponse {
  /** The sign-in state the answer was made under. Not 'signed-in': every entry is null. */
  auth: GhAuthKind;
  /**
   * Keyed by the exact `ref` strings sent, one entry per distinct string the host's scanner takes. null, or no entry
   * (a string the scanner rejects): draw the chip from the address alone.
   */
  refs: Record<string, GhRefInfo | null>;
}
