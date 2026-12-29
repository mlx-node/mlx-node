/** Wire shapes of the GitHub routes: the host copy of `ui/src/lib/github-types.ts`, pinned equal by type in a test. */

/** What a github.com address names. For `pull` and `issue` GitHub may answer the other kind. */
export type GhRefKind = 'pull' | 'issue' | 'commit' | 'advisory' | 'release';

export type GhAuthKind = 'signed-in' | 'signed-out' | 'not-installed' | 'outdated' | 'error';

/** `no-account` and `bad-token` go with 'signed-out'; `timeout`, `failed` and `unreadable` with 'error'. */
export type GhAuthReason = 'no-account' | 'bad-token' | 'timeout' | 'failed' | 'unreadable';

/** What the GitHub CLI says about the sign-in. */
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

/**
 * `GET /api/github/auth`, `POST /api/github/auth/recheck` and `PUT /api/github/switches` (body `{ useInPersonal }`):
 * the sign-in state, and whether Personal may read GitHub with it. Off until the user turns it on.
 */
export interface GhAuthAnswer extends GhAuthState {
  useInPersonal: boolean;
}

export type GhPullStatus = 'open' | 'draft' | 'merged' | 'closed';
export type GhIssueStatus = 'open' | 'completed' | 'not-planned';
/** A repository security advisory's `state`. */
export type GhAdvisoryStatus = 'triage' | 'draft' | 'published' | 'closed' | 'withdrawn';
export type GhAdvisorySeverity = 'critical' | 'high' | 'medium' | 'low';
/** `latest` is the one release GitHub marks so; `published` any other that is neither a draft nor a pre-release. */
export type GhReleaseStatus = 'latest' | 'published' | 'prerelease' | 'draft';

/** A label of a pull request or an issue; `color` is 6 lower-case hex digits with no `#`, null when GitHub's does not read. */
export interface GhLabel {
  name: string;
  color: string | null;
}

/** Who opened a pull request or an issue, when, its labels and the start of its description. */
export interface GhThreadDetail {
  /** The login that opened it; null when GitHub names none. */
  author: string | null;
  /** Epoch ms. */
  openedAt: number | null;
  /** Epoch ms it was merged (a merged pull request) or closed (any other closed one); null while open. */
  endedAt: number | null;
  /** In GitHub's order, at most 10. */
  labels: GhLabel[];
  excerpt: string | null;
}

/**
 * What GitHub says about one ref: pull requests, issues and commits from one GraphQL request per batch, an advisory
 * from the REST repository advisory endpoint. `title` of a commit is the first line of its message, of an advisory its
 * summary. `severity` is null when the advisory has none. `excerpt` is the start of the description (of a commit, the
 * message after its first line) as one line of plain text, at most 300 UTF-16 units; null when there is none. A
 * commit's `author` is its GitHub login, else the name in the commit. `additions` and `deletions` are line counts.
 */
export type GhRefInfo =
  | ({
      kind: 'pull';
      status: GhPullStatus;
      title: string;
      additions: number | null;
      deletions: number | null;
    } & GhThreadDetail)
  | ({ kind: 'issue'; status: GhIssueStatus; title: string } & GhThreadDetail)
  | {
      kind: 'commit';
      title: string;
      author: string | null;
      /** Epoch ms of the commit (committer date). */
      committedAt: number | null;
      additions: number | null;
      deletions: number | null;
      excerpt: string | null;
    }
  | {
      kind: 'advisory';
      status: GhAdvisoryStatus;
      severity: GhAdvisorySeverity | null;
      title: string;
      author: string | null;
      /** Epoch ms it was opened, and published (null until it is). */
      openedAt: number | null;
      publishedAt: number | null;
      /** `CVE-2026-12345`, or null. */
      cve: string | null;
      excerpt: string | null;
    }
  | {
      kind: 'release';
      status: GhReleaseStatus;
      title: string;
      author: string | null;
      /** Epoch ms it was created, and published (null for a draft). */
      openedAt: number | null;
      publishedAt: number | null;
      excerpt: string | null;
    };

/** The most `ref` values one `GET /api/github/refs` takes. */
export const GH_REFS_MAX = 12;
/** The query parameter, repeated once per key. A key is `owner/repo/kind/id` with `kind` a `GhRefKind`. */
export const GH_REFS_PARAM = 'ref';

/**
 * One ref of a `refs` answer. `missing`: GitHub has no such ref the account can see (HTTP 404, 410 or 422, GraphQL
 * `NOT_FOUND`, a commit id GitHub does not know). `refused`: HTTP 403 or 429, GraphQL `FORBIDDEN` or `RATE_LIMITED`
 * (SAML SSO included); `resetAt` is the epoch ms GitHub names for the end of a rate limit, else null. `failed`: a 5xx,
 * a timeout, the network, a redirect off api.github.com, an answer that does not read. `unasked`: the answer's `auth`
 * is not 'signed-in', so nothing was asked.
 */
export type GhRefResult =
  | { status: 'rich'; info: GhRefInfo }
  | { status: 'missing' }
  | { status: 'refused'; resetAt: number | null }
  | { status: 'failed' }
  | { status: 'unasked' };

/** `GET /api/github/refs?ref=<key>&ref=<key>`. */
export interface GhRefsResponse {
  /** The sign-in state the answer was made under. Not 'signed-in': every entry is 'unasked'. */
  auth: GhAuthKind;
  /** The account the answer was made under; null when not signed in. Another one drops what the page holds. */
  login: string | null;
  /** Keyed by the exact `ref` strings sent, one entry per distinct string the host's scanner takes. */
  refs: Record<string, GhRefResult>;
}
