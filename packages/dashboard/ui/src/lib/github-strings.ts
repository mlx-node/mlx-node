/** Words of the GitHub links and their hover cards. `{x}` is filled by `fill()` in `chat-strings.ts`. */
export const GITHUB = {
  parseOnly: {
    pull: 'Pull request',
    issue: 'Issue',
    commit: 'Commit',
    advisory: 'Security advisory',
    release: 'Release',
  },
  pull: {
    open: 'Open pull request',
    draft: 'Draft pull request',
    merged: 'Merged pull request',
    closed: 'Closed pull request',
  },
  issue: {
    open: 'Open issue',
    completed: 'Closed issue',
    'not-planned': 'Closed issue, not planned',
  },
  commit: 'Commit',
  advisory: {
    triage: 'Security advisory in triage',
    draft: 'Draft security advisory',
    published: 'Published security advisory',
    closed: 'Closed security advisory',
    withdrawn: 'Withdrawn security advisory',
  },
  release: {
    latest: 'Latest release',
    published: 'Release',
    prerelease: 'Pre-release',
    draft: 'Draft release',
  },
  /** GitHub's own labels: the API's `medium` reads "Moderate". */
  severity: { critical: 'Critical', high: 'High', medium: 'Moderate', low: 'Low' },
  withSeverity: '{words}, {level} severity',
  hiddenTail: ', {words}',
  /** The state badge of a card. */
  badge: {
    pull: { open: 'Open', draft: 'Draft', merged: 'Merged', closed: 'Closed' },
    issue: { open: 'Open', completed: 'Completed', 'not-planned': 'Not planned' },
    advisory: { triage: 'Triage', draft: 'Draft', published: 'Published', closed: 'Closed', withdrawn: 'Withdrawn' },
    release: { latest: 'Latest', prerelease: 'Pre-release', draft: 'Draft' },
  },
  card: {
    repoOn: '{repo} on {date}',
    openedBy: 'Opened by {login}',
    by: 'By {login}',
    merged: 'Merged {date}',
    closed: 'Closed {date}',
    separator: ' · ',
    /** A commit's or a pull request's line counts, as GitHub prints them, and what a screen reader hears instead. */
    added: '+{n}',
    removed: '−{n}',
    linesChanged: '{added} lines added, {removed} removed',
  },
  /** Why a card has no detail; one muted line. */
  note: {
    streaming: 'Details load when the answer is complete',
    asking: 'Loading details from GitHub',
    'signed-out': 'Sign in to the GitHub CLI in Settings to see details',
    'not-installed': 'Install the GitHub CLI to see details',
    outdated: 'Update the GitHub CLI to see details',
    missing: 'No details from GitHub yet',
    refused: 'GitHub refused the lookup for now',
    failed: 'Could not reach GitHub',
  },
} as const;
