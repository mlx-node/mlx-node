/** Words of the GitHub link chips. `{x}` is filled by `fill()` in `chat-strings.ts`. */
export const GITHUB = {
  parseOnly: {
    pull: 'Pull request',
    issue: 'Issue',
    commit: 'Commit',
    advisory: 'Security advisory',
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
  /** GitHub's own labels: the API's `medium` reads "Moderate". */
  severity: { critical: 'Critical', high: 'High', medium: 'Moderate', low: 'Low' },
  withSeverity: '{words}, {level} severity',
  separator: '·',
  tooltip: '{words}: {text}',
  hiddenTail: ', {words}',
} as const;
