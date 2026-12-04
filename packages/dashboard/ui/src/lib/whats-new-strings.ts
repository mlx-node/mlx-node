/** Words of the What's new window. `{x}` is filled by `fill()` in `chat-strings.ts`. The notes are in `changelog.ts`. */
export const WHATS_NEW = {
  title: "What's new in Portato {version}",
  dotsLabel: 'Highlights',
  dotLabel: 'Highlight {n} of {count}: {title}',
  /** After a highlight's title when the window shows more than one version. */
  inVersion: 'In {version}',
  alsoOne: 'Also in this update ({n})',
  alsoMany: 'Also in these updates ({n})',
  changesLabel: 'Other changes',
  fullChangelog: 'Full changelog',
  fullChangelogLabel: 'Open the full changelog in your browser',
  done: 'Got it',
  changelogUrl: 'https://portato.si/changelog',
  command: {
    label: "What's new",
    description: 'The notes of this version',
    keywords: ['changelog', 'release notes', 'update', 'version'],
  },
  settings: {
    version: 'Portato {version}',
    open: "What's new",
  },
  demo: {
    engineTitle: 'Engine',
    engineDescription: 'The inference process, live.',
    stop: 'Stop engine',
    stopping: 'Stopping',
    start: 'Start engine',
    starting: 'Starting',
    ready: 'Ready',
    recommended: 'Recommended',
    models: 'Models',
  },
} as const;
