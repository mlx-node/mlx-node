/** Words of the Settings page (the Fonts part is in `fonts-strings.ts`). `{x}` is filled by `fill()` in `chat-strings.ts`. */
export const SETTINGS = {
  title: 'Settings',
  tabs: {
    label: 'Settings sections',
    appearance: 'Appearance',
    personal: 'Personal',
    notifications: 'Notifications',
    coding: 'Coding',
    integrations: 'Integrations',
    remote: 'Remote',
    data: 'Data',
    licenses: 'Licenses',
  },
  colors: {
    title: 'Colors',
    theme: 'Theme',
    themes: { system: 'System', light: 'Light', dark: 'Dark' },
    modelColors: 'Model colors',
    modelColorsNote: 'Colors follow each model across pages. Reset reassigns them.',
    reset: 'Reset colors',
    resetDone: 'Model colors reset',
  },
  links: {
    title: 'Links',
    openIn: 'Open links in',
    peek: 'Peek',
    /** `{browser}`: the default browser's short name. */
    note: {
      mac: '⇧-click always peeks. ⌘-click always opens {browser}.',
      other: '⇧-click always peeks. Ctrl-click always opens {browser}.',
    },
  },
  statusIcon: {
    title: 'Status icon',
    label: {
      mac: 'Show menu bar icon',
      other: 'Show system tray icon',
    },
    on: {
      mac: 'Show Portato in the menu bar.',
      other: 'Show Portato in the system tray.',
    },
    off: {
      mac: 'Hidden from the menu bar. Portato stays in the Dock while this is off.',
      other: 'Hidden from the system tray. Closing the window quits Portato.',
    },
  },
  notifications: {
    here: { mac: 'On this Mac', other: 'On this computer' },
    blocked: {
      mac: { title: 'macOS does not let Portato show notifications', open: 'Open System Settings' },
      windows: { title: 'Windows does not let Portato show notifications', open: 'Open Windows Settings' },
      note: 'Allow them there. Until then the messages wait in Portato.',
      dismiss: 'Dismiss',
    },
    needs: 'When Portato needs you',
    needsNote: 'An approval, a question or a plan waits for you.',
    finished: 'When work is finished',
    finishedNote: 'An answer, a picture or a download is ready and you are not looking at it.',
    sound: 'Sound',
    sounds: { needs: 'Only when needed', all: 'Always', off: 'Never' },
    tells: 'Messages of Personal',
    tellsNote: {
      words: 'A notification shows the words of the message.',
      fixed: 'A notification says only “A reminder is due”, “A question for you” or “Something for you”.',
      off: 'No notifications. The messages still come to Personal.',
    },
    tellWords: { words: 'With their words', fixed: 'Without their words', off: 'Off' },
    phone: 'On your iPhone',
    phoneNote:
      'Turn notifications on in Portato on your iPhone, under Settings. Portato on this computer then tells your phone when you are away or do not answer here.',
    openRemote: 'Open Remote',
    appOnly: 'The notification settings are in the Portato desktop app.',
  },
  github: {
    title: 'GitHub',
    description:
      'Portato uses the sign-in of the GitHub CLI (gh) to ask api.github.com. For a pull request, issue, commit or security advisory link in a conversation it sends the repository and the number or id, never message text. With Use in Personal on, Personal also reads the text and comments of issues and pull requests, and its answers stay in its thread.',
    recheck: 'Recheck',
    checking: 'Checking',
    group: 'GitHub CLI',
    badges: {
      checking: 'Checking',
      signedIn: 'Signed in',
      signedOut: 'Signed out',
      notInstalled: 'Not installed',
      outdated: 'Update needed',
      failed: 'Check failed',
    },
    sentences: {
      checking: 'Asking the GitHub CLI.',
      signedIn: 'Links show their title and state.',
      noAccount:
        'No account is signed in for github.com, so links show no title or state. Run this in a terminal, then recheck.',
      badToken:
        'The saved sign-in for {login} no longer works, so links show no title or state. Sign in again in a terminal, then recheck.',
      badTokenNoLogin:
        'The saved sign-in no longer works, so links show no title or state. Sign in again in a terminal, then recheck.',
      notInstalled:
        'Portato did not find gh on your PATH, so links show no title or state. Install it, sign in, then recheck.',
      outdated:
        'This GitHub CLI is too old for the sign-in check, so links show no title or state. Update it, then recheck.',
      timeout:
        'The check timed out. Links show no title or state until a check works. Check your connection, then recheck.',
      failed:
        'The GitHub CLI could not finish the check. Links show no title or state until a check works. Check your connection, or run this in a terminal to see why.',
      unreadable:
        'Portato could not read the answer of the GitHub CLI. Links show no title or state until a check works.',
      unreachable: 'Could not reach the app. Try again.',
    },
    loginCommand: 'gh auth login --hostname github.com',
    statusCommand: 'gh auth status --hostname github.com',
    copyCommand: 'Copy command',
    getCli: 'Get the GitHub CLI',
    getCliUrl: 'https://cli.github.com',
    rows: {
      label: 'GitHub CLI',
      account: 'Account',
      accountValue: '{login} on github.com',
      command: 'Command',
      version: 'Version',
      checked: 'Last checked',
      kept: 'Kept for 30 minutes',
      retried: 'Tried again after 1 minute',
    },
  },
  answers: {
    title: 'Answers',
    maxTokens: 'Max output tokens',
    maxTokensNote:
      'The most one reply can use in Chat and Work, with every model. Thinking can use up to {thinking} more. A reply that is running keeps the old limit.',
    range: '{min} to {max}',
    unavailable: 'This setting is not available right now.',
    saveFailed: 'Could not save the max output tokens',
  },
  work: {
    title: 'Work',
    claudeCode: 'Claude Code in Work',
    on: 'Work loads your Claude Code plugins, hooks, skills, agents and MCP servers, as in a terminal.',
    off: 'Work skips your Claude Code plugins, hooks, skills, agents, rules and MCP servers.',
    unavailable: 'Work settings are not available right now.',
    saveFailed: 'Could not save the Claude Code setting',
    defaultMode: 'Default permission mode',
    defaultModeNote: 'The mode each new Work conversation starts in.',
    defaultSaveFailed: 'Could not save the default permission mode',
    defaultConfirm: {
      title: 'Start new Work conversations in {mode}?',
      lead: 'Every new Work conversation will start in {mode}, with no confirm of its own.',
      after: 'You can still change the mode in each conversation. Open conversations do not change.',
      confirm: 'Start in {mode}',
      failed: 'Could not change the default',
    },
  },
  data: {
    title: 'Data',
    description: 'Where Portato keeps its files.',
    label: 'Data',
    models: 'Models',
    traces: 'Traces',
    runtime: 'Runtime',
    unavailable: 'The folders are not available right now.',
  },
  goToNotifications: {
    label: 'Notification settings',
    description: 'What this computer tells you, and its sound',
    keywords: ['settings', 'notifications', 'alerts', 'sound', 'iphone', 'push'],
  },
  goToCoding: {
    label: 'Coding settings',
    description: 'Answer length, Claude Code, skills and marketplaces',
    keywords: [
      'settings',
      'claude code',
      'work',
      'plugins',
      'hooks',
      'skills',
      'marketplaces',
      'mcp',
      'output',
      'tokens',
      'max',
      'length',
      'limit',
    ],
  },
  goToRemote: {
    label: 'Remote Access settings',
    /** `self` is this device mid-sentence: `Mac`, `RTX Spark`, `DGX Spark` or `device`. */
    description: (self: string) => `Share this ${self} or connect to another device`,
    keywords: ['remote', 'lan', 'bonjour', 'pair', 'pin', 'host', 'network', 'mlx serve'],
  },
} as const;
