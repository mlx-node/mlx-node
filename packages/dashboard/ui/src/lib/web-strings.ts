import { fill } from './chat-strings';

/** Words of Peek, the in-app pages beside the main column. `{x}` is filled by `fill()` in `chat-strings.ts`. */
export const WEB = {
  loading: 'Loading…',
  back: 'Back',
  forward: 'Forward',
  reload: 'Reload',
  stop: 'Stop',
  find: 'Find in page',
  copyLink: 'Copy link',
  openInBrowser: 'Open in browser',
  /** The toolbar button and the browser action of the link bar: `{browser}` is the default browser's short name. */
  openIn: 'Open in {browser}',
  /** The browser's name until the desktop app answers, and when its own name is unknown. */
  browserFallback: 'Browser',
  peek: 'Peek',
  copy: 'Copy',
  copied: 'Copied',
  linkActions: 'Link actions',
  /** The one-time line under the toolbar, the first time a plain click opens a link here. */
  peekNotice: {
    text: 'Links open here.',
    hint: { mac: '⌘-click opens {browser}.', other: 'Ctrl-click opens {browser}.' },
    settings: 'Settings',
    gotIt: 'Got it',
  },
  address: 'Page address',
  /** The address pill's name: a click turns it into a field. */
  editAddress: 'Edit address',
  /** The line under the address field when Enter cannot open what was typed. */
  addressInvalid: {
    mac: 'Only https pages and servers on this Mac open here',
    other: 'Only https pages and servers on this computer open here',
  },
  findPrevious: 'Previous match',
  findNext: 'Next match',
  findClose: 'Close find',
  matches: '{n} of {total}',
  noMatches: 'No matches',
  /** A tooltip with its keys, as the app writes them elsewhere: "Find in page (⌘F)". */
  withKeys: '{label} ({keys})',
  keys: {
    back: { mac: '⌘[', other: 'Alt+←' },
    forward: { mac: '⌘]', other: 'Alt+→' },
    reload: { mac: '⌘R', other: 'Ctrl+R' },
    find: { mac: '⌘F', other: 'Ctrl+F' },
    address: { mac: '⌘L', other: 'Ctrl+L' },
    devtools: { mac: '⌥⌘I', other: 'Ctrl+Alt+I' },
    pane: { mac: '⌥⌘B', other: 'Ctrl+Alt+B' },
    closeTab: { mac: '⌘W', other: 'Ctrl+W' },
  },
  devtools: 'Developer tools',
  failedTitle: 'This page did not load',
  failed: {
    offline: 'This computer is offline. Check the connection, then try again.',
    notFound: 'The address could not be found. Check the connection, then try again.',
    refused: 'The site refused the connection. Try again in a moment.',
    timedOut: 'The site took too long to answer. Try again in a moment.',
    certificate: 'The site’s certificate is not valid, so the page stays closed. Open it in your browser to see why.',
    other: 'The site did not answer. Try again, or open the page in your browser.',
  },
  retry: 'Try again',
  /** A page whose renderer went away: a crash, or the system took its memory. */
  crashedTitle: 'This page stopped working',
  crashed: 'Reload the page to start it again.',
  reloadPage: 'Reload page',
  googleSignIn: 'Google sign-in does not work inside Portato. To sign in with Google, open this page in your browser.',
  dismiss: 'Dismiss',
  /** The pane and its tab row. */
  pane: {
    region: 'Peek',
    tabs: 'Peek tabs',
    newTab: 'New tab',
    closeTab: 'Close tab',
    /** The close button of one tab: `{title}` is the tab's title. */
    closeNamed: 'Close {title}',
    show: 'Show Peek',
    hide: 'Hide Peek',
    resize: 'Resize Peek',
  },
  /** A tab with no page yet: its address field has the focus. */
  empty: {
    tab: 'New tab',
    title: 'Open a page',
    description: {
      mac: 'Enter an address. Servers on this Mac, such as localhost:5173, open here too.',
      other: 'Enter an address. Servers on this computer, such as localhost:5173, open here too.',
    },
  },
  /** A server on this machine, such as a dev server. `{host}` is its `host:port`. */
  local: {
    failedTitle: 'Nothing answers at {host}',
    failed: 'Start the dev server, then try again.',
    up: 'Answers',
    down: 'Not answering',
    /** The chip on a command's row that opens the server it printed. */
    open: 'Open {host} in Peek',
  },
  /** A finished `html` or `svg` code block, running in a tab. */
  preview: {
    button: 'Preview',
    /** The tab's title until the page names itself with `<title>`. */
    title: 'Preview',
    copyCode: 'Copy code',
    failedTitle: 'This preview did not load',
    failed: 'Try again, or open it in your browser.',
  },
} as const;

/** A label with the keys that run it on this platform. */
export function withKeys(label: string, keys: { mac: string; other: string }, mac: boolean): string {
  return fill(WEB.withKeys, { label, keys: mac ? keys.mac : keys.other });
}

/** The title bar's name for the pane's toggle, with its keys. */
export function paneToggleTooltip(mac: boolean): string {
  return withKeys(WEB.pane.region, WEB.keys.pane, mac);
}
