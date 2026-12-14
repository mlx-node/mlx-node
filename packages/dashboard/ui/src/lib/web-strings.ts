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
    keyMenu: { mac: '⌥⌘L', other: 'Ctrl+Alt+L' },
  },
  /**
   * Sign in with 1Password from Peek: the key button in the address pill, its picker, the approval sheet that hangs
   * from the toolbar, and the line under the toolbar after a fill. Lines marked derived are on no board.
   */
  signIn: {
    /** The key button's name with no book login for the page (derived). */
    key: 'Sign in with 1Password',
    keyOne: 'Sign in with 1Password, 1 login for this site',
    /** Derived plural. */
    keyMany: 'Sign in with 1Password, {n} logins for this site',
    keyMenu: 'Open the key menu',
    /** The hint under a focused login or one-time code field of the page (derived). */
    hint: {
      /** The panel's name. */
      label: 'Logins for this field',
      /** The second line of each login row. */
      fill: 'Fill with 1Password',
      /** The second line of each login row under a one-time code field. */
      code: 'Fill one-time code',
      /** After the rows when more logins match; the key menu's keys follow. */
      more: '{n} more in the key menu',
      /** Read to a screen reader once per show. */
      liveOne: '1Password can fill {title}.',
      liveMany: '1Password can fill {n} logins.',
      /** Under a one-time code field. */
      liveCodeOne: '1Password can fill the one-time code of {title}.',
      liveCodeMany: '1Password can fill the one-time code of {n} logins.',
      /** After the live line when the key menu lists logins; `{keys}` are the key menu's. */
      liveKeys: '{keys} opens the key menu.',
    },
    pickerTitle: 'Sign in to {host}',
    rowLine: '{username} · {vault}',
    /** The single forms are derived. */
    methods: { both: 'Password, code', password: 'Password', code: 'Code' },
    passwordBook: 'Password book',
    noLogin: 'No login for {host} in your Password book.',
    noLoginHint: 'After you sign in by hand, Portato offers to save the login.',
    sheetTitle: 'Fill this sign-in?',
    /** `{host}` is drawn in medium weight. */
    body: 'Portato fills {parts} on {host}, and the one-time code if the next page asks within 2 minutes.',
    /** A login with no one-time code (derived). */
    bodyNoCode: 'Portato fills {parts} on {host}.',
    /** The sheet for a one-time code alone, from the hint or the key menu on a code page (derived). */
    codeSheetTitle: 'Fill the one-time code?',
    /** `{host}` is drawn in medium weight. */
    bodyCode: 'Portato fills only the one-time code on {host}.',
    /** `email` when the username has an @; the other two are derived. */
    parts: { email: 'the email and password', username: 'the username and password', password: 'the password' },
    /** `{frameHost}` is drawn in medium weight. */
    crossSite: 'The sign-in form comes from {frameHost}, inside a page of {mainHost}. Portato fills only that form.',
    unlock: '1Password may ask for {unlock}.',
    cancel: 'Cancel',
    fill: 'Fill',
    tryAgain: 'Try again',
    noPassword: '1Password did not give the password. Nothing was filled.',
    notForSite:
      'Portato fills a login only on a site that the login lists. To use it here, add this site to the login in 1Password.',
    notFoundLine: 'Not found in 1Password',
    notFound: 'It was deleted or moved to a vault Portato cannot use.',
    notHttps: 'Portato fills only on https pages and on servers on {device}.',
    /** Derived. */
    off: 'Sign in from Peek is off. Nothing was filled.',
    /** Derived: the frame is gone, shows another page, or has no sign-in form. */
    noForm: 'Portato could not find the sign-in form on the page. Nothing was filled.',
    /** Derived: the form would submit with GET. */
    getForm: 'This form would put the password in the page address, so Portato did not fill it.',
    /** Derived: another fill of the page is still running. */
    busy: 'Portato is still filling this page. Try again in a moment.',
    filled: 'Filled from {title}. Press Sign in on the page.',
    clearFields: 'Clear fields',
    searchAll: 'Search all of 1Password',
    /** The search field's name (derived). */
    searchLabel: 'Search 1Password',
    /** Derived. */
    searching: 'Searching 1Password',
    /** Derived. */
    searchNone: 'No login in 1Password has that name or site.',
    /** Derived. */
    searchFailed: 'Portato could not search 1Password. Try again in a moment.',
    /** Derived: read to a screen reader when a search's logins show. */
    searchFoundOne: '1 login found',
    /** Derived. */
    searchFoundMany: '{n} logins found',
    /** Under a login search found: the host of its first website. */
    savedFor: 'Saved for {host}',
    /** A login with no website (derived). */
    savedForNone: 'Saved for no site',
    /** The sheet for a login search found (derived): it fills once and joins no book. */
    bodyFound: 'Portato fills this login on {host}. It is not added to your Password book.',
    openOnePassword: 'Open in 1Password',
    removeFromBook: 'Remove from book',
    otp: 'This page asks for a one-time code. {title} has one.',
    fillCode: 'Fill code',
    /** Derived: the code fill was refused for a reason with no line of its own. */
    noCode: '1Password did not give the one-time code. Nothing was filled.',
    /** Derived: the code form would submit with GET. */
    getFormCode: 'This form would put the one-time code in the page address, so Portato did not fill it.',
    signedIn: 'Signed in to {host}',
    failed: 'The sign-in did not work. Portato cleared what it filled.',
    tryAnother: 'Try another login',
    left: 'Portato does not carry the one-time code to another site. Pick the login again there.',
    /** The close button of a line under the toolbar (derived). */
    close: 'Close',
    /** The line under the toolbar after the person signed in by hand, and its answer (SavePrompt board). */
    save: {
      /** The username, when known, follows in mono. */
      ask: 'Save this login to 1Password?',
      vault: 'Vault: {vault}',
      /** A vault when the offer spans several accounts (derived). */
      vaultOf: '{vault} · {account}',
      notNow: 'Not now',
      save: 'Save',
      /** The name of the line's "…" menu (derived). */
      more: 'More for this login',
      /** In the line's "…" menu (derived placement). */
      never: 'Never for this site',
      update: 'Update the password of {title} in 1Password?',
      updateButton: 'Update',
      saved: 'Saved to 1Password, {vault} vault. Added to the Password book.',
      failed: '1Password did not save the login. Nothing was kept.',
      /** Derived. */
      updated: 'Updated the password of {title} in 1Password.',
      /** Derived. */
      updateFailed: '1Password did not update the password. Nothing was kept.',
      /** Derived: saved, but the Password book could not take it (the account was removed, the book is full). */
      savedNotInBook: 'Saved to 1Password, {vault} vault. The Password book could not add it.',
      /** Derived: Make saved the login, but the form did not get the password. */
      madeNotFilled: 'Saved to 1Password, {vault} vault. Added to the Password book. Portato could not fill the form.',
      /** Derived: Make saved the login, but neither the book nor the form took it. */
      madeNotFilledNotInBook:
        'Saved to 1Password, {vault} vault. Portato could not fill the form or add the login to the Password book.',
      /** Derived: the sign-up form was gone before 1Password made anything. */
      makeNoForm: 'Portato could not find the sign-up form on the page. Nothing was saved.',
      /** Derived: a save or Make got no answer, so 1Password may have saved the login, maybe not in the book. */
      lost: "Portato lost 1Password's answer. 1Password may have saved the login. Look for it in 1Password before you try again.",
      /** Derived: an update got no answer, so 1Password may have changed the password. */
      updateLost: "Portato lost 1Password's answer. Open the login in 1Password to see whether the password changed.",
    },
    /** The key menu on a page with a sign-up form and no sign-in form (SavePrompt board). */
    signUp: {
      /** The key button's name there (derived). */
      key: 'Sign up with 1Password',
      label: 'Sign up on {host}',
      header: 'New account on {host}',
      /** Derived: the sign-up form is in a frame of another origin than the page, as the sheet's `crossSite`. */
      crossSite: 'The sign-up form comes from {frameHost}, inside a page of {mainHost}.',
      make: 'Make a strong password',
      makeNote: '1Password makes it and saves it before Portato fills it',
      foot: '20 characters, letters, digits and symbols',
    },
    /**
     * The sheet when a page asks for a passkey (Passkeys board). macOS today: Portato cannot use passkeys yet; its
     * primary opens the page in the default browser (`WEB.openIn`), or is Use the password. Windows: Windows Security
     * shows its own window, and the sheet waits for it. Linux shows no sheet.
     */
    passkey: {
      /** The macOS sheet's name. */
      label: 'This site asks for a passkey',
      title: '{host} asks for a passkey',
      body: 'Portato cannot use passkeys on macOS yet. Apple must first approve Portato as a web browser.',
      close: 'Close',
      usePassword: 'Use the password',
      /** The Windows sheet's name. */
      waitLabel: 'Sign in with a passkey',
      waitTitle: 'Sign in to {host} with a passkey',
      /** The Windows sheet when the page makes a new passkey (derived). */
      createLabel: 'Make a passkey',
      createTitle: 'Make a passkey for {host}',
      waiting: 'Waiting for Windows Security',
      cancel: 'Cancel',
    },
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
  /** Command palette actions for Peek. */
  commands: {
    newTab: 'New Peek tab',
    closeTab: 'Close Peek tab',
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
export function paneToggleTooltip(shown: boolean, mac: boolean): string {
  return withKeys(shown ? WEB.pane.hide : WEB.pane.show, WEB.keys.pane, mac);
}
