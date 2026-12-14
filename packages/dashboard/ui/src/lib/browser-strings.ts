/**
 * Words of the agent's browser: its tab in Peek, the agent bar, the consent card and the transcript rows. Sentence
 * case, straight quotes. `{x}` is filled by `fill()` in `chat-strings.ts`.
 */
export const BROWSER = {
  /** The hidden end of an agent tab's name, after its title. */
  tabSuffix: {
    driving: 'the agent is using this tab',
    asking: 'the agent waits for your answer',
    user: 'you have control',
  },
  /** The close button's tooltip while the agent drives the tab or waits for it. */
  closeLive: 'Close tab and stop the agent',
  /** Back, Forward, Reload and the address while the agent drives. */
  busyTab: 'The agent is using this tab',
  /** The title bar's Peek toggle while the pane is hidden and the agent drives or waits on a tab. */
  titleDot: 'The agent is using a Peek tab',
  titleDotAsking: 'The agent waits for your answer in a Peek tab',

  bar: {
    asking: 'Waiting for your answer in the chat',
    user: 'You have control. The agent waits.',
    stopped: 'Stopped for this turn',
    /** A press on the page, or a key the page did not take, while the agent drives. */
    nudge: 'Take over to use this page yourself',
    goToChat: 'Go to chat',
    goToChatName: 'Go to this conversation',
    goToChatTip: 'Open this conversation in Chat',
    takeOver: 'Take over',
    takeOverName: 'Take over this tab',
    takeOverTip: 'Use this page yourself. The agent waits.',
    handBack: 'Hand back',
    handBackName: 'Hand this tab back to the agent',
    handBackTip: 'The agent goes on from this page',
    stop: 'Stop',
    stopName: "Stop the agent's browsing",
    stopTip: 'Stop browsing for this turn',
  },

  /** Said once per change of control, never per action. */
  announce: {
    driving: 'The agent is using a Peek tab.',
    user: 'You have control of the tab.',
    back: 'The agent has control of the tab again.',
    stopped: 'The agent stopped browsing.',
  },

  /**
   * The bar's caption: while the step runs; once the page took it (`done`); once it went with no answer that it took
   * (`maybe`); once it did not go through (`not`). A null target reads as the `…On` form.
   */
  caption: {
    open: {
      busy: 'Opening {host}',
      done: 'Opened {host}',
      maybe: 'May have opened {host}',
      not: 'Did not open {host}',
    },
    openOn: {
      busy: 'Opening a page',
      done: 'Opened a page',
      maybe: 'May have opened a page',
      not: 'Did not open the page',
    },
    read: {
      busy: 'Reading the page',
      done: 'Read the page',
      maybe: 'May have read the page',
      not: 'Did not read the page',
    },
    click: {
      busy: 'Clicking "{name}"',
      done: 'Clicked "{name}"',
      maybe: 'May have clicked "{name}"',
      not: 'Did not click "{name}"',
    },
    clickOn: {
      busy: 'Clicking on the page',
      done: 'Clicked on the page',
      maybe: 'May have clicked on the page',
      not: 'Did not click on the page',
    },
    type: {
      busy: 'Typing in "{name}"',
      done: 'Typed in "{name}"',
      maybe: 'May have typed in "{name}"',
      not: 'Did not type in "{name}"',
    },
    typeOn: {
      busy: 'Typing on the page',
      done: 'Typed on the page',
      maybe: 'May have typed on the page',
      not: 'Did not type on the page',
    },
    pick: {
      busy: 'Choosing "{option}"',
      done: 'Chose "{option}"',
      maybe: 'May have chosen "{option}"',
      not: 'Did not choose "{option}"',
    },
    pickOn: {
      busy: 'Choosing an option',
      done: 'Chose an option',
      maybe: 'May have chosen an option',
      not: 'Did not choose an option',
    },
    press: {
      busy: 'Pressing {key}',
      done: 'Pressed {key}',
      maybe: 'May have pressed {key}',
      not: 'Did not press {key}',
    },
    pressOn: {
      busy: 'Pressing a key',
      done: 'Pressed a key',
      maybe: 'May have pressed a key',
      not: 'Did not press a key',
    },
    scroll: { busy: 'Scrolling', done: 'Scrolled', maybe: 'May have scrolled', not: 'Did not scroll' },
    screenshot: {
      busy: 'Taking a screenshot',
      done: 'Took a screenshot',
      maybe: 'May have taken a screenshot',
      not: 'Did not take a screenshot',
    },
    back: { busy: 'Going back', done: 'Went back', maybe: 'May have gone back', not: 'Did not go back' },
  },

  /** The line under the agent bar when the agent tried an address its tab does not open. */
  blocked: {
    tried: 'The agent tried to open {address}.',
    chat: 'Agent tabs open only https pages.',
    work: {
      mac: 'Agent tabs open https pages and servers on this Mac.',
      other: 'Agent tabs open https pages and servers on this computer.',
    },
    chatLoopback: {
      mac: 'In Chat, agent tabs do not open servers on this Mac.',
      other: 'In Chat, agent tabs do not open servers on this computer.',
    },
    localNetwork: 'Agent tabs do not open addresses on your local network.',
    dismiss: 'Dismiss',
  },
  /** Added to a failed or crashed page of an agent tab. */
  agentTold: 'The agent was told.',

  /** The consent card in the chat. */
  ask: {
    title: {
      act: 'Let the agent act on {host}',
      open: 'Open a page on {host}',
      type: 'Type on {host}',
    },
    reason: {
      act: 'Web pages can try to steer the agent. Watch it in Peek and stop it if it goes off task.',
      open: 'This conversation read your mail. Check that nothing from your mail is in this address.',
      type: 'This conversation read your mail. Check that nothing from your mail is in this text.',
    },
    site: 'Site',
    firstAction: 'First action',
    action: 'Action',
    text: 'Text',
    address: 'Address',
    details: 'What the agent asks for',
    note: {
      act: "It can click, type and send forms on this site until this turn ends. Its tab has none of your browser's sign-ins.",
      open: 'Nothing is sent until you choose.',
      type: 'Nothing is typed until you choose.',
    },
    deny: "Don't allow",
    allowSite: 'Allow on {host}',
    allowOnce: 'Allow once',
    /** The activity rail's row of an open card. */
    rail: {
      act: 'Act on {host}',
      open: 'Open a page on {host}',
      type: 'Type on {host}',
    },
    /** The page's status line when the card arrives. */
    status: {
      act: 'The agent asks before it acts on a new site.',
      type: 'The agent asks before it types after reading your mail.',
    },
  },

  /** The host's notes to the model when the user did not allow a card: the thread shows them on the row. */
  deniedNote: {
    act: 'The user did not allow the agent to act on {host}. Do not try again on this site in this turn.',
    open: 'The user did not allow opening this page. Do not try it again. Answer without it.',
    type: 'The user did not allow typing this text. Do not try it again.',
  },

  /** A transcript row: running, done, failed. */
  row: {
    open: ['Opening', 'Opened', 'Could not open'],
    read: ['Reading the page', 'Read the page', 'Could not read the page'],
    click: ['Clicking', 'Clicked', 'Could not click'],
    type: ['Typing in', 'Typed in', 'Could not type in'],
    pick: ['Choosing', 'Chose', 'Could not choose'],
    press: ['Pressing', 'Pressed', 'Could not press'],
    scroll: ['Scrolling', 'Scrolled', 'Could not scroll'],
    screenshot: ['Taking a screenshot', 'Took a screenshot', 'Could not take a screenshot'],
    back: ['Going back', 'Went back', 'Could not go back'],
  },
  characters: '{n} characters',
  oneCharacter: '1 character',
  /** Extra detail on snapshot/read and scroll rows. */
  detail: {
    find: 'find "{words}"',
    offset: 'offset {n}',
    scroll: { up: 'up', down: 'down' },
  },
  /** Why a call did not act, or may not have, on a quiet row: never a failure. */
  quiet: {
    stopped: 'You stopped it',
    'taken-over': 'You kept the tab',
    'sent-taken-over': 'Sent, then you took over',
    'sent-stopped': 'Sent, then you stopped it',
    blocked: 'Blocked address',
    'no-window': 'The Portato window was closed',
    'consent-needed': 'Not asked, so not done',
    'step-limit': 'Step limit reached',
  },
  /** `no-window` when the Portato window controls another computer. */
  quietRemote: 'The window was showing another computer',
  /** Non-quiet browser error fallback wording when a result has no explicit `reason`. */
  errors: {
    'bad-request': 'The tool input was wrong',
    off: 'The browser is not available here',
    'no-tab': 'No page is open',
    'unknown-ref': 'No item has that ref',
    'stale-ref': 'That item is from an older page',
    'not-clickable': 'That item cannot be used now',
    'not-editable': 'That item cannot take text',
    'no-option': 'No option matched that text',
    'load-failed': 'The page did not load',
    timeout: 'The page took too long to answer',
    'no-vision': 'This model cannot see images',
    hidden: 'The browser tab is not on screen',
    'page-changed': 'The page changed before this step',
    'browser-error': 'The browser failed',
  },
  /** The quiet row of a call the user's close of the agent tab stopped. */
  closedTab: 'You closed the tab',
  /** The chip on the last browser row of a turn. */
  showInPeek: 'Show {host} in Peek',
  /** Command palette actions for the agent's browser tab. */
  commands: {
    showTab: 'Show agent tab in Peek',
    takeOver: 'Take over agent tab',
    handBack: 'Hand back agent tab',
    stop: 'Stop agent browsing',
  },
} as const;
