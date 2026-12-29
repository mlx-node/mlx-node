/** Undo gives the messages of the job back their old place; the answered message itself does not open again. */
const UNDONE = {
  undone: { one: 'Undone. The message stays done.', many: 'Undone. The messages stay done.' },
} as const;
const WITH_BRIEF = {
  done: 'comes with the brief from now on',
  doneMany: 'come with the brief from now on',
  ...UNDONE,
} as const;
const SILENT = {
  done: 'comes without a notification from now on',
  doneMany: 'come without a notification from now on',
  ...UNDONE,
} as const;

/** The words of the thread, its cards and Today. `{x}` is filled by `fill()` of `chat-strings.ts`. */
export const THREAD = {
  /** The lines between the turns. */
  newSince: 'New since {when}',
  fresh: '{name} starts fresh here',
  freshFiles: 'No longer open: {files}',
  partFailed: 'Earlier messages did not load.',
  partHurt: 'Some of this conversation could not be read.',
  loadingEarlier: 'Loading earlier messages',
  /** Said to a screen reader. */
  earlierLoaded: 'Earlier messages loaded',

  /** Above a message of the user, and above the message box. */
  about: 'To: {what}',
  aboutClose: 'Do not answer this',

  message: {
    placeholder: 'Message {name}',
    placeholderAnswer: 'Your answer',
    notSent: 'Your message was not sent.',
    /** Continue under an answer that was too long. */
    notContinued: 'The answer did not go on.',
    /** One that waits for Try again beside a newer one in the box. */
    keptNotSent: '“{words}” was not sent.',
    discard: 'Discard',
    discarded: 'Message discarded',
    /** The message it answers was deleted meanwhile. */
    aboutGone: 'What you answer was deleted. You can still send your words alone.',
    /** Chat's words for these lead to a new conversation or to Work. */
    pdfRoom: 'These pages do not fit in one message. Send fewer pages.',
    folder: 'A folder cannot be sent here. Ask to watch it instead.',
  },

  /** `When` of `Later`. */
  later: {
    button: 'Later',
    menu: 'Say it again',
    hour: 'In an hour',
    evening: 'This evening',
    /** In its place once the evening is here. */
    late: 'In 2 hours',
    tomorrow: 'Tomorrow',
  },

  card: {
    done: 'Done',
    answer: 'Answer',
    less: 'Less of this',
    quieted: 'Comes with the brief from now on',
    /** The same while the brief is switched off. */
    quietedSilent: 'Comes without a notification from now on',
    again: 'Turn on again',
    isAgain: 'It is on again',
    actBy: 'By {when}',
    back: 'Comes back {when}',
    backSoon: 'Comes back later',
    /** Before the answer of the user. */
    replied: 'You:',
    closed: 'Done',
    report: 'Read more',
    reportLess: 'Close',
    reportLoading: 'Loading the rest',
    reportFailed: 'The rest did not load.',
    openJob: 'Open',
  },
  /** After "Less of this", with the brief on and with the brief off. */
  undoKinds: {
    brief: {
      routine: { one: 'routine', many: 'routines', ...WITH_BRIEF },
      monitor: { one: 'monitor', many: 'monitors', ...WITH_BRIEF },
    },
    silent: {
      routine: { one: 'routine', many: 'routines', ...SILENT },
      monitor: { one: 'monitor', many: 'monitors', ...SILENT },
    },
  },

  brief: {
    title: 'Brief',
    report: 'Full brief',
    quiet: 'Nothing new for today.',
  },

  plan: {
    change: {
      routine: 'Change to a routine',
      monitor: 'Change to a monitor',
      reminder: 'Change to a reminder',
      task: 'Change to a task',
    },
    use: 'Use this',
    keep: 'Keep as it is',
    turnOn: 'Turn on',
    on: 'It is on',
    paused: 'It is paused',
    notOn: 'Not turned on',
    ended: 'It has ended',
    moved: 'It changed in the meantime. This is how it is now.',
    gone: 'This plan is not there any more.',
    loading: 'Loading the plan',
    failed: 'The plan did not load.',
    below: 'Changed below',
    /** On a card that was written in a chat with text of somebody else. */
    fromPage: 'Some of these words can come from a page or a file. Check them first.',
    show: 'Show',
    lookFor: '{url}, near "{words}"',
    /** How a plan that comes once stops. */
    once: 'after this one time',
    tells: {
      once: 'at this time',
      each: 'each time',
      change: 'at each change',
      end: 'when it is done',
      brief: 'with the brief',
      /** For the brief while it is switched off. */
      silent: 'without a notification',
      night: 'also at night',
    },
    editing: 'Change the plan',
  },

  notSet: {
    title: 'Nothing was set',
    description: 'You asked for a reminder or a note, and the answer made none.',
    action: 'Set a reminder',
    form: 'New reminder',
    done: 'Reminder set for {when}',
    doneSoon: 'Reminder set',
    saveNote: 'Save a note',
    noteSaved: 'Note saved',
    noteFailed: 'The note was not saved',
    openMemory: 'Open Memory',
  },

  status: {
    label: 'What Personal does now',
    running: 'Works on "{title}"',
    brief: 'Writes the brief',
    tidy: 'Tidies the notes',
    paused: 'Paused',
    pausedUntil: 'Paused until {when}',
    /** Why it waits, when more than one does. */
    waiting: '{why} · {n} things wait',
    start: 'Start engine',
    models: 'Models',
    settings: 'Settings',
    elsewhere: 'Your notes and accounts stay out of the engine of another computer',
  },

  /** The words of the menu bar. */
  menu: {
    label: 'Pause and settings',
    hour: 'Pause for an hour',
    tomorrow: 'Pause until tomorrow',
    pause: 'Pause',
    resume: 'Resume',
  },

  search: {
    open: 'Search the conversation',
    label: 'Search the conversation',
    placeholder: 'Search',
    none: 'No match for "{query}"',
    failed: 'The search did not work.',
    again: 'Try again',
    found: '{n} found',
    foundMore: 'More than {n} found',
    foundOne: '1 found',
    more: 'Show more',
    you: 'You',
    gone: 'This part of the conversation is not there any more.',
    messageGone: 'This message is not there any more.',
  },

  empty: {
    title: 'What should {name} do for you?',
    description: 'Pick an idea or write your own.',
    groups: { remind: 'Remind', watch: 'Watch', prepare: 'Prepare', remember: 'Remember' },
    /** `web`: it needs a web search. */
    prompts: [
      {
        id: 'stretch',
        group: 'remind',
        title: 'Remind me in 2 minutes to stretch',
        description: 'Go to another app to see the notification',
        prompt: 'Remind me in 2 minutes to stretch',
      },
      {
        id: 'call',
        group: 'remind',
        title: 'Remind me tomorrow morning',
        description: 'You add what it is about',
        prompt: 'Remind me tomorrow at 9:00 to ',
      },
      {
        id: 'weekly',
        group: 'remind',
        title: 'Remind me every week',
        description: 'The same day and time each week',
        prompt: 'Remind me every Thursday at 18:00 to put the bins out',
      },
      {
        id: 'page',
        group: 'watch',
        title: 'Watch a page for a change',
        description: 'You add the address',
        prompt: 'Tell me when this page changes: ',
      },
      {
        id: 'topic',
        group: 'watch',
        web: true,
        title: 'Watch a topic',
        description: 'Only when something new comes up',
        prompt: 'Watch the news about the next launch of a Mac Studio. Tell me only when there is a date.',
      },
      {
        id: 'folder',
        group: 'watch',
        title: 'Watch a folder',
        description: 'New files, by name',
        prompt: 'Tell me when a new file comes into my Downloads folder',
      },
      {
        id: 'reading',
        group: 'prepare',
        web: true,
        title: 'Something to read each morning',
        description: 'Three articles with a sentence for each',
        prompt:
          'Every weekday at 8:00, find three good articles about small language models and say why each is worth it.',
      },
      {
        id: 'compare',
        group: 'prepare',
        web: true,
        title: 'Compare things in the background',
        description: 'A message comes when it is done',
        prompt: 'Compare three quiet mechanical keyboards in the background and tell me which one to buy',
      },
      {
        id: 'day',
        group: 'prepare',
        title: 'Plan my day',
        description: 'From what it knows about you',
        prompt: 'Help me plan today',
      },
      {
        id: 'rule',
        group: 'remember',
        title: 'Remember how I like things',
        description: 'It keeps this in every conversation',
        prompt: 'Always answer me in short sentences',
      },
      {
        id: 'person',
        group: 'remember',
        title: 'Remember a birthday',
        description: 'You add the name and the day',
        prompt: 'Remember the birthday of ',
      },
      {
        id: 'know',
        group: 'remember',
        title: 'What do you know about me?',
        description: 'Everything is on the Memory page too',
        prompt: 'What do you know about me?',
      },
    ],
  },

  /** Said to a screen reader. */
  live: {
    done: 'Done',
    later: 'It comes back {when}',
  },

  rows: {
    /** Of a reminder or a task that was just set. */
    change: 'Change',
    undo: 'Undo',
    undone: 'Undone',
    /** Undo was pressed too late. */
    changed: 'Changed since',
    unfinished: 'not finished',
  },

  today: {
    title: 'Today',
    open: 'Show Today',
    close: 'Hide Today',
    brief: 'Brief',
    needs: 'Needs you',
    allDone: 'Mark all messages done',
    /** Beside a question that has no answer yet: it stays open. */
    allButQuestions: 'Mark all but the questions done',
    closedOne: '1 message is done',
    closedMany: '{n} messages are done',
    comingUp: 'Coming up',
    watching: 'Watching',
    watchingOne: '1 thing',
    watchingMany: '{n} things',
    looked: 'Looked {when}',
    notLooked: 'Has not looked yet',
    changed: 'Last change {when}',
    empty: { title: 'Nothing for today', description: 'What needs you and what comes next shows here.' },
    /** The dialog of a plan that waits. */
    plan: { draft: 'Turn this on?', change: 'Change this?' },
  },
} as const;
