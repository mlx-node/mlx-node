/** The words of the Routines page that its parts do not have. `{x}` is filled by `fill()` of `chat-strings.ts`. */
export const ROUTINES_PAGE = {
  filter: 'Show',
  filters: { all: 'All', routine: 'Routines', monitor: 'Monitors', reminder: 'Reminders', task: 'Tasks' },
  comes: 'They come while Portato runs on this computer.',
  comesElsewhere: 'They come while Portato runs on the other computer.',

  new: 'New',
  emptyForm: 'Empty form',
  templates: {
    reading: {
      label: 'Morning reading',
      note: 'Three articles, each weekday',
      title: 'Morning reading',
      task: 'Find three good articles from the last day. Give each one sentence on why it matters. The topic: ',
      asks: 'Write the topic at the end first.',
    },
    review: {
      label: 'Weekly review',
      note: 'What is done and what is open, each Friday',
      title: 'Weekly review',
      task: 'Look at my notes, reminders and messages of this week. Say what is done, what is open and what comes next week.',
    },
    page: { label: 'Watch a page', note: 'Tells you when a page changes' },
    topic: { label: 'Watch a topic', note: 'Tells you about new search results' },
    folder: { label: 'Watch a folder', note: 'Tells you about new and changed files' },
    posts: { label: 'New posts of a site', note: 'Follows the feed of a site' },
    remind: { label: 'Remind me', note: 'Tells you something at a time' },
    tonight: {
      label: 'Look something up tonight',
      note: 'Works at night, the answer comes as a message',
      title: 'Look it up tonight',
      task: 'Look this up and sum it up in a few lines: ',
      asks: 'Write what to look up first.',
    },
  },

  empty: {
    title: 'No routines yet',
    description: 'Start with one of these, or ask {agent} for one.',
    all: 'All',
    tabs: 'Show ideas for',
  },
  none: {
    routine: {
      title: 'No routines',
      description: 'A routine does something at a time, again and again.',
      new: 'New routine',
    },
    monitor: {
      title: 'No monitors',
      description: 'A monitor looks at a page, a topic, a site or a folder and tells you what changed.',
      new: 'New monitor',
    },
    reminder: { title: 'No reminders', description: 'A reminder tells you something at a time.', new: 'New reminder' },
    task: { title: 'No tasks', description: 'A task does one thing for you, now or later.', new: 'New task' },
  },

  form: {
    save: 'Save',
    noTimes: 'The next times did not load.',
    saveOn: 'Save and turn on',
    looking: {
      page: 'Looking at the page',
      search: 'Trying the search',
      feed: 'Looking at the site',
      folder: 'Looking at the folder',
    },
  },

  draft: {
    text: 'Personal wrote this for you. It is off until you turn it on.',
    on: 'Turn on',
    not: 'Not now',
  },
  proposal: {
    title: 'Personal suggests a change',
    text: 'It goes on as it is until you decide.',
    use: 'Use this',
    keep: 'Keep as it is',
    now: 'Now',
    next: 'New',
    name: 'Name',
    when: 'When',
    task: 'What it does',
    night: { on: 'Notifies in the quiet hours too', off: 'Waits until the quiet hours end' },
  },

  result: {
    loading: 'Loading the last result',
    report: 'Full report',
    question: 'It asks: {question}',
    open: 'Show in the conversation',
  },

  ended: {
    title: 'Ended earlier',
    show: 'Show what ended earlier',
    hide: 'Hide what ended earlier',
    noneOfKind: 'None of this kind so far.',
  },
  gone: 'This one is not there any more.',
  close: 'Close',

  failed: {
    on: 'It did not turn on',
    off: 'It did not turn off',
    pause: 'It did not pause',
    run: 'It did not start',
    stop: 'It did not stop',
    remove: 'It was not deleted',
  },
  undo: {
    routine: { one: 'routine', many: 'routines', done: 'deleted' },
    monitor: { one: 'monitor', many: 'monitors', done: 'deleted' },
    reminder: { one: 'reminder', many: 'reminders', done: 'deleted' },
    task: { one: 'task', many: 'tasks', done: 'deleted' },
  },
} as const;
