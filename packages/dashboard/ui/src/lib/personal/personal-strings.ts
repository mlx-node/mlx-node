/** The words that more than one part of Personal uses. `{x}` is filled by `fill()` of `chat-strings.ts`. */
export const PERSONAL = {
  title: 'Personal',
  tabs: {
    label: 'Parts of Personal',
    thread: 'Personal',
    routines: 'Routines',
    memory: 'Memory',
    activity: 'Activity',
  },
  badge: {
    needOne: '1 thing needs you',
    needs: '{n} things need you',
    unreadOne: '1 new message',
    unread: '{n} new messages',
  },
  goTo: {
    personal: ['agent', 'today', 'remind', 'brief'],
    routines: {
      label: 'Routines',
      description: 'What Personal does by itself',
      keywords: ['monitor', 'reminder', 'task'],
    },
    memory: { label: 'Memory', description: 'What Personal knows about you', keywords: ['notes', 'rules', 'forget'] },
    activity: { label: 'Activity', description: 'What Personal did', keywords: ['history', 'log', 'runs'] },
  },

  loading: 'Personal is loading',
  load: {
    title: 'Personal did not load',
    again: 'Try again',
  },
  more: 'Show more',
  loadingMore: 'Loading',
  missing: {
    title: 'This Portato has no Personal yet',
    description: 'Update Portato on this computer, then open this page again.',
  },

  /** Every refusal in one sentence. The host's own sentence shows for a plan or an address that cannot work. */
  problems: {
    off: 'Personal is off. Turn it on first.',
    store: 'The data of Personal does not open.',
    gone: 'It is not there any more.',
    moved: 'It changed while you looked at it. Look again.',
    'not-here': 'Do this on the computer itself.',
    offline: 'Portato does not answer. Nothing was changed.',
    other: 'It did not work. Try again.',
  },

  /** `there`: the description for the Personal of another computer. */
  store: {
    locked: {
      title: 'Personal is open somewhere else',
      description: 'Another copy of Portato on this computer uses it now. Close that copy, then try again.',
      there: 'Another copy of Portato on {host} uses it now. Close that copy, then try again.',
    },
    unreadable: {
      title: 'The data of Personal is damaged',
      description:
        'You can set the damaged file aside and start with an empty Personal. The file stays on this computer under another name.',
      there:
        'Open Portato on {host} itself. There you can set the damaged file aside and start with an empty Personal.',
      aside: 'Set it aside',
      confirm: 'Set the damaged file aside?',
      confirmText: 'Personal starts empty. Your notes, routines and messages stay in the old file.',
      working: 'Setting aside',
      done: 'Set aside',
    },
    newer: {
      title: 'A newer Portato wrote this data',
      description: 'Update Portato on this computer to use Personal again. Nothing was changed.',
      there: 'Update Portato on {host} to use Personal again. Nothing was changed.',
    },
  },

  off: {
    title: 'Personal is off',
    description: 'Nothing runs and no message comes. Your notes and routines are kept.',
    on: 'Turn on',
    turningOn: 'Turning on',
    onFailed: 'Personal did not turn on',
    export: 'Export',
    exportFailed: 'The export did not work',
    remove: 'Delete everything',
  },

  firstRun: {
    title: 'Personal',
    description: 'It remembers what you tell it, reminds you, watches pages and prepares things.',
    /** The page's own words for a start that failed. */
    failed: 'Personal did not start. Try again.',
    /** For the Personal of another computer. */
    staysOn: 'They stay on {host}.',
    hostLanguage: 'Same as {host}',
  },

  thread: {
    title: 'The thread',
    empty: { title: 'Nothing here yet', description: 'Messages and answers show here.' },
    earlier: 'Show earlier',
    you: 'You',
  },
  kinds: {
    reminder: 'Reminder',
    routine: 'Routine',
    monitor: 'Monitor',
    task: 'Task',
    brief: 'Brief',
    problem: 'Problem',
    hello: 'Hello',
    tidy: 'Tidy',
  },
  jobGroups: { routine: 'Routines', monitor: 'Monitors', reminder: 'Reminders', task: 'Tasks' },
  jobStates: { draft: 'Waits for you', on: 'On', paused: 'Paused', ended: 'Ended' },
  jobs: { empty: { title: 'No routines yet', description: 'Ask Personal to remind you or to watch something.' } },
  noteKinds: { rule: 'Rules', preference: 'Preferences', person: 'People', fact: 'Facts', plan: 'Plans' },
  noteAuthors: {
    person: 'You wrote it',
    agent: 'From the chat',
    writer: 'Kept from what you typed',
    tidy: 'From the nightly tidy',
  },
  notes: { empty: { title: 'No notes yet', description: 'Tell Personal something worth keeping.' } },
  activity: { empty: { title: 'Nothing happened yet', description: 'Each run and each change of a note shows here.' } },

  /** Why due work waits. */
  waiting: {
    'engine-off': 'The engine is off',
    'no-model': 'No model on this computer',
    busy: 'Waits until the engine is free',
    memory: 'Waits for free memory',
    battery: 'Waits until the computer has power',
    offline: 'Waits for the internet',
    'other-computer': 'Waits for the engine of your other computer',
    limit: 'No more runs today',
  },

  /** The rows under an answer. */
  tools: {
    running: {
      memory_search: 'Looking in memory',
      memory_save: 'Saving a note',
      memory_forget: 'Forgetting a note',
      reminder_set: 'Setting a reminder',
      task_start: 'Starting a task',
      routine_draft: 'Writing a routine',
      monitor_draft: 'Writing a monitor',
      jobs_list: 'Looking at your routines',
      job_set: 'Changing a routine',
      activity_read: 'Looking at the activity',
      skill_open: 'Reading how to do this',
      job_data: 'Reading its data',
    } as Record<string, string>,
    other: 'Used a tool of Personal',
    saved: 'Saved a note',
    known: 'The note was there already',
    forgotten: 'Forgot a note',
    found: 'Looked in memory',
    foundNothing: 'Looked in memory, found nothing',
    reminder: 'Reminder set for {when}',
    taskNow: 'Started a task',
    taskLater: 'Task set for {when}',
    draft: { routine: 'Wrote a routine', monitor: 'Wrote a monitor', task: 'Wrote a task' },
    changed: { routine: 'Changed a routine', monitor: 'Changed a monitor' },
    jobSet: { on: 'Turned it on', off: 'Turned it off', paused: 'Paused it' },
    pausedUntil: 'Paused it until {when}',
    jobs: 'Looked at your routines',
    activity: 'Looked at the activity',
    skill: 'Read how to do this',
    jobData: 'Read its data',
    failed: 'That did not work',
  },
} as const;
