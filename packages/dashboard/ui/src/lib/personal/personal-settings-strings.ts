/** Words of Settings, Personal and of the question before Personal goes off. `{x}` is filled by `fill()`. */
export const SETTINGS_PERSONAL = {
  goTo: {
    label: 'Personal settings',
    description: 'Name, brief, quiet hours, model and notes',
    keywords: ['agent', 'brief', 'quiet', 'memory', 'login', 'off'],
  },
  saveFailed: 'The setting was not saved',
  loading: 'The settings of Personal load.',
  loadFailed: 'The settings of Personal did not load.',
  again: 'Try again',

  /** In the place of the settings, or over them. */
  instead: {
    missing: 'This Portato has no Personal yet. Update Portato on this computer.',
    failed: 'Personal did not load.',
    problem: 'The data of Personal does not open, so nothing of it runs now. You can still change its settings.',
    problemAtFirst: 'The data of Personal does not open, so it cannot be set up now.',
    firstRun: 'Personal is not set up yet. It asks four short questions first.',
    open: 'Open Personal',
    setUp: 'Set it up',
  },

  power: {
    title: 'Personal',
    on: 'It keeps your notes and runs its reminders, routines and monitors.',
    off: 'It is off. Nothing runs and no message comes. Your notes and routines are kept.',
    /** Its data does not open. */
    onLater: 'It is on, and works again when its data opens.',
    offAnyway: 'It is off. Nothing runs and no message comes.',
  },
  turnOff: {
    title: 'Turn Personal off?',
    /** `{things}`: "3 reminders and 5 routines". */
    stops: '{things} stop.',
    stopsOne: '{things} stops.',
    nothing: 'Nothing is planned now.',
    unknown: 'Its reminders, routines and monitors stop.',
    /** Its data does not open. */
    laterToo: 'Nothing of it runs now, and nothing starts when its data opens again.',
    running: 'What runs now ends.',
    kept: 'Your notes stay on this computer.',
    keptThere: 'Your notes stay on {host}.',
    and: ' and ',
    kinds: {
      reminder: ['1 reminder', '{n} reminders'],
      routine: ['1 routine', '{n} routines'],
      monitor: ['1 monitor', '{n} monitors'],
      task: ['1 task', '{n} tasks'],
    },
    brief: 'the brief',
    confirm: 'Turn off',
    working: 'Turning off',
    done: 'Off',
    failed: 'Personal did not turn off',
  },

  about: {
    title: 'Name and style',
    agentName: 'Its name',
    userName: 'Your name',
    userNamePlaceholder: 'No name',
    style: 'It writes',
    styles: { short: 'Short', warm: 'Warm', thorough: 'Thorough' },
    styleNote: 'Your own line',
    styleNotePlaceholder: 'For example: no small talk',
    styleNoteNote: 'How it should write to you.',
    language: 'Language',
    computerLanguage: 'Same as this computer',
    computerLanguageThere: 'Same as {host}',
    languageNote:
      'For what {agent} writes by itself. An answer is in the language you write in. Short lines of the app are in English.',
    timeZone: 'Time zone',
    timeZoneNote: 'From this computer',
    timeZoneThere: 'The one of {host}',
    timeZoneOwn: 'Set for Personal',
  },
  notSaved: 'Not saved. {reason}',

  brief: {
    title: 'Brief',
    on: 'A brief each day',
    onNote: 'At most three points: what needs you and by when.',
    time: 'Time',
    days: 'Days',
    dayOptions: { daily: 'Every day', weekdays: 'Weekdays' },
    wishes: 'Your wishes',
    wishesPlaceholder: 'For example: deadlines first, and nothing about sports',
    wishesNote: 'They help to pick the points. For news or the weather, make a routine that goes to the brief.',
    sleep: 'Portato does not wake a sleeping computer. The brief comes when it wakes, up to 4 hours late.',
  },

  notifications: {
    title: 'Quiet hours and notifications',
    words: 'What a notification shows',
    wordsNote: 'The words of the message, only what kind of message it is, or nothing.',
    open: 'Notifications',
  },

  memory: {
    title: 'Memory',
    learn: 'Learn from what I type',
    learnOn: 'New notes are made from your messages.',
    learnOff: 'Only what you ask to remember is saved.',
    open: 'Open Memory',
    notes: 'Your notes',
    notesNote: 'Read, change, export or delete them.',
    notesNoteThere: 'Read, change or export them.',
    elsewhere: 'Notes and accounts with the engine of another computer',
    elsewhereOn:
      'Your notes and what Personal reads of your mail, messages and GitHub go to the other computer when you write. Routines, tasks and monitors wait until Portato uses this computer again.',
    elsewhereOff:
      'Your notes stay here, and Personal reads no mail, messages or GitHub. Routines, tasks and monitors wait until Portato uses this computer again.',
  },

  work: {
    title: 'Model and power',
    model: 'Model',
    asChat: 'The same model as Chat.',
    ownModel: 'Only for Personal.',
    useChat: 'Same model as Chat',
    modelGone:
      'The model of Personal is not there any more. Until you pick another one, it uses the same model as Chat.',
    battery: 'Work on battery',
    batteryOn: 'Routines and monitors may use the model on battery.',
    batteryOff: 'Routines and monitors that need the model wait for power. Reminders still come.',
  },

  background: {
    title: 'On this computer',
    login: 'Start Portato at login',
    loginNote: 'So reminders and routines go on after a restart.',
    approve: 'Allow Portato in System Settings, General, Login Items.',
    closing: 'Personal stops when you close the window',
    closingNote: 'With its icon in the system tray, Portato keeps running.',
    showIcon: 'Show the icon',
  },

  remove: {
    title: 'Delete everything',
    note: 'Notes, routines, messages and the conversation. After that Personal starts from the beginning.',
    notHere: 'Do this on {host} itself.',
    action: 'Delete everything',
  },
} as const;
