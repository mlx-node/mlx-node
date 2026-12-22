/** The words of the Memory page, the Off page and what they delete. `{x}` is filled by `fill()` of `chat-strings.ts`. */
export const MEMORY_PAGE = {
  deleteFailed: 'The note was not deleted',
  pinFailed: 'The pin was not changed',
  learnFailed: 'The switch was not changed',
  notThere: 'That note is not there any more',

  learned: {
    loading: 'Loading what was learned',
    failed: 'What was learned did not load.',
    again: 'Try again',
    moved: 'The note changed again after this. Change it in the list.',
  },

  undo: { one: 'note', many: 'notes', done: 'deleted' },

  left: {
    text: 'Deleted. The conversation still shows “{words}”.',
    remove: 'Delete that part',
    close: 'Close',
    confirm: 'Delete that part of the conversation?',
    confirmText:
      'This deletes everything you and {agent} said in the part of {day}. Your other notes and your routines stay. You cannot undo it.',
    confirmLabel: 'Delete that part',
    working: 'Deleting',
    busy: '{agent} is answering in this part now. Try again when the answer is there.',
    failed: 'The part was not deleted',
    done: 'That part of the conversation is deleted',
  },

  menu: 'More for Memory',
  export: 'Export',
  exportNote: 'One Markdown file with your notes and routines',
  remove: 'Delete everything',
  removeNote: 'Every note and its history',

  removeAll: {
    memory: {
      title: 'Delete everything in Memory?',
      unknown:
        'This deletes all your notes, their history and what {agent} keeps of earlier conversations, so the search no longer finds them.',
      none: 'This deletes the history of your notes and what {agent} keeps of earlier conversations, so the search no longer finds them.',
      one: 'This deletes your note, its history and what {agent} keeps of earlier conversations, so the search no longer finds them.',
      many: 'This deletes all {n} notes, their history and what {agent} keeps of earlier conversations, so the search no longer finds them.',
      stays: 'Routines, messages and the conversation itself stay. You cannot undo it.',
    },
    all: {
      title: 'Delete everything of Personal?',
      text: 'This deletes the notes, routines, reminders, messages and the whole conversation with {agent}, and turns Personal off. You cannot undo it.',
    },
    confirm: 'Delete everything',
    working: 'Deleting',
    failed: 'Not everything was deleted',
    done: 'Everything is deleted',
  },
} as const;
