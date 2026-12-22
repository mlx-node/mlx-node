// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.

/** One kind of note: a filter, a group with its heading, and an option of the kind pick. */
export interface MemoryKind<K extends string = string> {
  id: K;
  /** The filter and the group's heading: "Rules". */
  label: string;
  /** One of them, for the kind pick: "Rule". */
  one: string;
  /** Shown when the filter for this kind has nothing to list. */
  empty: string;
  /** False: its notes are always used, so a pin says nothing. Default true. */
  pin?: boolean;
}

export const MEMORY_KINDS = [
  {
    id: 'rule',
    label: 'Rules',
    one: 'Rule',
    empty: 'No rules yet. Say “always” or “never” in the conversation, or add one here.',
    pin: false,
  },
  {
    id: 'preference',
    label: 'Preferences',
    one: 'Preference',
    empty: 'No preferences yet. Say how you like things and it lands here.',
  },
  { id: 'person', label: 'People', one: 'Person', empty: 'No people yet. Someone you tell about by name lands here.' },
  { id: 'fact', label: 'Facts', one: 'Fact', empty: 'No facts yet. Where you live or what you do lands here.' },
  {
    id: 'plan',
    label: 'Plans',
    one: 'Plan',
    empty: 'No plans yet. Something with a date stays here until it is over.',
  },
] as const satisfies readonly MemoryKind[];

/** The person on a page, the agent in the chat, the memory writer, the nightly tidy. */
export type MemoryAuthor = 'person' | 'agent' | 'writer' | 'tidy';

export const MEMORY = {
  filter: 'Kind of note',
  all: 'All',
  search: 'Search notes',

  learn: 'Learn from what I type',
  learnOn: 'New notes are made from your messages',
  learnOff: 'Only what you ask to remember is saved',

  list: 'Notes',
  by: {
    person: 'Added by you',
    agent: 'Saved in the conversation',
    writer: 'Learned from your messages',
    tidy: 'Tidied up',
  } satisfies Record<MemoryAuthor, string>,
  /** The person wrote it another way after somebody saved it. */
  changedByPerson: 'Changed by you',
  /** The same authors beside one change, where the icon says what they did. */
  changeBy: {
    person: 'By you',
    agent: 'In the conversation',
    writer: 'From your messages',
    tidy: 'Nightly tidy',
  } satisfies Record<MemoryAuthor, string>,
  until: (day: string) => `Until ${day}`,
  agent: 'The agent',
  inPrompt: (agent: string) => `${agent} has this in mind now`,
  quoteTip: 'Open this part of the conversation',
  pin: (text: string) => `Pin note: ${text}`,
  pinTip: 'Pin',
  pinnedTip: (agent: string) => `Pinned: ${agent} always has this in mind`,
  edit: (text: string) => `Edit note: ${text}`,
  editTip: 'Edit',
  remove: (text: string) => `Delete note: ${text}`,
  removeTip: 'Delete',
  more: (count: number) => `Show ${count} more`,
  none: 'No notes yet. Add one here, or say it in the conversation.',
  loading: 'Loading notes',
  matches: (count: number) => (count === 1 ? '1 note matches' : `${count} notes match`),
  noMatch: (query: string) => `No notes match “${query}”`,
  clearSearch: 'Clear search',

  note: 'Note',
  kind: 'Kind',
  editHint: 'Enter to save, Esc to cancel',
  editEmpty: 'Write something, or delete the note.',
  tooLong: (length: number, max: number) => `${length} of ${max} characters`,
  save: 'Save',
  cancel: 'Cancel',
  saved: 'Note saved',
  saveFailed: 'Could not save. Try again.',

  addField: 'Add a note',
  add: 'Add',
  added: 'Added',
  addedTo: (label: string) => `Added to ${label}`,

  pill: { add: 'Memory updated', edit: 'Memory updated', forget: 'Note deleted' },
  pillOpen: (text: string) => `Open in Memory: ${text}`,
  undo: 'Undo',
  undoOf: (text: string) => `Undo: ${text}`,
  undone: 'Undone',
  undoFailed: 'Could not undo. Try again.',

  learned: 'Learned in the last 7 days',
  learnedNone: 'Nothing new this week.',
  learnedAll: (count: number) => `Show all ${count}`,
  learnedLess: 'Show less',
  ops: { add: 'Added', edit: 'Changed', forget: 'Deleted', restore: 'Put back', merge: 'Merged', end: 'Ended' },
  was: (text: string) => `Was: ${text}`,
  tidied: (count: number) => `Tidied up ${count} notes`,
} as const;
