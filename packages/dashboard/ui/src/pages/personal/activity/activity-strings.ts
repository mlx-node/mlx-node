/** The words of the Activity page and of "What it did". `{x}` is filled by `fill()` of `chat-strings.ts`. */
export const ACTIVITY = {
  steps: {
    loading: 'Loading what it did',
    failed: 'The steps did not load',
    /** Over the words of a run that told no message. */
    wrote: 'What it wrote',
    none: 'Its steps are not kept any more.',
    notYet: 'No steps yet.',
    tokens: '{n} tokens',
    took: '{time} of work',
    prompt: 'What it was given',
  },
  results: {
    told: 'Told you',
    brief: 'Kept for the brief',
    quiet: 'Nothing to tell',
    failed: 'Failed',
    cancelled: 'Stopped',
    missed: 'Missed',
  },
  running: 'Runs now',
  waiting: 'Waits',
} as const;
