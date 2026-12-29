/**
 * The tools of `mlx_personal` and their arguments: strings and numbers only, which small local models write best. The
 * server and the host read a call with the same function, so a call is checked again where it counts. A value that
 * does not fit is answered with the call as it should look, never guessed.
 */

export const PERSONAL_TOOL_NAMES = [
  'memory_search',
  'memory_save',
  'memory_forget',
  'reminder_set',
  'task_start',
  'routine_draft',
  'monitor_draft',
  'jobs_list',
  'job_set',
  'activity_read',
  'skill_open',
  'job_data',
] as const;
export type PersonalToolName = (typeof PERSONAL_TOOL_NAMES)[number];

/** The user's chat. */
export const THREAD_TOOL_NAMES: readonly PersonalToolName[] = PERSONAL_TOOL_NAMES.filter((name) => name !== 'job_data');
/** A background run. Only one that reads the user's records may call more than `job_data`. */
export const RUN_TOOL_NAMES: readonly PersonalToolName[] = ['job_data', 'memory_search', 'jobs_list', 'activity_read'];

/** `PERSONAL_LIMITS` of `src/personal/types.ts`, which this folder may not import. */
export const TEXT_MAX = { title: 80, task: 4_000, condition: 400, note: 400, quote: 500 } as const;
export const SEARCH_MAX_RESULTS = 20;
export const ACTIVITY_MAX_ITEMS = 50;
/** A web address, a folder path or search words. */
export const TARGET_MAX = 2_048;

interface ArgSpec {
  type: 'text' | 'number';
  description: string;
  /** Characters of a text; the largest value of a number. */
  max: number;
  /** The smallest value of a number. */
  min?: number;
  required?: true;
  /** A longer text is cut instead of refused. */
  cut?: true;
  /** The only values, with the other spellings that mean the same. */
  words?: Readonly<Record<string, readonly string[]>>;
}

interface ToolSpec {
  description: string;
  /** The arguments of a good call, for the sentence of a refusal. */
  example: string;
  args: Readonly<Record<string, ArgSpec>>;
  /** Other names that can mean only one argument. */
  aliases?: Readonly<Record<string, string>>;
}

const DAY = 'today, tomorrow, a weekday (fri), +3d, +2wd (working days), +2w, +6 months or a date (2026-12-24)';
const REPEAT =
  'daily, weekdays, mon,thu, 2weeks:tue, every 3 days, monthly:15, monthly:last, yearly or every:120 (minutes)';

const id = (description: string): ArgSpec => ({ type: 'text', max: 80, description });
const text = (max: number, description: string): ArgSpec => ({ type: 'text', max, description });
const day = (description: string): ArgSpec => ({ type: 'text', max: 40, description: `${description}: ${DAY}` });
const time = (description: string): ArgSpec => ({ type: 'text', max: 20, description: `${description}, HH:MM` });
const inMinutes: ArgSpec = {
  type: 'number',
  min: 1,
  max: 60 * 24 * 366,
  description: 'Minutes from now, instead of day and time',
};
const repeat: ArgSpec = { type: 'text', max: 80, description: REPEAT };
const title: ArgSpec = { type: 'text', max: TEXT_MAX.title, cut: true, description: 'What it is, in 2 to 5 words' };
const tellWhen = text(TEXT_MAX.condition, 'What is worth a message, or always');
const stopWhen = text(TEXT_MAX.condition, 'The condition that ends it');
const to: ArgSpec = {
  type: 'text',
  max: 20,
  description: 'Where a result goes: message, brief (the morning brief) or log (the Activity page only)',
  words: { message: ['messages'], brief: ['morning brief'], log: ['activity'] },
};
const reads: ArgSpec = {
  type: 'text',
  max: 20,
  description:
    'web (public pages), private (notes, jobs and earlier talks), mail, messages, github or nothing. Never two of them',
  words: {
    web: [],
    private: ['notes'],
    mail: ['email', 'emails', 'gmail'],
    messages: ['message', 'imessage', 'imessages'],
    github: [],
    nothing: ['none'],
  },
};

export const TOOL_SPECS: Readonly<Record<PersonalToolName, ToolSpec>> = {
  memory_search: {
    description: 'Look for words in the notes about the user and in earlier talks.',
    example: '{"query": "Lena birthday"}',
    args: {
      query: { type: 'text', required: true, cut: true, max: 200, description: 'The words to look for' },
      max: { type: 'number', min: 1, max: SEARCH_MAX_RESULTS, description: 'How many results. Default 8' },
    },
    aliases: { q: 'query', limit: 'max' },
  },
  memory_save: {
    description:
      'Save a note about the user, or change one with its id. It needs the words of the user. A question of theirs is no note.',
    example: '{"kind": "fact", "text": "Lena is allergic to nuts.", "quote": "Lena is allergic to nuts"}',
    args: {
      id: id('The note to change'),
      kind: {
        type: 'text',
        max: 20,
        description: 'rule (always or never), preference, person, fact or plan (something with a date)',
        words: {
          rule: ['rules'],
          preference: ['preferences'],
          person: ['people', 'persons'],
          fact: ['facts'],
          plan: ['plans'],
        },
      },
      text: { type: 'text', required: true, max: TEXT_MAX.note, description: 'One sentence' },
      quote: { type: 'text', max: TEXT_MAX.quote, cut: true, description: "The user's own words it comes from" },
      expires: day('Only for a plan, its last day'),
    },
  },
  memory_forget: {
    description: 'Forget one note that the user names. At most 3 a turn, unless they ask for all.',
    example: '{"id": "n_31"}',
    args: { id: { ...id('The note id'), required: true } },
  },
  reminder_set: {
    description:
      'Tell the user something at a time, once or again and again. With an id it changes that reminder. The result says if it is set or waits for the user on a card.',
    example: '{"title": "Call the school", "day": "fri", "time": "17:00"}',
    args: {
      id: id('The reminder to change'),
      title: text(TEXT_MAX.title, 'What the user is told, in 2 to 8 words'),
      day: day('The day'),
      time: time('The time'),
      in_minutes: inMinutes,
      repeat,
    },
    aliases: { date: 'day', message: 'title', text: 'title' },
  },
  task_start: {
    description:
      'Start one background run, now or at a day and time. The user gets a message with its result. The answer says if it starts or waits for the user on a card.',
    example: '{"title": "Compare three routers", "task": "<what to do>", "reads": "web"}',
    args: {
      title: { ...title, required: true },
      task: {
        type: 'text',
        required: true,
        max: TEXT_MAX.task,
        description: 'What to do, for a reader who has not seen this chat',
      },
      reads: { ...reads, required: true },
      day: day('The day, when it starts later'),
      time: time('The time, when it starts later'),
      in_minutes: inMinutes,
    },
    aliases: { date: 'day' },
  },
  routine_draft: {
    description: 'Propose a run that comes again and again, or change one with its id. The user turns it on.',
    example:
      '{"title": "AI papers", "task": "<what to do each time>", "reads": "web", "repeat": "fri", "time": "08:00", "tell_when": "always"}',
    args: {
      id: id('The routine to change'),
      title,
      task: text(TEXT_MAX.task, 'What to do each time, for a reader who has not seen this chat'),
      reads,
      repeat,
      day: day('The first day'),
      time: time('The time'),
      tell_when: tellWhen,
      stop_when: stopWhen,
      to,
    },
    aliases: { date: 'day' },
  },
  monitor_draft: {
    description:
      'Propose to watch a page, a search, a feed or a folder, or change one with its id. The user turns it on.',
    example:
      '{"title": "GPU prices", "watch": "page", "target": "https://shop.example/5090", "tell_when": "the price is under 1,900 euros"}',
    args: {
      id: id('The monitor to change'),
      title,
      watch: {
        type: 'text',
        max: 20,
        description: 'page, search, feed or folder',
        words: {
          page: ['site', 'website', 'url', 'web', 'webpage', 'web page'],
          search: ['topic'],
          feed: ['rss', 'atom'],
          folder: ['directory'],
        },
      },
      target: text(TARGET_MAX, 'The address, the search words or the folder'),
      look_for: text(TEXT_MAX.condition, 'Words that stand on the page, such as the name of the product'),
      every: { type: 'number', min: 1, max: 60 * 24 * 7, description: 'Minutes between two looks' },
      tell_when: tellWhen,
      stop_when: stopWhen,
      to,
      at_night: {
        type: 'text',
        max: 10,
        description: 'yes: notify in the quiet hours too',
        words: { yes: ['true', '1'], no: ['false', '0'] },
      },
    },
  },
  jobs_list: { description: "List the user's reminders, routines, monitors and tasks.", example: '{}', args: {} },
  job_set: {
    description: 'Pause, stop or resume one job, the morning brief (brief) or everything (all).',
    example: '{"id": "j_12", "state": "paused", "until": "mon"}',
    args: {
      id: { ...id('The job id, brief or all'), required: true },
      state: {
        type: 'text',
        required: true,
        max: 20,
        description: 'paused, off, on or less (its results go to the morning brief)',
        words: {
          paused: ['pause'],
          off: ['stop', 'stopped', 'ended', 'end'],
          on: ['resume', 'resumed', 'start'],
          less: ['quieter', 'less of this', 'brief'],
        },
      },
      until: day('Only for paused, when it goes on: a clock time (15:00), +1h, or a day'),
    },
  },
  activity_read: {
    description: 'See what ran, what the user was told, and why. With an id: one message, run or job in full.',
    example: '{"since": "today"}',
    args: {
      since: { type: 'text', max: 40, description: 'The first day: today, yesterday, -7d or a date. Default -1d' },
      id: id('A message, run or job id'),
      max: { type: 'number', min: 1, max: ACTIVITY_MAX_ITEMS, description: 'How many items. Default 20' },
      part: { type: 'number', min: 1, max: 99, description: 'The part of a long text' },
    },
    aliases: { limit: 'max' },
  },
  skill_open: {
    description: 'Open one of the skills named in the instructions.',
    example: '{"name": "plan-my-day"}',
    args: { name: { type: 'text', required: true, max: 64, description: 'The skill name' } },
  },
  job_data: {
    description: 'What the app has for this background job, and what the user was told last time.',
    example: '{}',
    args: { part: { type: 'number', min: 1, max: 99, description: 'The part of a long text' } },
  },
};

export type PersonalArgs = Record<string, string | number>;
export type ArgsRead = { ok: true; args: PersonalArgs } | { ok: false; code: string; sentence: string };

export function isPersonalTool(name: string): name is PersonalToolName {
  return (PERSONAL_TOOL_NAMES as readonly string[]).includes(name);
}

/** What small models write for "I leave this out". */
const LEFT_OUT = ['none', 'null', 'n/a', 'undefined', '-'];

function isLeftOut(name: string, value: string): boolean {
  const word = value.toLowerCase();
  return LEFT_OUT.includes(word) || (name === 'id' && word === 'new');
}

/** The argument a name of a call means: its own, or the one of an alias that the call does not have as well. */
function argName({ args, aliases = {} }: ToolSpec, name: string, call: object): string | null {
  if (Object.hasOwn(args, name)) return name;
  const other = Object.hasOwn(aliases, name) ? aliases[name]! : null;
  return other === null || Object.hasOwn(call, other) ? null : other;
}

/** A name can be a sentence of a page: only one that looks like an argument is repeated to the model. */
function isPlainName(name: string): boolean {
  return (
    name.length <= 24 &&
    name
      .toLowerCase()
      .split('')
      .every((char) => char === '_' || (char >= 'a' && char <= 'z'))
  );
}

/** A `<day word>` copied from the instructions. */
export function isPlaceholder(value: string): boolean {
  return value.startsWith('<') && value.endsWith('>') && value.indexOf('>') === value.length - 1;
}

/** The value as text: a number or a yes-or-no written as itself, a list joined with commas; null for anything else. */
function asText(value: unknown): string | null {
  if (typeof value === 'string') return value.trim();
  if (typeof value === 'number' && Number.isFinite(value)) return String(value);
  if (typeof value === 'boolean') return String(value);
  if (Array.isArray(value) && value.every((item) => typeof item === 'string')) return value.join(',');
  return null;
}

/** A cut text never ends in half a character. */
function cutText(value: string, max: number): string {
  if (value.length <= max) return value;
  const end = value.charCodeAt(max - 1) >= 0xd800 && value.charCodeAt(max - 1) <= 0xdbff ? max - 1 : max;
  return value.slice(0, end).trimEnd();
}

function wordOf(spec: ArgSpec, value: string): string | null {
  const low = value.toLowerCase();
  for (const [word, others] of Object.entries(spec.words ?? {})) {
    if (word === low || others.includes(low)) return word;
  }
  return null;
}

function listed(words: readonly string[]): string {
  return words.length < 2 ? words.join('') : `${words.slice(0, -1).join(', ')} or ${words[words.length - 1]}`;
}

/** What is wrong with a call, and how a good one looks. */
export function callAgain(tool: PersonalToolName, what: string): string {
  return `${what} Call ${tool} again, for example with ${TOOL_SPECS[tool].example}`;
}

/** The arguments of a call as the tool takes them, or a refusal that shows the right call. */
export function readArgs(tool: PersonalToolName, raw: unknown): ArgsRead {
  const spec = TOOL_SPECS[tool];
  const refuse = (what: string, code = 'bad-request'): ArgsRead => ({
    ok: false,
    code,
    sentence: callAgain(tool, what),
  });
  if (raw !== undefined && raw !== null && (typeof raw !== 'object' || Array.isArray(raw))) {
    return refuse('The input must be one object.');
  }
  const args: PersonalArgs = {};
  const names = Object.keys(spec.args);
  // Whatever a call writes here, the answer is the same.
  if (names.length === 0) return { ok: true, args };
  const call = (raw ?? {}) as Record<string, unknown>;
  for (const [key, value] of Object.entries(call)) {
    const name = argName(spec, key, call);
    if (name === null) {
      const what = isPlainName(key) ? `There is no "${key}".` : 'There is a wrong name.';
      return refuse(`${what} It takes ${listed(names)}.`);
    }
    const arg = spec.args[name]!;
    if (value === null || value === undefined) continue;
    const given = asText(value);
    if (given === null) return refuse(`"${name}" must be ${arg.type === 'number' ? 'a number' : 'text'}.`);
    if (given === '' || isPlaceholder(given)) continue;
    if (arg.required !== true && arg.words === undefined && isLeftOut(name, given)) continue;
    if (arg.type === 'number') {
      const n = Number(given);
      if (!Number.isFinite(n)) return refuse(`"${name}" must be a number.`);
      // A 0 in a field that starts at 1 is a field the model filled for form's sake.
      if (Math.round(n) >= (arg.min ?? 0)) args[name] = Math.min(arg.max, Math.round(n));
    } else if (arg.words !== undefined) {
      const word = wordOf(arg, given);
      if (word === null) return refuse(`"${name}" takes ${listed(Object.keys(arg.words))}.`);
      args[name] = word;
    } else if (given.length > arg.max && arg.cut !== true) {
      return refuse(`"${name}" can have ${arg.max} characters. Make it shorter.`, 'too-long');
    } else {
      args[name] = cutText(given, arg.max);
    }
  }
  for (const [name, arg] of Object.entries(spec.args)) {
    if (arg.required === true && args[name] === undefined) return refuse(`"${name}" is missing.`);
  }
  return { ok: true, args };
}

function schemaOf(spec: ToolSpec): Record<string, unknown> {
  const properties: Record<string, unknown> = {};
  for (const [name, arg] of Object.entries(spec.args)) {
    properties[name] =
      arg.type === 'number'
        ? { type: 'integer', minimum: arg.min ?? 0, maximum: arg.max, description: arg.description }
        : {
            type: 'string',
            ...(arg.words === undefined ? { maxLength: arg.max } : { enum: Object.keys(arg.words) }),
            description: arg.description,
          };
  }
  return {
    type: 'object',
    additionalProperties: false,
    required: Object.keys(spec.args).filter((name) => spec.args[name]!.required === true),
    properties,
  };
}

/** The `tools/list` entries of `names`. */
export function toolDefinitions(names: readonly PersonalToolName[]): Array<Record<string, unknown>> {
  return names.map((name) => ({
    name,
    description: TOOL_SPECS[name].description,
    inputSchema: schemaOf(TOOL_SPECS[name]),
  }));
}
