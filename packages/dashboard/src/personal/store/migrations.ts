/**
 * The tables of `personal.sqlite`, one step for each version of the file. A step that shipped is never changed: a new
 * one goes to the end. `PRAGMA user_version` holds the number of steps a file has.
 *
 * `n` is the number in an id (`n_31`, `j_12`). AUTOINCREMENT never gives a number again, also after a delete: an old
 * notification or a phone that was away must not reach another row.
 */

const VERSION_1 = `
CREATE TABLE meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TABLE sessions (
  n INTEGER PRIMARY KEY AUTOINCREMENT,
  id TEXT NOT NULL UNIQUE,
  started_at INTEGER NOT NULL,
  last_at INTEGER NOT NULL,
  ended_at INTEGER,
  why TEXT NOT NULL,
  closed_files TEXT NOT NULL,
  note_ids TEXT NOT NULL,
  web INTEGER NOT NULL CHECK (web IN (0, 1)),
  handover TEXT,
  handover_seq INTEGER
) STRICT;

-- Agent sessions that no row names any more and whose files still have to go. given: how many trims told of it.
CREATE TABLE loose_sessions (
  id TEXT PRIMARY KEY,
  given INTEGER NOT NULL DEFAULT 0
) STRICT, WITHOUT ROWID;

-- words: the text as the word search reads it, see word-search.ts.
CREATE TABLE said (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  who TEXT NOT NULL,
  at INTEGER NOT NULL,
  text TEXT NOT NULL,
  about TEXT,
  words TEXT NOT NULL
) STRICT;
CREATE INDEX said_session ON said(session_id, seq);
CREATE INDEX said_at ON said(at);

CREATE TABLE notes (
  n INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  text TEXT NOT NULL,
  quote TEXT,
  by TEXT NOT NULL,
  session_id TEXT,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  used_at INTEGER,
  expires_at INTEGER,
  pinned INTEGER NOT NULL CHECK (pinned IN (0, 1)),
  gone TEXT CHECK (gone IN ('forgot', 'ended')),
  gone_at INTEGER
) STRICT;
CREATE INDEX notes_gone ON notes(gone_at) WHERE gone IS NOT NULL;

-- was: JSON of what Undo puts back. undoes: the change this one took back.
-- No reference to notes: the empty line of a forgotten note stays longer than the note.
CREATE TABLE note_changes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  note INTEGER NOT NULL,
  at INTEGER NOT NULL,
  by TEXT NOT NULL,
  op TEXT NOT NULL,
  text TEXT NOT NULL,
  before TEXT,
  was TEXT,
  batch TEXT,
  undoes INTEGER,
  undone INTEGER NOT NULL DEFAULT 0 CHECK (undone IN (0, 1))
) STRICT;
CREATE INDEX note_changes_note ON note_changes(note, id);
CREATE INDEX note_changes_at ON note_changes(at);
CREATE INDEX note_changes_batch ON note_changes(batch) WHERE batch IS NOT NULL;

-- A said row is hidden while a change of the kind forget holds it. Two notes can hide one row.
CREATE TABLE said_hidden (
  seq INTEGER NOT NULL REFERENCES said(seq) ON DELETE CASCADE,
  change INTEGER NOT NULL REFERENCES note_changes(id) ON DELETE CASCADE,
  PRIMARY KEY (seq, change)
) STRICT, WITHOUT ROWID;
CREATE INDEX said_hidden_change ON said_hidden(change);

-- version: grows when what the job does or when it runs changes, so a run knows that its result is about an old job.
CREATE TABLE jobs (
  n INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  task TEXT NOT NULL,
  tell_when TEXT NOT NULL,
  stop_when TEXT NOT NULL,
  reads TEXT NOT NULL,
  delivery TEXT NOT NULL,
  plan TEXT NOT NULL,
  target TEXT,
  at_night INTEGER NOT NULL CHECK (at_night IN (0, 1)),
  state TEXT NOT NULL,
  by TEXT NOT NULL,
  quote TEXT,
  session_id TEXT,
  created_at INTEGER NOT NULL,
  updated_at INTEGER NOT NULL,
  version INTEGER NOT NULL DEFAULT 1,
  next_at INTEGER,
  paused_until INTEGER,
  proposal TEXT,
  answers TEXT NOT NULL DEFAULT '[]',
  addresses TEXT NOT NULL,
  fails INTEGER NOT NULL DEFAULT 0,
  problem TEXT,
  seen TEXT,
  checked_at INTEGER,
  changed_at INTEGER,
  ended_at INTEGER,
  deleted_at INTEGER
) STRICT;
CREATE INDEX jobs_due ON jobs(next_at) WHERE state = 'on' AND deleted_at IS NULL;
CREATE INDEX jobs_ended ON jobs(ended_at, n) WHERE state = 'ended';

-- The looks of one monitor on one local day that saw no change.
CREATE TABLE looks (
  job INTEGER NOT NULL REFERENCES jobs(n) ON DELETE CASCADE,
  day TEXT NOT NULL,
  count INTEGER NOT NULL,
  last_at INTEGER NOT NULL,
  PRIMARY KEY (job, day)
) STRICT, WITHOUT ROWID;
CREATE INDEX looks_at ON looks(last_at);

-- owner: the job's id, or the kind of the app's own work. It outlives the job, so one slot stays used.
-- day: the local day of the claim, as the user's zone was then.
CREATE TABLE runs (
  n INTEGER PRIMARY KEY AUTOINCREMENT,
  owner TEXT NOT NULL,
  slot TEXT NOT NULL,
  job INTEGER REFERENCES jobs(n) ON DELETE SET NULL,
  job_version INTEGER,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  cause TEXT NOT NULL,
  state TEXT NOT NULL,
  day TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  started_at INTEGER,
  ended_at INTEGER,
  result TEXT,
  why TEXT NOT NULL DEFAULT '',
  session_id TEXT,
  model TEXT,
  tokens INTEGER,
  sources TEXT NOT NULL DEFAULT '[]',
  input TEXT,
  input_sources TEXT NOT NULL,
  output TEXT,
  cuts INTEGER NOT NULL DEFAULT 0,
  UNIQUE (owner, slot)
) STRICT;
CREATE INDEX runs_open ON runs(n) WHERE ended_at IS NULL;
CREATE INDEX runs_ended ON runs(ended_at) WHERE ended_at IS NOT NULL;
CREATE INDEX runs_told ON runs(ended_at) WHERE result IN ('told', 'brief');
CREATE INDEX runs_failed ON runs(ended_at) WHERE result IN ('failed', 'missed');
CREATE INDEX runs_started ON runs(started_at);
CREATE INDEX runs_job ON runs(job, n);

-- counted_at: when a notification of it counted against the day's limit.
CREATE TABLE messages (
  n INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  title TEXT NOT NULL,
  text TEXT NOT NULL,
  report TEXT,
  points TEXT NOT NULL,
  question TEXT,
  act_by INTEGER,
  sources TEXT NOT NULL,
  job INTEGER REFERENCES jobs(n) ON DELETE SET NULL,
  run INTEGER REFERENCES runs(n) ON DELETE SET NULL,
  made_at INTEGER NOT NULL,
  at INTEGER NOT NULL,
  state TEXT NOT NULL DEFAULT 'open',
  later_until INTEGER,
  reply TEXT,
  read_at INTEGER,
  silent INTEGER NOT NULL CHECK (silent IN (0, 1)),
  counts INTEGER NOT NULL CHECK (counts IN (0, 1)),
  notify_at INTEGER,
  notified_at INTEGER,
  counted_at INTEGER
) STRICT;
CREATE INDEX messages_at ON messages(at, n);
CREATE INDEX messages_open ON messages(at, n) WHERE state = 'open';
CREATE INDEX messages_later ON messages(later_until) WHERE state = 'later';
CREATE INDEX messages_job ON messages(job);
CREATE INDEX messages_run ON messages(run);
CREATE INDEX messages_counted ON messages(counted_at) WHERE counted_at IS NOT NULL;

CREATE TABLE brief_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at INTEGER NOT NULL,
  text TEXT NOT NULL,
  act_by INTEGER,
  sources TEXT NOT NULL,
  job INTEGER REFERENCES jobs(n) ON DELETE SET NULL
) STRICT;

CREATE TABLE events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  at INTEGER NOT NULL,
  title TEXT NOT NULL,
  detail TEXT NOT NULL
) STRICT;
CREATE INDEX events_at ON events(at);
`;

/**
 * web_after: the newest run of the job when it got the web; 0 when it had the web from the start. The runs up to it
 * could read the notes, so a run with the web is told nothing of them.
 * brief_items.run: the run that kept the line.
 */
const VERSION_2 = `
ALTER TABLE jobs ADD COLUMN web_after INTEGER NOT NULL DEFAULT 0;
ALTER TABLE brief_items ADD COLUMN run INTEGER REFERENCES runs(n) ON DELETE SET NULL;
`;

/** was_on: the user, or the agent for them, turned the job on at some time. */
const VERSION_3 = `
ALTER TABLE jobs ADD COLUMN was_on INTEGER NOT NULL DEFAULT 1 CHECK (was_on IN (0, 1));
UPDATE jobs SET was_on = 0 WHERE state = 'draft';
`;

export const MIGRATIONS: readonly string[] = [VERSION_1, VERSION_2, VERSION_3];
