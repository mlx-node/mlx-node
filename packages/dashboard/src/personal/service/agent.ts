/** What the agent host of Personal gets: the tools with their keys, the prompts, and the check of each web call. */

import { readHead, refusalText } from '../../chat/personal/result-text.js';
import { pastedTexts } from '../../chat/typed-words.js';
import { PersonalBroker } from '../broker.js';
import { privateForWeb, privateRefusal } from '../evidence.js';
import { answeredCards, nowBlock } from '../now-block.js';
import type { KeyKind, PersonalAgentSource, PersonalStore, PersonalTools, SaidRow, ThreadPrompt } from '../ports.js';
import { threadSystem } from '../prompts.js';
import { type PersonalSkill, readPersonalSkills, skillLines } from '../skills.js';
import { PersonalToolbox } from '../tools.js';
import type { ComingItem, NoteChange, PersonalMessage, PersonalNote } from '../types.js';
import { withoutNotes } from './away-store.js';
import type { PersonalCore } from './core.js';
import type { EngineDesk } from './engine.js';
import type { JobDesk } from './jobs.js';
import { subjectOf } from './subject.js';
import type { ThreadDesk } from './thread.js';

const TOLD_ROWS = 50;
const TYPED_ROWS = 400;
const CHANGES_MAX = 200;
const NOTES_STAY =
  'The model runs on another computer, and the user has not allowed notes to go there. Tell them that they can allow it in the settings of Personal.';
const NOTES_IN_CHAT =
  'This part of the conversation has your notes, and the engine is on another computer now. Your message starts a new part once no answer runs and no message waits here. You can also allow notes to go there in the settings of Personal.';
const NOT_NOW = 'The web is not there for this chat now. Answer without it.';

/** A call with one of these made or changed something, so the answer did not only promise. */
const RECORDS: ReadonlySet<string> = new Set([
  'saved',
  'known',
  'forgotten',
  'reminder',
  'task',
  'draft',
  'changed',
  'job-set',
]);

export interface AgentParts {
  engine: EngineDesk;
  thread: ThreadDesk;
  jobs: JobDesk;
  next(): ComingItem | null;
  /** The switches as the tools use them. */
  settings: Pick<ConstructorParameters<typeof PersonalToolbox>[0], 'setSettings' | 'pause' | 'resume'>;
}

export class AgentSide implements PersonalAgentSource {
  private readonly broker: PersonalBroker;
  private readonly skills: readonly PersonalSkill[];

  constructor(
    private readonly core: PersonalCore,
    private readonly parts: AgentParts,
  ) {
    this.skills = this.readSkills();
    this.broker = new PersonalBroker({ dir: core.deps.dir, tools: this.tools() });
  }

  /** Without its skills the agent still remembers and reminds. */
  private readSkills(): PersonalSkill[] {
    try {
      return readPersonalSkills(this.core.deps.skillsDir);
    } catch {
      this.core.deps.onFault?.('skills');
      return [];
    }
  }

  // ---- The tools -------------------------------------------------------------------------------------------------

  private tools(): PersonalTools {
    const { core, parts } = this;
    const run = this.toolbox(() => core.store());
    const thread = this.toolbox(() => this.readingStore(this.shownStore()));
    return {
      call: async (call, signal) => {
        if (call.kind !== 'thread') return run.call(call, signal);
        if (call.tool === 'memory_search' && core.notesStay()) return refusalText('notes-stay', NOTES_STAY);
        const answer = await thread.call(call, signal);
        const head = readHead(answer);
        if (RECORDS.has(head?.kind ?? '')) parts.thread.madeRecord();
        if (head?.kind === 'saved' || head?.kind === 'known') parts.thread.gotNotes([head.id]);
        const isDraftOfPage = (): boolean =>
          core
            .store()
            .jobs({ states: ['draft'] })
            .some((job) => parts.jobs.isOfPage(job));
        // What runs said can quote the pages they read.
        if (
          head?.kind === 'detail' ||
          (head?.kind === 'activity' && head.count > 0) ||
          (head?.kind === 'jobs' && isDraftOfPage())
        ) {
          parts.thread.markRead(call.sessionId);
        }
        return answer;
      },
    };
  }

  private toolbox(store: () => PersonalStore): PersonalToolbox {
    const { core, skills } = this;
    const { engine, thread, jobs, settings } = this.parts;
    return new PersonalToolbox({
      ...settings,
      get store() {
        return store();
      },
      skills,
      isOn: () => this.serves(),
      settings: () => core.settings(),
      isPaused: () => core.isPaused(),
      webOn: () => core.deps.webRules() !== null,
      notesStay: () => core.notesStay(),
      turn: (sessionId) => {
        const typed = thread.typed(sessionId);
        if (typed === null) return null;
        return { typed, addresses: core.deps.thread.addresses(sessionId), hasRead: thread.hasRead(sessionId) };
      },
      reads: (runId) => engine.readsOf(runId),
      runs: { jobData: (runId, part) => core.room?.runner.jobData(runId, part) ?? null },
      preview: (input) => jobs.preview(input, 'agent'),
      startRun: (jobId) => core.live().runner.runNow(jobId),
      setJobState: (jobId, state, until) => void jobs.changeState(jobId, state, until),
      now: () => core.now(),
      homeDir: core.deps.homeDir,
      onFault: (tool) => core.deps.onFault?.(tool),
    });
  }

  /** What the agent of the thread may read of the store now. */
  private shownStore(): PersonalStore {
    const store = this.core.store();
    return this.core.notesStay() ? withoutNotes(store) : store;
  }

  /**
   * The store of the thread's tools. A note that a search found is one that this session knows from now on, and an
   * earlier answer that stood beside a page brings its words along.
   */
  private readingStore(store: PersonalStore): PersonalStore {
    return Object.create(store, {
      usedNotes: {
        value: (ids: readonly string[], at: number): void => {
          this.parts.thread.gotNotes(ids);
          store.usedNotes(ids, at);
        },
      },
      searchSaid: {
        value: (query: string, max: number): SaidRow[] => {
          const { thread } = this.parts;
          const rows = store.searchSaid(query, max);
          const live = thread.liveId();
          const isRead = rows.some(
            (row) => (row.who === 'agent' || row.about !== null) && thread.didRead(row.sessionId),
          );
          if (live !== null && isRead) thread.markRead(live);
          return rows;
        },
      },
    }) as PersonalStore;
  }

  // ---- The keys --------------------------------------------------------------------------------------------------

  serves(): boolean {
    const { isAtWork, room, saved } = this.core;
    return isAtWork && room !== null && saved.on;
  }

  get endpoint(): string {
    return this.broker.endpoint;
  }

  issueKey(kind: KeyKind, runId: string | null = null): string | null {
    return this.serves() ? this.broker.issue(kind, runId) : null;
  }

  bindKey(key: string, sessionId: string): void {
    this.broker.bind(key, sessionId);
  }

  revokeKey(key: string | null): void {
    this.broker.revoke(key);
  }

  revokeAll(): void {
    this.broker.revokeAll();
  }

  /** The socket is made in the folder of Personal, so only while Personal works. */
  async fresh(): Promise<void> {
    if (this.serves()) await this.core.attemptWait('broker', () => this.broker.listen());
  }

  secretNeedles(): string[] {
    return this.broker.liveKeys();
  }

  async makeWay(): Promise<void> {
    await this.core.room?.runner.makeWay();
  }

  close(): Promise<void> {
    return this.broker.close();
  }

  // ---- The words -------------------------------------------------------------------------------------------------

  threadSystem({ web }: { web: string | null }): string {
    return threadSystem({ agentName: this.core.saved.settings.agentName, skills: skillLines(this.skills), web });
  }

  note({
    sessionId,
    first,
    prompt,
  }: {
    sessionId: string;
    first: boolean;
    prompt: ThreadPrompt;
  }): { text: string; addresses: string[] } | null {
    const { core, parts } = this;
    const session = this.serves() ? core.store().session(sessionId) : null;
    if (session === null) return null;
    const store = this.shownStore();
    const lastTyped = this.lastTyped(store);
    const isOn = store.jobs({ kinds: ['monitor', 'routine'], states: ['on'] });
    const monitors = isOn.filter((job) => job.kind === 'monitor').length;
    const noteChanges = core.notesStay()
      ? null
      : {
          // An older change stands in the message before this one.
          changes: store.noteChanges({ limit: CHANGES_MAX, since: Math.max(session.startedAt, lastTyped) }),
          notes: store.notes(),
        };
    const about = subjectOf(store, prompt.about);
    const cards = answeredCards(
      [...store.jobs({ states: ['on', 'paused'] }), ...store.endedJobs(CHANGES_MAX)],
      lastTyped === 0 ? session.startedAt : lastTyped,
    );
    const block = nowBlock({
      ...core.clock(),
      web: core.deps.webRules() !== null,
      paused: core.isPaused() ? { until: core.saved.pausedUntil } : null,
      next: parts.next(),
      monitors,
      routines: isOn.length - monitors,
      pasted: pastedTexts(prompt.pasted),
      noteChanges,
      cards,
      about,
      told: store.messages({ limit: TOLD_ROWS, since: lastTyped }),
      setNothing: parts.thread.notSet !== null,
      first: first ? { user: parts.thread.aboutUser(), earlier: parts.thread.earlierOf(session) } : null,
    });
    // The title of a card that the user did not want can still be the words of a page.
    const named = [...(about?.type === 'job' ? [about.job] : []), ...cards.filter((job) => job.state === 'ended')];
    const isOfPage = named.some((job) => parts.jobs.isOfPage(job));
    if (isOfPage || block.messages.some((message) => quotesPages(store, message))) parts.thread.markRead(sessionId);
    if (noteChanges !== null) parts.thread.gotNotes([...block.noteIds, ...shownNotes(noteChanges)]);
    return { text: block.text, addresses: block.addresses };
  }

  /** What the host may open again after a restart. Any session: one that loads need not be the live one. */
  typed(sessionId: string): string[] {
    if (!this.serves()) return [];
    const rows = this.core.store().said({ sessionId, limit: TYPED_ROWS, last: true, hidden: true });
    return rows.filter((row) => row.who === 'user').map((row) => row.text);
  }

  /** When the user wrote last, in this session or one before it. */
  private lastTyped(store: PersonalStore): number {
    const rows = store.said({ limit: 40, last: true, hidden: true });
    return rows.findLast((row) => row.who === 'user')?.at ?? 0;
  }

  /** A message that waited, or one behind it, still goes to the old session, which can hold notes. */
  refuseSend(sessionId: string): string | null {
    const session = this.serves() && this.core.notesStay() ? this.core.store().session(sessionId) : null;
    return session !== null && this.parts.thread.hasNotes(session) ? NOTES_IN_CHAT : null;
  }

  refuseWeb({
    sessionId,
    tool,
    value,
  }: {
    sessionId: string;
    tool: 'web_search' | 'web_fetch';
    value: string;
  }): string | null {
    const typed = this.serves() ? this.parts.thread.typed(sessionId) : null;
    if (typed === null) return NOT_NOW;
    const why = privateForWeb({
      text: value,
      typed,
      notes: this.core.store().notes(),
      ...(tool === 'web_fetch' ? { known: this.core.deps.thread.addresses(sessionId) } : {}),
    });
    return why === null ? null : privateRefusal(why);
  }
}

/** The notes that the block names with their words. What the agent saved itself comes from this very chat. */
function shownNotes({ changes, notes }: { changes: readonly NoteChange[]; notes: readonly PersonalNote[] }): string[] {
  const live = new Set(notes.map((note) => note.id));
  return changes.filter(({ by, noteId }) => by !== 'agent' && live.has(noteId)).map(({ noteId }) => noteId);
}

/**
 * Its words can be from somebody else: a job wrote them that reads the web, the names of files, or what other jobs
 * said, or one that is gone and nobody knows.
 */
function quotesPages(store: PersonalStore, message: PersonalMessage): boolean {
  if (message.kind === 'reminder' || message.kind === 'hello') return false;
  if (message.kind === 'monitor' || message.sources.some((source) => source.url !== null)) return true;
  // A brief takes its lines from the results of jobs, and those without a point stand in its report.
  const jobs = [message, ...message.points].flatMap(({ jobId }) => jobId ?? []);
  return jobs.some((id) => store.job(id)?.reads !== 'nothing') || (message.kind === 'brief' && message.hasReport);
}
