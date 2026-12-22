/** What every tool of `mlx_personal` works with, and the forms of its answers. */

import { callAgain, type PersonalArgs, type PersonalToolName } from '../chat/personal/args.js';
import { headLine, refusalText, type PersonalHead } from '../chat/personal/result-text.js';
import type { DayClock } from './day-words.js';
import type { PersonalStore, RunDataSource } from './ports.js';
import type { PersonalSkill } from './skills.js';
import { fitLines } from './tool-text.js';
import type { JobInput, JobPreview, JobReads, PersonalRun, PersonalSettings } from './types.js';

/** What the user has typed and what the agent has seen in a session of the thread. */
export interface ToolTurn {
  /** The typed words of the session, oldest first, the message of this turn last. Never a pasted part or a file. */
  typed: readonly string[];
  /** The session's list for `web_fetch`: addresses the user typed, a search listed or a page linked to. */
  addresses: readonly string[];
  /**
   * Since the user's last message the agent has read a page, a search result, a file or pasted text. What it does now
   * may be the wish of that text, so a tool that changes something looks for the wish in the user's own words.
   */
  hasRead?: boolean;
}

/** What the tools need from the rest of Personal. */
export interface ToolDeps {
  store: PersonalStore;
  skills: readonly PersonalSkill[];
  /** Personal is on, and its store works. */
  isOn(): boolean;
  settings(): PersonalSettings;
  setSettings(patch: Partial<PersonalSettings>): void;
  /** A search provider is set. */
  webOn(): boolean;
  /** The model is on another computer, and no words of a note go there. */
  notesStay?(): boolean;
  /** Null for a session that is not the live one of the thread. */
  turn(sessionId: string): ToolTurn | null;
  /** What a run may read, as it was when the run started; null when it does not run now. */
  reads(runId: string): JobReads | null;
  /** What `job_data` answers. */
  runs: RunDataSource;
  /** The plan and the target checked as for the form, for a target that the agent wrote: it sends nothing. */
  preview(input: JobInput): Promise<JobPreview>;
  /** A run of the job now, as Run now does it. Null when none could be made. */
  startRun(jobId: string): PersonalRun | null;
  /** The one way to turn a job on, pause it or end it, with all that goes with it. `until`: only for `paused`. */
  setJobState(jobId: string, state: 'on' | 'paused' | 'ended', until: number | null): void;
  /** Pauses Personal. Null: until the user resumes it. */
  pause(until: number | null): void;
  resume(): void;
  now?(): number;
  /** For `~` in the path of a folder. */
  homeDir?: string;
  /** A tool failed by an error of the app. Holds no text of the user. */
  onFault?(tool: string): void;
}

export interface ToolContext {
  deps: ToolDeps;
  store: PersonalStore;
  settings: PersonalSettings;
  sessionId: string;
  clock: DayClock;
  typed: readonly string[];
  addresses: readonly string[];
  /** As in `ToolTurn`. */
  hasRead: boolean;
  signal: AbortSignal;
}

/** The message the user typed for this turn; '' when the turn has none. */
export function typedNow(ctx: ToolContext): string {
  return ctx.typed.at(-1) ?? '';
}

export function textArg(args: PersonalArgs, name: string): string | undefined {
  const value = args[name];
  return typeof value === 'string' ? value : undefined;
}

export function numberArg(args: PersonalArgs, name: string): number | undefined {
  const value = args[name];
  return typeof value === 'number' ? value : undefined;
}

/** A result: its first line for the page, then short lines for the model. An empty line is kept, a null one is not. */
export function answer(head: Exclude<PersonalHead, { kind: 'error' }>, ...lines: ReadonlyArray<string | null>): string {
  return fitLines([headLine(head), ...lines.filter((line) => line !== null)]);
}

export function refuse(code: string, sentence: string): string {
  return refusalText(code, sentence);
}

/** A call that is missing something, with how it should look. */
export function refuseCall(tool: PersonalToolName, what: string): string {
  return refusalText('bad-request', callAgain(tool, what));
}
