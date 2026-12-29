/**
 * The tools of `mlx_personal` on the host's side: each call is checked here again, whatever its server let through. A
 * run gets only what its key may read; the thread changes notes and jobs, and a new routine or monitor stays off until
 * the user turns it on.
 */

import { isPersonalTool, readArgs, type PersonalArgs, type PersonalToolName } from '../chat/personal/args.js';
import { errorText } from '../chat/personal/result-text.js';
import type { PersonalTools, ToolCall } from './ports.js';
import {
  answer,
  numberArg,
  refuse,
  refuseCall,
  textArg,
  type ToolContext,
  type ToolDeps,
  type ToolTurn,
} from './tool-context.js';
import { monitorDraft, routineDraft } from './tool-drafts.js';
import { jobOf, reminderSet, taskStart } from './tool-jobs.js';
import { memoryForget, memorySave, memorySearch } from './tool-notes.js';
import { activityRead, jobSet, jobsList } from './tool-records.js';
import { cleanTitle } from './tool-title.js';
import type { JobReads } from './types.js';
import { zoneOf } from './zone-time.js';

export type { ToolDeps, ToolTurn } from './tool-context.js';

type Context = ToolContext & { isPaused: boolean };
type Tool = (ctx: Context, args: PersonalArgs) => string | Promise<string>;

/** Every tool but `job_data`, which belongs to one run. */
const TOOLS: Readonly<Record<Exclude<PersonalToolName, 'job_data'>, Tool>> = {
  memory_search: memorySearch,
  memory_save: memorySave,
  memory_forget: memoryForget,
  reminder_set: reminderSet,
  task_start: taskStart,
  routine_draft: routineDraft,
  monitor_draft: monitorDraft,
  jobs_list: jobsList,
  job_set: jobSet,
  activity_read: activityRead,
  skill_open: skillOpen,
};

/** What a run may call beside `job_data`: a run that reads the web or an account never sees a note. */
const RUN_TOOLS: Readonly<Record<JobReads, readonly PersonalToolName[]>> = {
  private: ['memory_search', 'jobs_list', 'activity_read'],
  web: [],
  mail: [],
  messages: [],
  github: [],
  nothing: [],
};

export class PersonalToolbox implements PersonalTools {
  /** `isPaused`: the user paused Personal, so routines, monitors and the brief wait. */
  constructor(private readonly deps: ToolDeps & { isPaused?(): boolean }) {}

  async call(call: ToolCall, signal: AbortSignal): Promise<string> {
    try {
      return await this.answer(call, signal);
    } catch {
      if (signal.aborted) return errorText('timeout');
      this.deps.onFault?.(isPersonalTool(call.tool) ? call.tool : 'call');
      return errorText('failed');
    }
  }

  private async answer(call: ToolCall, signal: AbortSignal): Promise<string> {
    if (!this.deps.isOn() || signal.aborted) return errorText(signal.aborted ? 'timeout' : 'off');
    if (!isPersonalTool(call.tool)) return errorText('not-allowed');
    const { tool } = call;
    const read = readArgs(tool, call.args);
    if (call.kind === 'run') {
      const reads = call.runId === null ? null : this.deps.reads(call.runId);
      if (reads === null) return errorText('off');
      if (tool !== 'job_data' && !RUN_TOOLS[reads].includes(tool)) return errorText('not-allowed');
      if (!read.ok) return refuse(read.code, read.sentence);
      if (tool === 'job_data') return this.jobData(call.runId!, numberArg(read.args, 'part') ?? 1);
      return TOOLS[tool](this.context(call, { typed: [], addresses: [] }, signal), read.args);
    }
    if (tool === 'job_data') return errorText('not-allowed');
    const turn = this.deps.turn(call.sessionId);
    if (turn === null) return errorText('off');
    if (!read.ok) return refuse(read.code, read.sentence);
    const ctx = this.context(call, turn, signal);
    const args = { ...read.args };
    const title = textArg(args, 'title');
    if (title !== undefined) args.title = cleanTitle(title, [...turn.typed, titleOf(ctx, args)]);
    if (args.title === '') return refuseCall(tool, '"title" needs words, and no link.');
    return TOOLS[tool](ctx, args);
  }

  private context(call: ToolCall, turn: ToolTurn, signal: AbortSignal): Context {
    const { deps } = this;
    const settings = deps.settings();
    return {
      deps,
      settings,
      signal,
      store: deps.store,
      sessionId: call.sessionId,
      runId: call.kind === 'run' ? call.runId : null,
      typed: turn.typed,
      addresses: turn.addresses,
      hasRead: turn.hasRead ?? false,
      isSealed: turn.isSealed ?? false,
      isPaused: deps.isPaused?.() ?? false,
      clock: { now: deps.now?.() ?? Date.now(), zone: zoneOf(settings.timeZone) },
    };
  }

  private jobData(runId: string, part: number): string {
    const data = this.deps.runs.jobData(runId, part);
    if (data === null) return refuse('not-found', 'There is no such part. Go on with what you have.');
    return answer(
      { kind: 'job-data', part: data.part, parts: data.parts },
      data.text,
      data.part < data.parts ? `For more call job_data with "part": ${data.part + 1}.` : null,
    );
  }
}

/** The title that the job has already, for a call that changes one: an address in it stays. */
function titleOf({ store }: ToolContext, args: PersonalArgs): string {
  const id = textArg(args, 'id');
  return id === undefined ? '' : (jobOf(store, id)?.title ?? '');
}

function skillOpen(ctx: ToolContext, args: PersonalArgs): string {
  const { skills } = ctx.deps;
  const name = textArg(args, 'name')!.toLowerCase();
  const skill = skills.find((one) => one.name === name);
  if (skill !== undefined) return answer({ kind: 'skill', name: skill.name }, skill.body);
  return refuse('not-found', `There is no such skill. There are ${skills.map((one) => one.name).join(', ')}.`);
}
