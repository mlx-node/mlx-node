/**
 * The whole app with Personal ({@link personalApp}) on the scripted fake agent, whose calls reach the app as the ones
 * of the real one do, and on a fake engine.
 */

import { writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { onTestFinished } from 'vite-plus/test';

import type { PersonalJob, PersonalRun, PersonalState } from '../../src/personal/types.js';
import { FAKE_AGENT, readRecords, readScenario, type Json } from './chat-fake.js';
import { startFakeEngine, type FakeEngine } from './fake-engine.js';
import { eventually, personalApp, type PersonalApp, type PersonalAppOptions } from './personal-app.js';
import { told } from './personal-fakes.js';
import { MINUTE, tempDir } from './personal-store.js';

export const DONE = [
  { turnCompleted: { inputTokens: 400, outputTokens: 30, totalTokens: 430 } },
  { end: { stopReason: 'end_turn' } },
];
export const answers = (value: unknown, first: Json[] = []): Json => ({
  steps: [...first, { end: { stopReason: 'end_turn', meta: { structuredOutput: value } } }],
});

export interface Script {
  prompts?: Json[];
  runs?: Json[];
  /** What Chat's agent answers. */
  chat?: Json[];
  /** The models the agent lists. */
  models?: string[];
}

export interface App extends PersonalApp {
  engine: FakeEngine;
  /** What the agents got with this method, oldest first. */
  sent(method: string): Json[];
  /** For the next agent process: each reads its script when it starts. */
  script(next: Script): void;
  /** The process ids of the agents, oldest first. */
  agents(): number[];
}

export async function app(script: Script, more: Partial<PersonalAppOptions> = {}): Promise<App> {
  const engine = await startFakeEngine();
  onTestFinished(() => engine.close());
  const dir = tempDir();
  const scenario = join(dir, 'scenario.json');
  const recordTo = join(dir, 'record.jsonl');
  const basic = readScenario('chat-basic');
  const write = ({ prompts, runs, chat, models = ['qwen3.5-4b'] }: Script): void => {
    const listed = models.map((modelId) => ({ modelId, totalContextTokens: 32_768 }));
    const own = { personal: { prompts, runs }, ...(chat === undefined ? {} : { prompts: chat }) };
    const initialize = { ...(basic.initialize as Json), models: listed };
    writeFileSync(scenario, JSON.stringify({ ...basic, recordTo, initialize, ...own }));
  };
  write(script);
  const agent = { command: process.execPath, args: [FAKE_AGENT, scenario] };
  const personal = await personalApp({ agent, engineUrl: engine.url, ...more });
  return Object.assign(personal, {
    engine,
    sent: (method: string) =>
      readRecords(recordTo)
        .filter((row) => row.kind === 'in' && (row.msg as Json).method === method)
        .map((row) => (row.msg as Json).params as Json),
    script: write,
    agents: () =>
      readRecords(recordTo)
        .filter((row) => row.kind === 'start')
        .map((row) => row.pid as number),
  });
}

/** A run that still works when the test ends. */
export const WORKS: Json = answers(told('Late.'), [{ sleepMs: 30_000 }]);
export const task = (more: Json = {}): Json => ({
  kind: 'task',
  title: 'Compare routers',
  task: 'Compare them.',
  tellWhen: '',
  stopWhen: '',
  reads: 'nothing',
  delivery: 'message',
  plan: { type: 'once', at: 0 },
  target: null,
  atNight: false,
  ...more,
});
export const now = async (it: PersonalApp): Promise<PersonalState['now']> => (await it.state()).now;

/** A task that is at work on the agent. */
export async function working(it: PersonalApp): Promise<string> {
  await it.after(MINUTE);
  const { job } = (await it.post('jobs', task())) as { job: PersonalJob };
  await eventually(async () => (await now(it)).running?.step !== undefined);
  await eventually(async () => (await runOf(it, job.id))?.sessionId !== null);
  return job.id;
}
export const runOf = async (it: PersonalApp, jobId: string): Promise<PersonalRun | null> => {
  const { job, runs } = (await it.get(`jobs/${jobId}`)) as { job: PersonalJob; runs: PersonalRun[] };
  return job.live ?? runs[0] ?? null;
};
