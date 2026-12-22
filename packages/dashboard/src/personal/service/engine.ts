/**
 * The engine as Personal shares it with the user: when a run or a question of the app may start, what gives way when the
 * user types or sends, and what each run may read.
 */

import { sendMessage } from '../../chat/agent/select-model.js';
import { LocalAsker } from '../ask-json.js';
import { EngineGate } from '../engine-gate.js';
import type { HostRunEnd, HostRunInput, Presence, RunHost } from '../ports.js';
import type { JobReads } from '../types.js';
import type { PersonalCore } from './core.js';

export class EngineDesk {
  readonly gate: EngineGate;
  readonly asker: LocalAsker;
  /** The run host of the app, with a note of each run at work. */
  readonly runs: RunHost = { run: (input) => this.run(input) };
  /** Session names of the app's own requests: they are nobody's work. */
  private readonly own = new Set<string>();
  private readonly reading = new Map<string, JobReads>();
  private typedAt = 0;
  private presence: Presence | null = null;

  constructor(
    private readonly core: PersonalCore,
    private readonly isThreadBusy: () => boolean,
  ) {
    const { deps } = core;
    this.gate = new EngineGate({
      ...deps.engine,
      threadBusy: isThreadBusy,
      runWorks: () => core.room !== null && core.room.runner.running() !== null,
      asks: () => this.asker.isAsking(),
      typedAt: () => this.typedAt,
      presence: () => this.presence,
      modelId: () => core.saved.settings.modelId,
      own: this.own,
      now: () => core.now(),
    });
    this.asker = new LocalAsker({
      gate: (need, mayLoad) => this.gate.forAsk(need, mayLoad),
      send: deps.send ?? sendMessage,
      own: this.own,
    });
  }

  /** What a run may read, as it was when the run started; null when it does not run now. */
  readsOf(runId: string): JobReads | null {
    return this.reading.get(runId) ?? null;
  }

  private async run(input: HostRunInput): Promise<HostRunEnd> {
    this.reading.set(input.runId, this.startsWith(input));
    let session: string | null = null;
    const onSession = (id: string): void => {
      session = id;
      this.own.add(id);
      input.onSession(id);
    };
    try {
      return await this.core.deps.runs.run({ ...input, onSession });
    } finally {
      this.reading.delete(input.runId);
      if (session !== null) this.own.delete(session);
    }
  }

  /** The job can change while its run works, so its access is fixed here. A run with the web never has more. */
  private startsWith({ runId, web }: HostRunInput): JobReads {
    if (web) return 'web';
    const store = this.core.room?.store;
    const jobId = store?.run(runId)?.jobId ?? null;
    const reads = jobId === null ? undefined : store?.job(jobId)?.reads;
    return reads === 'private' ? 'private' : 'nothing';
  }

  // ---- The user --------------------------------------------------------------------------------------------------

  typing(): void {
    this.typedAt = this.core.now();
    this.asker.yieldToUser();
  }

  /** The user sends a message: a run makes room when the engine has no place for both. */
  sends(): void {
    this.typing();
    void this.makeRoom();
  }

  private async makeRoom(): Promise<void> {
    const { room, deps } = this.core;
    if (room === null || room.runner.running() === null) return;
    const wanted = this.core.modelId();
    const lanes = await deps.engine.state().then(
      ({ answers }) => answers.find((row) => row.modelId === wanted)?.maxConcurrent ?? 1,
      () => 1,
    );
    if (lanes <= 1 && this.core.room === room) room.runner.giveWay();
  }

  /** What MAIN said last. The answer: the computer woke up, or got power again. */
  setPresence(presence: Presence): { woke: boolean; hasPower: boolean } {
    const before = this.presence;
    this.presence = presence;
    return {
      woke: before?.asleep === true && !presence.asleep,
      hasPower: before?.onBattery === true && !presence.onBattery,
    };
  }

  /** The user's work has ended: what waits for it may start. */
  freed(): void {
    if (this.core.isAtWork && !this.isThreadBusy()) this.core.room?.runner.pump();
  }
}
