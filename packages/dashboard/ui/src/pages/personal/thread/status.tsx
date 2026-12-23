import { type ReactElement, type Ref, useMemo } from 'react';
import { type NavigateFunction, useNavigate } from 'react-router-dom';

import { AgentStatus, type AgentStatusLine } from '../../../components/arc-x/agent-status/agent-status';
import { shortMoment } from '../../../components/personal/short-moment';
import { THREAD } from '../../../components/personal/thread-strings';
import { mutate } from '../../../lib/api';
import { fill } from '../../../lib/chat-strings';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import { problemWords } from '../../../lib/personal/problem-words';
import { usePersonalValue } from '../../../lib/personal/state';
import { type TimeWords, useTimes } from '../../../lib/personal/times';
import type { PersonalState, WaitReason } from '../../../lib/personal/types';
import { resumePersonal, stopRun } from '../../../lib/personal/writes';
import { jobAddress, PERSONAL_SETTINGS } from '../addresses';
import styles from './thread.module.css';

const WORDS = THREAD.status;

type Shown = Pick<PersonalState, 'now' | 'isPaused' | 'pausedUntil' | 'engineElsewhere'>;

function runningWords({ kind, title }: NonNullable<Shown['now']['running']>): string {
  if (kind === 'brief') return WORDS.brief;
  return kind === 'tidy' ? WORDS.tidy : fill(WORDS.running, { title });
}

/** What the line says; null when nothing runs, waits or is paused. */
export function statusOf(state: Shown, times: TimeWords): AgentStatusLine | null {
  const { running, waiting } = state.now;
  if (running !== null) {
    const { step, startedAt } = running;
    return { state: 'running', text: runningWords(running), step: step === '' ? null : step, startedAt };
  }
  // Also in a pause: only what the user asked for waits then, and Resume does not start it.
  if (waiting !== null) {
    const why = PERSONAL.waiting[waiting.why];
    if (waiting.count <= 1) return { state: 'waiting', text: why };
    // A reason of whole sentences goes on with the number.
    const words = why.endsWith('.') ? why.slice(0, -1) : why;
    return { state: 'waiting', text: fill(WORDS.waiting, { why: words, n: waiting.count }) };
  }
  if (state.isPaused) {
    const until = state.pausedUntil;
    return {
      state: 'paused',
      text: until === null ? WORDS.paused : fill(WORDS.pausedUntil, { when: shortMoment(until, times) }),
    };
  }
  if (state.engineElsewhere?.allowed === false) return { state: 'waiting', text: WORDS.elsewhere };
  return null;
}

type Act = { label: string; onAct: () => void | Promise<unknown> };

/** The button that ends the wait, where one can. */
function actionOf(why: WaitReason | 'notes', navigate: NavigateFunction): Act | undefined {
  switch (why) {
    case 'engine-off':
      return {
        label: WORDS.start,
        onAct: () => mutate('POST', '/engine/start').catch(() => void navigate('/engine')),
      };
    case 'no-model':
      return { label: WORDS.models, onAct: () => void navigate('/models') };
    case 'battery':
    case 'limit':
    case 'notes':
      return { label: WORDS.settings, onAct: () => void navigate(PERSONAL_SETTINGS) };
    default:
      return undefined;
  }
}

/** The line shows the words of an error, so a refusal gets the sentence of Personal. */
const said = (call: Promise<unknown>): Promise<unknown> =>
  call.catch((error: unknown) => {
    throw new Error(problemWords(error));
  });

/** What Personal does now, or why it does not, with the one button that changes it. */
export function StatusLine({ ref }: { ref?: Ref<HTMLDivElement> }): ReactElement {
  const navigate = useNavigate();
  const times = useTimes();
  const now = usePersonalValue((state) => state?.now ?? null);
  const isPaused = usePersonalValue((state) => state?.isPaused === true);
  const pausedUntil = usePersonalValue((state) => state?.pausedUntil ?? null);
  const engineElsewhere = usePersonalValue((state) => state?.engineElsewhere ?? null);
  const status = useMemo(
    () => (now === null ? null : statusOf({ now, isPaused, pausedUntil, engineElsewhere }, times)),
    [now, isPaused, pausedUntil, engineElsewhere, times],
  );
  const running = now?.running ?? null;
  const jobId = running?.jobId ?? null;
  return (
    <div ref={ref} className={styles.status} data-on={status === null ? undefined : ''}>
      <AgentStatus
        status={status}
        label={WORDS.label}
        onOpen={jobId === null ? undefined : () => void navigate(jobAddress(jobId))}
        onStop={running === null ? undefined : () => said(stopRun(running.runId))}
        onResume={() => said(resumePersonal())}
        action={status?.state === 'waiting' ? actionOf(now?.waiting?.why ?? 'notes', navigate) : undefined}
      />
    </div>
  );
}
