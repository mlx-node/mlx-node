/**
 * The Engine page's Start / Stop button: the one place the app starts or stops its engine. The click posts the
 * request; the state comes back through the supervisor file on the live channel. The supervisor has no stopping
 * state, so "Stopping…" is held from the click until the state reads stopped or failed.
 */

import { Play, Square } from 'lucide-react';
import { useCallback, useEffect, useState, type ReactElement } from 'react';

import { ConfirmDialog } from '../../components/arc-x/confirm-dialog/confirm-dialog';
import { Button } from '../../components/arc/button/button';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { ENGINE } from '../../lib/engine-strings';
import { errMessage } from '../../lib/errors';
import { formatNumber } from '../../lib/format';
import { deviceKindNoun, useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import type { RuntimeLive, RuntimeProcessLive } from '../../lib/types';

const WORDS = ENGINE.control;

export type EngineButtonKind = 'start' | 'stop' | 'starting' | 'stopping';

type Pending = { action: 'start'; generation: number } | { action: 'stop' } | null;

function isDown(state: string): boolean {
  return state === 'stopped' || state === 'failed';
}

/** The app engine's live processes: started by the desktop supervisor. */
function appProcesses(live: RuntimeLive): RuntimeProcessLive[] {
  return live.processes.filter((item) => item.host === 'desktop' && item.status !== 'dead');
}

/** Answers on the app engine now: the sum of its models' turns in flight. */
export function runningAnswers(live: RuntimeLive | undefined): number {
  if (live === undefined) return 0;
  let total = 0;
  for (const item of appProcesses(live)) for (const model of item.models) total += model.inFlight;
  return total;
}

/**
 * Which button the header shows, or null for none: outside the desktop app, before the first snapshot, and while
 * the page shows a process that is not the app's engine (a terminal `mlx serve`) and the app engine runs too.
 */
export function engineButtonKind(
  live: RuntimeLive | undefined,
  process: RuntimeProcessLive | null,
  control: boolean,
  pending: Pending,
  remoteEngineActive = false,
): EngineButtonKind | null {
  if (!control || live === undefined || live.supervisor === null) return null;
  if (process !== null && process.host !== 'desktop' && appProcesses(live).length > 0) return null;
  const { state, generation } = live.supervisor;
  const down = isDown(state);
  if (pending?.action === 'stop' && !down) return 'stopping';
  if (pending?.action === 'start' && !remoteEngineActive && down && generation === pending.generation)
    return 'starting';
  if (state === 'starting') return 'starting';
  return down ? 'start' : 'stop';
}

export interface EngineControl {
  kind: EngineButtonKind | null;
  /** The header button and its confirm dialog. */
  button: ReactElement | null;
}

export function useEngineControl(
  live: RuntimeLive | undefined,
  process: RuntimeProcessLive | null,
  control: boolean,
): EngineControl {
  const [pending, setPending] = useState<Pending>(null);
  /** The answer count when the confirm opened; null while it is closed. */
  const [confirming, setConfirming] = useState<number | null>(null);
  const supervisor = live?.supervisor ?? null;
  const remote = useRemoteSnapshot();
  const remoteEngineActive = remote?.active.mode === 'remote-engine';

  // The click is done once the state it asked for (or a new start) is on the live channel.
  useEffect(() => {
    if (pending === null) return;
    if (supervisor === null || (remoteEngineActive && pending.action === 'start')) {
      setPending(null);
      return;
    }
    const down = isDown(supervisor.state);
    if (pending.action === 'stop' ? down : !down || supervisor.generation !== pending.generation) setPending(null);
  }, [pending, supervisor, remoteEngineActive]);

  const send = useCallback(
    async (action: 'start' | 'stop'): Promise<void> => {
      if (action === 'start' && remoteEngineActive) return;
      setPending(action === 'start' ? { action, generation: supervisor?.generation ?? 0 } : { action });
      try {
        await mutate('POST', `/engine/${action}`);
      } catch (err) {
        setPending(null);
        throw err;
      }
    },
    [supervisor, remoteEngineActive],
  );

  const kind = engineButtonKind(live, process, control, pending, remoteEngineActive);
  if (kind === null) return { kind, button: null };

  const answers = runningAnswers(live);
  const run = (action: 'start' | 'stop'): void => {
    send(action).catch((err: unknown) => {
      toast.error(action === 'start' ? WORDS.startFailed : WORDS.stopFailed, { description: errMessage(err) });
    });
  };

  const button =
    kind === 'start' ? (
      <Button
        type="button"
        variant="primary"
        size="sm"
        disabled={remoteEngineActive}
        title={
          remoteEngineActive
            ? fill(WORDS.startDisabledRemoteEngine, { device: deviceKindNoun(remote?.deviceKind) })
            : undefined
        }
        onClick={() => {
          if (!remoteEngineActive) run('start');
        }}
      >
        <Play size={16} aria-hidden="true" />
        {WORDS.start}
      </Button>
    ) : kind === 'stop' ? (
      <Button
        type="button"
        variant="secondary"
        size="sm"
        onClick={() => {
          if (answers > 0) setConfirming(answers);
          else run('stop');
        }}
      >
        <Square size={16} aria-hidden="true" />
        {WORDS.stop}
      </Button>
    ) : (
      <Button type="button" variant={kind === 'starting' ? 'primary' : 'secondary'} size="sm" loading disabled>
        {kind === 'starting' ? WORDS.starting : WORDS.stopping}
      </Button>
    );

  return {
    kind,
    button: (
      <>
        {button}
        <ConfirmDialog
          open={confirming !== null}
          onOpenChange={(open) => {
            if (!open) setConfirming(null);
          }}
          focusCancel
          title={WORDS.confirmTitle}
          description={
            confirming === 1 ? WORDS.confirmBodyOne : fill(WORDS.confirmBody, { n: formatNumber(confirming ?? 0) })
          }
          cancelLabel={WORDS.cancel}
          confirmLabel={WORDS.stop}
          workingLabel={WORDS.stopping}
          successLabel={WORDS.stopping}
          tone="danger"
          onConfirm={() => send('stop')}
        />
      </>
    ),
  };
}
