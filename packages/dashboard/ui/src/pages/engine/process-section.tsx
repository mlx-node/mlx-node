import type { ReactElement } from 'react';

import { KeyValue } from '../../components/arc-x/key-value/key-value';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { Panel } from '../../components/arc-x/panel/panel';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { fill } from '../../lib/chat-strings';
import { ENGINE } from '../../lib/engine-strings';
import { governorAlertKind, nativeErrorText } from '../../lib/engine-view';
import { formatBytes, formatClock, formatDuration, formatNumber, formatRelativeTime } from '../../lib/format';
import type { EngineStatus, RuntimeLive, RuntimeProcessLive, SupervisorLive } from '../../lib/types';

const BADGE: Record<EngineStatus, { tone: 'success' | 'info' | 'warning' | 'danger' | 'neutral'; text: string }> = {
  running: { tone: 'success', text: 'Running' },
  loading: { tone: 'info', text: 'Loading a model' },
  starting: { tone: 'info', text: 'Starting' },
  restarting: { tone: 'warning', text: 'Restarting' },
  unresponsive: { tone: 'warning', text: 'Not responding' },
  failed: { tone: 'danger', text: 'Failed' },
  untrusted: { tone: 'danger', text: 'Not trustworthy' },
  stopped: { tone: 'neutral', text: 'Stopped' },
};

/** `change`: the app engine is starting or stopping from the Engine page's button; it wins over `status`. */
export function StatusBadge({
  status,
  change,
}: {
  status: EngineStatus | undefined;
  change?: 'starting' | 'stopping';
}): ReactElement {
  if (status === undefined && change === undefined) return <Placeholder width={72} height={20} radius="pill" inline />;
  const badge =
    change === 'stopping'
      ? { tone: 'info' as const, text: 'Stopping' }
      : change === 'starting'
        ? BADGE.starting
        : BADGE[status ?? 'stopped'];
  const active = change !== undefined || status === 'loading' || status === 'starting' || status === 'restarting';
  return (
    <Badge tone={badge.tone} dot size="sm">
      <LiveLabel active={active}>{badge.text}</LiveLabel>
    </Badge>
  );
}

/** ` Reason: <text>` with a closing period, or '' when the supervisor has no reason. */
function reasonText(supervisor: SupervisorLive | null): string {
  const reason = supervisor?.failureReason ?? null;
  if (reason === null) return '';
  return ` Reason: ${reason}${['.', '…', '?', '!'].includes(reason.slice(-1)) ? '' : '.'}`;
}

/** The alert under the header for a status that needs one; null otherwise. */
export function StatusAlert({
  live,
  process,
}: {
  live: RuntimeLive | undefined;
  process: RuntimeProcessLive | null;
}): ReactElement | null {
  if (live === undefined) return null;
  const supervisor = live.supervisor;
  switch (live.status) {
    case 'restarting':
      return (
        <Alert tone="warning" title="Inference is restarting">
          {`Failures in a row: ${formatNumber(supervisor?.streak ?? 0)}.${reasonText(supervisor)}`}
        </Alert>
      );
    case 'unresponsive': {
      const age = process?.ageMs ?? live.processes.find((item) => item.status === 'unresponsive')?.ageMs ?? null;
      return (
        <Alert tone="warning" title="Inference is not responding">
          {`No heartbeat for ${formatDuration(age)}. The process is alive; a long model load can block it.`}
        </Alert>
      );
    }
    case 'failed': {
      const exit = supervisor?.lastExit ?? null;
      const exitText =
        exit === null
          ? 'Last exit: —.'
          : `Last exit: ${exit.verdict}, code ${exit.code === null ? '—' : String(exit.code)}, signal ${exit.signal ?? '—'}, ${formatClock(exit.atMs)}.`;
      const shortLived = supervisor?.shortLivedFailures ?? 0;
      const failuresText = shortLived > 0 ? `Short-lived failures in a row: ${formatNumber(shortLived)}. ` : '';
      return (
        <Alert tone="danger" title="Inference failed">
          {`It stopped and was not restarted.${reasonText(supervisor)} ${failuresText}${exitText}`}
        </Alert>
      );
    }
    case 'untrusted': {
      const errors = supervisor === null ? '—' : nativeErrorText(supervisor);
      const plural =
        supervisor !== null && supervisor.nativeErrorCount === 1 && !supervisor.nativeErrorsCapped ? 'error' : 'errors';
      return (
        <Alert tone="danger" title="Output not trustworthy">
          {`The process reported ${errors} native ${plural}, last in ${supervisor?.lastNativeErrorContext ?? 'unknown'} at ${formatClock(supervisor?.lastNativeErrorAt ?? null)}. Stop the engine and start it again.`}
        </Alert>
      );
    }
    default:
      return null;
  }
}

/** Memory or prefix-cache pressure alert for the active engine process; null when healthy or absent. */
export function MemoryPressureAlert({ process }: { process: RuntimeProcessLive | null }): ReactElement | null {
  const governor = process?.governor ?? null;
  const kind = governorAlertKind(governor);
  if (governor === null || kind === 'none') return null;
  const M = ENGINE.memoryPressure;
  if (kind === 'critical') {
    const body =
      governor.metalOutOfMemory > 0
        ? fill(M.criticalOomBody, {
            oom: formatNumber(governor.metalOutOfMemory),
            oomNoun: governor.metalOutOfMemory === 1 ? 'error' : 'errors',
          })
        : M.criticalBody;
    return (
      <Alert tone="danger" title={M.criticalTitle}>
        {body}
      </Alert>
    );
  }
  if (kind === 'refused') {
    const refused = formatNumber(governor.publicationsRefused);
    const saveNoun = governor.publicationsRefused === 1 ? 'save' : 'saves';
    const liveNormal = governor.pressure === 'normal' && governor.hostPressure === 'normal' && governor.growthAllowed;
    const body = liveNormal
      ? fill(M.refusedEarlierBody, { refused, saveNoun })
      : governor.hostSpareBytes === null
        ? fill(M.refusedBody, { refused, saveNoun })
        : governor.hostSpareReserveBytes > 0
          ? fill(M.refusedBodyWithSpareReserve, {
              refused,
              saveNoun,
              spare: formatBytes(governor.hostSpareBytes),
              reserve: formatBytes(governor.hostSpareReserveBytes),
            })
          : fill(M.refusedBodyWithSpare, {
              refused,
              saveNoun,
              spare: formatBytes(governor.hostSpareBytes),
            });
    return (
      <Alert tone="warning" title={M.refusedTitle}>
        {body}
      </Alert>
    );
  }
  const hasSpare = governor.hostSpareBytes !== null;
  const spare = hasSpare ? formatBytes(governor.hostSpareBytes) : '';
  const body =
    governor.diskStatePublications > 0
      ? hasSpare
        ? fill(M.warningSpillBody, { spare, spilled: formatNumber(governor.diskStatePublications) })
        : fill(M.warningSpillBodyNoSpare, { spilled: formatNumber(governor.diskStatePublications) })
      : hasSpare
        ? fill(M.warningBody, { spare })
        : M.warningBodyNoSpare;
  return (
    <Alert tone="warning" title={M.warningTitle}>
      {body}
    </Alert>
  );
}

function lastExitText(supervisor: SupervisorLive): string | null {
  const exit = supervisor.lastExit;
  if (exit === null) return null;
  const parts = [exit.verdict, `code ${exit.code === null ? '—' : String(exit.code)}`];
  if (exit.signal !== null) parts.push(exit.signal);
  return parts.join(' · ');
}

export function SupervisorPanel({ supervisor }: { supervisor: SupervisorLive }): ReactElement {
  return (
    <Panel title="Supervisor" description="Portato starts and watches this process.">
      <div className="grid gap-3">
        <KeyValue
          layout="grid"
          ariaLabel="Supervisor"
          items={[
            {
              key: 'state',
              label: 'State',
              value: supervisor.state === 'lying' ? 'not trustworthy' : supervisor.state,
            },
            { key: 'generation', label: 'Generation', value: formatNumber(supervisor.generation), numeric: true },
            { key: 'streak', label: 'Failures in a row', value: formatNumber(supervisor.streak), numeric: true },
            {
              key: 'short-lived',
              label: 'Short-lived failures',
              value: formatNumber(supervisor.shortLivedFailures),
              numeric: true,
            },
            {
              key: 'exit',
              label: 'Last exit',
              value: lastExitText(supervisor),
              hint: supervisor.lastExit === null ? undefined : formatRelativeTime(supervisor.lastExit.atMs),
            },
            { key: 'health', label: 'Health check', value: supervisor.healthStatus },
            {
              key: 'native',
              label: 'Native errors',
              value: nativeErrorText(supervisor),
              hint:
                supervisor.lastNativeErrorContext === null
                  ? undefined
                  : `last in ${supervisor.lastNativeErrorContext} · ${formatRelativeTime(supervisor.lastNativeErrorAt)}`,
              numeric: true,
            },
            { key: 'updated', label: 'Updated', value: formatRelativeTime(supervisor.writtenAt) },
          ]}
        />
        <p className="text-caption text-secondary">Start and stop it with the button at the top of this page.</p>
      </div>
    </Panel>
  );
}
