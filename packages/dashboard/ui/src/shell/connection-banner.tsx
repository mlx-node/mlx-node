import { ShieldCheck } from 'lucide-react';
import { type ReactElement, useState } from 'react';
import { useInRouterContext, useLocation, useNavigate } from 'react-router-dom';

import { Alert } from '../components/arc/alert/alert';
import { Button } from '../components/arc/button/button';
import { StartHostEngineButton } from '../components/host-engine-button';
import { errMessage } from '../lib/errors';
import {
  activeHostName,
  connectRemoteHost,
  deviceKindNoun,
  PQ_TLS_GROUP,
  type RemoteState,
  safeRemoteLeavePath,
} from '../lib/remote';
import { useHostEngineOff } from '../lib/remote-engine';
import { toast } from '../lib/toast';
import shellStyles from './app-shell.module.css';
import styles from './connection-banner.module.css';

export interface ConnectionBannerProps {
  connected: boolean;
  remote?: RemoteState | null;
}

interface BannerViewProps {
  connected: boolean;
  remote: RemoteState | null;
  pathname: string;
  search: string;
  navigate: (to: string) => void;
}

function ConnectionBannerView({ connected, remote, pathname, search, navigate }: BannerViewProps): ReactElement | null {
  const [busyAction, setBusyAction] = useState<'local' | 'reconnect' | null>(null);

  const active = remote?.available === true ? remote.active : null;
  const isRemoteControl = active?.mode === 'remote-control';
  const self = deviceKindNoun(remote?.deviceKind);
  const hostName = remote === null ? '' : activeHostName(remote);
  const off = useHostEngineOff(remote?.available === true ? remote : null);

  const backToLocal = async (): Promise<void> => {
    if (busyAction !== null) return;
    setBusyAction('local');
    try {
      await connectRemoteHost({ mode: 'local' });
      if (isRemoteControl) {
        const safe = safeRemoteLeavePath(pathname, search);
        if (safe !== null) navigate(safe);
      }
    } catch (err) {
      toast.error(`Could not return to this ${self}`, { description: errMessage(err) });
    } finally {
      setBusyAction(null);
    }
  };

  const reconnectControl = async (): Promise<void> => {
    if (busyAction !== null || active === null || active.hostId === null) return;
    setBusyAction('reconnect');
    try {
      await connectRemoteHost({ mode: 'remote-control', hostId: active.hostId });
    } catch (err) {
      toast.error('Could not reconnect', { description: errMessage(err) });
    } finally {
      setBusyAction(null);
    }
  };

  if (!connected && !isRemoteControl) {
    return (
      <div className={shellStyles.banner}>
        <Alert tone="warning" title="Reconnecting to the control panel service…" />
      </div>
    );
  }

  if (active !== null && active.mode === 'remote-control') {
    if (active.status === 'connected' && connected) {
      const pqGroup = active.pqGroup ?? PQ_TLS_GROUP;
      return (
        <div className={shellStyles.banner}>
          <div className={styles.strip} role="status">
            <span className={styles.stripLead}>
              <ShieldCheck size={16} strokeWidth={1.75} className={styles.stripIcon} aria-hidden="true" />
              <span className={styles.stripText}>
                Controlling {hostName} · PQ TLS ({pqGroup})
              </span>
            </span>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              loading={busyAction === 'local'}
              onClick={() => void backToLocal()}
            >
              Back to this {self}
            </Button>
          </div>
        </div>
      );
    }

    if (active.status === 'connecting') {
      return (
        <div className={shellStyles.banner}>
          <div className={styles.strip} role="status">
            <span className={styles.stripLead}>
              <ShieldCheck size={16} strokeWidth={1.75} className={styles.stripIcon} aria-hidden="true" />
              <span className={styles.stripText}>Connecting to {hostName}…</span>
            </span>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              loading={busyAction === 'local'}
              onClick={() => void backToLocal()}
            >
              Back to this {self}
            </Button>
          </div>
        </div>
      );
    }

    return (
      <div className={shellStyles.banner}>
        <Alert tone="warning" title={`Disconnected from ${hostName}`}>
          <span className={styles.alertBody}>
            {active.error !== null && active.error.length > 0 ? (
              <span className={styles.alertDetail}>{active.error}</span>
            ) : null}
            <span className={styles.actions}>
              {active.hostId !== null ? (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  disabled={busyAction !== null && busyAction !== 'reconnect'}
                  loading={busyAction === 'reconnect'}
                  onClick={() => void reconnectControl()}
                >
                  Reconnect
                </Button>
              ) : null}
              <Button
                type="button"
                variant="ghost"
                size="sm"
                disabled={busyAction !== null && busyAction !== 'local'}
                loading={busyAction === 'local'}
                onClick={() => void backToLocal()}
              >
                Back to this {self}
              </Button>
            </span>
          </span>
        </Alert>
      </div>
    );
  }

  if (remote !== null && off !== null) {
    // The Engine page says it itself, beside its own Start.
    if (pathname === '/engine') return null;
    return (
      <div className={shellStyles.banner}>
        <Alert tone="warning" title={off.words.title}>
          <span className={styles.alertBody}>
            <span className={styles.alertDetail}>{off.words.body}</span>
            <span className={styles.actions}>
              <StartHostEngineButton remote={remote} variant="secondary" />
              <Button
                type="button"
                variant="ghost"
                size="sm"
                loading={busyAction === 'local'}
                onClick={() => void backToLocal()}
              >
                Use this {self}
              </Button>
            </span>
          </span>
        </Alert>
      </div>
    );
  }

  if (
    active !== null &&
    active.mode === 'remote-engine' &&
    (active.status === 'reconnecting' || active.status === 'error')
  ) {
    return (
      <div className={shellStyles.banner}>
        <Alert tone="warning" title={`Remote engine unreachable (${hostName})`}>
          <span className={styles.alertBody}>
            {active.error !== null && active.error.length > 0 ? (
              <span className={styles.alertDetail}>{active.error}</span>
            ) : null}
            <span className={styles.actions}>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                loading={busyAction === 'local'}
                onClick={() => void backToLocal()}
              >
                Use this {self}
              </Button>
            </span>
          </span>
        </Alert>
      </div>
    );
  }

  return null;
}

function ConnectionBannerWithRouter({
  connected,
  remote,
}: {
  connected: boolean;
  remote: RemoteState | null;
}): ReactElement | null {
  const navigate = useNavigate();
  const location = useLocation();
  return (
    <ConnectionBannerView
      connected={connected}
      remote={remote}
      pathname={location.pathname}
      search={location.search}
      navigate={(to) => void navigate(to)}
    />
  );
}

/** At the top of `<main>`: local reconnect warning, remote-control PQ TLS strip, or remote unreachable alert. */
export function ConnectionBanner({ connected, remote = null }: ConnectionBannerProps): ReactElement | null {
  const inRouter = useInRouterContext();
  if (inRouter) return <ConnectionBannerWithRouter connected={connected} remote={remote} />;
  return <ConnectionBannerView connected={connected} remote={remote} pathname="" search="" navigate={() => {}} />;
}
