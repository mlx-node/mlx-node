import { ShieldCheck } from 'lucide-react';
import { type ReactElement, useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'react-router-dom';

import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { showMeHowAction, useShowMeHow } from '../../components/onepassword-switch-guide';
import { errMessage } from '../../lib/errors';
import {
  activeHostKind,
  connectRemoteHost,
  deviceKindNoun,
  type DiscoveredPeer,
  useRemoteState,
} from '../../lib/remote';
import { errorReason, isSupersededStart, toastConnectProblem } from '../../lib/remote-engine';
import { toast } from '../../lib/toast';
import { PageSection } from '../../shell/page';
import { RemoteHostSection } from './remote-host';
import { type ConnectTarget, RemoteHostsSection } from './remote-hosts';
import { RemoteHowSection } from './remote-how';
import { type PairTarget, RemotePairDialog } from './remote-pair-dialog';
import styles from './remote.module.css';
import settingsStyles from './settings.module.css';

interface PairDialogState {
  target: PairTarget;
  /** A new dialog per open, so each starts fresh while a closing one keeps its last stage. */
  key: number;
  open: boolean;
}

/** Settings, Remote: Host Sharing on this device + LAN discovery, pairing, and switching to other devices. */
export function RemoteSection(): ReactElement {
  const { data: remote, loading, error, refresh } = useRemoteState();
  const [params, setParams] = useSearchParams();
  const [connectBusyKey, setConnectBusyKey] = useState<string | null>(null);
  const [pair, setPair] = useState<PairDialogState | null>(null);
  const howTo = useShowMeHow();

  const openPair = useCallback((target: PairTarget): void => {
    setPair((current) => ({ target, key: (current?.key ?? 0) + 1, open: true }));
  }, []);
  const openPairDialog = useCallback((peer: DiscoveredPeer): void => openPair({ kind: 'peer', peer }), [openPair]);

  // The title bar's Pair links here with `?pair=<hostId>`.
  const pairParam = params.get('pair');
  useEffect(() => {
    if (pairParam === null || remote === null) return;
    if (remote.available) {
      const saved = new Set(remote.savedHosts.map((item) => item.hostId));
      const peer = remote.discovered.find((item) => item.hostId === pairParam && !saved.has(item.hostId));
      if (peer !== undefined) openPairDialog(peer);
    }
    setParams(
      (current) => {
        const next = new URLSearchParams(current);
        next.delete('pair');
        return next;
      },
      { replace: true },
    );
  }, [pairParam, remote, openPairDialog, setParams]);

  if (loading && remote === null) {
    return (
      <div className={settingsStyles.body}>
        <PageSection title="Remote access">
          <div className={settingsStyles.group}>
            <p className={settingsStyles.status}>
              <Placeholder width="60%" inline />
            </p>
          </div>
        </PageSection>
      </div>
    );
  }

  if (remote === null) {
    return (
      <div className={settingsStyles.body}>
        <PageSection title="Remote access">
          <Alert tone="danger" title="Could not load remote access">
            {error !== undefined ? errMessage(error) : 'Remote access state is unavailable.'}
          </Alert>
        </PageSection>
      </div>
    );
  }

  if (!remote.available) {
    return (
      <div className={settingsStyles.body}>
        <PageSection title="Remote access">
          <div className={settingsStyles.group}>
            <p className={settingsStyles.status}>Remote access is only available in the Portato desktop app.</p>
          </div>
        </PageSection>
      </div>
    );
  }

  const { active } = remote;
  const self = deviceKindNoun(remote.deviceKind);

  const handleConnect = async (mode: ConnectTarget, hostId?: string, startEngine = false): Promise<void> => {
    const host = remote.savedHosts.find((item) => item.hostId === hostId);
    const key = `${mode}:${hostId ?? ''}`;
    if (connectBusyKey !== null) return;
    setConnectBusyKey(key);
    try {
      await connectRemoteHost(
        mode === 'local' ? { mode: 'local' } : { mode, hostId, ...(startEngine ? { startEngine: true } : {}) },
      );
      await refresh();
      if (startEngine && host !== undefined) toast.success(`Connected to ${host.name}`);
    } catch (err) {
      if (startEngine && isSupersededStart(err)) return;
      if (host === undefined) {
        toast.error('Could not switch connection', { description: errMessage(err) });
      } else if (howTo && errorReason(err) === 'link-off') {
        toast.error('Could not connect', {
          description: errMessage(err),
          action: showMeHowAction(() => void handleConnect(mode, hostId)),
        });
      } else {
        toastConnectProblem(err, host.name, () => handleConnect(mode, hostId, true));
      }
    } finally {
      setConnectBusyKey(null);
    }
  };

  return (
    <div className={settingsStyles.body}>
      {remote.isRemoteSession ? (
        <div className={styles.noticeCard} role="status">
          <div className={styles.noticeLead}>
            <ShieldCheck size={16} strokeWidth={1.75} className={styles.noticeIcon} aria-hidden="true" />
            <div className={styles.noticeText}>
              <p className={styles.noticeTitle}>
                You are controlling{' '}
                {active.hostName ?? active.hostAddress ?? `a remote ${deviceKindNoun(activeHostKind(remote))}`}.
              </p>
              <p className={styles.noticeBody}>Settings below manage this {self}&apos;s remote access.</p>
            </div>
          </div>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            loading={connectBusyKey === 'local:'}
            onClick={() => void handleConnect('local')}
          >
            Back to this {self}
          </Button>
        </div>
      ) : null}

      <RemoteHowSection remote={remote} />

      <RemoteHostSection remote={remote} refresh={refresh} />

      <RemoteHostsSection
        remote={remote}
        refresh={refresh}
        connectBusyKey={connectBusyKey}
        onConnect={(mode, hostId) => void handleConnect(mode, hostId)}
        onPairPeer={openPairDialog}
        onPairAddress={() => openPair({ kind: 'address' })}
      />

      {pair !== null ? (
        <RemotePairDialog
          key={pair.key}
          target={pair.target}
          open={pair.open}
          remote={remote}
          refresh={refresh}
          onClose={() => setPair((current) => (current === null ? null : { ...current, open: false }))}
        />
      ) : null}
    </div>
  );
}
