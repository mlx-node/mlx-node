import { Check, ChevronDown, Laptop, Monitor, Radio, Server, Settings2, ShieldCheck } from 'lucide-react';
import { type ReactElement, useState, useSyncExternalStore } from 'react';
import { useInRouterContext, useLocation, useNavigate } from 'react-router-dom';

import { LiveDot, type LiveDotProps } from '../components/arc-x/live-dot/live-dot';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { Popover, PopoverContent, PopoverTrigger } from '../components/arc/popover/popover';
import { showMeHowAction, useShowMeHow } from '../components/onepassword-switch-guide';
import { getTransportUp, subscribeConnection } from '../lib/connection';
import { errMessage } from '../lib/errors';
import {
  type ActiveConnectionMode,
  activeHostName,
  type ActiveRemoteConnection,
  connectRemoteHost,
  deviceKindLabel,
  deviceKindNoun,
  formatHostPort,
  pairedPeerHostIds,
  PQ_TLS_GROUP,
  type RemoteConnectionStatus,
  type RemoteState,
  safeRemoteLeavePath,
  type SavedRemoteHost,
  useRemoteState,
} from '../lib/remote';
import { engineOffState, errorReason, isSupersededStart, toastConnectProblem } from '../lib/remote-engine';
import { toast } from '../lib/toast';
import styles from './host-switcher.module.css';

function statusDotTone(status: RemoteConnectionStatus): LiveDotProps['tone'] {
  switch (status) {
    case 'connected':
      return 'success';
    case 'connecting':
      return 'accent';
    case 'reconnecting':
      return 'warning';
    case 'error':
      return 'danger';
    case 'disconnected':
      return 'neutral';
  }
}

function engineStatus(active: ActiveRemoteConnection): string {
  return active.engineOff === undefined ? active.status : engineOffState(active.engineOff);
}

function pillSummary(remote: RemoteState): {
  label: string;
  tone: LiveDotProps['tone'];
  pulse: boolean;
  dotLabel: string;
  isRemote: boolean;
} {
  const { active, host } = remote;
  const self = deviceKindNoun(remote.deviceKind);
  if (active.mode === 'remote-control') {
    const name = activeHostName(remote);
    return {
      label: `${name} · Remote`,
      tone: statusDotTone(active.status),
      pulse: active.status === 'connected' || active.status === 'connecting' || active.status === 'reconnecting',
      dotLabel: `Remote control ${active.status}`,
      isRemote: true,
    };
  }
  if (active.mode === 'remote-engine') {
    const name = activeHostName(remote);
    return {
      label: `${name} · Engine`,
      tone: active.engineOff !== undefined ? 'warning' : statusDotTone(active.status),
      pulse:
        active.engineOff === undefined &&
        (active.status === 'connected' || active.status === 'connecting' || active.status === 'reconnecting'),
      dotLabel: `Remote engine ${engineStatus(active)}`,
      isRemote: true,
    };
  }
  if (host.running) {
    return {
      label: `This ${self} · Sharing`,
      tone: 'accent',
      pulse: false,
      dotLabel: `Sharing this ${self}`,
      isRemote: false,
    };
  }
  return {
    label: `This ${self}`,
    tone: 'neutral',
    pulse: false,
    dotLabel: `This ${self}`,
    isRemote: false,
  };
}

function headerLabel(remote: RemoteState): { title: string; subtitle: string } {
  const { active, host } = remote;
  if (active.mode === 'remote-control') {
    return { title: activeHostName(remote), subtitle: `Remote control · ${active.status}` };
  }
  if (active.mode === 'remote-engine') {
    return { title: activeHostName(remote), subtitle: `Remote engine · ${engineStatus(active)}` };
  }
  const port = host.boundPort ?? host.port;
  return {
    title: host.hostName.length > 0 ? host.hostName : `This ${deviceKindNoun(remote.deviceKind)}`,
    subtitle: host.running ? `Sharing on :${port}` : 'Local engine',
  };
}

interface HostSwitcherViewProps {
  remote: RemoteState;
  pathname: string;
  search: string;
  navigate: (to: string) => void;
  onRefresh: () => Promise<void>;
}

function HostSwitcherView({ remote, pathname, search, navigate, onRefresh }: HostSwitcherViewProps): ReactElement {
  const [open, setOpen] = useState(false);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const howTo = useShowMeHow();

  const summary = pillSummary(remote);
  const head = headerLabel(remote);
  const savedIds = new Set(remote.savedHosts.map((item) => item.hostId));
  const discoveredIds = new Set(remote.discovered.map((peer) => peer.hostId));
  const unpairedPeers = remote.discovered.filter((peer) => !savedIds.has(peer.hostId));
  const clientIds = pairedPeerHostIds(remote.host);
  const showPqBadge = remote.active.mode !== 'local' && remote.active.pqGroup !== null;

  const switchTarget = async (
    mode: ActiveConnectionMode,
    host?: SavedRemoteHost,
    startEngine = false,
  ): Promise<void> => {
    const hostId = host?.hostId;
    const key = `${mode}:${hostId ?? ''}`;
    if (busyKey !== null) return;
    const leavingOrEnteringControl = remote.active.mode === 'remote-control' || mode === 'remote-control';
    setBusyKey(key);
    try {
      await connectRemoteHost(
        mode === 'local' ? { mode: 'local' } : { mode, hostId, ...(startEngine ? { startEngine: true } : {}) },
      );
      await onRefresh();
      setOpen(false);
      if (startEngine && host !== undefined) toast.success(`Connected to ${host.name}`);
      if (leavingOrEnteringControl) {
        const safe = safeRemoteLeavePath(pathname, search);
        if (safe !== null) navigate(safe);
      }
    } catch (err) {
      if (startEngine && isSupersededStart(err)) return;
      if (host === undefined) {
        toast.error('Could not switch host', { description: errMessage(err) });
      } else if (howTo && errorReason(err) === 'link-off') {
        toast.error('Could not connect', {
          description: errMessage(err),
          action: showMeHowAction(() => void switchTarget(mode, host)),
        });
      } else {
        toastConnectProblem(err, host.name, () => switchTarget(mode, host, true));
      }
    } finally {
      setBusyKey(null);
    }
  };

  const openRemoteSettings = (): void => {
    setOpen(false);
    navigate('/settings?section=remote');
  };

  const openPairDialog = (hostId: string): void => {
    setOpen(false);
    navigate(`/settings?section=remote&pair=${encodeURIComponent(hostId)}`);
  };

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          className={styles.trigger}
          data-remote={summary.isRemote ? '' : undefined}
          aria-label={`Host: ${summary.label}`}
        >
          <LiveDot tone={summary.tone} pulse={summary.pulse} size={6} label={summary.dotLabel} />
          <span className={styles.triggerLabel}>{summary.label}</span>
          <ChevronDown size={12} strokeWidth={1.75} className={styles.chevron} aria-hidden="true" />
        </button>
      </PopoverTrigger>
      <PopoverContent align="end" className={styles.popover} aria-label="Switch host">
        <div className={styles.panel}>
          <div className={styles.head}>
            <div className={styles.headRow}>
              <span className={styles.headTitle}>{head.title}</span>
              {showPqBadge ? (
                <Badge size="sm" tone="info" icon={<ShieldCheck size={11} strokeWidth={1.75} />}>
                  {remote.active.pqGroup ?? PQ_TLS_GROUP}
                </Badge>
              ) : null}
            </div>
            <span className={styles.headMeta}>{head.subtitle}</span>
          </div>

          <div className={styles.section}>
            <button
              type="button"
              className={styles.localRow}
              data-active={remote.active.mode === 'local' ? '' : undefined}
              disabled={busyKey !== null || remote.active.mode === 'local'}
              onClick={() => void switchTarget('local')}
            >
              <Laptop size={15} strokeWidth={1.75} className={styles.rowIcon} aria-hidden="true" />
              <span className={styles.rowText}>
                <span className={styles.rowName}>{`This ${deviceKindNoun(remote.deviceKind)}`}</span>
                <span className={styles.rowSub}>
                  {remote.host.running ? `Sharing on :${remote.host.boundPort ?? remote.host.port}` : 'Local engine'}
                </span>
              </span>
              {remote.active.mode === 'local' ? (
                <Check size={14} strokeWidth={2} className={styles.check} aria-hidden="true" />
              ) : null}
            </button>
          </div>

          {remote.savedHosts.length > 0 ? (
            <div className={styles.section}>
              <p className={styles.sectionLabel}>Saved hosts</p>
              <ul className={styles.list}>
                {remote.savedHosts.map((host) => {
                  const isActiveHost = remote.active.mode !== 'local' && remote.active.hostId === host.hostId;
                  const isEngineActive = isActiveHost && remote.active.mode === 'remote-engine';
                  const isControlActive = isActiveHost && remote.active.mode === 'remote-control';
                  const address =
                    host.kind === 'mlx-serve'
                      ? (host.baseUrl ?? formatHostPort(host.host, host.port))
                      : host.deviceKind !== undefined
                        ? `${deviceKindLabel(host.deviceKind)} · ${formatHostPort(host.host, host.port)}`
                        : formatHostPort(host.host, host.port);
                  const nearby = host.kind === 'portato' && discoveredIds.has(host.hostId);
                  return (
                    <li key={host.hostId} className={styles.hostRow} data-active={isActiveHost ? '' : undefined}>
                      {host.kind === 'mlx-serve' ? (
                        <Server size={15} strokeWidth={1.75} className={styles.rowIcon} aria-hidden="true" />
                      ) : (
                        <Monitor size={15} strokeWidth={1.75} className={styles.rowIcon} aria-hidden="true" />
                      )}
                      <span className={styles.rowText}>
                        <span className={styles.rowName}>{host.name}</span>
                        <span className={styles.rowSub}>{nearby ? `${address} · Nearby` : address}</span>
                      </span>
                      <span className={styles.hostActions}>
                        <Button
                          type="button"
                          size="sm"
                          variant={isEngineActive ? 'primary' : 'secondary'}
                          disabled={busyKey !== null || isEngineActive}
                          loading={busyKey === `remote-engine:${host.hostId}`}
                          aria-label={`Use engine on ${host.name}`}
                          onClick={() => void switchTarget('remote-engine', host)}
                        >
                          Engine
                        </Button>
                        {host.kind === 'portato' && host.scope === 'control' ? (
                          <Button
                            type="button"
                            size="sm"
                            variant={isControlActive ? 'primary' : 'secondary'}
                            disabled={busyKey !== null || isControlActive}
                            loading={busyKey === `remote-control:${host.hostId}`}
                            aria-label={`Remote control ${host.name}`}
                            onClick={() => void switchTarget('remote-control', host)}
                          >
                            Control
                          </Button>
                        ) : null}
                      </span>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}

          {unpairedPeers.length > 0 ? (
            <div className={styles.section}>
              <p className={styles.sectionLabel}>Nearby devices</p>
              <ul className={styles.list}>
                {unpairedPeers.map((peer) => {
                  const addr =
                    peer.addresses[0] !== undefined ? formatHostPort(peer.addresses[0], peer.port) : `:${peer.port}`;
                  const base = `${deviceKindLabel(peer.deviceKind)} · ${addr}`;
                  const line = clientIds.has(peer.hostId)
                    ? `${base} · Uses this ${deviceKindNoun(remote.deviceKind)}`
                    : base;
                  return (
                    <li key={peer.hostId} className={styles.hostRow}>
                      <Radio size={15} strokeWidth={1.75} className={styles.rowIcon} aria-hidden="true" />
                      <span className={styles.rowText}>
                        <span className={styles.rowName}>{peer.name}</span>
                        <span className={styles.rowSub}>{line}</span>
                      </span>
                      <Button
                        type="button"
                        size="sm"
                        variant="ghost"
                        aria-label={`Pair with ${peer.name}`}
                        onClick={() => openPairDialog(peer.hostId)}
                      >
                        Pair
                      </Button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ) : null}

          <div className={styles.footer}>
            <button type="button" className={styles.footerButton} onClick={openRemoteSettings}>
              <Settings2 size={14} strokeWidth={1.75} aria-hidden="true" />
              <span>Remote settings</span>
            </button>
          </div>
        </div>
      </PopoverContent>
    </Popover>
  );
}

function HostSwitcherWithRouter({
  remote,
  onRefresh,
}: {
  remote: RemoteState;
  onRefresh: () => Promise<void>;
}): ReactElement {
  const navigate = useNavigate();
  const location = useLocation();
  return (
    <HostSwitcherView
      remote={remote}
      pathname={location.pathname}
      search={location.search}
      navigate={(to) => void navigate(to)}
      onRefresh={onRefresh}
    />
  );
}

function HostSwitcherConnected(): ReactElement | null {
  const inRouter = useInRouterContext();
  const { data: remote, refresh } = useRemoteState();
  if (remote === null || !remote.available) return null;
  if (inRouter) return <HostSwitcherWithRouter remote={remote} onRefresh={refresh} />;
  return <HostSwitcherView remote={remote} pathname="" search="" navigate={() => {}} onRefresh={refresh} />;
}

/** Title-bar host switcher pill. Hidden cleanly whenever Remote Access is unavailable. */
export function HostSwitcher(): ReactElement | null {
  const transportUp = useSyncExternalStore(subscribeConnection, getTransportUp, getTransportUp);
  if (!transportUp) return null;
  return <HostSwitcherConnected />;
}
