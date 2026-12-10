import { Monitor, Plus, Radio, RefreshCw, Server } from 'lucide-react';
import { type FormEvent, type ReactElement, useEffect, useState } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { ConnectorList, ConnectorRow } from '../../components/arc-x/connector-list/connector-list';
import { LiveDot } from '../../components/arc-x/live-dot/live-dot';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { SecretField } from '../../components/arc-x/secret-field/secret-field';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { Input } from '../../components/arc/input/input';
import { errMessage } from '../../lib/errors';
import { hostTokenNote } from '../../lib/password-book-view';
import {
  addManualRemoteHost,
  deviceKindLabel,
  deviceKindNoun,
  type DiscoveredPeer,
  forgetRemoteHost,
  formatHostPort,
  pairedPeerHostIds,
  relayHostName,
  type RemoteState,
  savedHostPathLine,
  type SavedRemoteHost,
  triggerRemoteDiscover,
} from '../../lib/remote';
import { engineOffState } from '../../lib/remote-engine';
import { toast } from '../../lib/toast';
import { PageSection } from '../../shell/page';
import styles from './remote-hosts.module.css';
import { ScopeBadge } from './remote-pairing';
import shared from './remote.module.css';

/**
 * The Bonjour browser runs for as long as the app does (`discovering` stays true), so "looking" is this window after
 * the page opens or Refresh is pressed; after it, an empty list says nothing was found.
 */
const SCAN_WINDOW_MS = 5000;

export type ConnectTarget = 'local' | 'remote-engine' | 'remote-control';

export function peerAddress(peer: DiscoveredPeer): string {
  return peer.addresses[0] !== undefined ? formatHostPort(peer.addresses[0], peer.port) : `:${peer.port}`;
}

/** kind · address */
export function peerLine(peer: DiscoveredPeer): string {
  return `${deviceKindLabel(peer.deviceKind)} · ${peerAddress(peer)}`;
}

function savedHostAddress(host: SavedRemoteHost): string {
  if (host.kind === 'mlx-serve') return host.baseUrl ?? formatHostPort(host.host, host.port);
  // A host paired by its Cloudflare address alone has no network address yet.
  if (host.host.length === 0 && host.relay !== undefined) return relayHostName(host.relay.url);
  return formatHostPort(host.host, host.port);
}

function savedHostLine(host: SavedRemoteHost, remote: RemoteState, nearby: boolean): string {
  const path = savedHostPathLine(host);
  const parts = [
    ...(host.kind === 'portato' && host.deviceKind !== undefined ? [deviceKindLabel(host.deviceKind)] : []),
    path ?? savedHostAddress(host),
  ];
  if (host.kind === 'mlx-serve') parts.push('mlx serve');
  const token = hostTokenNote(host);
  if (token !== null) parts.push(token);
  if (nearby) parts.push('Nearby');
  if (remote.active.mode !== 'local' && remote.active.hostId === host.hostId) {
    const { engineOff } = remote.active;
    const use = remote.active.mode === 'remote-control' ? 'Control' : 'Engine';
    if (engineOff !== undefined) parts.push(`Engine ${engineOffState(engineOff)}`);
    else if (path === null) parts.push('Connected', use);
    else parts.push(use);
  }
  return parts.join(' · ');
}

interface AddManualDialogProps {
  open: boolean;
  onClose: () => void;
  onAdded: () => Promise<void>;
}

function AddManualHostDialog({ open, onClose, onAdded }: AddManualDialogProps): ReactElement {
  const [name, setName] = useState('');
  const [url, setUrl] = useState('');
  const [token, setToken] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    if (!open) return;
    setName('');
    setUrl('');
    setToken('');
    setError(null);
  }, [open]);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (submitting) return;
    setError(null);

    const trimmedName = name.trim();
    const trimmedUrl = url.trim();
    if (trimmedName.length === 0) {
      setError('Enter a name for this server.');
      return;
    }
    if (trimmedUrl.length === 0) {
      setError('Enter the server URL (http:// or https://).');
      return;
    }

    setSubmitting(true);
    try {
      const trimmedToken = token.trim();
      const saved = await addManualRemoteHost({
        name: trimmedName,
        url: trimmedUrl,
        ...(trimmedToken.length > 0 ? { token: trimmedToken } : {}),
      });
      await onAdded();
      toast.success(`Added ${saved.name}`);
      onClose();
    } catch (err) {
      setError(errMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && !submitting) onClose();
      }}
    >
      <DialogContent
        title="Add mlx serve server"
        description="Connect to a standalone mlx serve endpoint for remote inference."
      >
        <form className={shared.dialogForm} onSubmit={(event) => void handleSubmit(event)}>
          <Input
            label="Name"
            placeholder="Mac Studio mlx serve"
            value={name}
            autoFocus
            onChange={(event) => setName(event.target.value)}
          />
          <Input
            label="Server URL"
            placeholder="http:// or https:// (e.g. host:8080)"
            value={url}
            onChange={(event) => setUrl(event.target.value)}
          />
          <SecretField
            label="Bearer token (optional)"
            value={token}
            onValueChange={setToken}
            placeholder="Optional API token"
          />

          {error !== null ? (
            <Alert tone="danger" title="Could not add server">
              {error}
            </Alert>
          ) : null}

          <div className={shared.dialogFooter}>
            <Button type="button" variant="ghost" size="sm" disabled={submitting} onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" size="sm" loading={submitting}>
              Add server
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

interface RemoteHostsSectionProps {
  remote: RemoteState;
  refresh: () => Promise<void>;
  /** `${target}:${hostId}` of the switch in flight, or null. */
  connectBusyKey: string | null;
  onConnect: (target: ConnectTarget, hostId?: string) => void;
  onPairPeer: (peer: DiscoveredPeer) => void;
  onPairAddress: () => void;
}

/** Settings, Remote: the saved hosts, the devices nearby that are not saved yet, and the ways to add one. */
export function RemoteHostsSection({
  remote,
  refresh,
  connectBusyKey,
  onConnect,
  onPairPeer,
  onPairAddress,
}: RemoteHostsSectionProps): ReactElement {
  const { active } = remote;
  const self = deviceKindNoun(remote.deviceKind);
  const [discoverBusy, setDiscoverBusy] = useState(false);
  const [manualOpen, setManualOpen] = useState(false);
  const [scanRound, setScanRound] = useState(0);
  const [scanOpen, setScanOpen] = useState(true);

  useEffect(() => {
    const timer = setTimeout(() => setScanOpen(false), SCAN_WINDOW_MS);
    return () => clearTimeout(timer);
  }, [scanRound]);

  const savedIds = new Set(remote.savedHosts.map((item) => item.hostId));
  const discoveredIds = new Set(remote.discovered.map((peer) => peer.hostId));
  const nearbyPeers = remote.discovered.filter((peer) => !savedIds.has(peer.hostId));
  const clientIds = pairedPeerHostIds(remote.host);
  const looking = remote.discovering && scanOpen;

  const handleDiscover = async (): Promise<void> => {
    if (discoverBusy) return;
    setDiscoverBusy(true);
    setScanOpen(true);
    setScanRound((round) => round + 1);
    try {
      await triggerRemoteDiscover();
      await refresh();
    } catch (err) {
      toast.error('Could not scan network', { description: errMessage(err) });
    } finally {
      setDiscoverBusy(false);
    }
  };

  return (
    <PageSection
      title="Connect to another device"
      description="Discover devices on your network, pair securely, or connect to an mlx serve server."
      actions={
        <div className={shared.sectionActions}>
          <Button type="button" variant="secondary" size="sm" onClick={onPairAddress}>
            Pair with an address
          </Button>
          <Button type="button" variant="secondary" size="sm" onClick={() => setManualOpen(true)}>
            <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
            Add mlx serve
          </Button>
        </div>
      }
    >
      <div className={shared.stack}>
        <div className={shared.subSection}>
          <div className={shared.subHead}>
            <h3 className={shared.subTitle}>
              Saved hosts <span className={shared.subCount}>({remote.savedHosts.length})</span>
            </h3>
          </div>

          {remote.savedHosts.length === 0 ? (
            <p className={shared.emptyCard}>
              No saved hosts yet. Pair a device on this network or add an mlx serve endpoint.
            </p>
          ) : (
            <ConnectorList label="Saved hosts">
              {remote.savedHosts.map((savedHost) => {
                const isActiveHost = active.mode !== 'local' && active.hostId === savedHost.hostId;
                const isEngineActive = isActiveHost && active.mode === 'remote-engine';
                const isControlActive = isActiveHost && active.mode === 'remote-control';
                const nearby = savedHost.kind === 'portato' && discoveredIds.has(savedHost.hostId);
                return (
                  <ConnectorRow
                    key={savedHost.hostId}
                    name={savedHost.name}
                    mark={
                      savedHost.kind === 'mlx-serve' ? (
                        <Server size={18} strokeWidth={1.75} />
                      ) : (
                        <Monitor size={18} strokeWidth={1.75} />
                      )
                    }
                    line={{ text: savedHostLine(savedHost, remote, nearby), tone: 'quiet' }}
                    actionKey={`${savedHost.hostId}:${isActiveHost ? active.mode : 'idle'}`}
                    detailsId={`saved-host-${savedHost.hostId}`}
                    open={false}
                    action={
                      <span className={shared.rowActions}>
                        {isActiveHost ? (
                          <LiveDot
                            tone={active.engineOff === undefined ? 'success' : 'warning'}
                            size={6}
                            label={
                              isControlActive
                                ? 'Remote control active'
                                : active.engineOff === undefined
                                  ? 'Remote engine active'
                                  : `Remote engine ${engineOffState(active.engineOff)}`
                            }
                          />
                        ) : null}
                        {savedHost.kind === 'portato' ? (
                          <ScopeBadge scope={savedHost.scope} />
                        ) : (
                          <Badge size="sm" tone="neutral">
                            mlx serve
                          </Badge>
                        )}
                        <Button
                          type="button"
                          size="sm"
                          variant="secondary"
                          disabled={connectBusyKey !== null}
                          loading={
                            isEngineActive
                              ? connectBusyKey === 'local:'
                              : connectBusyKey === `remote-engine:${savedHost.hostId}`
                          }
                          onClick={() =>
                            isEngineActive ? onConnect('local') : onConnect('remote-engine', savedHost.hostId)
                          }
                        >
                          {isEngineActive ? 'Disconnect' : 'Use engine'}
                        </Button>
                        {savedHost.kind === 'portato' && savedHost.scope === 'control' ? (
                          <Button
                            type="button"
                            size="sm"
                            variant="secondary"
                            disabled={connectBusyKey !== null}
                            loading={
                              isControlActive
                                ? connectBusyKey === 'local:'
                                : connectBusyKey === `remote-control:${savedHost.hostId}`
                            }
                            onClick={() =>
                              isControlActive ? onConnect('local') : onConnect('remote-control', savedHost.hostId)
                            }
                          >
                            {isControlActive ? 'Disconnect' : 'Control'}
                          </Button>
                        ) : null}
                        <ConfirmPopover
                          trigger={{ kind: 'button', label: 'Forget', size: 'sm', variant: 'ghost' }}
                          title={`Forget ${savedHost.name}?`}
                          description={`Saved credentials for ${savedHost.name} will be removed from this ${self}.`}
                          confirmLabel="Forget"
                          workingLabel="Forgetting…"
                          successLabel="Forgotten"
                          onConfirm={async () => {
                            await forgetRemoteHost(savedHost.hostId);
                            await refresh();
                          }}
                        />
                      </span>
                    }
                  />
                );
              })}
            </ConnectorList>
          )}
        </div>

        <div className={shared.subSection}>
          <div className={shared.subHead}>
            <h3 className={shared.subTitle}>Nearby devices</h3>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              loading={discoverBusy || looking}
              onClick={() => void handleDiscover()}
            >
              <RefreshCw size={13} strokeWidth={1.75} aria-hidden="true" />
              Refresh
            </Button>
          </div>

          {nearbyPeers.length === 0 ? (
            looking ? (
              <p className={shared.emptyCard}>
                <LiveLabel active>Looking for devices on this network…</LiveLabel>
              </p>
            ) : (
              <p className={shared.emptyCard}>
                No other devices found. On the other device, open Settings › Remote and turn on sharing.{' '}
                <button type="button" className={styles.inlineLink} onClick={onPairAddress}>
                  Pair with an address
                </button>
              </p>
            )
          ) : (
            <ul className={styles.peerList} aria-label="Nearby devices">
              {nearbyPeers.map((peer) => (
                <li key={peer.hostId} className={styles.peerRow}>
                  <div className={styles.peerLead}>
                    <Radio size={18} strokeWidth={1.75} className={styles.peerIcon} aria-hidden="true" />
                    <div className={styles.peerInfo}>
                      <span className={styles.peerName}>{peer.name}</span>
                      <span className={styles.peerSub}>
                        {clientIds.has(peer.hostId) ? `${peerLine(peer)} · Uses this ${self}` : peerLine(peer)}
                      </span>
                    </div>
                  </div>
                  <div className={shared.rowActions}>
                    <Button
                      type="button"
                      size="sm"
                      variant="primary"
                      aria-label={`Pair with ${peer.name}`}
                      onClick={() => onPairPeer(peer)}
                    >
                      Pair
                    </Button>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <AddManualHostDialog open={manualOpen} onClose={() => setManualOpen(false)} onAdded={refresh} />
    </PageSection>
  );
}
