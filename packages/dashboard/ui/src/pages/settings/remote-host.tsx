import { Laptop, PenLine, Smartphone } from 'lucide-react';
import { type ReactElement, useEffect, useId, useLayoutEffect, useRef, useState } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { ConnectorList, ConnectorRow } from '../../components/arc-x/connector-list/connector-list';
import { Disclosure } from '../../components/arc-x/disclosure/disclosure';
import { LiveDot } from '../../components/arc-x/live-dot/live-dot';
import { StageSwap } from '../../components/arc-x/stage-swap/stage-swap';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Input } from '../../components/arc/input/input';
import { NumberField } from '../../components/arc/number-field/number-field';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Switch } from '../../components/arc/switch/switch';
import { errMessage } from '../../lib/errors';
import { formatCountNoun, formatRelativeTime } from '../../lib/format';
import {
  cancelRemotePairing,
  deviceKindNoun,
  formatHostPort,
  type HostSharingMode,
  type PairedApp,
  type PairedClientDevice,
  type PairingSessionInfo,
  PQ_TLS_GROUP,
  type RemoteHostState,
  type RemoteScope,
  type RemoteState,
  revokeRemoteDevice,
  startRemotePairing,
  updateRemoteHost,
} from '../../lib/remote';
import { toast } from '../../lib/toast';
import { PageSection } from '../../shell/page';
import { CloudflareAccess } from './remote-cloudflare';
import styles from './remote-host.module.css';
import { DotLine, PinCodes, PinCountdown, ScopeBadge, scopeLabel } from './remote-pairing';
import shared from './remote.module.css';
import settingsStyles from './settings.module.css';

const HOST_MODE_OPTIONS: Segment[] = [
  { value: 'off', label: 'Off' },
  { value: 'inference', label: 'Engine only' },
  { value: 'control', label: 'Full control' },
];

function hostModeNote(mode: HostSharingMode, self: string): string {
  switch (mode) {
    case 'off':
      return `This ${self} is not shared on the network.`;
    case 'inference':
      return `Paired computers can use this ${self}'s engine: run models, download models, and start or stop the engine. They cannot see your chats or files. A phone that you approve still gets full control.`;
    case 'control':
      return `Paired devices can use this ${self}'s engine and control the full Portato workspace.`;
  }
}

const SCOPE_OPTIONS: Segment[] = [
  { value: 'inference', label: 'Engine only' },
  { value: 'control', label: 'Full control' },
];

/** How long a newly paired device row keeps its wash; the stylesheet's wash ends just before. */
const FRESH_DEVICE_MS = 2000;

const NO_IDS: ReadonlySet<string> = new Set();

const APP_NAMES: Record<PairedApp, string> = { legato: 'Legato' };

function rowName(device: PairedClientDevice): string {
  return device.app === undefined ? device.name : APP_NAMES[device.app];
}

/** An app can do less than an "Engine only" device: it cannot start or stop the engine, or download a model. */
function accessLabel(device: PairedClientDevice): string {
  return device.app === undefined ? scopeLabel(device.scope) : 'Models only';
}

function deviceLine(device: PairedClientDevice, nearby: boolean): string {
  const seen = device.connected
    ? 'Online'
    : device.lastSeenAt !== null
      ? `Last seen ${formatRelativeTime(device.lastSeenAt)}`
      : 'Not connected yet';
  const line = `${seen} · ${accessLabel(device)}`;
  return nearby ? `${line} · Nearby` : line;
}

/** A PIN this device made on its own, for the pairing code path (another network, Tailscale). */
function HostPinCard({
  session,
  cancelling,
  onCancel,
}: {
  session: PairingSessionInfo;
  cancelling: boolean;
  onCancel: () => void;
}): ReactElement {
  return (
    <div className={styles.pinCard}>
      <div className={styles.pinTop}>
        <PinCodes pin={session.pin} shortCode={session.shortCode} />
        <div className={styles.pinActions}>
          <ScopeBadge scope={session.scope} />
          <CopyButton value={session.pairingCode} label="Copy pairing code" />
          <Button type="button" variant="ghost" size="sm" loading={cancelling} onClick={onCancel}>
            Cancel
          </Button>
        </div>
      </div>
      <p className={styles.pinHelp}>On the other device, choose Pair with an address, then Paste a pairing code.</p>
      <PinCountdown expiresAt={session.expiresAt} />
    </div>
  );
}

function pairIdleLine(host: RemoteHostState, boundPort: number, self: string): string {
  if (host.advertiseMdns) return `Other devices can ask to pair. They see this ${self} under Nearby devices.`;
  const first = host.addresses[0];
  return first !== undefined
    ? `Other devices can ask to pair at ${formatHostPort(first, boundPort)}.`
    : `Other devices can ask to pair at this ${self}'s address, port ${String(boundPort)}.`;
}

/** Ids of devices that joined the list after it first showed; each keeps its mark for FRESH_DEVICE_MS. */
function useFreshDeviceIds(devices: readonly PairedClientDevice[]): ReadonlySet<string> {
  const seen = useRef<Set<string> | null>(null);
  const [fresh, setFresh] = useState<ReadonlySet<string>>(NO_IDS);

  useLayoutEffect(() => {
    const known = seen.current;
    if (known === null) {
      seen.current = new Set(devices.map((device) => device.id));
      return;
    }
    const added: string[] = [];
    for (const device of devices) {
      if (known.has(device.id)) continue;
      known.add(device.id);
      added.push(device.id);
    }
    if (added.length > 0) setFresh((current) => new Set([...current, ...added]));
  }, [devices]);

  useEffect(() => {
    if (fresh.size === 0) return;
    const timer = setTimeout(() => setFresh(NO_IDS), FRESH_DEVICE_MS);
    return () => clearTimeout(timer);
  }, [fresh]);

  return fresh;
}

interface DeviceRowProps {
  device: PairedClientDevice;
  /** The apps that got their access through this device. */
  apps?: readonly PairedClientDevice[];
  /** For an app: the phone it is on. */
  phone?: PairedClientDevice;
  nearby: boolean;
  fresh: boolean;
  refresh: () => Promise<void>;
}

/** One paired device, or one app under its phone. */
function DeviceRow({ device, apps = [], phone, nearby, fresh, refresh }: DeviceRowProps): ReactElement {
  const name = rowName(device);
  const Mark = phone !== undefined ? PenLine : device.mobile === true ? Smartphone : Laptop;
  const loss =
    phone !== undefined
      ? `${name} will lose access immediately. ${phone.name} keeps its access.`
      : apps.length === 0
        ? `${name} will lose access immediately and must pair again.`
        : `${name} and ${apps.map(rowName).join(', ')} on it will lose access immediately and must connect again.`;
  return (
    <ConnectorRow
      name={name}
      nested={phone !== undefined}
      mark={
        <span className={styles.deviceMark} data-fresh={fresh ? '' : undefined}>
          <Mark size={18} strokeWidth={1.75} />
        </span>
      }
      line={{ text: deviceLine(device, nearby), tone: 'quiet' }}
      actionKey={`${device.id}:${device.connected ? 'on' : 'off'}`}
      detailsId={`paired-device-${device.id}`}
      open={false}
      action={
        <span className={shared.rowActions}>
          {device.connected ? <LiveDot tone="success" size={6} label="Online" /> : null}
          <span className={styles.scope}>
            <ScopeBadge scope={device.scope} label={accessLabel(device)} />
          </span>
          <ConfirmPopover
            trigger={{ kind: 'button', label: 'Revoke', size: 'sm', variant: 'ghost' }}
            title={phone === undefined ? `Revoke ${name}?` : `Revoke ${name} on ${phone.name}?`}
            description={loss}
            confirmLabel="Revoke"
            workingLabel="Revoking…"
            successLabel="Revoked"
            onConfirm={async () => {
              await revokeRemoteDevice(device.id);
              await refresh();
            }}
          />
        </span>
      }
    />
  );
}

function SaveBar({ busy, onReset, onSave }: { busy: boolean; onReset: () => void; onSave: () => void }): ReactElement {
  return (
    <div className={styles.saveBar}>
      <Button type="button" variant="ghost" size="sm" disabled={busy} onClick={onReset}>
        Reset
      </Button>
      <Button type="button" variant="primary" size="sm" loading={busy} onClick={onSave}>
        Save changes
      </Button>
    </div>
  );
}

interface RemoteHostSectionProps {
  remote: RemoteState;
  refresh: () => Promise<void>;
}

/** Settings, Remote: sharing this device, its name, pairing, the paired devices and the connection details. */
export function RemoteHostSection({ remote, refresh }: RemoteHostSectionProps): ReactElement {
  const bonjourTitleId = useId();
  const bonjourNoteId = useId();
  const { host } = remote;
  const self = deviceKindNoun(remote.deviceKind);

  const [nameDraft, setNameDraft] = useState(host.hostName);
  const [nameDirty, setNameDirty] = useState(false);
  const [portDraft, setPortDraft] = useState(host.port);
  const [portDirty, setPortDirty] = useState(false);
  const [hostBusy, setHostBusy] = useState(false);
  const [pairingScope, setPairingScope] = useState<RemoteScope>('control');
  const [pairingBusy, setPairingBusy] = useState(false);
  const freshIds = useFreshDeviceIds(host.devices);
  const nearbyIds = new Set(remote.discovered.map((peer) => peer.hostId));
  const devices = host.devices.filter((device) => device.on === undefined);

  useEffect(() => {
    if (!nameDirty) setNameDraft(host.hostName);
  }, [nameDirty, host.hostName]);

  useEffect(() => {
    if (!portDirty) setPortDraft(host.port);
  }, [portDirty, host.port]);

  useEffect(() => {
    if (host.mode === 'inference' && pairingScope === 'control') {
      setPairingScope('inference');
    }
  }, [host.mode, pairingScope]);

  const nameEdited = nameDraft.trim() !== host.hostName;
  const portEdited = portDraft !== host.port;
  const effectivePairingScope: RemoteScope = host.mode === 'control' ? pairingScope : 'inference';
  const boundPort = host.boundPort ?? host.port;
  const pairing = host.activePairing;

  const handleModeChange = async (nextMode: string): Promise<void> => {
    if (hostBusy || (nextMode !== 'off' && nextMode !== 'inference' && nextMode !== 'control')) return;
    if (nextMode === host.mode) return;
    setHostBusy(true);
    try {
      await updateRemoteHost({ mode: nextMode });
      await refresh();
    } catch (err) {
      toast.error('Could not update sharing mode', { description: errMessage(err) });
    } finally {
      setHostBusy(false);
    }
  };

  const handleSaveName = async (): Promise<void> => {
    if (hostBusy) return;
    const trimmedName = nameDraft.trim();
    if (trimmedName.length === 0) {
      toast.error('Name cannot be empty');
      return;
    }
    setHostBusy(true);
    try {
      await updateRemoteHost({ hostName: trimmedName });
      setNameDirty(false);
      await refresh();
      toast.success('Host settings saved');
    } catch (err) {
      toast.error('Could not save host settings', { description: errMessage(err) });
    } finally {
      setHostBusy(false);
    }
  };

  const handleSavePort = async (): Promise<void> => {
    if (hostBusy) return;
    setHostBusy(true);
    try {
      await updateRemoteHost({ port: portDraft });
      setPortDirty(false);
      await refresh();
      toast.success('Host settings saved');
    } catch (err) {
      toast.error('Could not save host settings', { description: errMessage(err) });
    } finally {
      setHostBusy(false);
    }
  };

  const handleToggleMdns = async (checked: boolean): Promise<void> => {
    if (hostBusy) return;
    setHostBusy(true);
    try {
      await updateRemoteHost({ advertiseMdns: checked });
      await refresh();
    } catch (err) {
      toast.error('Could not update LAN discovery setting', { description: errMessage(err) });
    } finally {
      setHostBusy(false);
    }
  };

  const handleStartPairing = async (): Promise<void> => {
    if (pairingBusy) return;
    setPairingBusy(true);
    try {
      await startRemotePairing(effectivePairingScope);
      await refresh();
    } catch (err) {
      toast.error('Could not start pairing', { description: errMessage(err) });
    } finally {
      setPairingBusy(false);
    }
  };

  const handleCancelPairing = async (): Promise<void> => {
    if (pairingBusy) return;
    setPairingBusy(true);
    try {
      await cancelRemotePairing();
      await refresh();
    } catch (err) {
      toast.error('Could not cancel pairing', { description: errMessage(err) });
    } finally {
      setPairingBusy(false);
    }
  };

  return (
    <PageSection
      title={`Share this ${self}`}
      description={`Let your other devices use this ${self}'s engine or control Portato over encrypted post-quantum TLS.`}
    >
      <div className={shared.stack}>
        <div className={settingsStyles.group}>
          <div className={styles.modeBlock}>
            <div className={styles.modeHeader}>
              <div className={styles.modeHeading}>
                <span className={settingsStyles.toggleTitle}>Sharing mode</span>
                <p className={styles.modeExplain}>{hostModeNote(host.mode, self)}</p>
                {host.running ? (
                  <p className={styles.statusLine}>
                    <LiveDot
                      tone="success"
                      size={6}
                      showLabel
                      label={`Sharing on :${boundPort} · ${formatCountNoun(host.activeConnections, 'active connection', 'active connections')}`}
                    />
                  </p>
                ) : host.mode !== 'off' ? (
                  <p className={styles.statusLine}>
                    <LiveDot tone="accent" pulse size={6} showLabel label="Starting…" />
                  </p>
                ) : null}
              </div>
              <SegmentedControl
                label="Sharing mode"
                options={HOST_MODE_OPTIONS}
                value={host.mode}
                onValueChange={(value) => void handleModeChange(value)}
              />
            </div>
            {host.error !== null && host.error.length > 0 ? (
              <Alert tone="danger" title="Host sharing error">
                {host.error}
              </Alert>
            ) : null}
          </div>

          <div className={styles.nameRow}>
            <div className={styles.nameField}>
              <Input
                label="Name"
                description="Other devices see this name."
                value={nameDraft}
                disabled={hostBusy}
                onChange={(event) => {
                  setNameDraft(event.target.value);
                  setNameDirty(true);
                }}
              />
            </div>
            {nameEdited ? (
              <SaveBar
                busy={hostBusy}
                onReset={() => {
                  setNameDraft(host.hostName);
                  setNameDirty(false);
                }}
                onSave={() => void handleSaveName()}
              />
            ) : null}
          </div>

          {host.running ? (
            <div className={styles.pairingBox}>
              <StageSwap
                stage={pairing === null ? 'idle' : pairing.requestId === null ? 'pin' : 'bound'}
                order={pairing === null ? 0 : 1}
              >
                {pairing === null ? (
                  <div className={styles.pairingHeader}>
                    <div className={styles.modeHeading}>
                      <span className={settingsStyles.toggleTitle}>Pair a device</span>
                      <p className={settingsStyles.groupDescription}>{pairIdleLine(host, boundPort, self)}</p>
                    </div>
                    <div className={styles.pairingControls}>
                      {host.mode === 'control' ? (
                        <SegmentedControl
                          label="PIN access"
                          options={SCOPE_OPTIONS}
                          value={effectivePairingScope}
                          onValueChange={(value) => {
                            if (value === 'inference' || value === 'control') setPairingScope(value);
                          }}
                        />
                      ) : null}
                      <Button
                        type="button"
                        variant="secondary"
                        size="sm"
                        loading={pairingBusy}
                        onClick={() => void handleStartPairing()}
                      >
                        Show a PIN instead
                      </Button>
                    </div>
                  </div>
                ) : pairing.requestId === null ? (
                  <HostPinCard session={pairing} cancelling={pairingBusy} onCancel={() => void handleCancelPairing()} />
                ) : (
                  <DotLine tone="accent" pulse text={`Showing a PIN for ${pairing.deviceName ?? 'another device'}`} />
                )}
              </StageSwap>
            </div>
          ) : null}
        </div>

        <CloudflareAccess cloudflare={remote.cloudflare} self={remote.deviceKind} />

        <div className={shared.subSection}>
          <div className={shared.subHead}>
            <h3 className={shared.subTitle}>
              Paired devices <span className={shared.subCount}>({devices.length})</span>
            </h3>
          </div>
          {devices.length === 0 ? (
            <p className={shared.emptyCard}>No devices paired with this {self} yet.</p>
          ) : (
            <div className={styles.devices}>
              <ConnectorList label="Paired devices">
                {devices.flatMap((device) => {
                  const apps = host.devices.filter((other) => other.on === device.id);
                  return [device, ...apps].map((row) => (
                    <DeviceRow
                      key={row.id}
                      device={row}
                      {...(row === device ? { apps } : { phone: device })}
                      nearby={row.peerHostId !== null && nearbyIds.has(row.peerHostId)}
                      fresh={freshIds.has(row.id)}
                      refresh={refresh}
                    />
                  ));
                })}
              </ConnectorList>
            </div>
          )}
        </div>

        <div className={styles.detailsCard}>
          <Disclosure title="Connection details">
            <div className={styles.details}>
              <div className={styles.portRow}>
                <NumberField
                  label="Port"
                  value={portDraft}
                  disabled={hostBusy}
                  min={1}
                  max={65535}
                  step={1}
                  size="sm"
                  formatOptions={{ useGrouping: false }}
                  onValueChange={(next) => {
                    setPortDraft(next);
                    setPortDirty(true);
                  }}
                />
                {portEdited ? (
                  <SaveBar
                    busy={hostBusy}
                    onReset={() => {
                      setPortDraft(host.port);
                      setPortDirty(false);
                    }}
                    onSave={() => void handleSavePort()}
                  />
                ) : null}
              </div>

              <div className={styles.bonjourRow}>
                <div className={settingsStyles.toggleText}>
                  <span id={bonjourTitleId} className={styles.detailTitle}>
                    Advertise on LAN (Bonjour)
                  </span>
                  <p id={bonjourNoteId} className={styles.detailNote}>
                    Make this {self} discoverable automatically on your local network.
                  </p>
                </div>
                <Switch
                  aria-labelledby={bonjourTitleId}
                  aria-describedby={bonjourNoteId}
                  checked={host.advertiseMdns}
                  disabled={hostBusy}
                  onCheckedChange={(checked) => void handleToggleMdns(checked)}
                />
              </div>

              <dl className={styles.metaGrid}>
                {host.addresses.length > 0 ? (
                  <div className={styles.metaLine}>
                    <dt className={styles.metaLabel}>LAN addresses</dt>
                    <dd className={styles.monoChips}>
                      {host.addresses.map((addr) => {
                        const addrPort = formatHostPort(addr, boundPort);
                        return (
                          <span key={addrPort} className={styles.monoValue}>
                            <span>{addrPort}</span>
                            <CopyButton value={addrPort} label={`Copy ${addrPort}`} iconOnly variant="plain" />
                          </span>
                        );
                      })}
                    </dd>
                  </div>
                ) : null}

                <div className={styles.metaLine}>
                  <dt className={styles.metaLabel}>Security</dt>
                  <dd className={styles.metaValue}>
                    TLS 1.3 · {host.pqGroup || PQ_TLS_GROUP} + {host.identityAlgorithm}
                  </dd>
                </div>

                {host.shortCode.length > 0 ? (
                  <div className={styles.metaLine}>
                    <dt className={styles.metaLabel}>Verification code</dt>
                    <dd className={styles.monoChips}>
                      <span className={styles.monoValue}>
                        <span>{host.shortCode}</span>
                        <CopyButton value={host.shortCode} label="Copy verification code" iconOnly variant="plain" />
                      </span>
                    </dd>
                  </div>
                ) : null}
              </dl>
            </div>
          </Disclosure>
        </div>
      </div>
    </PageSection>
  );
}
