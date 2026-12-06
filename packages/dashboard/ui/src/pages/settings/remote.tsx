import { Laptop, Monitor, Plus, Radio, RefreshCw, Server, ShieldCheck } from 'lucide-react';
import { type FormEvent, type ReactElement, useEffect, useId, useState } from 'react';

import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { ConnectorList, ConnectorRow } from '../../components/arc-x/connector-list/connector-list';
import { LiveDot } from '../../components/arc-x/live-dot/live-dot';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { SecretField } from '../../components/arc-x/secret-field/secret-field';
import { Alert } from '../../components/arc/alert/alert';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { Input } from '../../components/arc/input/input';
import { NumberField } from '../../components/arc/number-field/number-field';
import SegmentedControl, { type Segment } from '../../components/arc/segmented-control/segmented-control';
import { Switch } from '../../components/arc/switch/switch';
import { useNow } from '../../components/wait-clock';
import { errMessage } from '../../lib/errors';
import { formatCountNoun, formatRelativeTime } from '../../lib/format';
import {
  addManualRemoteHost,
  cancelRemotePairing,
  connectRemoteHost,
  DEFAULT_REMOTE_PORT,
  type DiscoveredPeer,
  forgetRemoteHost,
  formatHostPort,
  type HostSharingMode,
  type PairedClientDevice,
  type PairingSessionInfo,
  pairRemoteHost,
  PQ_TLS_GROUP,
  type RemoteScope,
  type RemoteState,
  revokeRemoteDevice,
  type SavedRemoteHost,
  startRemotePairing,
  triggerRemoteDiscover,
  updateRemoteHost,
  useRemoteState,
} from '../../lib/remote';
import { isAsciiDigit } from '../../lib/text-scan';
import { toast } from '../../lib/toast';
import { PageSection } from '../../shell/page';
import styles from './remote.module.css';
import settingsStyles from './settings.module.css';

const HOST_MODE_OPTIONS: Segment[] = [
  { value: 'off', label: 'Off' },
  { value: 'inference', label: 'Inference only' },
  { value: 'control', label: 'Full control' },
];

const HOST_MODE_NOTE: Record<HostSharingMode, string> = {
  off: 'This Mac is not shared on the network.',
  inference: "Paired Macs can send model requests to this Mac's inference engine.",
  control: "Paired Macs can use this Mac's engine and control the full Portato workspace.",
};

const PAIR_DIALOG_MODES: Segment[] = [
  { value: 'code', label: 'Pairing code' },
  { value: 'host-pin', label: 'Host and PIN' },
];

const SCOPE_OPTIONS: Segment[] = [
  { value: 'inference', label: 'Inference only' },
  { value: 'control', label: 'Full control' },
];

function isSixDigitPin(value: string): boolean {
  if (value.length !== 6) return false;
  for (let i = 0; i < 6; i += 1) {
    if (!isAsciiDigit(value[i] ?? '')) return false;
  }
  return true;
}

function isHexCode(code: number): boolean {
  return (code >= 0x30 && code <= 0x39) || (code >= 0x41 && code <= 0x46) || (code >= 0x61 && code <= 0x66);
}

/**
 * Validate and normalize an 8-hex-character host verification code (`XXXX-XXXX`).
 * Accepts optional spaces and an optional hyphen between the two 4-character halves.
 */
function normalizeVerificationCode(value: string): string | null {
  let compact = '';
  for (let i = 0; i < value.length; i += 1) {
    const ch = value[i]!;
    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') continue;
    compact += ch;
  }
  let hex = compact;
  if (compact.length === 9) {
    if (compact[4] !== '-') return null;
    hex = `${compact.slice(0, 4)}${compact.slice(5)}`;
  }
  if (hex.length !== 8) return null;
  for (let i = 0; i < 8; i += 1) {
    if (!isHexCode(hex.charCodeAt(i))) return null;
  }
  const upper = hex.toUpperCase();
  return `${upper.slice(0, 4)}-${upper.slice(4)}`;
}

function formatCountdown(expiresAt: number, now: number): string {
  const remaining = Math.max(0, Math.ceil((expiresAt - now) / 1000));
  if (remaining === 0) return 'Expired';
  if (remaining < 60) return `Expires in ${remaining}s`;
  const minutes = Math.floor(remaining / 60);
  const seconds = remaining % 60;
  return `Expires in ${minutes}m ${seconds < 10 ? '0' : ''}${seconds}s`;
}

function scopeLabel(scope: RemoteScope): string {
  return scope === 'control' ? 'Full control' : 'Inference only';
}

function deviceLine(device: PairedClientDevice): string {
  const seen = device.connected
    ? 'Online'
    : device.lastSeenAt !== null
      ? `Last seen ${formatRelativeTime(device.lastSeenAt)}`
      : 'Not connected yet';
  return `${seen} · ${scopeLabel(device.scope)}`;
}

function savedHostLine(host: SavedRemoteHost, remote: RemoteState): string {
  const address =
    host.kind === 'mlx-serve'
      ? (host.baseUrl ?? formatHostPort(host.host, host.port))
      : formatHostPort(host.host, host.port);
  const parts = [address];
  if (host.kind === 'portato') {
    parts.push(`PQ TLS · ${PQ_TLS_GROUP}`);
    if (host.shortCode !== undefined && host.shortCode.length > 0) parts.push(host.shortCode);
  } else {
    parts.push('mlx serve');
  }
  if (remote.active.mode !== 'local' && remote.active.hostId === host.hostId) {
    parts.push(remote.active.mode === 'remote-control' ? 'Active control' : 'Active engine');
  }
  return parts.join(' · ');
}

interface PairingCountdownProps {
  session: PairingSessionInfo;
  cancelling: boolean;
  onCancel: () => void;
}

function ActivePairingCard({ session, cancelling, onCancel }: PairingCountdownProps): ReactElement {
  const now = useNow(true);

  return (
    <div className={styles.activePairingCard}>
      <div className={styles.pinRow}>
        <div className={styles.pinGroup}>
          <span className={styles.pinLabel}>6-digit pairing PIN</span>
          <span className={styles.pinCode} data-pairing-pin="">
            {session.pin}
          </span>
        </div>
        <div className={styles.rowActions}>
          <Badge size="sm" tone="info">
            {session.scope === 'control' ? 'Full control' : 'Inference only'}
          </Badge>
          <Button type="button" variant="ghost" size="sm" loading={cancelling} onClick={onCancel}>
            Cancel pairing
          </Button>
        </div>
      </div>

      <div className={styles.pairingMeta}>
        <span>{formatCountdown(session.expiresAt, now)}</span>
        <span>·</span>
        <span>Verification code: {session.shortCode}</span>
      </div>

      <div className={styles.pairingCodeRow}>
        <code className={styles.pairingCodeText} title={session.pairingCode}>
          {session.pairingCode}
        </code>
        <CopyButton value={session.pairingCode} label="Copy pairing code" />
      </div>
    </div>
  );
}

interface PairDialogPrefill {
  mode: 'code' | 'host-pin';
  peerName?: string;
  host?: string;
  port?: number;
  scope?: RemoteScope;
}

interface PairHostDialogProps {
  prefill: PairDialogPrefill | null;
  onClose: () => void;
  onPaired: () => Promise<void>;
}

function PairHostDialog({ prefill, onClose, onPaired }: PairHostDialogProps): ReactElement {
  const [mode, setMode] = useState<'code' | 'host-pin'>('code');
  const [pairingCode, setPairingCode] = useState('');
  const [host, setHost] = useState('');
  const [port, setPort] = useState(DEFAULT_REMOTE_PORT);
  const [pin, setPin] = useState('');
  const [scope, setScope] = useState<RemoteScope>('control');
  const [expectedShortCode, setExpectedShortCode] = useState('');
  const [codeError, setCodeError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [lastTitle, setLastTitle] = useState('Pair with a Mac');

  useEffect(() => {
    if (prefill === null) return;
    setMode(prefill.mode);
    setPairingCode('');
    setHost(prefill.host ?? '');
    setPort(prefill.port ?? DEFAULT_REMOTE_PORT);
    setPin('');
    setScope(prefill.scope ?? 'control');
    setExpectedShortCode('');
    setCodeError(null);
    setError(null);
    setLastTitle(prefill.peerName !== undefined ? `Pair with ${prefill.peerName}` : 'Pair with a Mac');
  }, [prefill]);

  const handleSubmit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (submitting) return;
    setError(null);
    setCodeError(null);

    if (mode === 'code') {
      const code = pairingCode.trim();
      if (code.length === 0) {
        setError('Paste a pairing code from the host Mac.');
        return;
      }
      setSubmitting(true);
      try {
        const saved = await pairRemoteHost({ pairingCode: code });
        await onPaired();
        toast.success(`Paired with ${saved.name}`);
        onClose();
      } catch (err) {
        setError(errMessage(err));
      } finally {
        setSubmitting(false);
      }
      return;
    }

    const trimmedHost = host.trim();
    const trimmedPin = pin.trim();
    const trimmedCode = expectedShortCode.trim();
    const normalizedCode = normalizeVerificationCode(trimmedCode);
    const nextCodeError =
      trimmedCode.length === 0
        ? 'Enter the 8-character verification code shown on the host Mac.'
        : normalizedCode === null
          ? 'Verification code must be 8 hex characters (for example, A1B2-C3D4).'
          : null;
    if (nextCodeError !== null) setCodeError(nextCodeError);
    if (trimmedHost.length === 0) {
      setError('Enter the host address.');
      return;
    }
    if (!isSixDigitPin(trimmedPin)) {
      setError('Enter the 6-digit PIN shown on the host Mac.');
      return;
    }
    if (nextCodeError !== null || normalizedCode === null) {
      return;
    }

    setSubmitting(true);
    try {
      const saved = await pairRemoteHost({
        host: trimmedHost,
        port,
        pin: trimmedPin,
        scope,
        expectedShortCode: normalizedCode,
      });
      await onPaired();
      toast.success(`Paired with ${saved.name}`);
      onClose();
    } catch (err) {
      setError(errMessage(err));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Dialog
      open={prefill !== null}
      onOpenChange={(nextOpen) => {
        if (!nextOpen && !submitting) onClose();
      }}
    >
      <DialogContent title={lastTitle} description="Verify and pair over post-quantum TLS (X25519MLKEM768).">
        <form className={styles.dialogForm} noValidate onSubmit={(event) => void handleSubmit(event)}>
          <SegmentedControl
            label="Pairing method"
            options={PAIR_DIALOG_MODES}
            value={mode}
            onValueChange={(value) => {
              if (value === 'code' || value === 'host-pin') {
                setMode(value);
                setError(null);
                setCodeError(null);
              }
            }}
          />

          {mode === 'code' ? (
            <Input
              label="Pairing code"
              placeholder="portato-pair-v1:..."
              value={pairingCode}
              autoFocus
              onChange={(event) => setPairingCode(event.target.value)}
            />
          ) : (
            <>
              <div className={styles.fieldGrid}>
                <Input
                  label="Host"
                  placeholder="192.168.1.42"
                  value={host}
                  onChange={(event) => setHost(event.target.value)}
                />
                <NumberField
                  label="Port"
                  value={port}
                  onValueChange={setPort}
                  min={1}
                  max={65535}
                  step={1}
                  size="sm"
                  formatOptions={{ useGrouping: false }}
                />
              </div>
              <Input
                label="6-digit PIN"
                description="Click Generate pairing code on the host Mac first."
                placeholder="123456"
                inputMode="numeric"
                maxLength={6}
                value={pin}
                onChange={(event) => setPin(event.target.value)}
              />
              <div className={styles.dialogField}>
                <span className={styles.dialogLabel} aria-hidden="true">
                  Requested access
                </span>
                <SegmentedControl
                  label="Requested access"
                  options={SCOPE_OPTIONS}
                  value={scope}
                  onValueChange={(value) => {
                    if (value === 'inference' || value === 'control') setScope(value);
                  }}
                />
              </div>
              <Input
                label="Verification code"
                description="8-character code shown next to the PIN on the host Mac."
                placeholder="A1B2-C3D4"
                required
                aria-required="true"
                autoComplete="off"
                spellCheck={false}
                value={expectedShortCode}
                error={codeError ?? undefined}
                onChange={(event) => {
                  setExpectedShortCode(event.target.value);
                  if (codeError !== null) setCodeError(null);
                }}
              />
            </>
          )}

          {error !== null ? (
            <Alert tone="danger" title="Pairing failed">
              {error}
            </Alert>
          ) : null}

          <div className={styles.dialogFooter}>
            <Button type="button" variant="ghost" size="sm" disabled={submitting} onClick={onClose}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" size="sm" loading={submitting}>
              Pair
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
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
        <form className={styles.dialogForm} onSubmit={(event) => void handleSubmit(event)}>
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

          <div className={styles.dialogFooter}>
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

/** Settings, Remote: Host Sharing on this Mac + LAN discovery, pairing, and switching to other Macs. */
export function RemoteSection(): ReactElement {
  const bonjourTitleId = useId();
  const bonjourNoteId = useId();
  const { data: remote, loading, error, refresh } = useRemoteState();

  const [hostNameDraft, setHostNameDraft] = useState('');
  const [portDraft, setPortDraft] = useState(DEFAULT_REMOTE_PORT);
  const [draftDirty, setDraftDirty] = useState(false);
  const [hostBusy, setHostBusy] = useState(false);
  const [pairingScope, setPairingScope] = useState<RemoteScope>('control');
  const [pairingBusy, setPairingBusy] = useState(false);
  const [discoverBusy, setDiscoverBusy] = useState(false);
  const [connectBusyKey, setConnectBusyKey] = useState<string | null>(null);
  const [pairPrefill, setPairPrefill] = useState<PairDialogPrefill | null>(null);
  const [manualOpen, setManualOpen] = useState(false);

  const serverHostName = remote?.host.hostName ?? '';
  const serverPort = remote?.host.port ?? DEFAULT_REMOTE_PORT;
  const serverMode = remote?.host.mode ?? 'off';

  useEffect(() => {
    if (!draftDirty && remote !== null) {
      setHostNameDraft(serverHostName);
      setPortDraft(serverPort);
    }
  }, [draftDirty, remote, serverHostName, serverPort]);

  useEffect(() => {
    if (serverMode === 'inference' && pairingScope === 'control') {
      setPairingScope('inference');
    }
  }, [serverMode, pairingScope]);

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

  const { host, active } = remote;
  const hasConfigEdits = hostNameDraft.trim() !== host.hostName || portDraft !== host.port;
  const effectivePairingScope: RemoteScope = host.mode === 'control' ? pairingScope : 'inference';
  const pairingScopeOptions: Segment[] =
    host.mode === 'control' ? SCOPE_OPTIONS : [{ value: 'inference', label: 'Inference only' }];
  const savedById = new Map(remote.savedHosts.map((item) => [item.hostId, item]));
  const boundPort = host.boundPort ?? host.port;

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

  const handleSaveHostConfig = async (): Promise<void> => {
    if (hostBusy) return;
    const trimmedName = hostNameDraft.trim();
    if (trimmedName.length === 0) {
      toast.error('Friendly name cannot be empty');
      return;
    }
    setHostBusy(true);
    try {
      await updateRemoteHost({ hostName: trimmedName, port: portDraft });
      setDraftDirty(false);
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

  const handleDiscover = async (): Promise<void> => {
    if (discoverBusy) return;
    setDiscoverBusy(true);
    try {
      await triggerRemoteDiscover();
      await refresh();
    } catch (err) {
      toast.error('Could not scan network', { description: errMessage(err) });
    } finally {
      setDiscoverBusy(false);
    }
  };

  const handleConnect = async (mode: 'local' | 'remote-engine' | 'remote-control', hostId?: string): Promise<void> => {
    const key = `${mode}:${hostId ?? ''}`;
    if (connectBusyKey !== null) return;
    setConnectBusyKey(key);
    try {
      await connectRemoteHost(mode === 'local' ? { mode: 'local' } : { mode, hostId });
      await refresh();
    } catch (err) {
      toast.error('Could not switch connection', { description: errMessage(err) });
    } finally {
      setConnectBusyKey(null);
    }
  };

  const openPeerPairDialog = (peer: DiscoveredPeer): void => {
    setPairPrefill({
      mode: 'host-pin',
      peerName: peer.name,
      host: peer.addresses[0] ?? '',
      port: peer.port,
      scope: peer.capabilities.includes('control') ? 'control' : 'inference',
    });
  };

  return (
    <div className={settingsStyles.body}>
      {remote.isRemoteSession ? (
        <div className={styles.noticeCard} role="status">
          <div className={styles.noticeLead}>
            <ShieldCheck size={16} strokeWidth={1.75} className={styles.noticeIcon} aria-hidden="true" />
            <div className={styles.noticeText}>
              <p className={styles.noticeTitle}>
                You are controlling {active.hostName ?? active.hostAddress ?? 'a remote Mac'}.
              </p>
              <p className={styles.noticeBody}>Settings below manage this Mac&apos;s remote access.</p>
            </div>
          </div>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            loading={connectBusyKey === 'local:'}
            onClick={() => void handleConnect('local')}
          >
            Back to this Mac
          </Button>
        </div>
      ) : null}

      {/* Section 1: Share this Mac (host mode) */}
      <PageSection
        title="Share this Mac"
        description="Let your other Macs use this Mac's engine or control Portato over encrypted post-quantum TLS."
      >
        <div className={styles.stack}>
          <div className={settingsStyles.group}>
            <div className={styles.modeBlock}>
              <div className={styles.modeHeader}>
                <div className={styles.modeHeading}>
                  <span className={settingsStyles.toggleTitle}>Sharing mode</span>
                  <p className={styles.modeExplain}>{HOST_MODE_NOTE[host.mode]}</p>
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

            <div className={settingsStyles.row}>
              <span className={settingsStyles.rowLabel}>Host identity</span>
              <div className={settingsStyles.rowControl}>
                <div className={styles.fieldGrid}>
                  <Input
                    label="Friendly name"
                    value={hostNameDraft}
                    disabled={hostBusy}
                    onChange={(event) => {
                      setHostNameDraft(event.target.value);
                      setDraftDirty(true);
                    }}
                  />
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
                      setDraftDirty(true);
                    }}
                  />
                </div>
                {hasConfigEdits ? (
                  <div className={styles.saveBar}>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      disabled={hostBusy}
                      onClick={() => {
                        setHostNameDraft(host.hostName);
                        setPortDraft(host.port);
                        setDraftDirty(false);
                      }}
                    >
                      Reset
                    </Button>
                    <Button
                      type="button"
                      variant="primary"
                      size="sm"
                      loading={hostBusy}
                      onClick={() => void handleSaveHostConfig()}
                    >
                      Save changes
                    </Button>
                  </div>
                ) : null}
              </div>
            </div>

            <div className={settingsStyles.toggleRow}>
              <div className={settingsStyles.toggleText}>
                <span id={bonjourTitleId} className={settingsStyles.toggleTitle}>
                  Advertise on LAN (Bonjour)
                </span>
                <p id={bonjourNoteId} className={settingsStyles.groupDescription}>
                  Make this Mac discoverable automatically on your local network.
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

            {host.running || host.mode !== 'off' ? (
              <div className={styles.statusStrip}>
                <div className={styles.badgeRow}>
                  <Badge size="sm" tone="info" icon={<ShieldCheck size={12} strokeWidth={1.75} />}>
                    TLS 1.3 · {host.pqGroup || PQ_TLS_GROUP} + {host.identityAlgorithm}
                  </Badge>
                  <Badge size="sm" tone={host.running ? 'success' : 'neutral'} dot={host.running}>
                    {host.running
                      ? formatCountNoun(host.activeConnections, 'active connection', 'active connections')
                      : 'Starting…'}
                  </Badge>
                </div>

                <div className={styles.metaGrid}>
                  {host.shortCode.length > 0 ? (
                    <div className={styles.metaLine}>
                      <span className={styles.metaLabel}>Host short code</span>
                      <span className={styles.monoChips}>
                        <span className={styles.monoValue}>{host.shortCode}</span>
                        <CopyButton value={host.shortCode} label="Copy host short code" iconOnly />
                      </span>
                    </div>
                  ) : null}

                  {host.addresses.length > 0 ? (
                    <div className={styles.metaLine}>
                      <span className={styles.metaLabel}>LAN addresses</span>
                      <span className={styles.monoChips}>
                        {host.addresses.map((addr) => {
                          const addrPort = formatHostPort(addr, boundPort);
                          return (
                            <span key={addrPort} className={styles.monoValue}>
                              <span>{addrPort}</span>
                              <CopyButton value={addrPort} label={`Copy ${addrPort}`} iconOnly variant="plain" />
                            </span>
                          );
                        })}
                      </span>
                    </div>
                  ) : null}
                </div>
              </div>
            ) : null}

            {host.running ? (
              <div className={styles.pairingBox}>
                {host.activePairing !== null ? (
                  <ActivePairingCard
                    session={host.activePairing}
                    cancelling={pairingBusy}
                    onCancel={() => void handleCancelPairing()}
                  />
                ) : (
                  <div className={styles.pairingHeader}>
                    <div className={styles.modeHeading}>
                      <span className={settingsStyles.toggleTitle}>Pair a new device</span>
                      <p className={settingsStyles.groupDescription}>
                        Generate a temporary 6-digit PIN and pairing code for another Mac.
                      </p>
                    </div>
                    <div className={styles.pairingControls}>
                      <SegmentedControl
                        label="Pairing access scope"
                        options={pairingScopeOptions}
                        value={effectivePairingScope}
                        onValueChange={(value) => {
                          if (value === 'inference' || value === 'control') setPairingScope(value);
                        }}
                      />
                      <Button
                        type="button"
                        variant={hasConfigEdits ? 'secondary' : 'primary'}
                        size="sm"
                        loading={pairingBusy}
                        onClick={() => void handleStartPairing()}
                      >
                        Generate pairing code
                      </Button>
                    </div>
                  </div>
                )}
              </div>
            ) : null}
          </div>

          <div className={styles.subSection}>
            <div className={styles.subHead}>
              <h3 className={styles.subTitle}>
                Paired devices <span className={styles.subCount}>({host.devices.length})</span>
              </h3>
            </div>
            {host.devices.length === 0 ? (
              <p className={styles.emptyCard}>No devices paired with this Mac yet.</p>
            ) : (
              <ConnectorList label="Paired devices">
                {host.devices.map((device) => (
                  <ConnectorRow
                    key={device.id}
                    name={device.name}
                    mark={<Laptop size={18} strokeWidth={1.75} />}
                    line={{ text: deviceLine(device), tone: 'quiet' }}
                    actionKey={`${device.id}:${device.connected ? 'on' : 'off'}`}
                    detailsId={`paired-device-${device.id}`}
                    open={false}
                    action={
                      <span className={styles.rowActions}>
                        {device.connected ? <LiveDot tone="success" size={6} label="Online" /> : null}
                        <Badge size="sm" tone={device.scope === 'control' ? 'info' : 'neutral'}>
                          {scopeLabel(device.scope)}
                        </Badge>
                        <ConfirmPopover
                          trigger={{ kind: 'button', label: 'Revoke', size: 'sm', variant: 'ghost' }}
                          title={`Revoke ${device.name}?`}
                          description={`${device.name} will lose access immediately and must pair again.`}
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
                ))}
              </ConnectorList>
            )}
          </div>
        </div>
      </PageSection>

      {/* Section 2: Connect to another Mac (client mode) */}
      <PageSection
        title="Connect to another Mac"
        description="Discover Macs on your network, pair securely, or connect to an mlx serve server."
        actions={
          <div className={styles.sectionActions}>
            <Button type="button" variant="secondary" size="sm" onClick={() => setPairPrefill({ mode: 'code' })}>
              Pair manually
            </Button>
            <Button type="button" variant="secondary" size="sm" onClick={() => setManualOpen(true)}>
              <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
              Add mlx serve
            </Button>
          </div>
        }
      >
        <div className={styles.stack}>
          {/* Discovered on LAN */}
          <div className={styles.subSection}>
            <div className={styles.subHead}>
              <h3 className={styles.subTitle}>Discovered on LAN</h3>
              <Button
                type="button"
                variant="ghost"
                size="sm"
                loading={discoverBusy}
                onClick={() => void handleDiscover()}
              >
                <RefreshCw size={13} strokeWidth={1.75} aria-hidden="true" />
                Refresh
              </Button>
            </div>

            {remote.discovered.length === 0 ? (
              <p className={styles.emptyCard}>
                No Macs found on this network yet. Turn on sharing in Remote settings on another Mac, or pair manually.
              </p>
            ) : (
              <ul className={styles.peerList} aria-label="Discovered Macs on LAN">
                {remote.discovered.map((peer) => {
                  const saved = savedById.get(peer.hostId);
                  const addr =
                    peer.addresses[0] !== undefined ? formatHostPort(peer.addresses[0], peer.port) : `:${peer.port}`;
                  const isActiveHost = saved !== undefined && active.mode !== 'local' && active.hostId === saved.hostId;
                  const isEngineActive = isActiveHost && active.mode === 'remote-engine';
                  const isControlActive = isActiveHost && active.mode === 'remote-control';
                  return (
                    <li key={peer.hostId} className={styles.peerRow}>
                      <div className={styles.peerLead}>
                        <Radio size={18} strokeWidth={1.75} className={styles.peerIcon} aria-hidden="true" />
                        <div className={styles.peerInfo}>
                          <div className={styles.peerNameRow}>
                            <span className={styles.peerName}>{peer.name}</span>
                            {peer.hardware !== undefined && peer.hardware.length > 0 ? (
                              <Badge size="sm" tone="neutral">
                                {peer.hardware}
                              </Badge>
                            ) : null}
                            {peer.capabilities.includes('inference') ? (
                              <Badge size="sm" tone="neutral">
                                Engine
                              </Badge>
                            ) : null}
                            {peer.capabilities.includes('control') ? (
                              <Badge size="sm" tone="info">
                                Full control
                              </Badge>
                            ) : null}
                            {isActiveHost ? (
                              <Badge size="sm" tone="success" dot>
                                Connected
                              </Badge>
                            ) : null}
                            {peer.pairingOpen === true ? (
                              <Badge size="sm" tone="success" dot>
                                Pairing open
                              </Badge>
                            ) : null}
                          </div>
                          <span className={styles.peerSub}>{addr}</span>
                        </div>
                      </div>
                      <div className={styles.rowActions}>
                        {saved !== undefined ? (
                          <>
                            <Button
                              type="button"
                              size="sm"
                              variant="secondary"
                              disabled={connectBusyKey !== null}
                              loading={
                                isEngineActive
                                  ? connectBusyKey === 'local:'
                                  : connectBusyKey === `remote-engine:${saved.hostId}`
                              }
                              onClick={() =>
                                void (isEngineActive
                                  ? handleConnect('local')
                                  : handleConnect('remote-engine', saved.hostId))
                              }
                            >
                              {isEngineActive ? 'Disconnect' : 'Use engine'}
                            </Button>
                            {saved.scope === 'control' ? (
                              <Button
                                type="button"
                                size="sm"
                                variant="secondary"
                                disabled={connectBusyKey !== null}
                                loading={
                                  isControlActive
                                    ? connectBusyKey === 'local:'
                                    : connectBusyKey === `remote-control:${saved.hostId}`
                                }
                                onClick={() =>
                                  void (isControlActive
                                    ? handleConnect('local')
                                    : handleConnect('remote-control', saved.hostId))
                                }
                              >
                                {isControlActive ? 'Disconnect' : 'Remote control'}
                              </Button>
                            ) : null}
                          </>
                        ) : (
                          <Button type="button" size="sm" variant="secondary" onClick={() => openPeerPairDialog(peer)}>
                            Pair
                          </Button>
                        )}
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          {/* Saved hosts */}
          <div className={styles.subSection}>
            <div className={styles.subHead}>
              <h3 className={styles.subTitle}>
                Saved hosts <span className={styles.subCount}>({remote.savedHosts.length})</span>
              </h3>
            </div>

            {remote.savedHosts.length === 0 ? (
              <p className={styles.emptyCard}>
                No saved hosts yet. Pair a Mac on this network or add an mlx serve endpoint.
              </p>
            ) : (
              <ConnectorList label="Saved hosts">
                {remote.savedHosts.map((savedHost) => {
                  const isActiveHost = active.mode !== 'local' && active.hostId === savedHost.hostId;
                  const isEngineActive = isActiveHost && active.mode === 'remote-engine';
                  const isControlActive = isActiveHost && active.mode === 'remote-control';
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
                      line={{ text: savedHostLine(savedHost, remote), tone: 'quiet' }}
                      actionKey={`${savedHost.hostId}:${isActiveHost ? active.mode : 'idle'}`}
                      detailsId={`saved-host-${savedHost.hostId}`}
                      open={false}
                      action={
                        <span className={styles.rowActions}>
                          {isActiveHost ? (
                            <LiveDot
                              tone="success"
                              size={6}
                              label={isControlActive ? 'Remote control active' : 'Remote engine active'}
                            />
                          ) : null}
                          <Badge size="sm" tone={savedHost.kind === 'portato' ? 'info' : 'neutral'}>
                            {savedHost.kind === 'portato' ? scopeLabel(savedHost.scope) : 'mlx serve'}
                          </Badge>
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
                              void (isEngineActive
                                ? handleConnect('local')
                                : handleConnect('remote-engine', savedHost.hostId))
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
                                void (isControlActive
                                  ? handleConnect('local')
                                  : handleConnect('remote-control', savedHost.hostId))
                              }
                            >
                              {isControlActive ? 'Disconnect' : 'Remote control'}
                            </Button>
                          ) : null}
                          <ConfirmPopover
                            trigger={{ kind: 'button', label: 'Forget', size: 'sm', variant: 'ghost' }}
                            title={`Forget ${savedHost.name}?`}
                            description={`Saved credentials for ${savedHost.name} will be removed from this Mac.`}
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
        </div>
      </PageSection>

      <PairHostDialog prefill={pairPrefill} onClose={() => setPairPrefill(null)} onPaired={refresh} />
      <AddManualHostDialog open={manualOpen} onClose={() => setManualOpen(false)} onAdded={refresh} />
    </div>
  );
}
