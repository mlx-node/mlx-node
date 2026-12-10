import { CircleX, Cpu, Monitor, TriangleAlert } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type FormEvent, type ReactElement, useEffect, useId, useRef, useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';

import { ChoiceCard } from '../../components/arc-x/choice-card/choice-card';
import { CodeField, type CodeFieldHandle } from '../../components/arc-x/code-field/code-field';
import { DrawnCheck } from '../../components/arc-x/drawn-check/drawn-check';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { StageSwap } from '../../components/arc-x/stage-swap/stage-swap';
import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { Input } from '../../components/arc/input/input';
import { motionTokens } from '../../components/arc/motion-tokens';
import { NumberField } from '../../components/arc/number-field/number-field';
import { useNow } from '../../components/wait-clock';
import { fill } from '../../lib/chat-strings';
import { ENGINE } from '../../lib/engine-strings';
import { errMessage } from '../../lib/errors';
import {
  cancelPairRequest,
  classifyPairError,
  clearPairRequest,
  connectRemoteHost,
  DEFAULT_REMOTE_PORT,
  deviceKindLabel,
  deviceKindNoun,
  type DiscoveredPeer,
  formatHostPort,
  formatMinSec,
  isCloudflareAddress,
  type OutgoingPairStatus,
  pairRemoteHost,
  type RemoteState,
  relayHostName,
  type RequestPairRequest,
  requestRemotePair,
  safeRemoteLeavePath,
  type SavedRemoteHost,
  secondsLeft,
} from '../../lib/remote';
import { connectProblem, type ConnectProblem, isSupersededStart } from '../../lib/remote-engine';
import { toast } from '../../lib/toast';
import { peerAddress } from './remote-hosts';
import styles from './remote-pair-dialog.module.css';
import { DotLine, ScopeBadge } from './remote-pairing';

export type PairTarget = { kind: 'peer'; peer: DiscoveredPeer } | { kind: 'address' };

type PairAsk = Omit<RequestPairRequest, 'id'>;

type Stage = 'address' | 'paste' | 'requesting' | 'waiting' | 'code' | 'denied' | 'expired' | 'error' | 'done';

const STAGE_ORDER: Record<Stage, number> = {
  address: 0,
  paste: 1,
  requesting: 2,
  waiting: 3,
  code: 4,
  denied: 5,
  expired: 5,
  error: 5,
  done: 5,
};

/** The PIN line turns to warning at this many seconds left. */
const WARN_SECONDS = 20;

interface PairAlert {
  tone: 'warning' | 'danger';
  title: string;
  detail: string;
  /** The host's own words, in a quiet second line. */
  raw?: string;
}

function isOpenStatus(status: OutgoingPairStatus | undefined): boolean {
  return status === 'requesting' || status === 'waiting' || status === 'approved';
}

/** `other` names the host mid-sentence: `the other RTX Spark`, or `the other device` when its kind is unknown. */
function unreachableText(name: string, address: string | null, relay: boolean, other: string): string {
  const where = address === null ? name : `${name} at ${address}`;
  return relay
    ? `Could not reach ${where}. Check that ${other} is awake and its Cloudflare row reads Ready.`
    : `Could not reach ${where}. Check that both devices are on the same network.`;
}

/** "The PIN expires in 1:52.", warning near the end. */
function PinTimeLine({ expiresAt }: { expiresAt: number }): ReactElement {
  const now = useNow(true);
  const left = secondsLeft(expiresAt, now);
  return (
    <p className={styles.timeLine} data-warn={left <= WARN_SECONDS ? '' : undefined}>
      The PIN expires in <SwapText text={formatMinSec(left)} granularity="char" />.
    </p>
  );
}

interface RemotePairDialogProps {
  target: PairTarget;
  open: boolean;
  remote: RemoteState;
  refresh: () => Promise<void>;
  onClose: () => void;
}

/**
 * Pair with another device: ask it (a nearby one at once, or an address), wait for its Approve, type the PIN and
 * verification code it shows, then choose how to use it. Follows this device's one outgoing request in the live state;
 * closing in any stage drops the request.
 */
export function RemotePairDialog({ target, open, remote, refresh, onClose }: RemotePairDialogProps): ReactElement {
  const navigate = useNavigate();
  const location = useLocation();
  const still = useStaticMotion();
  const engineId = useId();
  const controlId = useId();
  const out = remote.outgoingPair;

  const [entry, setEntry] = useState<'address' | 'paste'>('address');
  const [asked, setAsked] = useState<PairAsk | null>(() =>
    target.kind === 'peer' ? { hostId: target.peer.hostId } : null,
  );
  const [sending, setSending] = useState(target.kind === 'peer');
  const [sendError, setSendError] = useState<string | null>(null);
  const [host, setHost] = useState('');
  const [port, setPort] = useState(DEFAULT_REMOTE_PORT);
  const [addressError, setAddressError] = useState<string | undefined>();
  const [pairingCode, setPairingCode] = useState('');
  const [pairingCodeError, setPairingCodeError] = useState<string | undefined>();
  const [pin, setPin] = useState('');
  const [code, setCode] = useState('');
  const [pinError, setPinError] = useState<string | undefined>();
  const [codeError, setCodeError] = useState<string | undefined>();
  const [alert, setAlert] = useState<PairAlert | null>(null);
  const [pairing, setPairing] = useState(false);
  const [paired, setPaired] = useState<SavedRemoteHost | null>(null);
  const [use, setUse] = useState<'engine' | 'control'>('engine');
  const [connecting, setConnecting] = useState(false);
  const [problem, setProblem] = useState<ConnectProblem | null>(null);
  /** The connect under way starts the host's engine first. */
  const [starting, setStarting] = useState(false);
  const [frozen, setFrozen] = useState<Stage | null>(null);
  const pinRef = useRef<CodeFieldHandle>(null);
  const pairingNow = useRef(false);
  const closed = useRef(false);
  const started = useRef(false);
  const mounted = useRef(false);
  /** The outgoing request this dialog made; cancel and clear never touch a newer one. */
  const requestId = useRef<string | null>(null);

  if (paired === null && asked !== null && !sending && out?.status === 'paired' && out.savedHostId !== null) {
    const found = remote.savedHosts.find((item) => item.hostId === out.savedHostId);
    if (found !== undefined) setPaired(found);
  }

  let liveStage: Stage;
  if (paired !== null) liveStage = 'done';
  else if (asked === null) liveStage = entry;
  else if (sending) liveStage = 'requesting';
  else if (sendError !== null) liveStage = 'error';
  else if (out === null) liveStage = 'requesting';
  else {
    switch (out.status) {
      case 'requesting':
        liveStage = 'requesting';
        break;
      case 'waiting':
        liveStage = 'waiting';
        break;
      case 'approved':
        liveStage = 'code';
        break;
      case 'denied':
        liveStage = 'denied';
        break;
      case 'expired':
        liveStage = 'expired';
        break;
      case 'paired':
        liveStage = 'done';
        break;
      case 'cancelled':
      case 'error':
        liveStage = 'error';
        break;
    }
  }
  const stage = frozen ?? liveStage;

  const peer = target.kind === 'peer' ? target.peer : null;
  const saved =
    paired === null ? undefined : (remote.savedHosts.find((item) => item.hostId === paired.hostId) ?? paired);
  // A Cloudflare address holds the relay's access key: only the relay's name ever shows.
  const askedRelay = asked?.host !== undefined && isCloudflareAddress(asked.host) ? relayHostName(asked.host) : null;
  const typedRelay = isCloudflareAddress(host);
  // Bonjour is unauthenticated: once paired, the kind comes only from the pinned pair reply.
  const peerKind = saved !== undefined ? saved.deviceKind : peer?.deviceKind;
  const other = `the other ${deviceKindNoun(peerKind)}`;
  const name = saved?.name ?? out?.hostName ?? peer?.name ?? askedRelay ?? asked?.host ?? other;
  const address =
    out?.address ??
    (peer !== null
      ? peerAddress(peer)
      : askedRelay !== null
        ? askedRelay
        : asked?.host !== undefined
          ? formatHostPort(asked.host, asked.port ?? DEFAULT_REMOTE_PORT)
          : null);

  const resetCode = (): void => {
    setPin('');
    setCode('');
    setPinError(undefined);
    setCodeError(undefined);
    setAlert(null);
  };

  const send = async (ask: PairAsk): Promise<void> => {
    setAsked(ask);
    setSendError(null);
    setSending(true);
    resetCode();
    const before = remote.outgoingPair;
    const id = crypto.randomUUID();
    requestId.current = id;
    try {
      if (before !== null && (isOpenStatus(before.status) || before.status === 'paired')) {
        await clearPairRequest(before.id);
      }
      await requestRemotePair({ ...ask, id });
      // The reply is not a state: wait for the new request in the state before leaving the asking stage.
      await refresh();
    } catch (err) {
      if (!closed.current) setSendError(errMessage(err));
    } finally {
      setSending(false);
    }
  };

  useEffect(() => {
    if (started.current || target.kind !== 'peer') return;
    started.current = true;
    void send({ hostId: target.peer.hostId });
  });

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      // Deferred so the mount, unmount, mount check of StrictMode does not drop a request that is just starting.
      setTimeout(() => {
        const id = requestId.current;
        if (!mounted.current && !closed.current && id !== null) void clearPairRequest(id).catch(() => undefined);
      }, 0);
    };
  }, []);

  const close = (): void => {
    if (closed.current) return;
    closed.current = true;
    setFrozen(stage);
    onClose();
    const id = requestId.current;
    if (id !== null) void clearPairRequest(id).catch(() => undefined);
  };

  const cancel = (): void => {
    if (closed.current) return;
    closed.current = true;
    setFrozen(stage);
    onClose();
    const id = requestId.current;
    if (id === null) return;
    void cancelPairRequest(id)
      .catch(() => undefined)
      .then(() => clearPairRequest(id))
      .catch(() => undefined);
  };

  const submitPair = async (pinValue: string, codeValue: string): Promise<void> => {
    if (pairingNow.current) return;
    if (pinValue.length !== 6) {
      setPinError(`Type the 6-digit PIN shown on ${name}.`);
      return;
    }
    if (codeValue.length !== 8) {
      setCodeError(`Type the 8-character verification code shown on ${name}.`);
      return;
    }
    pairingNow.current = true;
    setPairing(true);
    setPinError(undefined);
    setCodeError(undefined);
    setAlert(null);
    try {
      const result = await pairRemoteHost({
        pin: pinValue,
        expectedShortCode: `${codeValue.slice(0, 4)}-${codeValue.slice(4)}`,
      });
      if (!closed.current) setPaired(result);
    } catch (err) {
      if (closed.current) return;
      const message = errMessage(err);
      switch (classifyPairError(message)) {
        case 'wrong-pin':
          setPinError(`This PIN is not right. Check the PIN on ${name}.`);
          setPin('');
          pinRef.current?.focus(0);
          break;
        case 'code-mismatch':
          setCodeError(`This code does not match ${name}. Do not pair if the code on ${name} is different.`);
          break;
        case 'no-pin':
          setAlert({ tone: 'warning', title: `${name} has no open PIN`, detail: 'Close this and send a new request.' });
          break;
        case 'locked':
          setAlert({
            tone: 'danger',
            title: `${name} closed pairing after 5 wrong PINs`,
            detail: 'Send a new request to get a new PIN.',
          });
          break;
        case 'unreachable':
          setAlert({
            tone: 'danger',
            title: 'Could not pair',
            detail: unreachableText(name, address, askedRelay !== null, other),
            raw: message,
          });
          break;
        default:
          setAlert({ tone: 'danger', title: 'Could not pair', detail: message });
      }
    } finally {
      pairingNow.current = false;
      setPairing(false);
    }
  };

  const changePin = (value: string): void => {
    const before = pin.length === 6 && code.length === 8;
    setPin(value);
    setPinError(undefined);
    if (!before && value.length === 6 && code.length === 8) void submitPair(value, code);
  };

  const changeCode = (value: string): void => {
    const before = pin.length === 6 && code.length === 8;
    setCode(value);
    setCodeError(undefined);
    if (!before && pin.length === 6 && value.length === 8) void submitPair(pin, value);
  };

  const sendAddress = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    const value = host.trim();
    if (value.length === 0) {
      setAddressError('Type the address of the other device.');
      return;
    }
    setAddressError(undefined);
    void send(isCloudflareAddress(value) ? { host: value } : { host: value, port });
  };

  const submitPairingCode = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (pairingNow.current) return;
    const value = pairingCode.trim();
    if (value.length === 0) {
      setPairingCodeError('Paste the pairing code from the other device.');
      return;
    }
    pairingNow.current = true;
    setPairing(true);
    setPairingCodeError(undefined);
    setAlert(null);
    try {
      const result = await pairRemoteHost({ pairingCode: value });
      if (!closed.current) setPaired(result);
    } catch (err) {
      if (closed.current) return;
      const message = errMessage(err);
      switch (classifyPairError(message)) {
        case 'code-mismatch':
          setPairingCodeError('The device that answered does not match this pairing code. Do not pair.');
          break;
        case 'pairing-code':
          setPairingCodeError(
            message.toLowerCase().includes('expired')
              ? 'This pairing code expired. Copy a new one on the other device.'
              : 'This is not a pairing code. Copy it again on the other device with Copy pairing code.',
          );
          break;
        case 'wrong-pin':
        case 'no-pin':
          setPairingCodeError('This pairing code is no longer open. Copy a new one on the other device.');
          break;
        case 'locked':
          setAlert({
            tone: 'danger',
            title: 'The other device closed pairing after 5 wrong PINs',
            detail: 'Show a new PIN on the other device and copy its pairing code.',
          });
          break;
        case 'unreachable':
          setAlert({
            tone: 'danger',
            title: 'Could not pair',
            detail: unreachableText('the other device', null, false, 'the other device'),
            raw: message,
          });
          break;
        default:
          setAlert({ tone: 'danger', title: 'Could not pair', detail: message });
      }
    } finally {
      pairingNow.current = false;
      setPairing(false);
    }
  };

  const canControl = saved !== undefined && saved.kind === 'portato' && saved.scope === 'control';
  const choice = canControl ? use : 'engine';

  const connect = async (): Promise<void> => {
    if (saved === undefined || connecting) return;
    const mode = choice === 'control' ? 'remote-control' : 'remote-engine';
    const leavingOrEnteringControl = mode === 'remote-control' || remote.active.mode === 'remote-control';
    const startEngine = mode === 'remote-engine' && problem !== null && problem.start !== null;
    setConnecting(true);
    setStarting(startEngine);
    if (!startEngine) setProblem(null);
    try {
      await connectRemoteHost({ mode, hostId: saved.hostId, ...(startEngine ? { startEngine: true } : {}) });
      await refresh();
      if (leavingOrEnteringControl) {
        const safe = safeRemoteLeavePath(location.pathname, location.search);
        if (safe !== null) void navigate(safe);
      }
      toast.success(`Connected to ${saved.name}`);
      close();
    } catch (err) {
      if (!startEngine || !isSupersededStart(err)) setProblem(connectProblem(err, saved.name));
    } finally {
      setConnecting(false);
      setStarting(false);
    }
  };

  const chooseUse = (next: 'engine' | 'control'): void => {
    setUse(next);
    setProblem(null);
  };

  const alertView =
    alert === null ? null : (
      <Alert tone={alert.tone} title={alert.title}>
        {alert.detail}
        {alert.raw !== undefined ? <span className={styles.raw}>{alert.raw}</span> : null}
      </Alert>
    );

  const switchEntry = (next: 'address' | 'paste'): void => {
    setEntry(next);
    setAlert(null);
    setAddressError(undefined);
    setPairingCodeError(undefined);
  };

  let title = `Pair with ${name}`;
  let description: string | undefined =
    address === null ? undefined : peer !== null ? `${address} · ${deviceKindLabel(peerKind)}` : address;
  let body: ReactElement;

  switch (stage) {
    case 'address':
      title = 'Pair with a device';
      description =
        'Send a pair request to a device by its address, for example over Tailscale, or a Cloudflare address.';
      body = (
        <form className={styles.stage} noValidate onSubmit={sendAddress}>
          <div className={styles.addressFields}>
            <Input
              label="Address"
              placeholder="192.168.1.42"
              value={host}
              autoFocus
              autoComplete="off"
              spellCheck={false}
              error={addressError}
              onChange={(event) => {
                setHost(event.target.value);
                setAddressError(undefined);
              }}
            />
            {/* A Cloudflare address names its relay whole, so the port folds away. */}
            <AnimatePresence initial={false}>
              {typedRelay ? null : (
                <motion.div
                  key="port"
                  className={styles.portClip}
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  transition={still ? { duration: 0 } : motionTokens.spring.smooth}
                >
                  <div className={styles.portField}>
                    <NumberField
                      label="Port"
                      value={port}
                      onValueChange={setPort}
                      min={1}
                      max={65535}
                      step={1}
                      formatOptions={{ useGrouping: false }}
                    />
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
          <div className={styles.footer}>
            <button type="button" className={styles.link} onClick={() => switchEntry('paste')}>
              Paste a pairing code
            </button>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" onClick={close}>
                Cancel
              </Button>
              <Button type="submit" variant="primary" size="sm">
                Send request
              </Button>
            </span>
          </div>
        </form>
      );
      break;
    case 'paste':
      title = 'Pair with a device';
      description = 'Paste the pairing code the other device copied with Copy pairing code.';
      body = (
        <form className={styles.stage} noValidate onSubmit={(event) => void submitPairingCode(event)}>
          <Input
            label="Pairing code"
            placeholder="portato-pair-v1:…"
            value={pairingCode}
            autoFocus
            autoComplete="off"
            spellCheck={false}
            error={pairingCodeError}
            onChange={(event) => {
              setPairingCode(event.target.value);
              setPairingCodeError(undefined);
            }}
          />
          {alertView}
          <div className={styles.footer}>
            <button type="button" className={styles.link} onClick={() => switchEntry('address')}>
              Use an address
            </button>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" disabled={pairing} onClick={close}>
                Cancel
              </Button>
              <Button type="submit" variant="primary" size="sm" loading={pairing}>
                Pair
              </Button>
            </span>
          </div>
        </form>
      );
      break;
    case 'requesting':
      body = (
        <div className={styles.stage}>
          <p className={styles.lead} role="status">
            <LiveLabel active>{`Asking ${name}…`}</LiveLabel>
          </p>
          <div className={styles.footer}>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" onClick={cancel}>
                Cancel
              </Button>
            </span>
          </div>
        </div>
      );
      break;
    case 'waiting':
      body = (
        <div className={styles.stage}>
          <div className={styles.copy} role="status">
            <DotLine tone="accent" pulse text={`Approve the request on ${name}.`} />
            <p className={styles.quiet}>{`${name} shows a PIN after you approve.`}</p>
          </div>
          <div className={styles.footer}>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" onClick={cancel}>
                Cancel
              </Button>
            </span>
          </div>
        </div>
      );
      break;
    case 'code':
      body = (
        <form
          className={styles.stage}
          noValidate
          onSubmit={(event) => {
            event.preventDefault();
            void submitPair(pin, code);
          }}
        >
          <p className={styles.lead}>{`Type the PIN and verification code shown on ${name}.`}</p>
          <div className={styles.fields}>
            <CodeField
              ref={pinRef}
              label="PIN"
              length={6}
              groups={[3, 3]}
              value={pin}
              onChange={changePin}
              error={pinError}
              autoFocus
              size="lg"
            />
            <CodeField
              label="Verification code"
              length={8}
              groups={[4, 4]}
              separator="-"
              charset="hex"
              value={code}
              onChange={changeCode}
              error={codeError}
              size="md"
            />
          </div>
          {out?.pinExpiresAt !== null && out?.pinExpiresAt !== undefined ? (
            <PinTimeLine expiresAt={out.pinExpiresAt} />
          ) : null}
          {alertView}
          <div className={styles.footer}>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" disabled={pairing} onClick={cancel}>
                Cancel
              </Button>
              <Button type="submit" variant="primary" size="sm" loading={pairing}>
                Pair
              </Button>
            </span>
          </div>
        </form>
      );
      break;
    case 'denied':
    case 'expired':
    case 'error': {
      const failed = stage === 'error';
      let text: string;
      let raw: string | null = null;
      if (stage === 'denied') text = `${name} declined.`;
      else if (stage === 'expired') {
        text = out !== null && out.pinExpiresAt !== null ? 'The PIN expired.' : `${name} did not answer in time.`;
      } else if (out?.status === 'cancelled') text = 'The request was cancelled.';
      else {
        const message =
          (out?.status === 'error' ? out.error : null) ?? sendError ?? `The request did not reach ${name}.`;
        if (classifyPairError(message) === 'unreachable') {
          text = unreachableText(name, address, askedRelay !== null, other);
          raw = message;
        } else {
          text = message;
        }
      }
      const Icon = failed ? CircleX : TriangleAlert;
      body = (
        <div className={styles.stage}>
          <div className={styles.copy}>
            <p className={styles.result} data-tone={failed ? 'danger' : 'warning'} role={failed ? 'alert' : 'status'}>
              <Icon size={16} strokeWidth={1.75} className={styles.resultIcon} aria-hidden="true" />
              <span>{text}</span>
            </p>
            {raw !== null ? <p className={styles.quiet}>{raw}</p> : null}
          </div>
          <div className={styles.footer}>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" onClick={close}>
                Close
              </Button>
              <Button
                type="button"
                variant="primary"
                size="sm"
                onClick={() => {
                  if (asked !== null) void send(asked);
                }}
              >
                Try again
              </Button>
            </span>
          </div>
        </div>
      );
      break;
    }
    case 'done': {
      const shownName = saved?.name ?? name;
      title = `Paired with ${shownName}`;
      body = (
        <div className={styles.stage}>
          <div className={styles.doneRow} role="status">
            <DrawnCheck size={36} />
            <span className={styles.srOnly}>{`Paired with ${shownName}.`}</span>
            {saved !== undefined ? <ScopeBadge scope={saved.scope} /> : null}
          </div>
          {saved !== undefined ? (
            <fieldset className={styles.choices}>
              <legend className={styles.legend}>How do you want to use it?</legend>
              <ChoiceCard
                name="pair-use"
                value="engine"
                checked={choice === 'engine'}
                onChange={() => chooseUse('engine')}
                ariaLabel="Use its engine"
                describedBy={engineId}
                descriptionId={engineId}
                media={<Cpu size={20} strokeWidth={1.75} aria-hidden="true" />}
                title="Use its engine"
                description={`Models run on ${shownName}. Your chats, files and agents stay on this ${deviceKindNoun(remote.deviceKind)}.`}
              />
              {canControl ? (
                <ChoiceCard
                  name="pair-use"
                  value="control"
                  checked={choice === 'control'}
                  onChange={() => chooseUse('control')}
                  ariaLabel={`Control ${shownName}`}
                  describedBy={controlId}
                  descriptionId={controlId}
                  media={<Monitor size={20} strokeWidth={1.75} aria-hidden="true" />}
                  title={`Control ${shownName}`}
                  description={`Use ${shownName}'s Portato from here: its chats, sessions, models and folders.`}
                />
              ) : null}
            </fieldset>
          ) : null}
          {problem !== null ? (
            <div className={styles.problem} data-starting={starting ? '' : undefined}>
              <Alert tone={problem.tone} title={problem.title}>
                {problem.body}
              </Alert>
              {starting ? (
                <p className={styles.starting} role="status">
                  <LiveLabel active>{fill(ENGINE.host.connecting, { host: shownName })}</LiveLabel>
                </p>
              ) : null}
            </div>
          ) : null}
          <div className={styles.footer}>
            <span className={styles.footerEnd}>
              <Button type="button" variant="ghost" size="sm" disabled={connecting} onClick={close}>
                Not now
              </Button>
              {saved !== undefined ? (
                <Button type="button" variant="primary" size="sm" loading={connecting} onClick={() => void connect()}>
                  {problem?.start ?? 'Connect'}
                </Button>
              ) : null}
            </span>
          </div>
        </div>
      );
      break;
    }
  }

  const asks = stage === 'requesting' || stage === 'waiting' || stage === 'code';
  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (nextOpen || !open) return;
        if (pairing || connecting) return;
        if (asks) cancel();
        else close();
      }}
    >
      <DialogContent
        title={title}
        description={description}
        className={styles.dialog}
        onInteractOutside={(event) => {
          if (asks || pairing || connecting) event.preventDefault();
        }}
      >
        <StageSwap stage={stage} order={STAGE_ORDER[stage]}>
          {body}
        </StageSwap>
      </DialogContent>
    </Dialog>
  );
}
