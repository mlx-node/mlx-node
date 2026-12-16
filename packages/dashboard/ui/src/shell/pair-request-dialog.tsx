import { Laptop, Smartphone, TriangleAlert } from 'lucide-react';
import { type ReactElement, useEffect, useState } from 'react';

import { DrawnCheck } from '../components/arc-x/drawn-check/drawn-check';
import { StageSwap } from '../components/arc-x/stage-swap/stage-swap';
import { SwapText } from '../components/arc-x/swap-text/swap-text';
import { Button } from '../components/arc/button/button';
import { Dialog, DialogContent } from '../components/arc/dialog/dialog';
import SegmentedControl, { type Segment } from '../components/arc/segmented-control/segmented-control';
import { errMessage } from '../lib/errors';
import {
  approvePairRequest,
  cancelRemotePairing,
  denyPairRequest,
  type IncomingPairRequest,
  type PairingSessionInfo,
  type RemoteScope,
  useRemoteSnapshot,
} from '../lib/remote';
import { toast } from '../lib/toast';
import { PinCodes, PinCountdown, ScopeBadge } from '../pages/settings/remote-pairing';
import styles from './pair-request-dialog.module.css';

type Stage = 'ask' | 'pin' | 'done' | 'ended';

const STAGE_ORDER: Record<Stage, number> = { ask: 0, pin: 1, done: 2, ended: 2 };

const ACCESS_OPTIONS: Segment[] = [
  { value: 'control', label: 'Full control' },
  { value: 'inference', label: 'Engine only' },
];

const ACCESS_NOTE: Record<RemoteScope, string> = {
  control: 'Everything in this Portato: chats, files and models.',
  inference: 'Runs and downloads models, starts and stops the engine. No chats or files.',
};

/** The done stage closes by itself after this long. */
const DONE_CLOSE_MS = 2500;

const NO_REQUESTS: readonly IncomingPairRequest[] = [];

interface Shown {
  request: IncomingPairRequest;
  /** The PIN made when this request was approved, kept after the session ends. */
  session: PairingSessionInfo | null;
}

interface Busy {
  id: string;
  stage: Stage;
  action: 'approve' | 'deny' | 'cancel';
}

function oldestPending(requests: readonly IncomingPairRequest[]): IncomingPairRequest | undefined {
  let oldest: IncomingPairRequest | undefined;
  for (const request of requests) {
    if (request.status !== 'pending') continue;
    if (oldest === undefined || request.createdAt < oldest.createdAt) oldest = request;
  }
  return oldest;
}

/** The approved request whose PIN this device shows now, with that PIN. */
function boundRequest(requests: readonly IncomingPairRequest[], session: PairingSessionInfo | null): Shown | null {
  const id = session?.requestId ?? null;
  if (session === null || id === null) return null;
  const request = requests.find((item) => item.id === id && item.status === 'approved');
  return request === undefined ? null : { request, session };
}

function sameRequest(a: IncomingPairRequest, b: IncomingPairRequest): boolean {
  return (
    a.status === b.status &&
    a.expiresAt === b.expiresAt &&
    a.scope === b.scope &&
    a.deviceName === b.deviceName &&
    a.address === b.address &&
    a.pairedDeviceId === b.pairedDeviceId
  );
}

function sameSession(a: PairingSessionInfo | null, b: PairingSessionInfo | null): boolean {
  if (a === null || b === null) return a === b;
  return a.pin === b.pin && a.expiresAt === b.expiresAt && a.shortCode === b.shortCode && a.scope === b.scope;
}

/** null: the request ended in a way that needs no word here (this device denied it or took its PIN back). */
function stageOf(request: IncomingPairRequest): Stage | null {
  switch (request.status) {
    case 'pending':
      return 'ask';
    case 'approved':
      return 'pin';
    case 'paired':
      return 'done';
    case 'cancelled':
    case 'expired':
      return 'ended';
    case 'denied':
      return null;
  }
}

function endedText(request: IncomingPairRequest): string {
  if (request.status === 'cancelled') return `${request.deviceName} cancelled the request.`;
  return request.scope !== undefined ? 'The PIN expired.' : 'The request expired.';
}

/**
 * Another device asks to pair with this one: the question shows on every page, and after Approve the same dialog shows
 * the PIN and verification code to type on that device, then the outcome. Requests wait in a queue, oldest first.
 */
export function PairRequestDialog(): ReactElement | null {
  const remote = useRemoteSnapshot();
  const host = remote !== null && remote.available ? remote.host : null;
  const requests = host?.pairRequests ?? NO_REQUESTS;
  const [shown, setShown] = useState<Shown | null>(null);
  const [closedId, setClosedId] = useState<string | null>(null);
  const [scope, setScope] = useState<RemoteScope>('control');
  const [busy, setBusy] = useState<Busy | null>(null);

  let next = shown;
  if (next !== null) {
    const id = next.request.id;
    const live = requests.find((request) => request.id === id);
    if (live !== undefined && !sameRequest(live, next.request)) {
      next = { ...next, request: live };
    } else if (live === undefined && (next.request.status === 'pending' || next.request.status === 'approved')) {
      // Sharing stopped or the host dropped it: nothing is left to answer.
      next = { ...next, request: { ...next.request, status: 'denied' } };
    }
    const session = host?.activePairing?.requestId === id ? host.activePairing : null;
    if (session !== null && !sameSession(session, next.session)) next = { ...next, session };
  }
  const liveStage = next === null ? null : stageOf(next.request);
  const pending = oldestPending(requests);
  // An ended request gives way to the next one waiting, so the queue never sits behind a stale popup.
  const open =
    next !== null &&
    liveStage !== null &&
    closedId !== next.request.id &&
    !(liveStage === 'ended' && pending !== undefined);
  if (!open) {
    // A window made again after Approve opens on the PIN it showed: the request is no longer pending.
    const bound = boundRequest(requests, host?.activePairing ?? null);
    if (bound !== null && bound.request.id !== next?.request.id) {
      next = bound;
    } else if (pending !== undefined && pending.id !== next?.request.id) {
      next = { request: pending, session: null };
      setScope(host?.mode === 'control' ? 'control' : 'inference');
    }
  }
  if (next !== shown) setShown(next);

  const view = next;
  const stage = view === null ? null : stageOf(view.request);
  const isOpen = view !== null && stage !== null && closedId !== view.request.id;
  const doneId = isOpen && stage === 'done' ? view.request.id : null;

  useEffect(() => {
    if (doneId === null) return;
    const timer = setTimeout(() => setClosedId(doneId), DONE_CLOSE_MS);
    return () => clearTimeout(timer);
  }, [doneId]);

  if (view === null) return null;

  const { request } = view;
  const name = request.deviceName;
  // While the dialog leaves after a deny or a taken back PIN, it keeps showing the stage it had.
  const shownStage: Stage = stage ?? (request.scope !== undefined && view.session !== null ? 'pin' : 'ask');
  const working = busy !== null && busy.id === request.id && busy.stage === shownStage ? busy.action : null;
  const controlMode = host?.mode === 'control';
  const asksControl = request.requestedScope === 'control';
  const grant: RemoteScope = asksControl ? 'control' : controlMode ? scope : 'inference';
  const waiting = requests.filter((item) => item.status === 'pending').length;
  const description =
    shownStage === 'ask' && waiting > 1 ? `${request.address} · 1 of ${String(waiting)}` : request.address;

  const run = async (action: Busy['action'], call: () => Promise<unknown>, failTitle: string): Promise<void> => {
    if (working !== null) return;
    setBusy({ id: request.id, stage: shownStage, action });
    try {
      await call();
    } catch (err) {
      setBusy(null);
      toast.error(failTitle, { description: errMessage(err) });
    }
  };
  const approve = (): Promise<void> =>
    run('approve', () => approvePairRequest(request.id, grant), 'Could not approve the request');
  const deny = (): Promise<void> => run('deny', () => denyPairRequest(request.id), 'Could not deny the request');
  const cancel = (): Promise<void> => run('cancel', cancelRemotePairing, 'Could not cancel the PIN');
  const close = (): void => setClosedId(request.id);

  let title: string;
  let body: ReactElement;
  if (shownStage === 'ask') {
    title = `${name} wants to pair`;
    body = (
      <div className={styles.stage}>
        <div className={styles.askRow}>
          <span className={styles.mark} aria-hidden="true">
            {request.mobile === true ? (
              <Smartphone size={20} strokeWidth={1.75} />
            ) : (
              <Laptop size={20} strokeWidth={1.75} />
            )}
          </span>
          <div className={styles.access}>
            <span className={styles.accessLabel} aria-hidden="true">
              Access
            </span>
            {controlMode && !asksControl ? (
              <SegmentedControl
                label="Access"
                options={ACCESS_OPTIONS}
                value={grant}
                onValueChange={(value) => {
                  if (value === 'control' || value === 'inference') setScope(value);
                }}
              />
            ) : (
              <ScopeBadge scope={grant} />
            )}
          </div>
        </div>
        <p className={styles.accessNote}>
          <SwapText text={ACCESS_NOTE[grant]} />
        </p>
        <div className={styles.footer}>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={working === 'approve'}
            loading={working === 'deny'}
            onClick={() => void deny()}
          >
            Deny
          </Button>
          <Button
            type="button"
            variant="primary"
            size="sm"
            disabled={working === 'deny'}
            loading={working === 'approve'}
            onClick={() => void approve()}
          >
            Approve
          </Button>
        </div>
      </div>
    );
  } else if (shownStage === 'pin') {
    title = `Type this on ${name}`;
    const session = view.session;
    body = (
      <div className={styles.stage}>
        {session !== null ? (
          <>
            <PinCodes pin={session.pin} shortCode={session.shortCode} />
            <PinCountdown expiresAt={session.expiresAt} />
          </>
        ) : null}
        <div className={styles.footer}>
          <Button type="button" variant="ghost" size="sm" loading={working === 'cancel'} onClick={() => void cancel()}>
            Cancel
          </Button>
        </div>
      </div>
    );
  } else if (shownStage === 'done') {
    title = `${name} is paired`;
    body = (
      <div className={styles.stage}>
        <div className={styles.doneRow} role="status">
          <DrawnCheck size={36} />
          <span className={styles.srOnly}>{`${name} is paired.`}</span>
          {request.scope !== undefined ? <ScopeBadge scope={request.scope} /> : null}
        </div>
      </div>
    );
  } else {
    title = 'Pair request ended';
    body = (
      <div className={styles.stage}>
        <p className={styles.endedLine} role="status">
          <TriangleAlert size={16} strokeWidth={1.75} className={styles.endedIcon} aria-hidden="true" />
          <span>{endedText(request)}</span>
        </p>
        <div className={styles.footer}>
          <Button type="button" variant="secondary" size="sm" onClick={close}>
            Close
          </Button>
        </div>
      </div>
    );
  }

  const asks = shownStage === 'ask' || shownStage === 'pin';
  return (
    <Dialog
      open={isOpen}
      onOpenChange={(nextOpen) => {
        if (nextOpen || !isOpen) return;
        if (shownStage === 'ask') void deny();
        else if (shownStage === 'pin') void cancel();
        else close();
      }}
    >
      <DialogContent
        title={title}
        description={description}
        className={styles.dialog}
        onInteractOutside={(event) => {
          if (asks) event.preventDefault();
        }}
      >
        <StageSwap stage={`${request.id}:${shownStage}`} order={STAGE_ORDER[shownStage]}>
          {body}
        </StageSwap>
      </DialogContent>
    </Dialog>
  );
}
