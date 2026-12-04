import { useEffect, useRef, useState, type ReactElement } from 'react';

import { ConfirmPopover } from '../components/arc-x/confirm-popover/confirm-popover';
import { UpdateCard, UpdateRail, type UpdateCardContent } from '../components/arc-x/update-card/update-card';
import { Button } from '../components/arc/button/button';
import { DashboardApiError, mutate } from '../lib/api';
import { fill } from '../lib/chat-strings';
import { errMessage } from '../lib/errors';
import { useAppUpdate } from '../lib/live';
import { toast } from '../lib/toast';
import type { AppUpdateRequest, AppUpdateState } from '../lib/types';
import { UPDATE } from '../lib/update-strings';
import { chatActivity, chatHostSnapshot } from '../pages/chat/use-chat-host';

/** The Control Panel's reason for a plain restart while answers run (`handlers/app.ts`). */
const ANSWERS_RUNNING = 'answers-running';

/** Hand one action to MAIN; a failure is a toast, never a throw. A restart refused while answers run asks first. */
export async function postUpdateAction(action: AppUpdateRequest): Promise<void> {
  try {
    await mutate('POST', '/app/update', { action });
  } catch (err) {
    if (err instanceof DashboardApiError && err.reason === ANSWERS_RUNNING) {
      toast.warning(UPDATE.guard.title, {
        description: UPDATE.guard.some,
        action: { label: UPDATE.guard.confirm, onClick: () => void postUpdateAction('restart-anyway') },
      });
      return;
    }
    if (action !== 'seen') toast.error(UPDATE.toast.failed, { description: errMessage(err) });
  }
}

/** Answers a restart would stop: running turns and those that wait for the user. */
export function answersRunning(activity: { running: number; waiting: number } | null): number {
  return activity === null ? 0 : activity.running + activity.waiting;
}

/** The restart guard's opener of the mounted card: shows the card and opens its confirmation. */
const confirmOpeners = new Set<() => void>();

/** Restart from outside the card (the toast): with answers running, the card's confirmation asks first. */
export function requestRestart(): void {
  if (answersRunning(chatActivity(chatHostSnapshot())) > 0 && confirmOpeners.size > 0) {
    for (const open of confirmOpeners) open();
    return;
  }
  void postUpdateAction('restart');
}

/** What the card shows for a state, or null when there is no card. */
export function updateCardContent(state: AppUpdateState | undefined): UpdateCardContent | null {
  if (state === undefined) return null;
  const version = state.version ?? '';
  if (state.mode === 'install' && state.status === 'downloading') {
    const percent = state.percent;
    return {
      tone: 'progress',
      progress: (percent ?? 0) / 100,
      ringText: percent === null ? '' : String(percent),
      title:
        state.version === null
          ? UPDATE.card.downloadingTitleNoVersion
          : fill(UPDATE.card.downloadingTitle, { version }),
      meta: percent === null ? UPDATE.card.downloadingMetaStart : fill(UPDATE.card.downloadingMeta, { percent }),
      pill: fill(UPDATE.card.pillDownloading, { percent: percent ?? 0 }),
    };
  }
  if (state.mode === 'install' && (state.status === 'ready' || state.status === 'installing')) {
    return {
      tone: 'ready',
      progress: 1,
      ringText: '',
      title: UPDATE.card.readyTitle,
      meta: fill(UPDATE.card.readyMeta, { version }),
      pill: UPDATE.card.pillReady,
    };
  }
  if (state.mode === 'notify' && state.status === 'available') {
    return {
      tone: 'out',
      progress: 1,
      ringText: '',
      title: fill(UPDATE.card.outTitle, { version }),
      meta: UPDATE.card.outMeta,
      pill: UPDATE.card.pillOut,
    };
  }
  return null;
}

/** Toasts each version MAIN asks this window to announce, once, then tells MAIN it was seen. */
const toasted = new Set<string>();

export function useUpdateToast(): void {
  const state = useAppUpdate();
  const announce = state?.announce ?? null;
  const mode = state?.mode;
  useEffect(() => {
    if (announce === null) return;
    if (!toasted.has(announce)) {
      toasted.add(announce);
      const id = `app-update:${announce}`;
      if (mode === 'notify') {
        toast.info(fill(UPDATE.toast.outTitle, { version: announce }), {
          id,
          description: UPDATE.toast.outText,
          action: { label: UPDATE.toast.download, onClick: () => void postUpdateAction('download') },
        });
      } else {
        toast.success(fill(UPDATE.toast.readyTitle, { version: announce }), {
          id,
          description: UPDATE.toast.readyText,
          action: { label: UPDATE.toast.restart, onClick: requestRestart },
        });
      }
    }
    void postUpdateAction('seen');
  }, [announce, mode]);
}

/** Folded for the rest of this app run; a reload of the window keeps it. */
const HIDDEN_KEY = 'mlx-node:update-card-hidden';

function readHidden(): boolean {
  try {
    return globalThis.sessionStorage?.getItem(HIDDEN_KEY) === '1';
  } catch {
    return false;
  }
}

function storeHidden(hidden: boolean): void {
  try {
    if (hidden) globalThis.sessionStorage?.setItem(HIDDEN_KEY, '1');
    else globalThis.sessionStorage?.removeItem(HIDDEN_KEY);
  } catch {
    // The fold still holds in this window.
  }
}

export function RestartAction({
  answers,
  installing,
  size,
  variant,
  confirmOpen,
  onConfirmOpenChange,
  buttonRef,
  label,
}: {
  answers: number;
  installing: boolean;
  size: 'sm' | 'md';
  variant: 'primary' | 'secondary';
  confirmOpen?: boolean;
  onConfirmOpenChange?: (open: boolean) => void;
  buttonRef?: (node: HTMLButtonElement | null) => void;
  label: string;
}): ReactElement {
  if (answers > 0 && !installing) {
    return (
      <ConfirmPopover
        trigger={{ kind: 'button', label, variant, size }}
        align="start"
        tone="neutral"
        title={UPDATE.guard.title}
        description={answers === 1 ? UPDATE.guard.one : fill(UPDATE.guard.many, { n: answers })}
        confirmLabel={UPDATE.guard.confirm}
        cancelLabel={UPDATE.guard.cancel}
        workingLabel={UPDATE.guard.working}
        successLabel={UPDATE.guard.done}
        open={confirmOpen}
        onOpenChange={onConfirmOpenChange}
        onConfirm={() => postUpdateAction('restart-anyway')}
      />
    );
  }
  return (
    <Button
      ref={buttonRef}
      type="button"
      variant={variant}
      size={size}
      loading={installing}
      onClick={() => void postUpdateAction('restart')}
    >
      {label}
    </Button>
  );
}

/** The sidebar's update card above the status footer, or its icon in the rail. Nothing without an update. */
export function UpdateNotice({
  rail,
  activity,
}: {
  rail: boolean;
  activity: { running: number; waiting: number } | null;
}): ReactElement | null {
  const state = useAppUpdate();
  const content = updateCardContent(state);
  const [collapsed, setCollapsed] = useState(readHidden);
  const [railOpen, setRailOpen] = useState(false);
  const [confirmOpen, setConfirmOpen] = useState(false);
  const actionRef = useRef<HTMLElement | null>(null);
  const answers = answersRunning(activity);

  useEffect(() => {
    const open = (): void => {
      setCollapsed(false);
      storeHidden(false);
      setRailOpen(true);
      setConfirmOpen(true);
    };
    confirmOpeners.add(open);
    return () => {
      confirmOpeners.delete(open);
    };
  }, []);

  if (state === undefined || content === null) return null;
  const installing = state.status === 'installing';
  const action =
    content.tone === 'progress' ? undefined : content.tone === 'ready' ? (
      <RestartAction
        answers={answers}
        installing={installing}
        size="md"
        variant="primary"
        confirmOpen={confirmOpen}
        onConfirmOpenChange={setConfirmOpen}
        buttonRef={(node) => {
          actionRef.current = node;
        }}
        label={UPDATE.card.restart}
      />
    ) : (
      <Button
        ref={(node) => {
          actionRef.current = node;
        }}
        type="button"
        variant="primary"
        size="md"
        onClick={() => void postUpdateAction('download')}
      >
        {UPDATE.card.download}
      </Button>
    );
  const link =
    content.tone === 'ready'
      ? { href: UPDATE.changelogUrl, text: UPDATE.card.changelog, label: UPDATE.card.changelogLabel }
      : undefined;

  if (rail) {
    return (
      <UpdateRail
        content={content}
        label={UPDATE.card.label}
        openLabel={UPDATE.card.railOpen}
        action={action}
        link={link}
        closeLabel={UPDATE.card.hide}
        open={railOpen}
        onOpenChange={(open) => {
          setRailOpen(open);
          if (!open) setConfirmOpen(false);
        }}
      />
    );
  }
  return (
    <UpdateCard
      content={content}
      label={UPDATE.card.label}
      action={action}
      link={link}
      hideLabel={UPDATE.card.hide}
      pillLabel={fill(UPDATE.card.pillShow, { pill: content.pill })}
      pillNote={state.mode === 'install' && content.tone === 'ready' ? UPDATE.card.quitNote : undefined}
      hiddenNotice={UPDATE.card.hidden}
      collapsed={collapsed}
      onCollapsedChange={(next) => {
        setCollapsed(next);
        storeHidden(next);
        if (next) setConfirmOpen(false);
      }}
      actionRef={actionRef}
    />
  );
}

/** Settings' Updates row: what the updater is doing, and the one action that fits. */
export function useUpdateRow(platform: string | undefined): {
  text: string;
  action: 'check' | 'restart' | 'download' | null;
  busy: boolean;
} | null {
  const state = useAppUpdate();
  if (state === undefined) return null;
  if (state.mode === 'store') return { text: UPDATE.settings.store, action: null, busy: false };
  if (state.status === 'disabled' || state.mode === 'none') {
    return platform === 'win32' ? { text: UPDATE.settings.winget, action: null, busy: false } : null;
  }
  const version = state.version ?? '';
  switch (state.status) {
    case 'idle':
      return { text: UPDATE.settings.idle, action: 'check', busy: false };
    case 'current':
      return { text: UPDATE.settings.current, action: 'check', busy: false };
    case 'checking':
      return { text: UPDATE.settings.checking, action: 'check', busy: true };
    case 'downloading':
      return {
        text:
          state.percent === null
            ? UPDATE.settings.downloadingStart
            : fill(UPDATE.settings.downloading, { percent: state.percent }),
        action: 'check',
        busy: true,
      };
    case 'available':
      return { text: fill(UPDATE.settings.out, { version }), action: 'download', busy: false };
    case 'ready':
      return { text: fill(UPDATE.settings.ready, { version }), action: 'restart', busy: false };
    case 'installing':
      return { text: UPDATE.settings.installing, action: 'restart', busy: true };
    case 'error':
      return { text: UPDATE.settings.error, action: 'check', busy: false };
  }
}
