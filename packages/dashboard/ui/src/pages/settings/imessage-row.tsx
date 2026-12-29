import { CircleAlert, MessageCircle, RefreshCw, Shield, X } from 'lucide-react';
import {
  type FormEvent,
  type ReactElement,
  type ReactNode,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';

import {
  ConnectorAction,
  ConnectorChecks,
  ConnectorFoot,
  ConnectorRow,
  ConnectorToggle,
} from '../../components/arc-x/connector-list/connector-list';
import { Rule } from '../../components/arc-x/rule/rule';
import { Badge, type BadgeTone } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { Input } from '../../components/arc/input/input';
import { Select } from '../../components/arc/select/select';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration, subscribeConnection } from '../../lib/connection';
import { formatRelativeTime } from '../../lib/format';
import { IMESSAGE } from '../../lib/imessage-strings';
import {
  IMESSAGE_ALLOWED_HANDLES_MAX,
  IMESSAGE_TRIGGER_DEFAULT,
  type IMessagePermissionPane,
  type IMessagePermissionStatus,
  type IMessageRemoteControlConfig,
  type IMessageRemoteControlInput,
  type IMessageRemoteControlMode,
  type IMessageRemoteControlTarget,
  type IMessageState,
  type IMessageSwitchesInput,
} from '../../lib/imessage-types';
import {
  imessageOff,
  imessagePermissionSteps,
  imessageRemoteControlSummary,
  imessageRowModel,
  imessageSyncSummary,
  type IMessagePermissionStep,
} from '../../lib/imessage-view';
import { INTEGRATIONS } from '../../lib/integrations-strings';
import { useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { useChatHost } from '../chat/use-chat-host';
import rowStyles from './imessage-row.module.css';
import { InlineAction, SwitchRow } from './integrations';
import styles from './integrations.module.css';

const IMESSAGE_MARK = <MessageCircle size={18} strokeWidth={1.75} />;
const CAPABILITIES = [IMESSAGE.canList, IMESSAGE.canRead, IMESSAGE.canSearch, IMESSAGE.canDraft] as const;
const DEBOUNCE_CHOICES = [1_500, 2_000, 2_500, 3_000] as const;
const RECHECK_LABEL = 'Re-check permissions';
const HOST_ONLY_PERMISSIONS_NOTE = 'Only available directly on the host Mac.';
const HOST_ONLY_REMOTE_NOTE = 'Remote control can only be changed directly on the host Mac.';
const MANUAL_GUID_LABEL = 'Self-chat GUID';
const MANUAL_GUID_PLACEHOLDER = 'iMessage;-;+15551234567';
const SAVE_LABEL = 'Save';

function permissionTone(status: IMessagePermissionStatus): BadgeTone {
  switch (status) {
    case 'granted':
      return 'success';
    case 'denied':
      return 'danger';
    case 'not-determined':
      return 'warning';
    case 'unavailable':
      return 'neutral';
  }
}

function toggleAria(state: string, open: boolean): string {
  return fill(open ? INTEGRATIONS.hideDetails : INTEGRATIONS.showDetails, { name: IMESSAGE.name, state });
}

function PermissionsChecklist(props: {
  steps: readonly IMessagePermissionStep[];
  isRemoteSession: boolean;
  busyKey: string | null;
  checking: boolean;
  onOpenPane: (pane: IMessagePermissionPane) => void;
  onPrompt: (permission: 'automation' | 'contacts') => void;
  onRecheck: () => void;
}): ReactElement {
  const { steps, isRemoteSession, busyKey, checking } = props;
  return (
    <div className={rowStyles.section}>
      <div className={rowStyles.sectionHead}>
        <p className={rowStyles.sectionTitle}>{IMESSAGE.permissionsTitle}</p>
        <Button type="button" variant="ghost" size="sm" loading={checking} onClick={props.onRecheck}>
          <RefreshCw size={13} strokeWidth={1.75} aria-hidden="true" />
          {RECHECK_LABEL}
        </Button>
      </div>
      <p className={styles.caption}>{IMESSAGE.permissionsLead}</p>
      {isRemoteSession ? (
        <p className={rowStyles.hostOnlyNote} role="note">
          {HOST_ONLY_PERMISSIONS_NOTE}
        </p>
      ) : null}
      <ol className={rowStyles.permList}>
        {steps.map((step, index) => {
          const openBusy = busyKey === `open:${step.id}`;
          const promptBusy = busyKey === `prompt:${step.id}`;
          const anyBusy = busyKey !== null;
          const disabled = isRemoteSession || anyBusy;
          return (
            <li key={step.id} className={rowStyles.permStep}>
              <div className={rowStyles.permHead}>
                <span className={rowStyles.permTitleGroup}>
                  <span className={rowStyles.permIndex} aria-hidden="true">
                    {index + 1}
                  </span>
                  <span className={rowStyles.permTitle}>{step.title}</span>
                  <span className={rowStyles.permRequirement}>
                    {step.required ? IMESSAGE.required : IMESSAGE.optional}
                  </span>
                </span>
                <Badge size="sm" tone={permissionTone(step.status)} dot>
                  {IMESSAGE.permissionStatus[step.status]}
                </Badge>
              </div>
              <p className={styles.caption}>{step.description}</p>
              {step.note !== null ? <p className={styles.caption}>{step.note}</p> : null}
              <div className={rowStyles.permActions}>
                {step.id === 'full-disk-access' ? (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    loading={openBusy}
                    disabled={disabled}
                    onClick={() => props.onOpenPane('full-disk-access')}
                  >
                    {IMESSAGE.openFullDisk}
                  </Button>
                ) : step.id === 'automation' ? (
                  <>
                    {step.status === 'granted' ? null : (
                      <Button
                        type="button"
                        variant={step.primaryAction === 'prompt' ? 'secondary' : 'ghost'}
                        size="sm"
                        loading={promptBusy}
                        disabled={disabled}
                        onClick={() => props.onPrompt('automation')}
                      >
                        {IMESSAGE.allowAutomation}
                      </Button>
                    )}
                    <Button
                      type="button"
                      variant={step.primaryAction === 'open-settings' ? 'secondary' : 'ghost'}
                      size="sm"
                      loading={openBusy}
                      disabled={disabled}
                      onClick={() => props.onOpenPane('automation')}
                    >
                      {IMESSAGE.openAutomation}
                    </Button>
                  </>
                ) : (
                  <>
                    {step.status === 'granted' ? null : (
                      <Button
                        type="button"
                        variant={step.primaryAction === 'prompt' ? 'secondary' : 'ghost'}
                        size="sm"
                        loading={promptBusy}
                        disabled={disabled}
                        onClick={() => props.onPrompt('contacts')}
                      >
                        {IMESSAGE.allowContacts}
                      </Button>
                    )}
                    <Button
                      type="button"
                      variant={step.primaryAction === 'open-settings' ? 'secondary' : 'ghost'}
                      size="sm"
                      loading={openBusy}
                      disabled={disabled}
                      onClick={() => props.onOpenPane('contacts')}
                    >
                      {IMESSAGE.openContacts}
                    </Button>
                  </>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </div>
  );
}

function SyncSection(props: {
  state: IMessageState;
  isRemoteSession: boolean;
  syncing: boolean;
  onSync: () => void;
}): ReactElement {
  const { sync } = props.state;
  return (
    <div className={rowStyles.section}>
      <div className={rowStyles.sectionHead}>
        <p className={rowStyles.sectionTitle}>{IMESSAGE.syncTitle}</p>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          loading={props.syncing}
          disabled={props.isRemoteSession}
          onClick={props.onSync}
        >
          {props.syncing ? IMESSAGE.syncing : IMESSAGE.syncNow}
        </Button>
      </div>
      <p className={rowStyles.syncStats}>{imessageSyncSummary(sync)}</p>
      <div className={rowStyles.syncMeta}>
        <Badge size="sm" tone={sync.watching ? 'success' : 'neutral'} dot>
          {sync.watching ? IMESSAGE.syncWatching : IMESSAGE.syncNotWatching}
        </Badge>
        <span className={styles.caption}>
          {sync.lastSyncAt === null
            ? IMESSAGE.syncNever
            : fill(IMESSAGE.syncLastAt, { when: formatRelativeTime(sync.lastSyncAt) })}
        </span>
      </div>
      {sync.lastError !== null && sync.lastError.trim() !== '' ? (
        <p className={styles.errorCaption} role="alert">
          <CircleAlert size={12} strokeWidth={1.75} aria-hidden="true" />
          <span>{fill(IMESSAGE.syncFailed, { error: sync.lastError })}</span>
        </p>
      ) : null}
    </div>
  );
}

function RemoteControlSection(props: {
  state: IMessageState;
  isRemoteSession: boolean;
  pending: boolean;
  onUpdate: (input: IMessageRemoteControlInput) => void;
}): ReactElement {
  const { state, isRemoteSession, pending, onUpdate } = props;
  const rc: IMessageRemoteControlConfig = state.remoteControl;
  const disabled = isRemoteSession || pending;

  const [manualGuid, setManualGuid] = useState(rc.selfChatGuid ?? '');
  const [seenGuid, setSeenGuid] = useState(rc.selfChatGuid);
  if (seenGuid !== rc.selfChatGuid) {
    setSeenGuid(rc.selfChatGuid);
    setManualGuid(rc.selfChatGuid ?? '');
  }

  const [handleInput, setHandleInput] = useState('');

  const [triggerDraft, setTriggerDraft] = useState(rc.triggerPrefix);
  const [seenTrigger, setSeenTrigger] = useState(rc.triggerPrefix);
  if (seenTrigger !== rc.triggerPrefix) {
    setSeenTrigger(rc.triggerPrefix);
    setTriggerDraft(rc.triggerPrefix);
  }

  const detected = state.detectedSelfChats;
  const selectOptions = detected.map((chat) => ({
    value: chat.guid,
    label:
      chat.displayName.trim() !== '' && chat.displayName !== chat.handle
        ? `${chat.displayName} (${chat.handle})`
        : chat.handle || chat.guid,
  }));
  if (
    rc.selfChatGuid !== null &&
    rc.selfChatGuid.trim() !== '' &&
    !selectOptions.some((option) => option.value === rc.selfChatGuid)
  ) {
    selectOptions.push({ value: rc.selfChatGuid, label: rc.selfChatGuid });
  }

  const submitManualGuid = (event: FormEvent): void => {
    event.preventDefault();
    if (disabled) return;
    const trimmed = manualGuid.trim();
    const next = trimmed === '' ? null : trimmed;
    if (next === rc.selfChatGuid) return;
    onUpdate({ selfChatGuid: next });
  };

  const atHandleLimit = rc.allowedHandles.length >= IMESSAGE_ALLOWED_HANDLES_MAX;
  const submitHandle = (event: FormEvent): void => {
    event.preventDefault();
    if (disabled || atHandleLimit) return;
    const trimmed = handleInput.trim();
    if (trimmed === '') return;
    const lower = trimmed.toLowerCase();
    if (rc.allowedHandles.some((existing) => existing.toLowerCase() === lower)) {
      setHandleInput('');
      return;
    }
    onUpdate({ allowedHandles: [...rc.allowedHandles, trimmed] });
    setHandleInput('');
  };

  const removeHandle = (handle: string): void => {
    if (disabled) return;
    onUpdate({ allowedHandles: rc.allowedHandles.filter((item) => item !== handle) });
  };

  const submitTrigger = (event: FormEvent): void => {
    event.preventDefault();
    if (disabled) return;
    const trimmed = triggerDraft.trim() || IMESSAGE_TRIGGER_DEFAULT;
    if (trimmed === rc.triggerPrefix) return;
    onUpdate({ triggerPrefix: trimmed });
  };

  const setMode = (mode: IMessageRemoteControlMode): void => {
    if (disabled || rc.mode === mode) return;
    onUpdate({ mode });
  };

  const setTarget = (targetAgent: IMessageRemoteControlTarget): void => {
    if (disabled || rc.targetAgent === targetAgent) return;
    onUpdate({ targetAgent });
  };

  const summary = imessageRemoteControlSummary(rc);
  const enableNote = isRemoteSession
    ? `${IMESSAGE.remoteEnableNote} ${HOST_ONLY_REMOTE_NOTE}`
    : rc.enabled
      ? `${IMESSAGE.remoteEnableNote} ${summary}.`
      : IMESSAGE.remoteEnableNote;

  return (
    <div className={rowStyles.section}>
      <SwitchRow
        title={IMESSAGE.remoteEnable}
        note={enableNote}
        checked={rc.enabled}
        disabled={disabled}
        onChange={(enabled) => onUpdate({ enabled })}
      />
      {rc.enabled ? (
        <div className={rowStyles.rcBody}>
          {isRemoteSession ? (
            <p className={rowStyles.hostOnlyNote} role="note">
              {HOST_ONLY_REMOTE_NOTE}
            </p>
          ) : null}

          <div className={rowStyles.fieldGroup}>
            <span className={rowStyles.fieldLabel}>{IMESSAGE.remoteModeLabel}</span>
            <div className={rowStyles.choiceRow} role="group" aria-label={IMESSAGE.remoteModeLabel}>
              <Button
                type="button"
                size="sm"
                variant={rc.mode === 'self-only' ? 'primary' : 'secondary'}
                aria-pressed={rc.mode === 'self-only'}
                disabled={disabled}
                onClick={() => setMode('self-only')}
              >
                {IMESSAGE.remoteModeSelfOnly}
              </Button>
              <Button
                type="button"
                size="sm"
                variant={rc.mode === 'allowlist' ? 'primary' : 'secondary'}
                aria-pressed={rc.mode === 'allowlist'}
                disabled={disabled}
                onClick={() => setMode('allowlist')}
              >
                {IMESSAGE.remoteModeAllowlist}
              </Button>
            </div>
            <p className={styles.caption}>
              {rc.mode === 'self-only' ? IMESSAGE.remoteModeSelfOnlyNote : IMESSAGE.remoteModeAllowlistNote}
            </p>
          </div>

          <div className={rowStyles.fieldGroup}>
            {selectOptions.length > 0 ? (
              <Select
                label={IMESSAGE.remoteSelfChatLabel}
                placeholder={IMESSAGE.remoteSelfChatPick}
                options={selectOptions}
                value={rc.selfChatGuid ?? ''}
                disabled={disabled}
                onValueChange={(guid) => {
                  if (guid !== '' && guid !== rc.selfChatGuid) onUpdate({ selfChatGuid: guid });
                }}
              />
            ) : (
              <p className={styles.caption}>{IMESSAGE.remoteSelfChatEmpty}</p>
            )}
            <form className={rowStyles.inputRow} onSubmit={submitManualGuid}>
              <div className={rowStyles.inputGrow}>
                <Input
                  label={MANUAL_GUID_LABEL}
                  placeholder={MANUAL_GUID_PLACEHOLDER}
                  value={manualGuid}
                  disabled={disabled}
                  autoComplete="off"
                  spellCheck={false}
                  onChange={(event) => setManualGuid(event.target.value)}
                />
              </div>
              <Button
                type="submit"
                variant="secondary"
                size="sm"
                className={rowStyles.inputSubmit}
                disabled={disabled || (manualGuid.trim() || null) === rc.selfChatGuid}
              >
                {SAVE_LABEL}
              </Button>
            </form>
          </div>

          {rc.mode === 'allowlist' ? (
            <div className={rowStyles.fieldGroup}>
              <form className={rowStyles.inputRow} onSubmit={submitHandle}>
                <div className={rowStyles.inputGrow}>
                  <Input
                    label={IMESSAGE.remoteAllowlistLabel}
                    placeholder={IMESSAGE.remoteAllowlistPlaceholder}
                    description={
                      atHandleLimit
                        ? fill(IMESSAGE.remoteAllowlistFull, { max: IMESSAGE_ALLOWED_HANDLES_MAX })
                        : IMESSAGE.remoteAllowlistLocalNote
                    }
                    value={handleInput}
                    disabled={disabled || atHandleLimit}
                    autoComplete="off"
                    spellCheck={false}
                    onChange={(event) => setHandleInput(event.target.value)}
                  />
                </div>
                <Button
                  type="submit"
                  variant="secondary"
                  size="sm"
                  className={rowStyles.inputSubmit}
                  disabled={disabled || atHandleLimit || handleInput.trim() === ''}
                >
                  {IMESSAGE.remoteAllowlistAdd}
                </Button>
              </form>
              {rc.allowedHandles.length === 0 ? (
                <p className={styles.caption}>{IMESSAGE.remoteAllowlistEmpty}</p>
              ) : (
                <ul className={rowStyles.handleList} aria-label={IMESSAGE.remoteAllowlistLabel}>
                  {rc.allowedHandles.map((handle) => (
                    <li key={handle} className={rowStyles.handleChip}>
                      <span className={rowStyles.handleText}>{handle}</span>
                      <button
                        type="button"
                        className={rowStyles.handleRemove}
                        aria-label={fill(IMESSAGE.remoteAllowlistRemove, { handle })}
                        disabled={disabled}
                        onClick={() => removeHandle(handle)}
                      >
                        <X size={12} strokeWidth={1.75} aria-hidden="true" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ) : null}

          <form className={rowStyles.inputRow} onSubmit={submitTrigger}>
            <div className={rowStyles.inputGrow}>
              <Input
                label={IMESSAGE.remoteTriggerLabel}
                description={IMESSAGE.remoteTriggerNote}
                placeholder={IMESSAGE_TRIGGER_DEFAULT}
                value={triggerDraft}
                disabled={disabled}
                autoComplete="off"
                spellCheck={false}
                onChange={(event) => setTriggerDraft(event.target.value)}
              />
            </div>
            <Button
              type="submit"
              variant="secondary"
              size="sm"
              className={rowStyles.inputSubmit}
              disabled={disabled || triggerDraft.trim() === '' || triggerDraft.trim() === rc.triggerPrefix}
            >
              {SAVE_LABEL}
            </Button>
          </form>

          <div className={rowStyles.fieldGroup}>
            <span className={rowStyles.fieldLabel}>{IMESSAGE.remoteDebounceLabel}</span>
            <div className={rowStyles.choiceRow} role="group" aria-label={IMESSAGE.remoteDebounceLabel}>
              {DEBOUNCE_CHOICES.map((ms) => {
                const label = fill(IMESSAGE.remoteDebounceValue, { seconds: (ms / 1000).toFixed(1) });
                const selected = rc.debounceMs === ms;
                return (
                  <Button
                    key={ms}
                    type="button"
                    size="sm"
                    variant={selected ? 'primary' : 'secondary'}
                    aria-pressed={selected}
                    disabled={disabled}
                    onClick={() => {
                      if (!selected) onUpdate({ debounceMs: ms });
                    }}
                  >
                    {label}
                  </Button>
                );
              })}
            </div>
            <p className={styles.caption}>{IMESSAGE.remoteDebounceNote}</p>
          </div>

          <div className={rowStyles.fieldGroup}>
            <span className={rowStyles.fieldLabel}>{IMESSAGE.remoteTargetLabel}</span>
            <div className={rowStyles.choiceRow} role="group" aria-label={IMESSAGE.remoteTargetLabel}>
              <Button
                type="button"
                size="sm"
                variant={rc.targetAgent === 'chat' ? 'primary' : 'secondary'}
                aria-pressed={rc.targetAgent === 'chat'}
                disabled={disabled}
                onClick={() => setTarget('chat')}
              >
                {IMESSAGE.remoteTargetChat}
              </Button>
              <Button
                type="button"
                size="sm"
                variant={rc.targetAgent === 'personal' ? 'primary' : 'secondary'}
                aria-pressed={rc.targetAgent === 'personal'}
                disabled={disabled}
                onClick={() => setTarget('personal')}
              >
                {IMESSAGE.remoteTargetPersonal}
              </Button>
            </div>
          </div>

          <div className={rowStyles.guardrail} role="note">
            <Shield size={14} strokeWidth={1.75} aria-hidden="true" />
            <span>{IMESSAGE.remoteGuardrailNote}</span>
          </div>
        </div>
      ) : null}
    </div>
  );
}

/**
 * Settings, Integrations, iMessage: 3-step macOS TCC permissions onboarding, local mirror sync status,
 * Chat/Work/web-guard switches, and local-only remote control configuration.
 */
export function IMessageRow(): ReactElement {
  const detailsId = useId();
  const generation = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const fetched = useJson<IMessageState>('/imessage');
  const { reload } = fetched;
  const live = useChatHost().state?.imessage;
  const isRemoteSession = useRemoteSnapshot()?.isRemoteSession === true;

  const [source, setSource] = useState<{
    generation: number;
    live: IMessageState | undefined;
    fetched: IMessageState | undefined;
    latest: IMessageState | undefined;
  }>({ generation, live: undefined, fetched: undefined, latest: undefined });

  if (source.generation !== generation) {
    setSource({ generation, live, fetched: fetched.data, latest: live ?? fetched.data });
  } else if (source.live !== live || source.fetched !== fetched.data) {
    const nextLatest =
      live !== source.live
        ? (live ?? fetched.data)
        : fetched.data !== source.fetched && fetched.data !== undefined
          ? fetched.data
          : source.latest;
    setSource({ generation, live, fetched: fetched.data, latest: nextLatest });
  }

  const state = source.latest ?? live ?? fetched.data;

  const [rechecking, setRechecking] = useState(false);
  const [permBusy, setPermBusy] = useState<string | null>(null);
  const [syncing, setSyncing] = useState(false);
  const [switchPending, setSwitchPending] = useState<IMessageSwitchesInput | null>(null);
  const [rcPending, setRcPending] = useState(false);

  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const onFocus = useCallback((): void => reload(), [reload]);
  useEffect(() => {
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [onFocus]);

  useEffect(() => {
    if (rechecking && !fetched.loading && !fetched.refreshing) setRechecking(false);
  }, [rechecking, fetched.loading, fetched.refreshing]);

  const applyState = useCallback((next: IMessageState, startedGen: number): void => {
    if (!active.current || startedGen !== getConnectionGeneration()) return;
    setSource((current) => (current.generation === startedGen ? { ...current, latest: next } : current));
  }, []);

  const recheck = useCallback((): void => {
    setRechecking(true);
    reload();
  }, [reload]);

  const openPane = (pane: IMessagePermissionPane): void => {
    if (isRemoteSession || permBusy !== null) return;
    const startedGen = getConnectionGeneration();
    setPermBusy(`open:${pane}`);
    mutate<IMessageState>('POST', '/imessage/permissions/open', { pane }).then(
      (next) => {
        applyState(next, startedGen);
        if (active.current) setPermBusy(null);
      },
      () => {
        toast.error(IMESSAGE.loadError);
        if (active.current) setPermBusy(null);
      },
    );
  };

  const promptPermission = (permission: 'automation' | 'contacts'): void => {
    if (isRemoteSession || permBusy !== null) return;
    const startedGen = getConnectionGeneration();
    setPermBusy(`prompt:${permission}`);
    mutate<IMessageState>('POST', '/imessage/permissions/prompt', { permission }).then(
      (next) => {
        applyState(next, startedGen);
        if (active.current) setPermBusy(null);
      },
      () => {
        toast.error(IMESSAGE.loadError);
        if (active.current) setPermBusy(null);
      },
    );
  };

  const syncNow = (): void => {
    if (syncing) return;
    const startedGen = getConnectionGeneration();
    setSyncing(true);
    mutate<IMessageState>('POST', '/imessage/sync').then(
      (next) => {
        applyState(next, startedGen);
        if (active.current) setSyncing(false);
      },
      () => {
        toast.error(IMESSAGE.statusError);
        if (active.current) setSyncing(false);
      },
    );
  };

  const writeSwitch = (input: IMessageSwitchesInput): void => {
    if (switchPending !== null) return;
    const startedGen = getConnectionGeneration();
    setSwitchPending(input);
    mutate<IMessageState>('PUT', '/imessage/switches', input).then(
      (next) => {
        applyState(next, startedGen);
        if (active.current) setSwitchPending(null);
      },
      () => {
        toast.error(IMESSAGE.switchFailed);
        if (active.current) setSwitchPending(null);
      },
    );
  };

  const writeRemoteControl = (input: IMessageRemoteControlInput): void => {
    if (isRemoteSession || rcPending) return;
    const startedGen = getConnectionGeneration();
    setRcPending(true);
    mutate<IMessageState>('PUT', '/imessage/remote-control', input).then(
      (next) => {
        applyState(next, startedGen);
        if (active.current) setRcPending(false);
      },
      () => {
        toast.error(IMESSAGE.remoteSaveFailed);
        if (active.current) setRcPending(false);
      },
    );
  };

  const checking = rechecking || fetched.refreshing;
  const model = imessageRowModel(state ?? null, fetched.error !== undefined, checking);

  const [toggled, setToggled] = useState<boolean | null>(null);
  const [seenDetails, setSeenDetails] = useState(model.details);
  if (seenDetails !== model.details) {
    setSeenDetails(model.details);
    if (seenDetails === 'setup' && model.details === 'ready') setToggled(true);
    else if (model.details === 'setup') setToggled(true);
    else if (model.details === 'none') setToggled(null);
  }
  const open = model.details !== 'none' && (toggled ?? model.details === 'setup');

  let action: ReactNode = null;
  if (state === undefined) {
    if (fetched.error !== undefined) {
      action = <ConnectorAction tone="accent" label={IMESSAGE.tryAgain} onClick={recheck} />;
    }
  } else if (state.status === 'unavailable' && state.unavailableReason === 'no-messages-db') {
    action = <ConnectorAction label={IMESSAGE.checkAgain} loading={checking} onClick={recheck} />;
  } else if (model.canToggle) {
    const label = model.badge ?? IMESSAGE.details;
    action = (
      <ConnectorToggle
        label={label}
        ariaLabel={toggleAria(label, open)}
        ok={model.badge === IMESSAGE.badgeConnected}
        open={open}
        controls={detailsId}
        onToggle={() => setToggled(!open)}
      />
    );
  }

  let details: ReactNode;
  if (state !== undefined && (model.details === 'setup' || model.details === 'ready')) {
    const steps = imessagePermissionSteps(state.permissions);
    const useInChat = switchPending?.useInChat ?? state.useInChat;
    const useInWork = switchPending?.useInWork ?? state.useInWork;
    const useInPersonal = switchPending?.useInPersonal ?? state.useInPersonal;
    const askBeforeWeb = switchPending?.askBeforeWeb ?? state.askBeforeWeb;
    const ready = state.status === 'ready';
    const canSync = ready || (state.status === 'error' && state.permissions.fullDiskAccess === 'granted');
    details = (
      <>
        <div className={styles.promise} role="note">
          <div className={styles.promiseText}>
            <p className={styles.promiseTitle}>{IMESSAGE.privacyTitle}</p>
            <p className={styles.caption}>{IMESSAGE.privacyText}</p>
          </div>
          <ConnectorChecks
            label={INTEGRATIONS.can}
            checks={CAPABILITIES}
            layout={model.details === 'ready' ? 'columns' : 'list'}
          />
        </div>
        {ready && imessageOff(state) ? (
          <InlineAction
            text={IMESSAGE.offText}
            label={IMESSAGE.turnOn}
            ariaLabel={IMESSAGE.turnOnAria}
            disabled={isRemoteSession || switchPending !== null}
            onClick={() => writeSwitch({ useInChat: true, useInWork: true, useInPersonal: true })}
          />
        ) : null}
        <Rule />
        <PermissionsChecklist
          steps={steps}
          isRemoteSession={isRemoteSession}
          busyKey={permBusy}
          checking={checking}
          onOpenPane={openPane}
          onPrompt={promptPermission}
          onRecheck={recheck}
        />
        {canSync ? (
          <>
            <Rule />
            <SyncSection state={state} isRemoteSession={isRemoteSession} syncing={syncing} onSync={syncNow} />
          </>
        ) : null}
        {ready ? (
          <>
            <Rule />
            <div className={styles.switches}>
              <SwitchRow
                title={IMESSAGE.useInChat}
                note={IMESSAGE.useInChatNote}
                checked={useInChat}
                disabled={isRemoteSession || switchPending !== null}
                onChange={(next) => writeSwitch({ useInChat: next })}
              />
              <SwitchRow
                title={IMESSAGE.useInWork}
                note={IMESSAGE.useInWorkNote}
                checked={useInWork}
                disabled={isRemoteSession || switchPending !== null}
                onChange={(next) => writeSwitch({ useInWork: next })}
              />
              <SwitchRow
                title={IMESSAGE.useInPersonal}
                note={IMESSAGE.useInPersonalNote}
                checked={useInPersonal}
                disabled={isRemoteSession || switchPending !== null}
                onChange={(next) => writeSwitch({ useInPersonal: next })}
              />
              <SwitchRow
                title={IMESSAGE.askBeforeWeb}
                note={askBeforeWeb ? IMESSAGE.askBeforeWebOn : IMESSAGE.askBeforeWebOff}
                warning={!askBeforeWeb}
                checked={askBeforeWeb}
                disabled={isRemoteSession || switchPending !== null}
                onChange={(next) => writeSwitch({ askBeforeWeb: next })}
              />
              <p className={styles.caption}>{IMESSAGE.workNote}</p>
            </div>
            <Rule />
            <RemoteControlSection
              state={state}
              isRemoteSession={isRemoteSession}
              pending={rcPending}
              onUpdate={writeRemoteControl}
            />
          </>
        ) : null}
        {state.status === 'unavailable' && state.unavailableReason === 'no-messages-db' ? (
          <ConnectorFoot text={IMESSAGE.unavailableNoDbText} />
        ) : null}
      </>
    );
  }

  return (
    <ConnectorRow
      name={IMESSAGE.name}
      mark={IMESSAGE_MARK}
      line={model.line}
      actionKey={model.key}
      action={action}
      settled={model.key !== 'loading'}
      detailsId={detailsId}
      open={open}
      details={details}
    />
  );
}
