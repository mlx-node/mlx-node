import { Check, ExternalLink } from 'lucide-react';
import { type ReactElement, useEffect, useRef, useState } from 'react';

import { ProviderMark } from '../../components/arc-x/brand-mark/brand-mark';
import { ConfirmPopover } from '../../components/arc-x/confirm-popover/confirm-popover';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { MorphLoader } from '../../components/arc-x/morph-loader/morph-loader';
import { Rule } from '../../components/arc-x/rule/rule';
import { SecretField } from '../../components/arc-x/secret-field/secret-field';
import { SwapCell } from '../../components/arc-x/swap-cell/swap-cell';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { Tooltip } from '../../components/arc/tooltip/tooltip';
import { storeText } from '../../lib/gmail-view';
import { PROVIDERS } from '../../lib/providers-strings';
import type { ProviderState } from '../../lib/providers-types';
import {
  badgeState,
  BILLING_PAGES,
  checkedLine,
  factsLine,
  fill,
  KEY_PAGES,
  linkedKeyText,
  providerName,
} from '../../lib/providers-view';

export interface ProviderCardProps {
  provider: ProviderState;
  /** This provider's key is being saved or checked. */
  checking: boolean;
  /** Another change is in flight, or the Keychain is down. */
  locked: boolean;
  onCheck: () => void | Promise<void>;
  /** Why the controls are off, when the Keychain is down. */
  lockedReason?: string;
  /** Resolves to null when the key was saved, else to the field error. */
  onSave: (key: string) => Promise<string | null>;
  /** Rejects with an Error whose message is fixed text. */
  onRemove: () => Promise<void>;
  onRemoved: () => void;
  /** Where a linked key lives in 1Password; null while unknown and in a remote window. */
  linkedPath?: string | null;
  /** The window controls another Mac, which checks a linked key only on its own screen. */
  remote?: boolean;
}

function StatusBadge({ provider, checking }: { provider: ProviderState; checking: boolean }): ReactElement {
  const state = badgeState(provider, checking);
  if (state === 'checking') {
    return (
      <span className="inline-flex items-center gap-1.5 text-caption font-medium text-secondary">
        <MorphLoader size={14} status="loading" />
        <LiveLabel active>{PROVIDERS.badgeChecking}</LiveLabel>
      </span>
    );
  }
  if (state === 'no-key') return <Badge outline>{PROVIDERS.badgeNoKey}</Badge>;
  if (state === 'ready')
    return (
      <Badge tone="success" dot>
        {PROVIDERS.noKeyNeeded}
      </Badge>
    );
  if (state === 'valid')
    return (
      <Badge tone="success" dot>
        {PROVIDERS.badgeValid}
      </Badge>
    );
  if (state === 'rejected')
    return (
      <Badge tone="danger" dot>
        {PROVIDERS.badgeRejected}
      </Badge>
    );
  if (state === 'no-credit')
    return (
      <Badge tone="warning" dot>
        {PROVIDERS.badgeNoCredit}
      </Badge>
    );
  return (
    <Badge tone="warning" dot>
      {PROVIDERS.badgeUnverified}
    </Badge>
  );
}

/** The second column starts beneath the role badges: the 172px name block plus the 8px gap, as in the heading. */
const LABEL_GRID = 'grid items-start gap-x-2 gap-y-2 grid-cols-[172px_minmax(0,1fr)]';
const PROVIDER_SECTION = 'grid gap-3 border-b border-subtle pb-5 last:border-b-0 last:pb-0';

function ProviderHeading({ provider, checking }: { provider: ProviderState; checking: boolean }): ReactElement {
  const keyless = provider.auth === 'none';
  return (
    <div className="grid gap-1">
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <div className="flex w-[172px] shrink-0 items-center gap-2">
          <ProviderMark id={provider.id} size={20} />
          <h3 className="m-0 text-strong font-medium text-foreground">{providerName(provider.id)}</h3>
        </div>
        {PROVIDERS.roles[provider.id].map((role) => (
          <Badge key={role} size="sm" outline>
            {role}
          </Badge>
        ))}
        <span className="ms-auto">
          <StatusBadge provider={provider} checking={checking} />
        </span>
      </div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className="m-0 text-body text-secondary">{PROVIDERS.lines[provider.id]}</p>
        {keyless ? (
          <span className="inline-flex items-center gap-1 text-caption text-secondary">
            <Check size={12} aria-hidden="true" />
            {PROVIDERS.builtIn}
          </span>
        ) : (
          <a
            className="link inline-flex items-center gap-1 text-caption"
            href={KEY_PAGES[provider.id as Exclude<ProviderState['id'], 'duckduckgo'>]}
            target="_blank"
            rel="noreferrer"
          >
            {PROVIDERS.getKey}
            <ExternalLink size={12} aria-hidden="true" />
          </a>
        )}
      </div>
    </div>
  );
}

/** A keyless provider has no secret field. Its real search check reports availability beside the action. */
function KeylessProviderCard(props: ProviderCardProps): ReactElement {
  const p = props.provider;
  return (
    <section aria-label={providerName(p.id)} className={PROVIDER_SECTION}>
      <ProviderHeading provider={p} checking={props.checking} />
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <span className="text-caption text-secondary">{PROVIDERS.noKeySetup}</span>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          disabled={props.locked}
          loading={props.checking}
          onClick={props.onCheck}
        >
          {PROVIDERS.check}
        </Button>
      </div>
      {p.check === 'unverified' ? (
        <span className="text-caption text-warning">{PROVIDERS.duckduckgoUnavailable}</span>
      ) : null}
      {p.check === 'ok' && checkedLine(p) !== null ? (
        <span className="text-caption text-secondary">{checkedLine(p)}</span>
      ) : null}
    </section>
  );
}

/**
 * One keyed provider: its key (entered, saved, checked, replaced, removed). A key linked from 1Password is changed
 * in the Password book, so its row has Check only, and none in a remote window.
 */
export function ProviderCard(props: ProviderCardProps): ReactElement {
  const p = props.provider;
  const name = providerName(p.id);
  const [draft, setDraft] = useState('');
  const [replacing, setReplacing] = useState(false);
  const [error, setError] = useState<string | undefined>(undefined);
  const [saving, setSaving] = useState(false);
  const entering = !p.configured || (replacing && !p.linked);
  const off = props.locked || props.checking;
  const root = useRef<HTMLElement>(null);
  /** Where focus goes when the form and the key row swap: the control that had it is hidden by the swap. */
  const refocus = useRef<'key-row' | 'replace' | null>(null);
  /** A Remove went through: once its popover has closed, focus goes to the new key field. */
  const removed = useRef(false);

  useEffect(() => {
    const target = refocus.current;
    refocus.current = null;
    if (target === null) return;
    root.current
      ?.querySelector<HTMLElement>(target === 'replace' ? '[data-replace]' : '[data-key-row] button')
      ?.focus();
  }, [entering]);

  if (p.auth === 'none') return <KeylessProviderCard {...props} />;

  const save = async (): Promise<void> => {
    if (saving || off) return;
    refocus.current = root.current?.contains(document.activeElement) === true ? 'key-row' : null;
    setSaving(true);
    setError(undefined);
    try {
      const failure = await props.onSave(draft);
      if (failure === null) {
        setDraft('');
        setReplacing(false);
      } else {
        refocus.current = null;
        setError(failure);
      }
    } finally {
      setSaving(false);
    }
  };

  const help =
    error !== undefined
      ? undefined
      : replacing
        ? PROVIDERS.replaceHelp
        : p.id === 'brave'
          ? PROVIDERS.saveHelpBrave
          : fill(PROVIDERS.saveHelp, { provider: name });

  const check = (label: string, variant: 'secondary' | 'ghost' | 'primary'): ReactElement => {
    const button = (
      <Button
        type="button"
        variant={variant}
        size="sm"
        disabled={props.locked}
        loading={props.checking && !saving}
        onClick={props.onCheck}
      >
        {label}
      </Button>
    );
    return p.id === 'brave' ? <Tooltip content={PROVIDERS.checkBraveTip}>{button}</Tooltip> : button;
  };
  const replace = (variant: 'ghost' | 'primary'): ReactElement => (
    <Button
      type="button"
      variant={variant}
      size="sm"
      disabled={off}
      data-replace=""
      onClick={() => {
        setError(undefined);
        setReplacing(true);
      }}
    >
      {PROVIDERS.replace}
    </Button>
  );
  const remove = (
    <ConfirmPopover
      trigger={{ kind: 'button', label: PROVIDERS.remove, size: 'sm', variant: 'ghost' }}
      disabled={off}
      disabledReason={props.lockedReason}
      title={fill(PROVIDERS.removeTitle, { provider: name })}
      description={
        p.selected
          ? `${storeText(PROVIDERS.removeText)} ${fill(PROVIDERS.removeSelected, { provider: name })}`
          : storeText(PROVIDERS.removeText)
      }
      confirmLabel={PROVIDERS.removeConfirm}
      workingLabel={PROVIDERS.removing2}
      successLabel={PROVIDERS.removedDone}
      tone="danger"
      align="start"
      onConfirm={async () => {
        await props.onRemove();
        removed.current = true;
      }}
      onDone={() => {
        props.onRemoved();
        if (!removed.current) return;
        removed.current = false;
        root.current?.querySelector<HTMLElement>('[data-key-form] input')?.focus();
      }}
    />
  );

  let line: ReactElement | null = null;
  let buttons: ReactElement;
  if (p.check === 'ok') {
    const facts = factsLine(p);
    line = (
      <span className="grid gap-0.5 text-caption text-secondary">
        {checkedLine(p) !== null ? <span>{checkedLine(p)}</span> : null}
        {facts !== null ? <span>{facts}</span> : null}
      </span>
    );
    buttons = (
      <>
        {check(PROVIDERS.check, 'secondary')}
        {replace('ghost')}
        {remove}
      </>
    );
  } else if (p.check === 'rejected') {
    line = <span className="text-caption text-danger">{fill(PROVIDERS.rejectedLater, { provider: name })}</span>;
    buttons = (
      <>
        {replace('primary')}
        {remove}
        {check(PROVIDERS.checkAgain, 'ghost')}
      </>
    );
  } else if (p.check === 'no-credit') {
    line = (
      <span className="text-caption text-warning">
        {fill(PROVIDERS.noCredit, { provider: name })}
        <a
          className="link"
          href={BILLING_PAGES[p.id as Exclude<ProviderState['id'], 'duckduckgo'>]}
          target="_blank"
          rel="noreferrer"
        >
          {BILLING_PAGES[p.id as Exclude<ProviderState['id'], 'duckduckgo'>]}
        </a>
      </span>
    );
    buttons = (
      <>
        {check(PROVIDERS.checkAgain, 'secondary')}
        {replace('ghost')}
        {remove}
      </>
    );
  } else {
    line =
      p.check === 'unverified' ? (
        <span className="text-caption text-secondary">{fill(PROVIDERS.unverified, { provider: name })}</span>
      ) : null;
    buttons = (
      <>
        {check(PROVIDERS.checkAgain, 'secondary')}
        {replace('ghost')}
        {remove}
      </>
    );
  }

  const form = (
    <div key={entering ? 'shown' : 'hidden'} className="grid gap-2" data-key-form="">
      <SecretField
        label={PROVIDERS.keyLabel}
        context={name}
        value={draft}
        onValueChange={(value) => {
          setDraft(value);
          if (error !== undefined) setError(undefined);
        }}
        placeholder={fill(PROVIDERS.keyPlaceholder, { provider: name })}
        description={help}
        error={error}
        readOnly={saving}
        disabled={props.locked}
        autoFocus={replacing}
        onSubmit={() => void save()}
      />
      <div className="flex flex-wrap items-center gap-2">
        <Button
          type="button"
          variant="primary"
          size="sm"
          loading={saving}
          disabled={props.locked || (!saving && draft.trim() === '')}
          onClick={() => void save()}
        >
          {PROVIDERS.save}
          <span className="sr-only"> for {name}</span>
        </Button>
        {replacing ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={saving}
            onClick={() => {
              refocus.current = 'replace';
              setDraft('');
              setError(undefined);
              setReplacing(false);
            }}
          >
            {PROVIDERS.cancel}
          </Button>
        ) : null}
      </div>
    </div>
  );

  if (p.linked) {
    buttons =
      props.remote === true ? <></> : check(p.check === 'ok' ? PROVIDERS.check : PROVIDERS.checkAgain, 'secondary');
  }

  const keyRow = (
    <div className={LABEL_GRID}>
      <span className="text-body text-secondary">{PROVIDERS.keyRow}</span>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2" data-key-row="">
        <div className="grid min-w-0 gap-0.5">
          <span className="text-body font-medium text-foreground [overflow-wrap:anywhere]">
            {p.linked ? linkedKeyText(props.linkedPath ?? null) : PROVIDERS.keySaved}
          </span>
          {line}
        </div>
        <div className="flex flex-wrap items-center gap-2">{buttons}</div>
      </div>
    </div>
  );

  return (
    <section ref={root} aria-label={name} className={PROVIDER_SECTION}>
      <ProviderHeading provider={p} checking={props.checking || saving} />
      <Rule />
      <div className={LABEL_GRID}>
        <SwapCell active={entering ? 'form' : 'key'} items={{ form, key: keyRow }} className="col-span-2" />
      </div>
    </section>
  );
}
