import { Check, CircleAlert, Copy, ExternalLink } from 'lucide-react';
import { type FormEvent, type ReactElement, type ReactNode, useEffect, useId, useRef, useState } from 'react';

import { CloudflareMark } from '../../components/arc-x/brand-mark/brand-mark';
import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import {
  ConnectorAction,
  ConnectorChecks,
  ConnectorFoot,
  ConnectorList,
  ConnectorRow,
  ConnectorToggle,
} from '../../components/arc-x/connector-list/connector-list';
import { type CopyState, useCopyRun } from '../../components/arc-x/copy-action/copy-action';
import { OptionList } from '../../components/arc-x/option-list/option-list';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { Combobox } from '../../components/arc/combobox/combobox';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { Input } from '../../components/arc/input/input';
import { writeClipboard } from '../../components/arc/lib/use-copy-feedback';
import { DashboardApiError } from '../../lib/api';
import { errMessage } from '../../lib/errors';
import {
  cancelCloudflare,
  type CloudflareRowAction,
  cloudflareRowView,
  type CloudflareRowView,
  type CloudflareState,
  type CloudflareStatus,
  type DeviceKind,
  deviceKindNoun,
  getCloudflareAddress,
  pickCloudflareAccount,
  retryCloudflare,
  setUpCloudflare,
  setUpCloudflareWithToken,
  signInToCloudflare,
  turnOffCloudflare,
} from '../../lib/remote';
import { toast } from '../../lib/toast';
import styles from './remote-cloudflare.module.css';
import shared from './remote.module.css';

const MARK = <CloudflareMark />;

interface TokenDialogProps {
  open: boolean;
  templateUrl: string;
  /** A relay is saved: the token updates it or finishes its Turn off, so the dialog does not promise a deploy. */
  relaySaved: boolean;
  /** The row's status and error: after a timeout, their change is how the dialog learns the setup ended. */
  status: CloudflareStatus;
  rowError: string | null;
  onClose: () => void;
}

interface RowMark {
  status: CloudflareStatus;
  error: string | null;
}

/** Set up with an API token: make one on Cloudflare's page, paste it, and Portato deploys the relay with it. */
function TokenDialog({ open, templateUrl, relaySaved, status, rowError, onClose }: TokenDialogProps): ReactElement {
  const [token, setToken] = useState('');
  const [fieldError, setFieldError] = useState<string | undefined>();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const row = useRef<RowMark>({ status, error: rowError });
  row.current = { status, error: rowError };
  /** The row when the panel stopped waiting for the answer; null while no answer is overdue. */
  const [overdue, setOverdue] = useState<RowMark | null>(null);
  const closed = useRef(false);
  /** The setup this dialog sent may still run in the app: also after the panel stopped waiting for its answer. */
  const running = useRef(false);
  /**
   * A second setup is refused while the first deploys, and that refusal must not make Cancel forget the first. A Turn
   * off that fails can leave the row as it was, so it never locks Set up.
   */
  const deployOverdue = overdue !== null && status === 'deploying';

  const close = (): void => {
    if (closed.current) return;
    closed.current = true;
    onClose();
  };

  /** Cancel, Escape and the outside click also stop a setup still running: hiding the dialog alone deploys anyway. */
  const dismiss = (): void => {
    if (closed.current) return;
    if (running.current) {
      cancelCloudflare().catch((err: unknown) => {
        toast.error('Could not cancel Cloudflare setup', { description: errMessage(err) });
      });
    }
    close();
  };

  // The row moved on from where it stood at the timeout: the setup ended, and the row tells how.
  useEffect(() => {
    if (overdue === null || closed.current) return;
    if (status === overdue.status && rowError === overdue.error) return;
    running.current = false;
    setOverdue(null);
    if (rowError === null) close();
    else setError(rowError);
  });

  const submit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (busy || deployOverdue) return;
    const value = token.trim();
    if (value.length === 0) {
      setFieldError('Paste the token Cloudflare showed you.');
      return;
    }
    setBusy(true);
    setError(null);
    setOverdue(null);
    running.current = true;
    try {
      await setUpCloudflareWithToken(value);
      running.current = false;
      close();
    } catch (err) {
      // A timeout ends only the wait: the app keeps going, and the row shows when it ends.
      if (err instanceof DashboardApiError && err.code === 'E_TIMEOUT') {
        if (!closed.current) setOverdue(row.current);
        return;
      }
      running.current = false;
      if (!closed.current) setError(errMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) dismiss();
      }}
    >
      <DialogContent
        title={relaySaved ? 'Sign in with an API token' : 'Set up with an API token'}
        description={
          relaySaved
            ? 'Portato uses the token to reach the relay in your Cloudflare account.'
            : 'Portato uses the token to deploy the relay to your Cloudflare account.'
        }
      >
        <form className={styles.form} noValidate onSubmit={(event) => void submit(event)}>
          {templateUrl.length > 0 ? (
            <div className={styles.create}>
              <ButtonLink href={templateUrl} variant="secondary" size="sm">
                Create a token
                <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" />
              </ButtonLink>
              <p className={styles.note}>
                Cloudflare opens with the permissions filled in. Click Continue to summary, then Create Token.
              </p>
            </div>
          ) : null}
          <Input
            type="password"
            label="Paste the token"
            value={token}
            autoComplete="off"
            spellCheck={false}
            error={fieldError}
            onChange={(event) => {
              setToken(event.target.value);
              setFieldError(undefined);
            }}
          />
          {overdue !== null ? (
            <Alert tone="info" title="Cloudflare is slow to answer">
              Portato is still working on it.
            </Alert>
          ) : error !== null ? (
            <Alert tone="danger" title="Could not set up Cloudflare">
              {error}
            </Alert>
          ) : null}
          <div className={styles.footer}>
            <Button type="button" variant="ghost" size="sm" onClick={dismiss}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" size="sm" loading={busy || deployOverdue}>
              Set up
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

type CloudflareAccount = CloudflareState['accounts'][number];

/** Up to this many accounts are one list; more take a search field. */
const LIST_MAX = 6;

/** The start of the account's ID, only when another account has the same name. */
function idNotes(accounts: readonly CloudflareAccount[]): (account: CloudflareAccount) => string | undefined {
  const seen = new Set<string>();
  const repeated = new Set<string>();
  for (const { name } of accounts) {
    if (seen.has(name)) repeated.add(name);
    seen.add(name);
  }
  return (account) => (repeated.has(account.name) ? `Account ID ${account.id.slice(0, 8)}` : undefined);
}

/** The first setup's account pick: one list for a few accounts, a search field and a button for more. */
function AccountPicker({
  accounts,
  busy,
  pickingNow,
}: {
  accounts: readonly CloudflareAccount[];
  /** Another action of the row is in flight. */
  busy: boolean;
  /** The row's status is still the pick; a ref, since the row's exit keeps this picker with its last props. */
  pickingNow: { readonly current: boolean };
}): ReactElement {
  const [picked, setPicked] = useState<string | null>(null);
  const [chosen, setChosen] = useState('');
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  const idNote = idNotes(accounts);

  const pick = (accountId: string): void => {
    if (picked !== null || busy || accountId === '') return;
    setPicked(accountId);
    pickCloudflareAccount(accountId).catch((err: unknown) => {
      // The row left the pick (Cancel, or a deploy that failed): its line already tells.
      if (!mounted.current || !pickingNow.current) return;
      setPicked(null);
      toast.error('Could not pick the Cloudflare account', { description: errMessage(err) });
    });
  };

  const note = (
    <p className={styles.pickNote}>
      Your sign-in can reach more than one account. Portato deploys the relay into the one you pick.
    </p>
  );

  if (accounts.length <= LIST_MAX)
    return (
      <>
        {note}
        <div className={styles.choices}>
          <OptionList
            label="Cloudflare accounts"
            value={picked ?? ''}
            onValueChange={pick}
            disabled={busy}
            stacked
            options={accounts.map((account) => ({
              value: account.id,
              title: account.name,
              note: idNote(account),
              working: picked === account.id,
              workingLabel: 'Deploying',
              disabled: picked !== null && picked !== account.id,
            }))}
          />
        </div>
      </>
    );

  // The ID leads, since the field and its items cut a long label at the end.
  const options = accounts.map((account) => {
    const id = idNote(account);
    return { value: account.id, label: id === undefined ? account.name : `${id} · ${account.name}` };
  });
  return (
    <>
      {note}
      <div className={styles.search}>
        <Combobox
          label="Cloudflare account"
          placeholder="Search accounts"
          emptyMessage="No account has that name"
          options={options}
          title={options.find((option) => option.value === chosen)?.label}
          value={chosen}
          onValueChange={setChosen}
          disabled={picked !== null || busy}
        />
        <Button
          type="button"
          variant="primary"
          loading={picked !== null}
          disabled={chosen === '' || busy}
          onClick={() => pick(chosen)}
        >
          Use this account
        </Button>
      </div>
    </>
  );
}

function authText(auth: CloudflareState['auth']): string {
  if (auth === 'token') return 'Set up with an API token';
  if (auth === 'oauth') return 'Signed in to Cloudflare';
  return '';
}

/** "Reach this Mac from anywhere": the section's title and the row group's name. */
export function cloudflareSectionTitle(self: DeviceKind): string {
  return `Reach this ${deviceKindNoun(self)} from anywhere`;
}

/** The row's button for `action`; `pending` is the action whose request is in flight, `copy` the state of Copy address. */
export function CloudflareActionButton({
  action,
  pending,
  copy,
  onAction,
}: {
  action: CloudflareRowAction;
  pending: CloudflareRowAction['kind'] | null;
  copy: CopyState;
  onAction: (action: CloudflareRowAction) => void;
}): ReactElement {
  switch (action.kind) {
    case 'set-up':
      return (
        <ConnectorAction
          tone="accent"
          label={action.label}
          ariaLabel={action.label === 'Set up' ? 'Set up Cloudflare' : 'Set up Cloudflare again'}
          disabled={action.disabled}
          loading={pending === 'set-up'}
          onClick={() => onAction(action)}
        />
      );
    case 'sign-in':
      return (
        <ConnectorAction
          tone="accent"
          label={action.label}
          ariaLabel="Sign in to Cloudflare"
          loading={pending === 'sign-in'}
          onClick={() => onAction(action)}
        />
      );
    case 'retry':
      return (
        <ConnectorAction
          tone="accent"
          label={action.label}
          ariaLabel="Try the Cloudflare relay again"
          loading={pending === 'retry'}
          onClick={() => onAction(action)}
        />
      );
    case 'cancel':
      return (
        <ConnectorAction
          label={action.label}
          ariaLabel="Cancel Cloudflare sign-in"
          loading={pending === 'cancel'}
          onClick={() => onAction(action)}
        />
      );
    case 'copy-address':
      return (
        <ConnectorAction
          label={action.label}
          ariaLabel="Copy the Cloudflare address"
          icon={
            copy === 'copied' ? (
              <Check className={styles.copied} size={16} strokeWidth={1.75} aria-hidden="true" />
            ) : copy === 'failed' ? (
              <CircleAlert size={16} strokeWidth={1.75} aria-hidden="true" />
            ) : (
              <Copy size={16} strokeWidth={1.75} aria-hidden="true" />
            )
          }
          loading={copy === 'busy'}
          onClick={() => onAction(action)}
        />
      );
  }
}

/**
 * "Reach this <device> from anywhere" and its one Cloudflare row, drawn from {@link cloudflareRowView}: `primary` is
 * the row's button ({@link CloudflareActionButton}), and Details shows once the relay can be turned off. The What's
 * new demo draws it with example state.
 */
export function CloudflareSection({
  title,
  view,
  ready,
  primary,
  open,
  detailsId,
  details,
  onToggle,
  children,
}: {
  title: string;
  view: CloudflareRowView;
  /** The relay is connected: Details gets its check. */
  ready: boolean;
  primary: ReactNode;
  open: boolean;
  detailsId: string;
  details?: ReactNode;
  onToggle: () => void;
  /** Beside the card: the token dialog. */
  children?: ReactNode;
}): ReactElement {
  const action = view.action;
  const toggle = view.canTurnOff ? (
    <ConnectorToggle
      label="Details"
      ariaLabel="Cloudflare details"
      ok={ready}
      open={open}
      controls={detailsId}
      onToggle={onToggle}
    />
  ) : null;
  return (
    <div className={shared.subSection}>
      <div className={shared.subHead}>
        <h3 className={shared.subTitle}>{title}</h3>
      </div>
      <div className={styles.block}>
        <ConnectorList label={title}>
          <ConnectorRow
            name="Cloudflare"
            mark={MARK}
            line={view.line}
            actionKey={`${action === null ? 'none' : `${action.kind}:${action.label}`}:${toggle === null ? '' : 'details'}`}
            action={
              primary !== null && toggle !== null ? (
                <span className={shared.rowActions}>
                  {primary}
                  {toggle}
                </span>
              ) : (
                (primary ?? toggle)
              )
            }
            progress={view.progress}
            detailsId={detailsId}
            open={open}
            details={details}
          />
        </ConnectorList>
        {children}
      </div>
    </div>
  );
}

interface TokenDialogState {
  /** A new dialog per open, so each starts empty while a closing one keeps what it showed. */
  key: number;
  open: boolean;
}

/**
 * Settings, Remote: "Reach this <device> from anywhere", one Cloudflare row. Its line, button and hairline come from
 * {@link cloudflareRowView}; the address is read only when Copy address is pressed, since it holds the access key.
 */
export function CloudflareAccess({
  cloudflare,
  self,
}: {
  cloudflare: CloudflareState;
  self: DeviceKind;
}): ReactElement {
  const detailsId = useId();
  const view = cloudflareRowView(cloudflare, self);
  const listLabel = cloudflareSectionTitle(self);
  const [toggled, setToggled] = useState(false);
  const [pending, setPending] = useState<CloudflareRowAction['kind'] | null>(null);
  const [tokenDialog, setTokenDialog] = useState<TokenDialogState | null>(null);
  const copy = useCopyRun<'address'>(`cloudflare:${cloudflare.hostName ?? ''}`);
  const { status } = cloudflare;
  const picking = status === 'pick-account';
  const pickingNow = useRef(picking);
  pickingNow.current = picking;
  const open = (toggled && view.canTurnOff) || picking;

  const openToken = (): void => setTokenDialog((current) => ({ key: (current?.key ?? 0) + 1, open: true }));

  /** One request at a time; `failTitle` null when a failure already shows on the row's line. */
  const call = (kind: CloudflareRowAction['kind'], request: () => Promise<unknown>, failTitle: string | null): void => {
    if (pending !== null) return;
    setPending(kind);
    request().then(
      () => setPending(null),
      (err: unknown) => {
        setPending(null);
        if (failTitle !== null) toast.error(failTitle, { description: errMessage(err) });
      },
    );
  };

  const copyAddress = (): void => {
    copy.start(
      'address',
      async () => {
        const { address } = await getCloudflareAddress();
        await writeClipboard(address);
      },
      (ok) => {
        if (ok)
          toast.success('Address copied', {
            description: 'On the other device, paste it in Settings › Remote › Pair with an address.',
          });
        else toast.error('Could not copy the Cloudflare address');
      },
    );
  };

  const onAction = (action: CloudflareRowAction): void => {
    switch (action.kind) {
      case 'set-up':
        if (action.via === 'token') openToken();
        else call('set-up', setUpCloudflare, 'Could not start Cloudflare setup');
        return;
      case 'sign-in':
        if (action.via === 'token') openToken();
        else call('sign-in', signInToCloudflare, 'Could not open Cloudflare sign-in');
        return;
      case 'retry':
        call('retry', retryCloudflare, null);
        return;
      case 'cancel':
        call('cancel', cancelCloudflare, 'Could not cancel Cloudflare sign-in');
        return;
      case 'copy-address':
        copyAddress();
        return;
    }
  };

  const details = picking ? (
    <AccountPicker accounts={cloudflare.accounts} busy={pending !== null} pickingNow={pickingNow} />
  ) : view.canTurnOff ? (
    <>
      <ConnectorChecks label="About the relay" checks={view.details} layout="line" />
      <ConnectorFoot
        placement={view.details.length > 0 ? 'foot' : 'head'}
        text={authText(cloudflare.auth)}
        remove={{
          label: 'Turn off',
          question: 'Turn off Cloudflare access?',
          note: 'This deletes the relay from your Cloudflare account. Paired devices can still connect on your network.',
          keepLabel: 'Keep',
          confirmAriaLabel: 'Turn off Cloudflare access',
          onConfirm: async () => {
            try {
              await turnOffCloudflare();
              setToggled(false);
            } catch (err) {
              // The app keeps turning off after the panel stops waiting: the row changes once Cloudflare answers.
              if (err instanceof DashboardApiError && err.code === 'E_TIMEOUT') {
                toast.info('Cloudflare is slow to answer', {
                  description:
                    'Portato keeps turning off the relay. If it is still here in a minute, turn it off again.',
                });
                return;
              }
              toast.error('Could not turn off Cloudflare access', { description: errMessage(err) });
              throw err;
            }
          },
        }}
      />
    </>
  ) : undefined;

  return (
    <CloudflareSection
      title={listLabel}
      view={view}
      ready={status === 'ready'}
      primary={
        view.action === null ? null : (
          <CloudflareActionButton action={view.action} pending={pending} copy={copy.state} onAction={onAction} />
        )
      }
      open={open}
      detailsId={detailsId}
      details={details}
      onToggle={() => setToggled(!open)}
    >
      {tokenDialog !== null ? (
        <TokenDialog
          key={tokenDialog.key}
          open={tokenDialog.open}
          templateUrl={cloudflare.tokenTemplateUrl}
          relaySaved={cloudflare.setUp}
          status={cloudflare.status}
          rowError={cloudflare.error}
          onClose={() => setTokenDialog((current) => (current === null ? null : { ...current, open: false }))}
        />
      ) : null}
    </CloudflareSection>
  );
}
