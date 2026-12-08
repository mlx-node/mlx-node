import { Check, CircleAlert, Copy, ExternalLink } from 'lucide-react';
import { type FormEvent, type ReactElement, type ReactNode, useId, useRef, useState } from 'react';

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
import { useCopyRun } from '../../components/arc-x/copy-action/copy-action';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { Dialog, DialogContent } from '../../components/arc/dialog/dialog';
import { Input } from '../../components/arc/input/input';
import { writeClipboard } from '../../components/arc/lib/use-copy-feedback';
import { errMessage } from '../../lib/errors';
import {
  cancelCloudflare,
  type CloudflareRowAction,
  cloudflareRowView,
  type CloudflareState,
  type DeviceKind,
  deviceKindNoun,
  getCloudflareAddress,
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
  onClose: () => void;
}

/** Set up with an API token: make one on Cloudflare's page, paste it, and Portato deploys the relay with it. */
function TokenDialog({ open, templateUrl, onClose }: TokenDialogProps): ReactElement {
  const [token, setToken] = useState('');
  const [fieldError, setFieldError] = useState<string | undefined>();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const closed = useRef(false);

  const close = (): void => {
    if (closed.current) return;
    closed.current = true;
    onClose();
  };

  const submit = async (event: FormEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    if (busy) return;
    const value = token.trim();
    if (value.length === 0) {
      setFieldError('Paste the token Cloudflare showed you.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await setUpCloudflareWithToken(value);
      close();
    } catch (err) {
      if (!closed.current) setError(errMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog
      open={open}
      onOpenChange={(nextOpen) => {
        if (!nextOpen) close();
      }}
    >
      <DialogContent
        title="Set up with an API token"
        description="Portato uses the token to deploy the relay to your Cloudflare account."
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
          {error !== null ? (
            <Alert tone="danger" title="Could not set up Cloudflare">
              {error}
            </Alert>
          ) : null}
          <div className={styles.footer}>
            <Button type="button" variant="ghost" size="sm" onClick={close}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" size="sm" loading={busy}>
              Set up
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function authText(auth: CloudflareState['auth']): string {
  if (auth === 'token') return 'Set up with an API token';
  if (auth === 'oauth') return 'Signed in to Cloudflare';
  return '';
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
  const listLabel = `Reach this ${deviceKindNoun(self)} from anywhere`;
  const [toggled, setToggled] = useState(false);
  const [pending, setPending] = useState<CloudflareRowAction['kind'] | null>(null);
  const [tokenDialog, setTokenDialog] = useState<TokenDialogState | null>(null);
  const copy = useCopyRun<'address'>(`cloudflare:${cloudflare.hostName ?? ''}`);
  const open = toggled && view.canTurnOff;
  const { status } = cloudflare;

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

  const action = view.action;
  let primary: ReactNode = null;
  if (action !== null) {
    switch (action.kind) {
      case 'set-up':
        primary = (
          <ConnectorAction
            tone="accent"
            label={action.label}
            ariaLabel={action.label === 'Set up' ? 'Set up Cloudflare' : 'Set up Cloudflare again'}
            disabled={action.disabled}
            loading={pending === 'set-up'}
            onClick={() => {
              if (action.via === 'token') openToken();
              else call('set-up', setUpCloudflare, 'Could not start Cloudflare setup');
            }}
          />
        );
        break;
      case 'sign-in':
        primary = (
          <ConnectorAction
            tone="accent"
            label={action.label}
            ariaLabel="Sign in to Cloudflare"
            loading={pending === 'sign-in'}
            onClick={() => {
              if (action.via === 'token') openToken();
              else call('sign-in', signInToCloudflare, 'Could not open Cloudflare sign-in');
            }}
          />
        );
        break;
      case 'retry':
        primary = (
          <ConnectorAction
            tone="accent"
            label={action.label}
            ariaLabel="Try the Cloudflare relay again"
            loading={pending === 'retry'}
            onClick={() => call('retry', retryCloudflare, null)}
          />
        );
        break;
      case 'cancel':
        primary = (
          <ConnectorAction
            label={action.label}
            ariaLabel="Cancel Cloudflare sign-in"
            loading={pending === 'cancel'}
            onClick={() => call('cancel', cancelCloudflare, 'Could not cancel Cloudflare sign-in')}
          />
        );
        break;
      case 'copy-address':
        primary = (
          <ConnectorAction
            label={action.label}
            ariaLabel="Copy the Cloudflare address"
            icon={
              copy.state === 'copied' ? (
                <Check className={styles.copied} size={16} strokeWidth={1.75} aria-hidden="true" />
              ) : copy.state === 'failed' ? (
                <CircleAlert size={16} strokeWidth={1.75} aria-hidden="true" />
              ) : (
                <Copy size={16} strokeWidth={1.75} aria-hidden="true" />
              )
            }
            loading={copy.state === 'busy'}
            onClick={copyAddress}
          />
        );
        break;
    }
  }

  const toggle = view.canTurnOff ? (
    <ConnectorToggle
      label="Details"
      ariaLabel="Cloudflare details"
      ok={status === 'ready'}
      open={open}
      controls={detailsId}
      onToggle={() => setToggled(!open)}
    />
  ) : null;

  const details = view.canTurnOff ? (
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
              toast.error('Could not turn off Cloudflare access', { description: errMessage(err) });
              throw err;
            }
          },
        }}
      />
    </>
  ) : undefined;

  return (
    <div className={shared.subSection}>
      <div className={shared.subHead}>
        <h3 className={shared.subTitle}>{listLabel}</h3>
      </div>
      <div className={styles.block}>
        <ConnectorList label={listLabel}>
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
        {tokenDialog !== null ? (
          <TokenDialog
            key={tokenDialog.key}
            open={tokenDialog.open}
            templateUrl={cloudflare.tokenTemplateUrl}
            onClose={() => setTokenDialog((current) => (current === null ? null : { ...current, open: false }))}
          />
        ) : null}
      </div>
    </div>
  );
}
