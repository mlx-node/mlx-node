import { ArrowLeft, ArrowRight, Lock, RotateCw, Server, X } from 'lucide-react';
import type { ReactElement, ReactNode, Ref } from 'react';

import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { MiddleText } from '../components/arc-x/middle-text/middle-text';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { BROWSER } from '../lib/browser-strings';
import { cn } from '../lib/cn';
import { WEB, withKeys } from '../lib/web-strings';
import peekStyles from './peek-signin.module.css';
import styles from './web-pane.module.css';

export interface PeekNavProps {
  mac: boolean;
  /** The agent uses the tab: every button is off and says so. */
  locked: boolean;
  canBack: boolean;
  canForward: boolean;
  /** Stop shows in place of Reload. */
  loading: boolean;
  /** A code preview has no history: only Reload or Stop. */
  history: boolean;
  onBack: () => void;
  onForward: () => void;
  onReload: () => void;
  onStop: () => void;
}

/** The start of a Peek tab's toolbar: Back, Forward, and Reload or Stop. */
export function PeekNav(props: PeekNavProps): ReactElement {
  const { mac, locked } = props;
  const tip = (text: string): string => (locked ? BROWSER.busyTab : text);
  return (
    <>
      {props.history ? (
        <>
          <IconButton
            label={WEB.back}
            tooltip={tip(withKeys(WEB.back, WEB.keys.back, mac))}
            icon={<ArrowLeft size={16} strokeWidth={1.75} />}
            disabled={locked || !props.canBack}
            onClick={props.onBack}
          />
          <IconButton
            label={WEB.forward}
            tooltip={tip(withKeys(WEB.forward, WEB.keys.forward, mac))}
            icon={<ArrowRight size={16} strokeWidth={1.75} />}
            disabled={locked || !props.canForward}
            onClick={props.onForward}
          />
        </>
      ) : null}
      {props.loading ? (
        <IconButton
          label={WEB.stop}
          tooltip={tip(WEB.stop)}
          icon={<X size={16} strokeWidth={1.75} />}
          disabled={locked}
          onClick={props.onStop}
        />
      ) : (
        <IconButton
          label={WEB.reload}
          tooltip={tip(withKeys(WEB.reload, WEB.keys.reload, mac))}
          icon={<RotateCw size={16} strokeWidth={1.75} />}
          disabled={locked}
          onClick={props.onReload}
        />
      )}
    </>
  );
}

/** `local`: a server on this computer, else a page of the web. */
function AddressIcon({ local }: { local: boolean }): ReactElement {
  const Icon = local ? Server : Lock;
  return <Icon className={styles.addressIcon} size={14} strokeWidth={1.75} aria-hidden="true" />;
}

/** The address of an agent's tab: the user reads it and cannot change it. */
export function AgentAddress({ url, local, locked }: { url: string; local: boolean; locked: boolean }): ReactElement {
  const pill = (
    <div
      className={styles.address}
      role="group"
      aria-label={WEB.address}
      aria-disabled={locked || undefined}
      data-locked={locked ? '' : undefined}
    >
      <AddressIcon local={local} />
      <MiddleText className={styles.addressText} text={url} title={locked ? undefined : url} />
    </div>
  );
  return locked ? <Tooltip content={BROWSER.busyTab}>{pill}</Tooltip> : pill;
}

/** The address of the user's tab, which opens its field, with the sign-in key (`signInKey`) over its end. */
export function PageAddress({
  url,
  local,
  mac,
  keyShown,
  signInKey,
  keyRef,
  onEdit,
}: {
  url: string;
  local: boolean;
  mac: boolean;
  /** The pill keeps room for the key. */
  keyShown: boolean;
  signInKey: ReactNode;
  /** The key's slot: the hint for a field inside a subframe hangs under it. */
  keyRef?: Ref<HTMLSpanElement>;
  onEdit: () => void;
}): ReactElement {
  return (
    <div className={peekStyles.addressGroup}>
      <Tooltip content={withKeys(WEB.editAddress, WEB.keys.address, mac)}>
        <button type="button" className={cn(styles.address, keyShown && peekStyles.addressWithKey)} onClick={onEdit}>
          <AddressIcon local={local} />
          <MiddleText className={styles.addressText} text={url} title={url} />
        </button>
      </Tooltip>
      {signInKey === null ? null : (
        <span ref={keyRef} className={peekStyles.keySlot}>
          {signInKey}
        </span>
      )}
    </div>
  );
}
