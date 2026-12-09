import { Ellipsis, Trash2 } from 'lucide-react';
import { AnimatePresence, motion, type Transition } from 'motion/react';
import { type ReactElement, type ReactNode, useCallback, useEffect, useRef, useState } from 'react';

import { ConfirmDialog } from '../components/arc-x/confirm-dialog/confirm-dialog';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { Menu, MenuItem } from '../components/arc-x/menu/menu';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { Panel } from '../components/arc-x/panel/panel';
import { Placeholder } from '../components/arc-x/placeholder/placeholder';
import { SiteMark } from '../components/arc-x/site-mark/site-mark';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { DashboardApiError, mutate } from '../lib/api';
import { changesBook, subscribeBookChanged } from '../lib/book-changed';
import { fill } from '../lib/chat-strings';
import { getConnectionGeneration } from '../lib/connection';
import { INTEGRATIONS } from '../lib/integrations-strings';
import type { BookKey, BookLoginView, PasswordBookState } from '../lib/onepassword-types';
import {
  chipTooltip,
  keyRemoveNote,
  keyRowModel,
  loginRowModel,
  loginsNote,
  removeFocus,
} from '../lib/password-book-view';
import { hostOs } from '../lib/platform';
import { type ActiveRemoteConnection, type SavedRemoteHost, useRemoteSnapshot, useRemoteState } from '../lib/remote';
import { useJson } from '../lib/use-api';
import { Page, PageHeader } from '../shell/page';
import { AddPanel } from './password-book/add-panel';
import styles from './password-book/password-book.module.css';

const BOOK = INTEGRATIONS.book;
const OP = INTEGRATIONS.onePassword;
/** The route table links Settings to Appearance; the book belongs to Integrations. */
const CRUMBS = [{ label: BOOK.settings, to: '/settings?section=integrations' }] as const;
const NO_HOSTS: readonly SavedRemoteHost[] = [];

/** A row that opens and closes with the height spring; its content rises in with the reveal motion. */
function RowCollapse({ children }: { children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const transition: Transition = still
    ? { duration: 0 }
    : {
        height: motionX.spring.expand,
        opacity: { duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] },
        y: { duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] },
      };
  return (
    <motion.li
      className={styles.rowClip}
      initial={{ height: 0, opacity: 0, y: still ? 0 : motionX.reveal.rise }}
      animate={{ height: 'auto', opacity: 1, y: 0 }}
      exit={{ height: 0, opacity: 0, y: 0 }}
      transition={transition}
    >
      {children}
    </motion.li>
  );
}

/** Remove from a row's More menu: the item, and the More button the dialog gives the focus back to on Keep. */
type OnRemove<T> = (item: T, opener: HTMLElement | null) => void;

/** One login: its letter tile, title and username, where it fills and its vault, its chips, and More. */
function LoginRow(props: { login: BookLoginView; onRemove: OnRemove<BookLoginView> }): ReactElement {
  const { login } = props;
  const model = loginRowModel(login);
  const [menu, setMenu] = useState(false);
  const moreButton = useRef<HTMLButtonElement>(null);
  const more = fill(BOOK.more, { title: model.title });
  return (
    <div className={styles.row}>
      <SiteMark letter={model.letter} size={28} />
      <span className={styles.rowText}>
        <span className={styles.rowTitle}>
          <span className={styles.rowName}>{model.title}</span>
          {model.username === null ? null : (
            <span className={styles.rowUser}>{fill(BOOK.titleLine, { username: model.username })}</span>
          )}
        </span>
        <span className={styles.rowLine}>{model.line}</span>
      </span>
      {model.warn || model.chips.length > 0 ? (
        <span className={styles.chips}>
          {model.warn ? (
            <Badge tone="warning" size="sm" pill>
              {BOOK.notHttps}
            </Badge>
          ) : null}
          {model.chips.map((chip) => {
            const badge = (
              <Badge key={chip} size="sm" pill>
                {chip}
              </Badge>
            );
            const tip = chipTooltip(chip, hostOs());
            return tip === null ? (
              badge
            ) : (
              <Tooltip key={chip} content={tip}>
                <span className={styles.chipTip} tabIndex={0}>
                  {badge}
                </span>
              </Tooltip>
            );
          })}
        </span>
      ) : null}
      <Menu
        label={more}
        open={menu}
        onOpenChange={setMenu}
        side="bottom"
        align="end"
        trigger={<IconButton ref={moreButton} label={more} icon={<Ellipsis size={16} strokeWidth={1.75} />} />}
      >
        <MenuItem
          icon={<Trash2 size={14} strokeWidth={1.75} />}
          label={BOOK.remove}
          onSelect={() => props.onRemove(login, moreButton.current)}
        />
      </Menu>
    </div>
  );
}

function Logins(props: { state: PasswordBookState; onRemove: OnRemove<BookLoginView> }): ReactElement {
  const { state } = props;
  const note = loginsNote(state);
  return (
    <Panel
      title={BOOK.logins}
      actions={note === null ? undefined : <span className={styles.headNote}>{note}</span>}
      padding="none"
    >
      {state.logins.length === 0 ? (
        <p className={styles.empty}>{state.connected ? BOOK.empty : BOOK.needsAccount}</p>
      ) : (
        <ul className={styles.rows}>
          <AnimatePresence initial={false}>
            {state.logins.map((login) => (
              <RowCollapse key={login.id}>
                <LoginRow login={login} onRemove={props.onRemove} />
              </RowCollapse>
            ))}
          </AnimatePresence>
        </ul>
      )}
    </Panel>
  );
}

/** One API key: what it is, where it lives in 1Password, what it is for, and More. */
function KeyRow(props: {
  bookKey: BookKey;
  hosts: readonly SavedRemoteHost[];
  onRemove: OnRemove<BookKey>;
}): ReactElement {
  const { bookKey } = props;
  const model = keyRowModel(bookKey, props.hosts);
  const [menu, setMenu] = useState(false);
  const moreButton = useRef<HTMLButtonElement>(null);
  const more = fill(BOOK.more, { title: model.name });
  return (
    <div className={styles.row}>
      <span className={styles.rowText}>
        <span className={styles.rowTitle}>
          <span className={styles.rowName}>{model.label}</span>
          {model.server === null ? null : <span className={styles.rowUser}>{model.server}</span>}
        </span>
        <span className={styles.rowLine}>{model.line}</span>
      </span>
      <span className={styles.rowGroup}>{model.group}</span>
      <Menu
        label={more}
        open={menu}
        onOpenChange={setMenu}
        side="bottom"
        align="end"
        trigger={<IconButton ref={moreButton} label={more} icon={<Ellipsis size={16} strokeWidth={1.75} />} />}
      >
        <MenuItem
          icon={<Trash2 size={14} strokeWidth={1.75} />}
          label={BOOK.remove}
          onSelect={() => props.onRemove(bookKey, moreButton.current)}
        />
      </Menu>
    </div>
  );
}

function Keys(props: {
  state: PasswordBookState;
  hosts: readonly SavedRemoteHost[];
  onRemove: OnRemove<BookKey>;
}): ReactElement {
  const { state } = props;
  return (
    <Panel title={BOOK.keys} actions={<span className={styles.headNote}>{BOOK.keysNote}</span>} padding="none">
      {state.keys.length === 0 ? (
        <p className={styles.empty}>{state.connected ? BOOK.keysEmpty : BOOK.needsAccount}</p>
      ) : (
        <ul className={styles.rows}>
          <AnimatePresence initial={false}>
            {state.keys.map((key) => (
              <RowCollapse key={key.id}>
                <KeyRow bookKey={key} hosts={props.hosts} onRemove={props.onRemove} />
              </RowCollapse>
            ))}
          </AnimatePresence>
        </ul>
      )}
    </Panel>
  );
}

/** What a Remove asks about: a login or an API key. */
type Removing = { kind: 'login'; login: BookLoginView } | { kind: 'key'; key: BookKey };

function removeWords(
  removing: Removing,
  active: ActiveRemoteConnection | null,
  hosts: readonly SavedRemoteHost[],
): { title: string; description: string; failed: string } {
  if (removing.kind === 'login') {
    return {
      title: fill(BOOK.removeQuestion, { title: removing.login.title }),
      description: BOOK.removeNote,
      failed: BOOK.removeFailed,
    };
  }
  return {
    title: fill(BOOK.keyRemoveQuestion, { label: keyRowModel(removing.key, hosts).name }),
    description: keyRemoveNote(removing.key, active),
    failed: BOOK.keyRemoveFailed,
  };
}

/** While the window controls another Mac: the book is this Mac's, so the page reads and sends nothing. */
function RemoteBook(): ReactElement {
  return (
    <Page width="reading">
      <PageHeader title={BOOK.title} description={BOOK.description} crumbs={CRUMBS} />
      <p className={styles.caption}>{OP.remoteOnly}</p>
    </Page>
  );
}

function LocalBook(): ReactElement {
  const fetched = useJson<PasswordBookState>('/onepassword/book');
  const { reload } = fetched;
  const state = fetched.data;
  const remote = useRemoteState().data;
  const active = remote?.active ?? null;
  const hosts = remote?.savedHosts ?? NO_HOSTS;
  const [adding, setAdding] = useState(false);
  const [removing, setRemoving] = useState<Removing | null>(null);
  // The dialog keeps its words while it closes.
  const [asked, setAsked] = useState<Removing | null>(null);
  if (removing !== null && removing !== asked) setAsked(removing);
  const addButton = useRef<HTMLButtonElement>(null);
  /** The More button that opened the Remove dialog, and whether its item went. */
  const opener = useRef<HTMLElement | null>(null);
  const removed = useRef(false);
  const askRemove = (what: Removing, from: HTMLElement | null): void => {
    opener.current = from;
    removed.current = false;
    setRemoving(what);
  };
  const focusAfterRemove = (): HTMLElement | null => {
    const add = addButton.current;
    const target = removeFocus(removed.current, opener.current?.isConnected === true, add !== null && !add.disabled);
    if (target === 'opener') return opener.current;
    if (target === 'add') return add;
    return add?.closest<HTMLElement>('main') ?? null;
  };

  const onFocus = useCallback((): void => reload(), [reload]);
  useEffect(() => {
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [onFocus]);
  useEffect(() => subscribeBookChanged(reload), [reload]);

  // An answer that comes after a host switch is the old host's: it is dropped.
  const show = (started: number, next: PasswordBookState): void => {
    if (started === getConnectionGeneration()) fetched.patch(() => next);
  };

  const remove = async (what: Removing): Promise<void> => {
    const started = getConnectionGeneration();
    const path =
      what.kind === 'login'
        ? `/onepassword/book/${encodeURIComponent(what.login.id)}`
        : `/onepassword/book/keys/${encodeURIComponent(what.key.id)}`;
    try {
      show(started, await changesBook(mutate<PasswordBookState>('DELETE', path)));
      removed.current = true;
    } catch (error) {
      // Already gone (another window removed it, or its account was removed): the page reads the book again.
      if (error instanceof DashboardApiError && error.code === 'E_NOT_FOUND') {
        removed.current = true;
        reload();
        return;
      }
      throw new Error(BOOK.removeRetry);
    }
  };

  const canAdd = state !== undefined && state.available && state.connected;
  // The panel goes when Add does; left open, it would open again by itself, and ask 1Password, once Add is back.
  if (!canAdd && adding) setAdding(false);
  let body: ReactNode;
  if (state === undefined) {
    body =
      fetched.error === undefined ? (
        <Placeholder height={176} radius="panel" />
      ) : (
        <div className={styles.loadFailed} role="alert">
          <p className={styles.caption}>{BOOK.loadError}</p>
          <Button type="button" variant="secondary" size="sm" onClick={reload}>
            {BOOK.tryAgain}
          </Button>
        </div>
      );
  } else if (!state.available) {
    body = <p className={styles.caption}>{OP.unavailable}</p>;
  } else {
    body = (
      <>
        <Logins state={state} onRemove={(login, from) => askRemove({ kind: 'login', login }, from)} />
        <Keys state={state} hosts={hosts} onRemove={(key, from) => askRemove({ kind: 'key', key }, from)} />
      </>
    );
  }

  return (
    <Page width="reading" busy={fetched.loading}>
      <PageHeader
        title={BOOK.title}
        description={BOOK.description}
        crumbs={CRUMBS}
        actions={
          <Button ref={addButton} type="button" variant="primary" disabled={!canAdd} onClick={() => setAdding(true)}>
            {BOOK.add}
          </Button>
        }
      />
      {body}
      <p className={styles.footer}>{BOOK.footer}</p>
      {canAdd ? (
        <AddPanel open={adding} onOpenChange={setAdding} state={state} onAdded={(next) => fetched.patch(() => next)} />
      ) : null}
      {asked === null ? null : (
        <ConfirmDialog
          open={removing !== null}
          onOpenChange={(open) => {
            if (!open) setRemoving(null);
          }}
          title={removeWords(asked, active, hosts).title}
          description={removeWords(asked, active, hosts).description}
          confirmLabel={BOOK.removeConfirm}
          cancelLabel={INTEGRATIONS.keep}
          workingLabel={BOOK.removing}
          successLabel={BOOK.removed}
          tone="danger"
          errorTitle={removeWords(asked, active, hosts).failed}
          focusCancel
          returnFocus={focusAfterRemove}
          onConfirm={() => remove(asked)}
        />
      )}
    </Page>
  );
}

/**
 * Settings, Integrations, Password book: the 1Password logins and API keys Portato may ask for, kept by reference, with
 * Add from 1Password and Remove. While the window controls another Mac the page reads nothing: the book is this Mac's.
 */
export default function PasswordBook(): ReactElement {
  const remote = useRemoteSnapshot()?.isRemoteSession === true;
  return remote ? <RemoteBook /> : <LocalBook />;
}
