import { ChevronLeft, ChevronRight } from 'lucide-react';
import { type ReactElement, type ReactNode, type RefObject, useEffect, useRef, useState } from 'react';

import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { OptionList } from '../../components/arc-x/option-list/option-list';
import { StageSwap } from '../../components/arc-x/stage-swap/stage-swap';
import { Button } from '../../components/arc/button/button';
import { Drawer, DrawerContent } from '../../components/arc/drawer/drawer';
import { SearchField } from '../../components/arc/search-field/search-field';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../components/arc/tabs/tabs';
import { ShowMeHow } from '../../components/onepassword-switch-guide';
import { DashboardApiError } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration } from '../../lib/connection';
import { INTEGRATIONS } from '../../lib/integrations-strings';
import type { BookCandidates, OnePasswordHelperField, PasswordBookState } from '../../lib/onepassword-types';
import {
  addKeyToBook,
  addToBook,
  bookCandidates,
  bookKeyCandidates,
  bookKeyFields,
  bookUsernames,
} from '../../lib/password-book-calls';
import {
  addCount,
  addEnd,
  bookAddInputs,
  type CandidateGroup,
  type CandidateRow,
  candidateErrorText,
  candidateRows,
  codeLine,
  defaultKeyField,
  type FailedRead,
  fieldsFailure,
  keptPicks,
  keyAddErrorText,
  keyAddInput,
  type KeyOption,
  keyFieldOptions,
  keyUseOptions,
  listFailure,
  usernameAsks,
  withUsernames,
} from '../../lib/password-book-view';
import { type SavedRemoteHost, useRemoteState } from '../../lib/remote';
import { toast } from '../../lib/toast';
import styles from './password-book.module.css';

const BOOK = INTEGRATIONS.book;
const OP = INTEGRATIONS.onePassword;

type Tab = 'logins' | 'keys';

type ListState =
  | { phase: 'waiting' }
  | { phase: 'failed'; failed: FailedRead }
  | { phase: 'ready'; candidates: BookCandidates };

type FieldsState =
  | { phase: 'waiting' }
  | { phase: 'failed'; failed: FailedRead }
  | { phase: 'ready'; fields: OnePasswordHelperField[] };

/** The API key item the person opened, to pick one of its fields. */
interface KeyItem {
  account: string;
  vaultId: string;
  itemId: string;
  title: string;
  vault: string;
}

function reasonOf(error: unknown): string | undefined {
  return error instanceof DashboardApiError ? error.reason : undefined;
}

function optionItems(
  options: readonly KeyOption[],
): Array<{ value: string; title: string; note: string | undefined; disabled: boolean }> {
  return options.map((option) => ({
    value: option.value,
    title: option.title,
    note: option.note === '' ? undefined : option.note,
    disabled: option.disabled,
  }));
}

function PickRow(props: {
  row: CandidateRow;
  checked: boolean;
  busy: boolean;
  toggle: (key: string) => void;
}): ReactElement {
  const { row } = props;
  return (
    <label className={styles.pick} data-disabled={row.disabled ? '' : undefined}>
      <input
        type="checkbox"
        checked={row.disabled || props.checked}
        disabled={row.disabled || props.busy}
        aria-label={row.label}
        onChange={() => props.toggle(row.key)}
      />
      <span className={styles.pickText}>
        <span className={styles.pickTitle}>
          {row.title}
          {row.username === null ? null : (
            <span className={styles.pickUser}>{fill(BOOK.titleLine, { username: row.username })}</span>
          )}
        </span>
        {row.host === null ? null : <span className={styles.pickHost}>{row.host}</span>}
      </span>
      <span className={styles.pickNote}>{row.note}</span>
    </label>
  );
}

/** An API key item: opens its fields, to pick the one that holds the key. */
function KeyPickRow(props: { row: CandidateRow; busy: boolean; open: (row: CandidateRow) => void }): ReactElement {
  const { row } = props;
  return (
    <button
      type="button"
      className={`${styles.pick} ${styles.pickButton}`}
      disabled={props.busy}
      onClick={() => props.open(row)}
    >
      <span className={styles.pickText}>
        <span className={styles.pickTitle}>{row.title}</span>
        {row.host === null ? null : <span className={styles.pickHost}>{row.host}</span>}
      </span>
      <span className={styles.pickNote}>{row.note}</span>
      <ChevronRight className={styles.pickChevron} size={14} strokeWidth={1.75} aria-hidden="true" />
    </button>
  );
}

/** The code line of a read that failed because the SDK switch in 1Password is off. */
const LINK_OFF = codeLine('link-off');

/** Why a read failed: its line, the code under it, and Try again; with the SDK switch off, how to turn it on. */
function FailedState(props: { failed: FailedRead; className: string; retry: () => void }): ReactElement {
  return (
    <div className={props.className} role="alert">
      <div className={styles.failedLines}>
        <p className={styles.failedText}>{props.failed.text}</p>
        {props.failed.code === null ? null : <p className={styles.failedCode}>{props.failed.code}</p>}
      </div>
      <div className={styles.failedActions}>
        <Button type="button" variant="secondary" size="sm" onClick={props.retry}>
          {BOOK.tryAgain}
        </Button>
        {props.failed.code === LINK_OFF ? <ShowMeHow retry={props.retry} /> : null}
      </div>
    </div>
  );
}

/**
 * One account's rows, under its label when the list has more than one account, or why it listed nothing with Try
 * again, which reads the whole list again.
 */
function Group(props: { group: CandidateGroup; empty: string; retry: () => void; children: ReactNode }): ReactElement {
  const { group } = props;
  let body: ReactNode;
  if (group.error !== null)
    body = (
      <FailedState
        className={styles.groupFailed}
        failed={{ text: candidateErrorText(group.error), code: codeLine(group.error) }}
        retry={props.retry}
      />
    );
  else if (group.rows.length === 0) body = <p className={styles.groupState}>{props.empty}</p>;
  else body = props.children;
  return (
    <div className={styles.group} role="group" aria-label={group.group ?? undefined}>
      {group.group === null ? null : <h3 className={styles.groupLabel}>{group.group}</h3>}
      {body}
      {group.usernamesNote === null ? null : <p className={styles.groupNote}>{group.usernamesNote}</p>}
    </div>
  );
}

function ListWait(props: {
  list: ListState;
  retry: () => void;
  children: (candidates: BookCandidates) => ReactNode;
}): ReactElement {
  const { list } = props;
  if (list.phase === 'waiting')
    return (
      <div className={styles.listState}>
        <LiveLabel active>{OP.waiting}</LiveLabel>
      </div>
    );
  if (list.phase === 'failed')
    return <FailedState className={styles.listState} failed={list.failed} retry={props.retry} />;
  return <>{props.children(list.candidates)}</>;
}

/** The opened key item: its fields to pick from, and what the key is for. */
function KeyItemStage(props: {
  item: KeyItem;
  fields: FieldsState;
  field: string;
  use: string;
  state: PasswordBookState | undefined;
  /** The saved servers, for a key that is a server's bearer token. */
  hosts: readonly SavedRemoteHost[];
  busy: boolean;
  back: () => void;
  retry: () => void;
  setField: (value: string) => void;
  setUse: (value: string) => void;
}): ReactElement {
  const { fields } = props;
  const backButton = useRef<HTMLButtonElement>(null);
  // The row that opened the item is gone with the list: the focus goes to Back, not to the drawer itself.
  useEffect(() => backButton.current?.focus({ preventScroll: true }), []);
  let body: ReactNode;
  if (fields.phase === 'waiting')
    body = (
      <div className={styles.keyState}>
        <LiveLabel active>{OP.waiting}</LiveLabel>
      </div>
    );
  else if (fields.phase === 'failed')
    body = <FailedState className={styles.keyState} failed={fields.failed} retry={props.retry} />;
  else if (fields.fields.length === 0) body = <p className={styles.keyState}>{BOOK.noFields}</p>;
  else
    body = (
      <>
        <section className={styles.keySection} aria-label={BOOK.pickField}>
          <h3 className={styles.keySectionTitle}>{BOOK.pickField}</h3>
          <OptionList
            label={BOOK.pickField}
            value={props.field}
            onValueChange={props.setField}
            options={optionItems(keyFieldOptions(fields.fields))}
            disabled={props.busy}
          />
        </section>
        <section className={styles.keySection} aria-label={BOOK.useFor}>
          <h3 className={styles.keySectionTitle}>{BOOK.useFor}</h3>
          <OptionList
            label={BOOK.useFor}
            value={props.use}
            onValueChange={props.setUse}
            options={optionItems(keyUseOptions(props.state, props.hosts))}
            disabled={props.busy}
          />
        </section>
      </>
    );
  return (
    <div className={styles.keyItem}>
      <div className={styles.keyItemHead}>
        <IconButton
          ref={backButton}
          label={BOOK.backToList}
          icon={<ChevronLeft size={16} strokeWidth={1.75} />}
          disabled={props.busy}
          onClick={props.back}
        />
        <span className={styles.pickText}>
          <span className={styles.pickTitle}>{props.item.title}</span>
          <span className={styles.pickHost}>{props.item.vault}</span>
        </span>
      </div>
      {body}
    </div>
  );
}

/** `text` one commit after its live region exists: text that arrives with its region is often not read. */
function useSpoken(text: string): string {
  const [spoken, setSpoken] = useState('');
  useEffect(() => setSpoken(text), [text]);
  return spoken;
}

/**
 * The panel's content: mounted on each open, so each tab's list is read once per open, the API keys only once their
 * tab is shown. A list or an item's fields may wait for Touch ID, so they say "Waiting for 1Password" meanwhile. The
 * logins show as soon as they are listed; the usernames of the rows that look alike are asked for then, one call per
 * account, and fill in as each answers. An answer from before a host switch is dropped.
 */
function AddPanelBody(props: {
  state: PasswordBookState | undefined;
  close: () => void;
  onAdded: (state: PasswordBookState) => void;
  search: RefObject<HTMLInputElement | null>;
}): ReactElement {
  const [tab, setTab] = useState<Tab>('logins');
  const [list, setList] = useState<ListState>({ phase: 'waiting' });
  const [attempt, setAttempt] = useState(0);
  /** The accounts whose usernames 1Password did not give for this list. */
  const [unread, setUnread] = useState<ReadonlySet<string>>(() => new Set());
  const [keyList, setKeyList] = useState<ListState>({ phase: 'waiting' });
  /** 0 until the API keys tab is first shown. */
  const [keyAttempt, setKeyAttempt] = useState(0);
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<ReadonlySet<string>>(() => new Set());
  const [item, setItem] = useState<KeyItem | null>(null);
  const [fieldsAttempt, setFieldsAttempt] = useState(0);
  const [fields, setFields] = useState<FieldsState>({ phase: 'waiting' });
  const [field, setField] = useState('');
  const [use, setUse] = useState('');
  const [adding, setAdding] = useState(false);
  const active = useRef(true);
  const hosts = useRemoteState().data?.savedHosts ?? [];

  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  useEffect(() => {
    let current = true;
    const started = getConnectionGeneration();
    const live = (): boolean => current && started === getConnectionGeneration();
    bookCandidates().then(
      (candidates) => {
        if (!live()) return;
        setList({ phase: 'ready', candidates });
        setSelected((picked) => keptPicks(candidates, picked));
        setUnread(new Set());
        for (const ask of usernameAsks(candidates)) {
          bookUsernames(ask).then(
            (answer) => {
              if (!live()) return;
              setList((was) =>
                was.phase === 'ready'
                  ? { phase: 'ready', candidates: withUsernames(was.candidates, ask.account, answer) }
                  : was,
              );
            },
            () => {
              if (live()) setUnread((was) => new Set(was).add(ask.account));
            },
          );
        }
      },
      (error: unknown) => {
        if (!live()) return;
        setList({ phase: 'failed', failed: listFailure(reasonOf(error)) });
      },
    );
    return () => {
      current = false;
    };
  }, [attempt]);

  useEffect(() => {
    if (keyAttempt === 0) return;
    let current = true;
    const started = getConnectionGeneration();
    bookKeyCandidates().then(
      (candidates) => {
        if (current && started === getConnectionGeneration()) setKeyList({ phase: 'ready', candidates });
      },
      (error: unknown) => {
        if (current && started === getConnectionGeneration())
          setKeyList({ phase: 'failed', failed: listFailure(reasonOf(error)) });
      },
    );
    return () => {
      current = false;
    };
  }, [keyAttempt]);

  useEffect(() => {
    if (item === null) return;
    let current = true;
    const started = getConnectionGeneration();
    bookKeyFields(item).then(
      (answer) => {
        if (!current || started !== getConnectionGeneration()) return;
        setFields({ phase: 'ready', fields: answer.fields });
        setField(defaultKeyField(answer.fields));
      },
      (error: unknown) => {
        if (current && started === getConnectionGeneration())
          setFields({ phase: 'failed', failed: fieldsFailure(reasonOf(error)) });
      },
    );
    return () => {
      current = false;
    };
  }, [item, fieldsAttempt]);

  const showTab = (next: string): void => {
    if (next !== 'logins' && next !== 'keys') return;
    setTab(next);
    if (next === 'keys' && keyAttempt === 0) setKeyAttempt(1);
  };

  const retry = (): void => {
    setList({ phase: 'waiting' });
    setAttempt((n) => n + 1);
  };

  const retryKeys = (): void => {
    setKeyList({ phase: 'waiting' });
    setKeyAttempt((n) => n + 1);
  };

  const openItem = (row: CandidateRow): void => {
    setFields({ phase: 'waiting' });
    setField('');
    setUse('');
    setItem({ account: row.account, vaultId: row.vaultId, itemId: row.itemId, title: row.title, vault: row.vault });
  };

  const retryFields = (): void => {
    setFields({ phase: 'waiting' });
    setFieldsAttempt((n) => n + 1);
  };

  const toggle = (key: string): void => {
    setSelected((picked) => {
      const next = new Set(picked);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  };

  // One Add per account. When a later one fails, the book of the last one that landed shows and the list is read again,
  // so what landed reads "In the book"; the book skips a pick it already holds.
  const add = async (): Promise<void> => {
    if (list.phase !== 'ready' || adding) return;
    const inputs = bookAddInputs(list.candidates, selected);
    if (inputs.length === 0) return;
    const started = getConnectionGeneration();
    setAdding(true);
    let last: PasswordBookState | null = null;
    let failed: { reason: string | undefined } | null = null;
    try {
      for (const input of inputs) last = await addToBook(input);
    } catch (error) {
      failed = { reason: reasonOf(error) };
    }
    const end = addEnd({ open: active.current, sameHost: started === getConnectionGeneration(), last, failed });
    if (active.current && !end.close) setAdding(false);
    if (end.toast !== null) toast.error(end.toast);
    if (end.show !== null) props.onAdded(end.show);
    if (end.relist) setAttempt((n) => n + 1);
    if (end.close) props.close();
  };

  const keyInput = keyAddInput(item, fields.phase === 'ready' ? fields.fields : [], field, use, hosts);
  const waiting = (tab === 'logins' ? list : item === null ? keyList : fields).phase === 'waiting';
  const spoken = useSpoken(waiting ? OP.waiting : '');

  const addKey = async (): Promise<void> => {
    if (keyInput === null || adding) return;
    const started = getConnectionGeneration();
    setAdding(true);
    let next: PasswordBookState | null = null;
    let reason: string | undefined;
    try {
      next = await addKeyToBook(keyInput);
    } catch (error) {
      reason = reasonOf(error);
    }
    // An answer from before a host switch shows nothing, as for the logins.
    const sameHost = started === getConnectionGeneration();
    if (!sameHost || next === null) {
      if (active.current) setAdding(false);
      if (sameHost) toast.error(keyAddErrorText(reason));
      return;
    }
    props.onAdded(next);
    if (active.current) props.close();
  };

  const loginsContent = (
    <ListWait list={list} retry={retry}>
      {(candidates) =>
        candidateRows(candidates, query, unread).map((group) => (
          <Group
            key={group.account}
            group={group}
            empty={query.trim() === '' ? BOOK.noLogins : BOOK.noMatch}
            retry={retry}
          >
            {group.rows.map((row) => (
              <PickRow key={row.key} row={row} checked={selected.has(row.key)} busy={adding} toggle={toggle} />
            ))}
          </Group>
        ))
      }
    </ListWait>
  );

  const keysContent = (
    <StageSwap stage={item === null ? 'list' : 'item'} order={item === null ? 0 : 1}>
      {item === null ? (
        <ListWait list={keyList} retry={retryKeys}>
          {(candidates) =>
            candidateRows(candidates, query).map((group) => (
              <Group
                key={group.account}
                group={group}
                empty={query.trim() === '' ? BOOK.noKeyItems : BOOK.noKeyMatch}
                retry={retryKeys}
              >
                {group.rows.map((row) => (
                  <KeyPickRow key={row.key} row={row} busy={adding} open={openItem} />
                ))}
              </Group>
            ))
          }
        </ListWait>
      ) : (
        <KeyItemStage
          item={item}
          fields={fields}
          field={field}
          use={use}
          state={props.state}
          hosts={hosts}
          busy={adding}
          back={() => {
            setItem(null);
            props.search.current?.focus({ preventScroll: true });
          }}
          retry={retryFields}
          setField={setField}
          setUse={setUse}
        />
      )}
    </StageSwap>
  );

  return (
    <>
      <span className={styles.srOnly} role="status">
        {spoken}
      </span>
      <Tabs value={tab} onValueChange={showTab} className={styles.tabs}>
        <div className={styles.panelHead}>
          <CompactField>
            <SearchField
              ref={props.search}
              label={tab === 'logins' ? BOOK.search : BOOK.searchKeys}
              placeholder={tab === 'logins' ? BOOK.search : BOOK.searchKeys}
              value={query}
              onValueChange={setQuery}
            />
          </CompactField>
          <TabsList aria-label={BOOK.kinds}>
            <TabsTrigger value="logins" disabled={adding}>
              {BOOK.kindLogins}
            </TabsTrigger>
            <TabsTrigger value="keys" disabled={adding}>
              {BOOK.kindKeys}
            </TabsTrigger>
          </TabsList>
        </div>
        <TabsContent value="logins" className={styles.list}>
          {loginsContent}
        </TabsContent>
        <TabsContent value="keys" className={styles.list}>
          {keysContent}
        </TabsContent>
      </Tabs>
      <div className={styles.panelFoot}>
        <span className={styles.panelNote}>{tab === 'logins' ? BOOK.panelNote : BOOK.keyPanelNote}</span>
        <Button type="button" variant="ghost" size="sm" disabled={adding} onClick={props.close}>
          {BOOK.cancel}
        </Button>
        {tab === 'logins' ? (
          <Button
            type="button"
            variant="primary"
            size="sm"
            loading={adding}
            disabled={list.phase !== 'ready' || selected.size === 0}
            onClick={() => void add()}
          >
            {addCount(selected)}
          </Button>
        ) : (
          <Button
            type="button"
            variant="primary"
            size="sm"
            loading={adding}
            disabled={keyInput === null}
            onClick={() => void addKey()}
          >
            {BOOK.addNone}
          </Button>
        )}
      </div>
    </>
  );
}

export interface AddPanelProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The book as the page shows it: which providers already have a key from 1Password. */
  state: PasswordBookState | undefined;
  /** The book after an Add that landed. */
  onAdded: (state: PasswordBookState) => void;
}

/**
 * Add from 1Password: the logins of every saved account, picked with a check each, or one field of an API key item and
 * what it is for (a web search provider, or a saved mlx serve server's bearer token), added by reference.
 */
export function AddPanel(props: AddPanelProps): ReactElement {
  const search = useRef<HTMLInputElement>(null);
  return (
    <Drawer open={props.open} onOpenChange={props.onOpenChange}>
      <DrawerContent
        side="right"
        title={BOOK.panelTitle}
        className={styles.panel}
        aria-describedby={undefined}
        onOpenAutoFocus={(event) => {
          const field = search.current;
          if (field === null) return;
          event.preventDefault();
          field.focus({ preventScroll: true });
        }}
      >
        <AddPanelBody
          state={props.state}
          close={() => props.onOpenChange(false)}
          onAdded={props.onAdded}
          search={search}
        />
      </DrawerContent>
    </Drawer>
  );
}
