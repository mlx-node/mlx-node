import { Book, Check, ChevronRight, CircleAlert, ExternalLink, KeyRound, Plus } from 'lucide-react';
import { AnimatePresence, motion, type Transition } from 'motion/react';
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
import { Link } from 'react-router-dom';

import {
  ConnectorAction,
  ConnectorChecks,
  ConnectorFoot,
  ConnectorRow,
  ConnectorToggle,
} from '../../components/arc-x/connector-list/connector-list';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Button } from '../../components/arc/button/button';
import { Input } from '../../components/arc/input/input';
import { motionTokens } from '../../components/arc/motion-tokens';
import { LiveOnePasswordSwitchGuide, OnePasswordSwitchGuide } from '../../components/onepassword-switch-guide';
import { DashboardApiError, mutate, type HttpMutation } from '../../lib/api';
import { bookChanged, changesBook, subscribeBookChanged } from '../../lib/book-changed';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration, subscribeConnection } from '../../lib/connection';
import { storeText } from '../../lib/gmail-view';
import { INTEGRATIONS } from '../../lib/integrations-strings';
import {
  onePasswordCurrent,
  type OnePasswordKept,
  onePasswordRemoteModel,
  type OnePasswordRowModel,
  onePasswordRowModel,
  onePasswordStatusText,
  type RowLine,
} from '../../lib/integrations-view';
import { switchGuidePhase, useOnePasswordSwitch } from '../../lib/onepassword-switch';
import {
  type BookSettingsInput,
  ONEPASSWORD_ACCOUNTS_MAX,
  ONEPASSWORD_FIELD_MAX,
  type OnePasswordAccount,
  type OnePasswordAttempt,
  type OnePasswordCliAccounts,
  type OnePasswordConnectInput,
  type OnePasswordState,
  type PasswordBookState,
} from '../../lib/onepassword-types';
import { accountRemoveNote, bookLinkLine } from '../../lib/password-book-view';
import { type HostOs, hostOs } from '../../lib/platform';
import { useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { SwitchRow } from './integrations';
import styles from './integrations.module.css';

const OP = INTEGRATIONS.onePassword;
/** How often the row reads the state while 1Password waits on the person. */
const POLL_MS = 1_000;
/** A neutral key: the row is Portato's, not a 1Password product. */
const MARK = <KeyRound size={18} strokeWidth={1.75} />;
const ADD_MARK = <Plus size={16} strokeWidth={1.75} aria-hidden="true" />;
const BOOK = INTEGRATIONS.book;
const CHECKS = [OP.canSee, OP.canFill, OP.canReadKey];
/** Where the row's Password book link goes. */
export const PASSWORD_BOOK_PATH = '/settings/password-book';
/** How long the guide stays checked off, once the switch is on, before it folds away above the accounts. */
const GUIDE_HOLD_MS = 1_400;

/** shown: the guide is up, and whether it opened the details. put-away: done or closed, until the switch reads again. */
type GuideState = { phase: 'shown'; opened: boolean } | { phase: 'put-away' } | null;

interface Actions {
  connect: (input: OnePasswordConnectInput) => void;
  cancel: () => void;
  check: () => void;
  remove: (account: OnePasswordAccount) => Promise<void>;
}

/** Connect again with the account and address of the Connect that ended. */
function retry(attempt: OnePasswordAttempt, actions: Actions): void {
  actions.connect({ account: attempt.account, ...(attempt.url === null ? {} : { url: attempt.url }) });
}

/** Opens and closes its content on the details' height spring; with reduced motion it only fades. */
function Fold({ shown, children }: { shown: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  const transition: Transition = still
    ? { height: { duration: 0 }, opacity: { duration: motionTokens.duration.instant } }
    : { height: motionX.spring.expand, opacity: { duration: motionX.swap.in.duration } };
  return (
    <AnimatePresence initial={false}>
      {shown ? (
        <motion.div
          key="fold"
          className={styles.fold}
          initial={{ height: 0, opacity: 0 }}
          animate={{ height: 'auto', opacity: 1 }}
          exit={{ height: 0, opacity: 0 }}
          transition={transition}
        >
          {children}
        </motion.div>
      ) : null}
    </AnimatePresence>
  );
}

/** The steps when no 1Password app is found: install, turn on the SDK link, Check again. */
function SetupSteps({ checking, check }: { checking: boolean; check: () => void }): ReactElement {
  return (
    <>
      <ol className={styles.steps}>
        <li>
          {OP.stepInstall}{' '}
          <a className="link inline-flex items-center gap-1" href={OP.getAppUrl} target="_blank" rel="noreferrer">
            {OP.getApp}
            <ExternalLink size={12} aria-hidden="true" />
          </a>
        </li>
        <li>{OP.stepIntegrate}</li>
        <li>{OP.stepCheck}</li>
      </ol>
      <div className={styles.inlineAction}>
        <ConnectorAction
          tone="accent"
          label={OP.checkAgain}
          ariaLabel={OP.checkAria}
          loading={checking}
          onClick={check}
        />
        <span className={styles.caption}>{OP.noCli}</span>
      </div>
    </>
  );
}

/** The accounts 1Password CLI lists, offered as picks; none when it is not installed or lists only kept ones. */
function CliPicks(props: { kept: readonly OnePasswordAccount[]; disabled: boolean; actions: Actions }): ReactNode {
  const listed = useJson<OnePasswordCliAccounts>('/onepassword/cli-accounts');
  const picks = (listed.data?.accounts ?? []).filter((pick) => !props.kept.some((a) => a.id === pick.accountUuid));
  if (picks.length === 0) return null;
  return (
    <div className={styles.picks}>
      <span className={styles.caption}>{storeText(OP.cliPick)}</span>
      <div className={styles.pickRow}>
        {picks.map((pick) => (
          <Button
            key={pick.accountUuid}
            type="button"
            variant="secondary"
            size="sm"
            aria-label={fill(OP.pickAria, { url: pick.url })}
            disabled={props.disabled}
            onClick={() => props.actions.connect({ account: pick.accountUuid, url: pick.url })}
          >
            {pick.url}
          </Button>
        ))}
      </div>
    </div>
  );
}

/** The account name field with Connect, the CLI picks, and what 1Password does next while it waits. */
function AccountForm(props: {
  model: OnePasswordRowModel;
  state: OnePasswordState;
  name: string;
  setName: (name: string) => void;
  os: HostOs;
  actions: Actions;
  /** It replaced the button that opened it: the name field takes the focus. */
  focus?: boolean;
}): ReactElement {
  const { model, name, actions } = props;
  const attempt = model.attempt;
  const waiting = attempt?.phase === 'waiting';
  const wrong = attempt?.phase === 'wrong-name';
  const typed = name.trim();
  const submit = (event: FormEvent): void => {
    event.preventDefault();
    if (waiting || typed === '') return;
    actions.connect({ account: typed });
  };
  return (
    <div className={styles.form}>
      <form className={styles.nameRow} onSubmit={submit}>
        <div className={styles.nameField}>
          <Input
            label={OP.accountName}
            placeholder={OP.accountPlaceholder}
            value={waiting && attempt.url === null ? attempt.label : name}
            maxLength={ONEPASSWORD_FIELD_MAX}
            autoComplete="off"
            spellCheck={false}
            disabled={waiting}
            description={wrong ? undefined : OP.accountHint}
            error={wrong ? OP.wrongNameHint : undefined}
            autoFocus={props.focus}
            onChange={(event) => props.setName(event.target.value)}
          />
        </div>
        <Button
          type="submit"
          variant="primary"
          size="sm"
          className={styles.nameSubmit}
          aria-label={typed === '' ? undefined : fill(OP.connectAria, { label: typed })}
          disabled={waiting || typed === ''}
        >
          {INTEGRATIONS.connect}
        </Button>
      </form>
      {waiting ? (
        <p className={styles.caption}>{fill(OP.waitingText, { unlock: OP.unlock[props.os] })}</p>
      ) : attempt?.phase === 'cancelled' ? (
        <p className={styles.caption}>{OP.cancelledText}</p>
      ) : (
        <CliPicks kept={props.state.accounts} disabled={waiting} actions={actions} />
      )}
    </div>
  );
}

function AccountStatus({ account }: { account: OnePasswordAccount }): ReactElement {
  if (account.status === 'waiting') return <LiveLabel active>{OP.waiting}</LiveLabel>;
  if (account.status === 'allowed')
    return (
      <span className={styles.statusOk}>
        <Check size={14} strokeWidth={2} aria-hidden="true" />
        {onePasswordStatusText('allowed')}
      </span>
    );
  return <span className={styles.caption}>{onePasswordStatusText(account.status)}</span>;
}

/** One kept account: its name and address, how it stands, Connect again when 1Password asks, and Remove. */
function AccountLine(props: {
  account: OnePasswordAccount;
  busy: boolean;
  book: PasswordBookState | undefined;
  actions: Actions;
}): ReactElement {
  const { account, actions } = props;
  const label = account.label;
  return (
    <div className={styles.opAccount}>
      <ConnectorFoot
        placement="head"
        text={
          <span className={styles.opAccountText}>
            <span className={styles.accountEmail}>{label}</span>
            {account.url !== null && account.url !== label ? (
              <span className={styles.opAccountUrl}>{account.url}</span>
            ) : null}
          </span>
        }
        actions={
          <>
            <AccountStatus account={account} />
            {account.status === 'asks' ? (
              <ConnectorAction
                label={INTEGRATIONS.connectAgain}
                ariaLabel={fill(OP.connectAgainAria, { label })}
                disabled={props.busy}
                onClick={() =>
                  actions.connect({ account: account.id, ...(account.url === null ? {} : { url: account.url }) })
                }
              />
            ) : null}
          </>
        }
        remove={{
          label: OP.remove,
          question: fill(OP.removeQuestion, { label }),
          note: accountRemoveNote(props.book, account.id),
          keepLabel: INTEGRATIONS.keep,
          confirmAriaLabel: fill(OP.removeAria, { label }),
          onConfirm: () => actions.remove(account),
        }}
      />
    </div>
  );
}

/** The kept accounts, Add account (or its form), what `children` add, and when 1Password asks again. */
function AccountList(props: {
  model: OnePasswordRowModel;
  state: OnePasswordState;
  book: PasswordBookState | undefined;
  adding: boolean;
  setAdding: (adding: boolean) => void;
  name: string;
  setName: (name: string) => void;
  os: HostOs;
  actions: Actions;
  /** The form opens from the guide's Add account: its name field takes the focus. */
  focusName: boolean;
  children?: ReactNode;
}): ReactElement {
  const { model, state } = props;
  const attempt = model.attempt;
  const busy = attempt?.phase === 'waiting';
  const kept = (id: string): boolean => state.accounts.some((account) => account.id === id);
  // A Connect for an account not kept yet shows in the form, as does how it ended.
  const formOpen = props.adding || (attempt !== null && !kept(attempt.account) && attempt.phase !== 'allowed');
  const full = state.accounts.length >= ONEPASSWORD_ACCOUNTS_MAX;
  return (
    <>
      <div className={styles.opAccounts} role="group" aria-label={OP.accountsLabel}>
        {state.accounts.map((account) => (
          <AccountLine key={account.id} account={account} busy={busy} book={props.book} actions={props.actions} />
        ))}
      </div>
      {formOpen ? (
        <AccountForm
          model={model}
          state={state}
          name={props.name}
          setName={props.setName}
          os={props.os}
          actions={props.actions}
          focus={props.focusName}
        />
      ) : (
        <div className={styles.addSlot}>
          <span className={styles.addAction}>
            <ConnectorAction
              label={OP.addAccount}
              icon={ADD_MARK}
              disabled={full || busy}
              onClick={() => props.setAdding(true)}
            />
          </span>
          {full ? <p className={styles.caption}>{fill(OP.accountsFull, { max: ONEPASSWORD_ACCOUNTS_MAX })}</p> : null}
        </div>
      )}
      {props.children}
      <p className={styles.caption}>{OP.approvalNote}</p>
    </>
  );
}

/** The two Password book switches; a change shows at once and a failed one goes back with a toast. */
function BookSwitches(props: {
  book: PasswordBookState;
  write: (input: BookSettingsInput) => Promise<void>;
}): ReactElement {
  const [pending, setPending] = useState<BookSettingsInput | null>(null);
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  const change = (input: BookSettingsInput): void => {
    setPending(input);
    void props.write(input).finally(() => {
      if (active.current) setPending(null);
    });
  };
  const { settings } = props.book;
  return (
    <div className={styles.switches}>
      <SwitchRow
        title={OP.peekSwitch}
        note={OP.peekSwitchNote}
        checked={pending?.peek ?? settings.peek}
        disabled={pending !== null}
        onChange={(peek) => change({ peek })}
      />
      <SwitchRow
        title={OP.agentsSwitch}
        note={OP.agentsSwitchNote}
        checked={pending?.agents ?? settings.agents}
        disabled={pending !== null}
        onChange={(agents) => change({ agents })}
      />
    </div>
  );
}

/** "Password book · 6 logins, 2 API keys", which opens the book's page. */
function BookLink({ book }: { book: PasswordBookState }): ReactElement {
  return (
    <Link className={styles.bookLink} to={PASSWORD_BOOK_PATH}>
      <Book size={16} strokeWidth={1.75} aria-hidden="true" className={styles.bookIcon} />
      <span className={styles.bookText}>
        <span className={styles.bookName}>{BOOK.title}</span>
        <span className={styles.bookCount}>{fill(BOOK.linkSummary, { summary: bookLinkLine(book) })}</span>
      </span>
      <ChevronRight size={16} strokeWidth={1.75} aria-hidden="true" className={styles.bookIcon} />
    </Link>
  );
}

/**
 * How a Connect ended when it needs the person: what to do, and the SDK's own words when 1Password did not answer. With
 * the SDK switch off, the guide to turn it on, whose Try again connects again.
 */
function Outcome({ model, actions }: { model: OnePasswordRowModel; actions: Actions }): ReactElement | null {
  const attempt = model.attempt;
  if (attempt === null) return null;
  if (attempt.phase === 'denied') return <p className={styles.caption}>{OP.deniedText}</p>;
  if (attempt.phase === 'link-off')
    return <LiveOnePasswordSwitchGuide finish={{ label: OP.tryAgain, onPress: () => retry(attempt, actions) }} />;
  return (
    <>
      {attempt.message === null ? null : (
        <div className={styles.sdkMessage} role="note" aria-label={OP.sdkMessage}>
          <CircleAlert size={12} strokeWidth={1.75} aria-hidden="true" />
          <code>{attempt.message}</code>
        </div>
      )}
      <p className={styles.caption}>{OP.noAnswerText}</p>
    </>
  );
}

function rowAction(
  model: OnePasswordRowModel,
  open: boolean,
  detailsId: string,
  checking: boolean,
  toggle: () => void,
  reload: () => void,
  actions: Actions,
  /** The check on Connected: off while the SDK switch is off. */
  ok: boolean,
): ReactNode {
  switch (model.action) {
    case 'none':
      return null;
    case 'reload':
      return <ConnectorAction tone="accent" label={OP.tryAgain} onClick={reload} />;
    case 'setup':
      return (
        <ConnectorToggle
          label={OP.setUp}
          ariaLabel={fill(open ? INTEGRATIONS.hideDetails : INTEGRATIONS.showDetails, {
            name: OP.name,
            state: OP.setUp,
          })}
          ok={false}
          open={open}
          controls={detailsId}
          onToggle={toggle}
        />
      );
    case 'check':
      return (
        <ConnectorAction label={OP.checkAgain} ariaLabel={OP.checkAria} loading={checking} onClick={actions.check} />
      );
    case 'cancel':
      return <ConnectorAction label={INTEGRATIONS.cancel} ariaLabel={OP.cancelAria} onClick={actions.cancel} />;
    case 'retry': {
      const attempt = model.attempt;
      if (attempt === null) return null;
      return (
        <ConnectorAction
          tone="accent"
          label={attempt.phase === 'no-answer' ? INTEGRATIONS.retry : OP.tryAgain}
          ariaLabel={OP.retryAria}
          onClick={() => retry(attempt, actions)}
        />
      );
    }
    case 'toggle':
      return (
        <ConnectorToggle
          label={INTEGRATIONS.connected}
          ariaLabel={fill(open ? INTEGRATIONS.hideDetails : INTEGRATIONS.showDetails, {
            name: OP.name,
            state: INTEGRATIONS.connected,
          })}
          ok={ok}
          open={open}
          controls={detailsId}
          onToggle={toggle}
        />
      );
  }
}

/**
 * Settings, Integrations, 1Password: whether the app is on this device (no prompt), the accounts Portato connects to,
 * and Connect, which is the one step 1Password asks about. While 1Password waits the row reads the state every second.
 * While the window controls another Mac the row reads and sends nothing: its accounts are this Mac's.
 */
export function OnePasswordRow(): ReactElement {
  const remote = useRemoteSnapshot()?.isRemoteSession === true;
  return remote ? <RemoteOnePasswordRow /> : <LocalOnePasswordRow />;
}

function RemoteOnePasswordRow(): ReactElement {
  const detailsId = useId();
  const model = onePasswordRemoteModel();
  return (
    <ConnectorRow
      name={OP.name}
      mark={MARK}
      line={model.line}
      actionKey={model.key}
      action={null}
      progress={null}
      settled
      detailsId={detailsId}
      open={false}
      details={undefined}
    />
  );
}

function LocalOnePasswordRow(): ReactElement {
  const detailsId = useId();
  const generation = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const fetched = useJson<OnePasswordState>('/onepassword');
  const { reload } = fetched;
  const book = useJson<PasswordBookState>('/onepassword/book');
  const reloadBook = book.reload;
  // Each state is kept with the connection that read it: after a switch it is another host's, so it is dropped.
  const [latest, setLatest] = useState<OnePasswordKept | undefined>(undefined);
  const [read, setRead] = useState(fetched.data);
  if (read !== fetched.data) {
    setRead(fetched.data);
    if (fetched.data !== undefined) setLatest({ generation, state: fetched.data });
  }
  const state = onePasswordCurrent(latest, generation) ?? fetched.data;
  const os = hostOs();

  // The Connect this window saw waiting: only its ending shows here.
  const waitingSeq = state?.attempt?.phase === 'waiting' ? state.attempt.seq : null;
  const [watched, setWatched] = useState<number | null>(null);
  const [watchedOn, setWatchedOn] = useState(generation);
  if (watchedOn !== generation) {
    setWatchedOn(generation);
    setWatched(null);
  }
  if (waitingSeq !== null && waitingSeq !== watched) setWatched(waitingSeq);

  const [checking, setChecking] = useState(false);
  const [toggled, setToggled] = useState(false);
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState('');
  const model = onePasswordRowModel(state, fetched.error !== undefined, watched, checking, os);

  // A Connect that starts or ends here opens the details; an account it adds closes the form.
  const attemptKey = model.attempt === null ? '' : `${model.attempt.seq}:${model.attempt.phase}`;
  const [seenAttempt, setSeenAttempt] = useState(attemptKey);
  if (seenAttempt !== attemptKey) {
    setSeenAttempt(attemptKey);
    if (attemptKey !== '') setToggled(true);
    const phase = model.attempt?.phase;
    if (phase === 'allowed' || phase === 'expired') {
      setAdding(false);
      setName('');
    }
  }

  useEffect(() => {
    if (waitingSeq === null) return;
    const timer = window.setInterval(reload, POLL_MS);
    return () => window.clearInterval(timer);
  }, [waitingSeq, reload]);

  // The SDK switch, read while the row would show its accounts or the name field. A sure "off" shows the guide before
  // any Connect fails; a closed 1Password says nothing of the switch, so it shows nothing.
  const proactive =
    state !== undefined &&
    state.available &&
    state.app.state === 'ready' &&
    (model.key === 'no-account' || model.key === 'accounts');
  const [guide, setGuide] = useState<GuideState>(null);
  const switchRead = useOnePasswordSwitch(proactive, guide?.phase === 'shown');
  const switchPhase = switchGuidePhase(switchRead);
  const hasAccounts = (state?.accounts.length ?? 0) > 0;
  if (guide !== null && !proactive) setGuide(null);
  else if (guide?.phase === 'put-away' && switchPhase !== 'waiting') setGuide(null);
  else if (guide === null && proactive && switchPhase === 'waiting') {
    setGuide({ phase: 'shown', opened: hasAccounts && !toggled });
    if (hasAccounts) setToggled(true);
  }
  const guideShown = guide?.phase === 'shown';
  const folds = guideShown && hasAccounts && switchPhase === 'ready';
  const openedByGuide = guide?.phase === 'shown' && guide.opened;
  useEffect(() => {
    if (!folds) return;
    const timer = window.setTimeout(() => {
      if (openedByGuide) setToggled(false);
      setGuide({ phase: 'put-away' });
    }, GUIDE_HOLD_MS);
    return () => window.clearTimeout(timer);
  }, [folds, openedByGuide]);
  const [nameFocus, setNameFocus] = useState(false);

  const onFocus = useCallback((): void => {
    reload();
    reloadBook();
  }, [reload, reloadBook]);
  useEffect(() => {
    window.addEventListener('focus', onFocus);
    return () => window.removeEventListener('focus', onFocus);
  }, [onFocus]);
  useEffect(() => subscribeBookChanged(reloadBook), [reloadBook]);

  // An account added or removed changes whether Peek may fill, and a removal drops its book items.
  const accountCount = state?.accounts.length ?? null;
  const countSeen = useRef(accountCount);
  useEffect(() => {
    const seen = countSeen.current;
    countSeen.current = accountCount;
    if (seen !== null && accountCount !== null && seen !== accountCount) bookChanged();
  }, [accountCount]);

  // An answer that comes after a switch is the old host's: it is dropped, and so is its failure.
  const send = (method: HttpMutation, path: string, body: unknown, failed: string): Promise<void> => {
    const started = getConnectionGeneration();
    return mutate<OnePasswordState>(method, path, body).then(
      (next) => {
        if (started === getConnectionGeneration()) setLatest({ generation: started, state: next });
      },
      (error: unknown) => {
        if (started !== getConnectionGeneration()) throw error;
        const busy = error instanceof DashboardApiError && error.reason === 'onepassword-busy';
        toast.error(busy ? OP.busy : failed);
        throw error;
      },
    );
  };
  const actions: Actions = {
    // Refused while another account waits: the row reads again and shows that Connect.
    connect: (input) => void send('POST', '/onepassword/connect', input, OP.connectFailed).catch(() => reload()),
    cancel: () => void send('POST', '/onepassword/connect/cancel', {}, OP.connectFailed).catch(() => {}),
    check: () => {
      if (checking) return;
      setChecking(true);
      void send('POST', '/onepassword/check', {}, OP.loadError)
        .catch(() => {})
        .finally(() => setChecking(false));
    },
    // Removing an account drops its Password book items too.
    remove: (account) =>
      send('DELETE', `/onepassword/accounts/${encodeURIComponent(account.id)}`, undefined, OP.removeFailed).then(
        reloadBook,
      ),
  };
  const writeBook = (input: BookSettingsInput): Promise<void> => {
    const started = getConnectionGeneration();
    return changesBook(mutate<PasswordBookState>('PUT', '/onepassword/book/settings', input)).then(
      (next) => {
        if (started === getConnectionGeneration()) book.patch(() => next);
      },
      () => {
        if (started === getConnectionGeneration()) toast.error(OP.switchFailed);
      },
    );
  };

  const toggle = (): void => {
    if (toggled) setAdding(false);
    // Closed by hand, the guide stays away until the switch reads otherwise.
    if (toggled && guideShown) setGuide({ phase: 'put-away' });
    setToggled(!toggled);
  };
  const switchOff = guideShown && switchPhase !== 'ready';
  let line: RowLine = model.line;
  if (switchOff) line = { text: OP.linkOff, tone: 'warning' };
  else if (guideShown && !hasAccounts) line = { text: OP.readyToAdd, tone: 'quiet' };
  const guideNode = (
    <OnePasswordSwitchGuide
      read={switchRead}
      os={os}
      finish={{
        label: OP.addAccount,
        // The details stay open: the name field takes the guide's place, or opens under the accounts.
        onPress: () => {
          setGuide({ phase: 'put-away' });
          setNameFocus(true);
          if (hasAccounts) setAdding(true);
        },
      }}
    />
  );
  const always = model.details === 'too-old' || model.details === 'form' || model.details === 'outcome';
  const open = always || (model.details !== 'none' && toggled);

  let details: ReactNode;
  if (state !== undefined) {
    const list = (extra?: ReactNode): ReactElement => (
      <AccountList
        model={model}
        state={state}
        book={book.data}
        adding={adding}
        setAdding={setAdding}
        name={name}
        setName={setName}
        os={os}
        actions={actions}
        focusName={nameFocus}
      >
        {extra}
      </AccountList>
    );
    switch (model.details) {
      case 'setup':
        details = <SetupSteps checking={checking} check={actions.check} />;
        break;
      case 'too-old':
        details = <p className={styles.caption}>{OP.tooOldText}</p>;
        break;
      case 'form':
        details = (
          <>
            <Fold shown={guideShown}>{guideNode}</Fold>
            <Fold shown={!guideShown}>
              <AccountForm
                model={model}
                state={state}
                name={name}
                setName={setName}
                os={os}
                actions={actions}
                focus={nameFocus}
              />
            </Fold>
          </>
        );
        break;
      case 'outcome':
        details = (
          <>
            <Outcome model={model} actions={actions} />
            {state.accounts.length > 0 ? list() : null}
          </>
        );
        break;
      case 'accounts':
        details = (
          <>
            <Fold shown={guideShown}>{guideNode}</Fold>
            <ConnectorChecks label={INTEGRATIONS.can} checks={CHECKS} />
            {list(
              book.data === undefined ? null : (
                <>
                  <BookSwitches book={book.data} write={writeBook} />
                  <BookLink book={book.data} />
                </>
              ),
            )}
          </>
        );
        break;
      case 'none':
        details = undefined;
        break;
    }
  }

  return (
    <ConnectorRow
      name={OP.name}
      mark={MARK}
      line={line}
      actionKey={model.key}
      action={rowAction(model, open, detailsId, checking, toggle, reload, actions, !switchOff)}
      progress={model.progress}
      settled={model.key !== 'loading'}
      detailsId={detailsId}
      open={open}
      details={details}
    />
  );
}
