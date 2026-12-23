import {
  type ReactElement,
  type ReactNode,
  type Ref,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';

import { Collapse } from '../../components/arc-x/agent-routines/routine-parts';
import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { ModelPicker } from '../../components/arc-x/model-picker/model-picker';
import {
  NotificationPreferences,
  type NotificationPreferencesSave,
  type NotificationPreferencesValue,
} from '../../components/arc-x/notification-preferences/notification-preferences';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Button } from '../../components/arc/button/button';
import SegmentedControl from '../../components/arc/segmented-control/segmented-control';
import { Select } from '../../components/arc/select/select';
import { Switch } from '../../components/arc/switch/switch';
import { TimePicker } from '../../components/arc/time-picker/time-picker';
import { fill } from '../../lib/chat-strings';
import { getConnectionGeneration, subscribeConnection } from '../../lib/connection';
import { askBackground, type Background, setOpenAtLogin, useBackground } from '../../lib/personal/background';
import { languageName, LANGUAGES } from '../../lib/personal/languages';
import { settingsList, useSettings } from '../../lib/personal/lists';
import { SETTINGS_PERSONAL } from '../../lib/personal/personal-settings-strings';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemDetail, withDetail } from '../../lib/personal/problem-words';
import { usePersonal, usePersonalValue } from '../../lib/personal/state';
import { useTimes } from '../../lib/personal/times';
import { PERSONAL_LIMITS, type PersonalSettings, type PersonalState, WRITING_STYLES } from '../../lib/personal/types';
import { saveSettings, setPower } from '../../lib/personal/writes';
import { activeHostName, useRemoteSnapshot } from '../../lib/remote';
import { setStatusIcon } from '../../lib/status-icon';
import { toast } from '../../lib/toast';
import { webViewAvailable } from '../../lib/web-view';
import { PageSection } from '../../shell/page';
import { modelBases, startModel } from '../chat/composer-tools';
import { useChatHost } from '../chat/use-chat-host';
import { LookAgain } from '../personal/look-again';
import { DeleteEverything } from '../personal/memory/delete-everything';
import { TurnOff } from '../personal/turn-off';
import { Row } from './fonts-section';
import styles from './personal.module.css';
import shared from './settings.module.css';
import { TextSetting } from './text-setting';

const words = SETTINGS_PERSONAL;
/** The Select has no empty value; no language tag is this word. */
const COMPUTER = 'computer';

type Change = Partial<PersonalSettings>;
type LoginStart = NonNullable<Background['openAtLogin']>;

/** A switch or a choice shows at once; when the host refuses it, the old value is back and a toast says so. */
function change(next: Change): void {
  saveSettings(next).catch((error: unknown) => {
    toast.error(words.saveFailed, { description: problemDetail(error) });
  });
}

interface SwitchRowProps {
  title: string;
  note: string;
  isOn: boolean;
  isDisabled?: boolean;
  onChange: (on: boolean) => void;
  switchRef?: Ref<HTMLButtonElement>;
}

function SwitchRow({ title, note, isOn, isDisabled, onChange, switchRef }: SwitchRowProps): ReactElement {
  const id = useId();
  return (
    <div className={shared.toggleRow}>
      <div className={shared.toggleText}>
        <span id={`${id}-title`} className={shared.toggleTitle}>
          {title}
        </span>
        <p id={`${id}-note`} className={shared.groupDescription}>
          {note}
        </p>
      </div>
      <Switch
        ref={switchRef}
        aria-labelledby={`${id}-title`}
        aria-describedby={`${id}-note`}
        checked={isOn}
        disabled={isDisabled}
        onCheckedChange={onChange}
      />
    </div>
  );
}

/** Words on the left, a button or a link on the right. */
function ActionRow({ title, note, children }: { title?: string; note: string; children?: ReactNode }): ReactElement {
  return (
    <div className={`${shared.toggleRow} ${styles.stacked}`}>
      <div className={shared.toggleText}>
        {title === undefined ? null : <span className={shared.toggleTitle}>{title}</span>}
        <p className={shared.groupDescription}>{note}</p>
      </div>
      {children === undefined ? null : <div className={styles.actions}>{children}</div>}
    </div>
  );
}

/** `hasProblem`: the data does not open, so the switch says what counts from then on. */
function PowerSection({ isOn, hasProblem }: { isOn: boolean; hasProblem: boolean }): ReactElement {
  const [isTurningOn, setTurningOn] = useState(false);
  const [asks, setAsks] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const turnOn = async (): Promise<void> => {
    setTurningOn(true);
    try {
      await setPower(true);
    } catch (error) {
      toast.error(PERSONAL.off.onFailed, { description: problemDetail(error) });
    }
    setTurningOn(false);
  };
  const isShownOn = isOn || isTurningOn;
  const { on, off, onLater, offAnyway } = words.power;
  const note = isShownOn ? (hasProblem ? onLater : on) : hasProblem ? offAnyway : off;
  return (
    <PageSection>
      <div className={shared.group}>
        <SwitchRow
          title={words.power.title}
          note={note}
          isOn={isShownOn}
          onChange={(on) => {
            if (!on) setAsks(isOn);
            else if (!isTurningOn) void turnOn();
          }}
          switchRef={button}
        />
      </div>
      <TurnOff open={asks} onOpenChange={setAsks} returnFocus={() => button.current} />
    </PageSection>
  );
}

function AboutSection({ settings, host }: { settings: PersonalSettings; host: string | null }): ReactElement {
  const times = useTimes();
  const text = words.about;
  const { language } = settings;
  const languages = useMemo(
    () => [
      {
        value: COMPUTER,
        label: host === null ? text.computerLanguage : fill(text.computerLanguageThere, { host }),
      },
      // A tag another device picked may not be in the list.
      ...(language === null || LANGUAGES.some(({ value }) => value === language)
        ? []
        : [{ value: language, label: languageName(language) }]),
      ...LANGUAGES,
    ],
    [host, language, text],
  );
  const isOwnZone = settings.timeZone !== null;
  return (
    <PageSection title={text.title}>
      <div className={shared.group}>
        <Row kind="font" label={text.agentName}>
          <TextSetting
            label={text.agentName}
            value={settings.agentName}
            limit={PERSONAL_LIMITS.name}
            isRequired
            onSave={(agentName) => saveSettings({ agentName })}
          />
        </Row>
        <Row kind="font" label={text.userName}>
          <TextSetting
            label={text.userName}
            value={settings.userName}
            placeholder={text.userNamePlaceholder}
            limit={PERSONAL_LIMITS.name}
            onSave={(userName) => saveSettings({ userName })}
          />
        </Row>
        <Row kind="font" label={text.style}>
          <SegmentedControl
            label={text.style}
            options={WRITING_STYLES.map((value) => ({ value, label: text.styles[value] }))}
            value={settings.style}
            onValueChange={(value) => {
              const style = WRITING_STYLES.find((known) => known === value);
              if (style !== undefined) change({ style });
            }}
          />
        </Row>
        <Row kind="font" label={text.styleNote}>
          <TextSetting
            label={text.styleNote}
            value={settings.styleNote}
            placeholder={text.styleNotePlaceholder}
            limit={PERSONAL_LIMITS.styleNote}
            onSave={(styleNote) => saveSettings({ styleNote })}
          />
          <p className={styles.under}>{text.styleNoteNote}</p>
        </Row>
        <Row kind="font" label={text.language}>
          <CompactField className={styles.short}>
            <Select
              label={text.language}
              options={languages}
              value={language ?? COMPUTER}
              onValueChange={(value) => change({ language: value === COMPUTER ? null : value })}
            />
          </CompactField>
          <p className={styles.under}>{fill(text.languageNote, { agent: settings.agentName })}</p>
        </Row>
        <Row kind="font" label={text.timeZone}>
          <p className={styles.fact}>
            {host === null || isOwnZone ? (
              <>
                <span>{times.zone}</span>
                <span className={styles.factNote}>{isOwnZone ? text.timeZoneOwn : text.timeZoneNote}</span>
              </>
            ) : (
              <span className={styles.factNote}>{fill(text.timeZoneThere, { host })}</span>
            )}
          </p>
        </Row>
      </div>
    </PageSection>
  );
}

/** Wishes that are saved while their field folds away must not turn the brief on again: that field knows only the old one. */
function newestBrief(shown: PersonalSettings['brief']): PersonalSettings['brief'] {
  return settingsList.of(null).getSnapshot().data?.brief ?? shown;
}

function BriefSection({ brief }: { brief: PersonalSettings['brief'] }): ReactElement {
  const text = words.brief;
  return (
    <PageSection title={text.title}>
      <div className={shared.group}>
        <SwitchRow
          title={text.on}
          note={text.onNote}
          isOn={brief.on}
          onChange={(on) => change({ brief: { ...brief, on } })}
        />
        <Collapse open={brief.on}>
          <Row kind="font" label={text.time}>
            <TimePicker
              className={styles.time}
              label={text.time}
              format="24h"
              value={brief.time}
              onChange={(time) => change({ brief: { ...brief, time } })}
            />
            <p className={styles.under}>{text.sleep}</p>
          </Row>
          <Row kind="font" label={text.days}>
            <SegmentedControl
              label={text.days}
              options={[
                { value: 'daily', label: text.dayOptions.daily },
                { value: 'weekdays', label: text.dayOptions.weekdays },
              ]}
              value={brief.days}
              onValueChange={(days) => {
                if (days === 'daily' || days === 'weekdays') change({ brief: { ...brief, days } });
              }}
            />
          </Row>
          <Row kind="font" label={text.wishes}>
            <TextSetting
              label={text.wishes}
              value={brief.wishes}
              placeholder={text.wishesPlaceholder}
              limit={PERSONAL_LIMITS.wishes}
              isLong
              onSave={(wishes) => saveSettings({ brief: { ...newestBrief(brief), wishes } })}
            />
            <p className={styles.under}>{text.wishesNote}</p>
          </Row>
        </Collapse>
      </div>
    </PageSection>
  );
}

function NotificationsSection({ quiet, perDay }: Pick<PersonalSettings, 'quiet' | 'perDay'>): ReactElement {
  const [save, setSave] = useState<NotificationPreferencesSave>('idle');
  /** What the last call sent. A change while it runs takes it along, so none goes back without a word. */
  const last = useRef<{ patch: Partial<NotificationPreferencesValue>; isDone: boolean }>({ patch: {}, isDone: true });
  const send = (next: Partial<NotificationPreferencesValue>): void => {
    const call = { patch: last.current.isDone ? next : { ...last.current.patch, ...next }, isDone: false };
    last.current = call;
    setSave('saving');
    const end = (how: NotificationPreferencesSave) => (): void => {
      call.isDone = true;
      if (last.current === call) setSave(how);
    };
    saveSettings(call.patch).then(end('saved'), end('failed'));
  };
  const text = words.notifications;
  return (
    <PageSection title={text.title}>
      <NotificationPreferences
        value={{ quiet, perDay }}
        save={save}
        onChange={send}
        onRetry={() => send(last.current.patch)}
      />
      <div className={shared.group}>
        <ActionRow title={text.words} note={text.wordsNote}>
          <ButtonLink to="/settings?section=notifications" size="sm">
            {text.open}
          </ButtonLink>
        </ActionRow>
      </div>
    </PageSection>
  );
}

function MemorySection({
  settings,
  elsewhere,
  hasNotes,
  host,
}: {
  settings: PersonalSettings;
  elsewhere: boolean;
  /** The notes can be read. */
  hasNotes: boolean;
  host: string | null;
}): ReactElement {
  const text = words.memory;
  return (
    <PageSection title={text.title}>
      <div className={shared.group}>
        <SwitchRow
          title={text.learn}
          note={settings.learn ? text.learnOn : text.learnOff}
          isOn={settings.learn}
          onChange={(learn) => change({ learn })}
        />
        {elsewhere ? (
          <SwitchRow
            title={text.elsewhere}
            note={settings.notesElsewhere ? text.elsewhereOn : text.elsewhereOff}
            isOn={settings.notesElsewhere}
            onChange={(notesElsewhere) => change({ notesElsewhere })}
          />
        ) : null}
        {hasNotes ? (
          <ActionRow title={text.notes} note={host === null ? text.notesNote : text.notesNoteThere}>
            <ButtonLink to="/personal/memory" size="sm">
              {text.open}
            </ButtonLink>
          </ActionRow>
        ) : null}
      </div>
    </PageSection>
  );
}

function ModelRow({ modelId }: { modelId: string | null }): ReactElement {
  const { state: host } = useChatHost();
  const text = words.work;
  const own = startModel(host);
  const picker = useRef<HTMLSpanElement>(null);
  const shown = modelId ?? own;
  const isGone = modelId !== null && host !== null && !host.models.some(({ id }) => id === modelId);
  const bases = useMemo(
    () =>
      host === null
        ? []
        : modelBases(host, new Set(host.resident.map((resident) => resident.modelId)), 'personal', shown, {}),
    [host, shown],
  );
  return (
    <ActionRow title={text.model} note={isGone ? text.modelGone : modelId === null ? text.asChat : text.ownModel}>
      {host === null ? (
        <Placeholder width={160} height={32} />
      ) : (
        <>
          {modelId === null ? null : (
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                // This button goes away: the keyboard goes on at the pick beside it.
                picker.current?.querySelector('button')?.focus();
                change({ modelId: null });
              }}
            >
              {text.useChat}
            </Button>
          )}
          <span ref={picker}>
            <ModelPicker
              value={shown}
              fallback={own}
              bases={bases}
              side="bottom"
              align="end"
              emptyTo="/models"
              onValueChange={(id) => change({ modelId: id })}
            />
          </span>
        </>
      )}
    </ActionRow>
  );
}

function WorkSection({ settings }: { settings: PersonalSettings }): ReactElement {
  const text = words.work;
  return (
    <PageSection title={text.title}>
      <div className={shared.group}>
        <ModelRow modelId={settings.modelId} />
        <SwitchRow
          title={text.battery}
          note={settings.onBattery ? text.batteryOn : text.batteryOff}
          isOn={settings.onBattery}
          onChange={(onBattery) => change({ onBattery })}
        />
      </div>
    </PageSection>
  );
}

function LoginRow({ login, switchRef }: { login: LoginStart; switchRef?: Ref<HTMLButtonElement> }): ReactElement {
  const text = words.background;
  return (
    <SwitchRow
      title={text.login}
      note={login.on && login.needsApproval ? text.approve : text.loginNote}
      isOn={login.on}
      onChange={setOpenAtLogin}
      switchRef={switchRef}
    />
  );
}

/** The start at login outlives Delete everything, and this is its only switch. It stays while the page is open. */
function LoginLeft(): ReactElement | null {
  const isElsewhere = useRemoteSnapshot()?.isRemoteSession === true;
  const login = useBackground()?.openAtLogin ?? null;
  const [wasOn, setWasOn] = useState(false);
  if (login?.on === true && !wasOn) setWasOn(true);
  if (login === null || !wasOn || isElsewhere) return null;
  return (
    <PageSection title={words.background.title}>
      <div className={shared.group}>
        <LoginRow login={login} />
      </div>
    </PageSection>
  );
}

/** What keeps Portato running without a window: only in the desktop app, and for the Personal of this computer. */
function BackgroundSection(): ReactElement | null {
  const background = useBackground();
  const login = useRef<HTMLButtonElement>(null);
  const closingQuits = background?.closingQuits === true;
  const didQuit = useRef(closingQuits);
  // The button that showed the icon goes away with its row: the keyboard goes on at the switch over it.
  useLayoutEffect(() => {
    if (didQuit.current && !closingQuits && document.activeElement === document.body) login.current?.focus();
    didQuit.current = closingQuits;
  }, [closingQuits]);
  if (background === null) return null;
  const { openAtLogin } = background;
  if (openAtLogin === null && !closingQuits) return null;
  const text = words.background;
  return (
    <PageSection title={text.title}>
      <div className={shared.group}>
        {openAtLogin === null ? null : <LoginRow login={openAtLogin} switchRef={login} />}
        {closingQuits ? (
          <ActionRow title={text.closing} note={text.closingNote}>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => {
                setStatusIcon(true);
                askBackground();
              }}
            >
              {text.showIcon}
            </Button>
          </ActionRow>
        ) : null}
      </div>
    </PageSection>
  );
}

function RemoveSection({ host }: { host: string | null }): ReactElement {
  const [asks, setAsks] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const text = words.remove;
  return (
    <PageSection title={text.title}>
      <div className={shared.group}>
        <ActionRow note={host === null ? text.note : fill(text.notHere, { host })}>
          {host === null ? (
            <Button ref={button} size="sm" variant="danger" onClick={() => setAsks(true)}>
              {text.action}
            </Button>
          ) : undefined}
        </ActionRow>
      </div>
      {host === null ? (
        <DeleteEverything what="all" open={asks} onOpenChange={setAsks} returnFocus={() => button.current} />
      ) : null}
    </PageSection>
  );
}

/** A group with one sentence and the way on, where the settings cannot be shown or cannot say all. */
function Instead({ text, children }: { text: string; children?: ReactNode }): ReactElement {
  return (
    <div className={shared.group}>
      <ActionRow note={text}>{children}</ActionRow>
    </div>
  );
}

function Loading(): ReactElement {
  return (
    <div className={shared.group} aria-busy="true">
      <span className="sr-only">{words.loading}</span>
      <div className={styles.loading}>
        <Placeholder width="40%" />
        <Placeholder width="70%" />
        <Placeholder width="55%" />
      </div>
    </div>
  );
}

function Sections({ state }: { state: PersonalState }): ReactElement {
  const { data: settings, error, isRefreshing, reload } = useSettings();
  const remote = useRemoteSnapshot();
  const host = remote?.isRemoteSession === true ? activeHostName(remote) : null;
  if (settings === null) {
    return error === null ? (
      <Loading />
    ) : (
      <Instead text={withDetail(words.loadFailed, error)}>
        <Button size="sm" variant="secondary" loading={isRefreshing} onClick={reload}>
          {words.again}
        </Button>
      </Instead>
    );
  }
  // The settings and the switch are not in the data of Personal: they work also when it does not open.
  const hasProblem = state.problem !== null;
  return (
    <>
      {hasProblem ? (
        <Instead text={words.instead.problem}>
          <ButtonLink to="/personal" size="sm">
            {words.instead.open}
          </ButtonLink>
        </Instead>
      ) : null}
      <PowerSection isOn={state.on} hasProblem={hasProblem} />
      <AboutSection settings={settings} host={host} />
      <BriefSection brief={settings.brief} />
      <NotificationsSection quiet={settings.quiet} perDay={settings.perDay} />
      <MemorySection
        settings={settings}
        elsewhere={state.engineElsewhere !== null}
        hasNotes={!hasProblem}
        host={host}
      />
      <WorkSection settings={settings} />
      {webViewAvailable() && host === null ? <BackgroundSection /> : null}
      {hasProblem ? null : <RemoveSection host={host} />}
    </>
  );
}

function Body(): ReactElement {
  const { state, isMissing, error } = usePersonal();
  if (isMissing) return <Instead text={words.instead.missing} />;
  if (state === null) {
    return error === null ? (
      <Loading />
    ) : (
      <Instead text={withDetail(words.instead.failed, error)}>
        <LookAgain />
      </Instead>
    );
  }
  if (!state.isSetUp) {
    return (
      <>
        <Instead text={state.problem === null ? words.instead.firstRun : words.instead.problemAtFirst}>
          <ButtonLink to="/personal" size="sm">
            {state.problem === null ? words.instead.setUp : words.instead.open}
          </ButtonLink>
        </Instead>
        <LoginLeft />
      </>
    );
  }
  return <Sections state={state} />;
}

/** Settings, Personal: how it writes, when it may disturb, what it keeps, and off. */
export function PersonalTab(): ReactElement {
  const connection = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const isSetUp = usePersonalValue((state) => state?.isSetUp === true);
  const root = useRef<HTMLDivElement>(null);
  // Delete everything takes its own button away with the settings: the keyboard goes on from what stands there now.
  const wasSetUp = useRef(isSetUp);
  useLayoutEffect(() => {
    if (wasSetUp.current && !isSetUp && document.activeElement === document.body) {
      root.current?.focus({ preventScroll: true });
    }
    wasSetUp.current = isSetUp;
  }, [isSetUp]);
  return (
    <div key={connection} ref={root} className={styles.body} tabIndex={-1}>
      <Body />
    </div>
  );
}
