// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { Anchor, Monitor, Search, Sparkles, TreePine } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useRef, type ReactElement, type ReactNode } from 'react';

import { BROWSER_TOOL_PREFIX, type BrowserToolName } from '../../../src/chat/browser/args.js';
import { ChatMarkdown } from '../components/arc-x/chat-markdown/chat-markdown';
import { ConnectorList, ConnectorRow } from '../components/arc-x/connector-list/connector-list';
import { DrawnCheck } from '../components/arc-x/drawn-check/drawn-check';
import { InteractionPresence } from '../components/arc-x/interaction-card/interaction-card';
import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { Message } from '../components/arc-x/message/message';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { RowLookContext } from '../components/arc-x/row-look';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import { MessageText } from '../components/command-text';
import { INITIAL_PROGRESS } from '../components/download-progress';
import { HostEngineProblem } from '../components/host-engine-problem';
import { BrowserRow } from '../components/tool-rows';
import { type BrowserDid, formatPageText, formatReadText } from '../lib/browser-result-text';
import { browserCallOf } from '../lib/browser-tools';
import type { DemoKey } from '../lib/changelog';
import { CHAT, fill } from '../lib/chat-strings';
import type { BrowserInteraction } from '../lib/chat-types';
import { ENGINE } from '../lib/engine-strings';
import { keyButtonModel, noticeModel, pickerModel, sheetModel } from '../lib/peek-signin-view';
import type { PeekFlow, PeekForm, PeekLogin, PeekMatch, PeekSnapshot } from '../lib/peek-types';
import { type ConnectProblem, engineOffState, engineOffWords } from '../lib/remote-engine';
import type { CatalogBuildItem, TranscriptEntry } from '../lib/types';
import type { AgentAction, AgentLive } from '../lib/web-view';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { BrowserAskCard } from '../pages/chat/browser-ask';
import { CatalogCardView } from '../pages/models/catalog';
import type { ActiveJob, CatalogDownloadProps } from '../pages/models/use-model-downloads';
import { AgentBar } from './agent-bar';
import { PeekKey } from './peek-key';
import { PeekNotice } from './peek-notice';
import { PeekSheet } from './peek-sheet';
import peekStyles from './peek-signin.module.css';
import { AgentAddress, PageAddress, PeekNav } from './peek-toolbar';
import paneStyles from './web-pane.module.css';
import styles from './whats-new-demos.module.css';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

export const NOOP = (): void => {};
const DONE = (): Promise<void> => Promise.resolve();
const NEVER = (): Promise<never> => new Promise(() => {});
const NO_FOCUS = (): null => null;

/** A press: a short scale on the snappy spring. */
function Press({ down, children }: { down: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.span
      className={styles.press}
      initial={false}
      animate={{ scale: down ? 0.97 : 1 }}
      transition={still ? INSTANT : motionTokens.spring.snappy}
    >
      {children}
    </motion.span>
  );
}

/** `Press` for a button inside a real part: `down` shrinks the buttons that `className` gives `scale: var(--press)`. */
function PressIn({
  down,
  className,
  children,
}: {
  down: boolean;
  className: string;
  children: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.div
      className={className}
      initial={false}
      animate={{ '--press': down ? 0.97 : 1 }}
      transition={still ? INSTANT : motionTokens.spring.snappy}
    >
      {children}
    </motion.div>
  );
}

/** Any fixed instant: the rows' times count from it. */
const SINCE = 1_767_225_600_000;

export type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

/** A tool call that runs from `at` to `end`, as the thread holds it at `time`. */
export function toolAt(time: number, at: number, end: number, name: string, input: object, output: string): ToolEntry {
  const done = time >= end;
  return {
    kind: 'tool',
    ts: SINCE + at,
    id: `${name}:${at}`,
    name,
    title: name,
    status: done ? 'completed' : 'in_progress',
    input: JSON.stringify(input),
    ...(done ? { output, endTs: SINCE + end } : {}),
  };
}

/** The words of a text, each with the white space after it. */
export function words(text: string): string[] {
  const out: string[] = [];
  let at = 0;
  while (at < text.length) {
    let end = at;
    while (end < text.length && text[end] !== ' ') end += 1;
    while (end < text.length && text[end] === ' ') end += 1;
    out.push(text.slice(at, end));
    at = end;
  }
  return out;
}

/** How far `time` is from `from` to `to`, 0 to 1. */
function part(time: number, from: number, to: number): number {
  return Math.min(1, Math.max(0, (time - from) / (to - from)));
}

/** The toolbar of a Peek tab up to its address. */
function PeekBar({ locked, back, address }: { locked: boolean; back: boolean; address: ReactNode }): ReactElement {
  return (
    <div className={paneStyles.toolbar}>
      <PeekNav
        mac
        locked={locked}
        canBack={back}
        canForward={false}
        loading={false}
        history
        onBack={NOOP}
        onForward={NOOP}
        onReload={NOOP}
        onStop={NOOP}
      />
      {address}
    </div>
  );
}

/**
 * ms: the tab opens, the agent asks to act on the site, Allow is pressed, the click and the typing run, the page is
 * read, the answer streams, and where one side fits the chat comes back to the front.
 */
const AGENT = {
  open: 600,
  opened: 1000,
  ask: 1300,
  allow: 2700,
  click: 2860,
  clicked: 3200,
  type: 3360,
  typed: 3900,
  read: 4000,
  readDone: 4300,
  answer: 4400,
  answerEnd: 5100,
  chat: 5200,
} as const;

const TRAILS_ORIGIN = `https://${DEMO.trailsHost}`;
const AGENT_ANSWER = words(DEMO.trailsAnswer);
const CHAT_LINKS = { mode: 'chat', hosts: new Set<string>() } as const;

function pageText(did: BrowserDid, url: string): string {
  const part = { kind: 'items', from: 1, to: 2, total: 2, cut: false } as const;
  return formatPageText({ did, changed: [], url, title: DEMO.trailsTitle, loading: false, part, lines: [] });
}

interface AgentStep {
  at: number;
  end: number;
  tool: BrowserToolName;
  input: object;
  output: string;
  action: AgentAction;
}

const AGENT_STEPS: readonly AgentStep[] = [
  {
    at: AGENT.open,
    end: AGENT.opened,
    tool: 'browser_open',
    input: { url: TRAILS_ORIGIN },
    output: pageText({ kind: 'opened', url: TRAILS_ORIGIN }, TRAILS_ORIGIN),
    action: { verb: 'open', target: DEMO.trailsHost },
  },
  {
    at: AGENT.ask,
    end: AGENT.clicked,
    tool: 'browser_click',
    input: { ref: 'e2' },
    output: pageText({ kind: 'clicked', ref: 2, role: 'link', name: DEMO.trailsLink }, TRAILS_ORIGIN),
    action: { verb: 'click', target: DEMO.trailsLink },
  },
  {
    at: AGENT.type,
    end: AGENT.typed,
    tool: 'browser_type',
    input: { ref: 'e4', text: DEMO.trailsFind },
    output: pageText(
      {
        kind: 'typed',
        chars: DEMO.trailsFind.length,
        ref: 4,
        role: 'searchbox',
        name: DEMO.trailsField,
        pressed: null,
      },
      TRAILS_ORIGIN,
    ),
    action: { verb: 'type', target: DEMO.trailsField },
  },
  {
    at: AGENT.read,
    end: AGENT.readDone,
    tool: 'browser_read',
    input: {},
    output: formatReadText({
      url: TRAILS_ORIGIN,
      title: DEMO.trailsTitle,
      part: { kind: 'chars', start: 0, end: 1, total: 1, cut: false },
      body: DEMO.trailsTitle,
    }),
    action: { verb: 'read', target: null },
  },
];

const AGENT_ASK: BrowserInteraction = {
  id: 'whats-new-agent-ask',
  kind: 'browser',
  toolCallId: 'whats-new-agent-click',
  ask: 'act',
  origin: TRAILS_ORIGIN,
  action: `Click "${DEMO.trailsLink}"`,
  exact: null,
  openedAt: SINCE,
};
const ONE_ASK = { index: 1, count: 1 } as const;

/** The agent tab's state at `time`: its last step, which runs until its end. */
function agentLiveAt(time: number): AgentLive {
  const asking = time >= AGENT.ask && time < AGENT.click;
  const last = AGENT_STEPS.filter((step) => time >= step.at && !(asking && step.at === AGENT.ask)).at(-1);
  const busy = last !== undefined && time < last.end;
  return {
    state: 'driving',
    action: last?.action ?? null,
    busy,
    outcome: busy ? null : 'done',
    blocked: null,
    nudge: 0,
    crash: 0,
  };
}

/** The example site: a list of trails, and the status page its link opens, which its field filters. */
function TrailsPage({ time }: { time: number }): ReactElement {
  const typed = DEMO.trailsFind.slice(0, Math.ceil(part(time, AGENT.type, AGENT.typed) * DEMO.trailsFind.length));
  const status = time >= AGENT.clicked;
  const found = DEMO.trails.filter((trail) => typed === '' || trail.name.toLowerCase().startsWith(typed));
  return (
    <div className={styles.site}>
      <div className={styles.siteHead}>
        <span className={styles.siteName}>
          <TreePine size={14} strokeWidth={1.75} aria-hidden="true" />
          {DEMO.trailsSite}
        </span>
        <Press down={pressedAt(time, AGENT.click)}>
          <span
            className={styles.siteLink}
            data-here={status ? '' : undefined}
            data-hit={time >= AGENT.click && !status ? '' : undefined}
          >
            {DEMO.trailsLink}
          </span>
        </Press>
      </div>
      {status ? (
        <>
          <span className={styles.siteField} data-hit={time >= AGENT.type && time < AGENT.read ? '' : undefined}>
            <Search size={12} strokeWidth={1.75} aria-hidden="true" />
            {typed === '' ? <span className={styles.siteHint}>{DEMO.trailsField}</span> : typed}
            {time >= AGENT.type && time < AGENT.read ? <span className={styles.caret} /> : null}
          </span>
          <ul className={styles.siteRows}>
            {found.map((trail) => (
              <li key={trail.name} className={styles.siteRow}>
                <span>{trail.name}</span>
                <Badge size="sm" dot tone={trail.open ? 'success' : 'neutral'}>
                  {trail.open ? DEMO.trailOpen : DEMO.trailClosed}
                </Badge>
              </li>
            ))}
          </ul>
        </>
      ) : (
        <>
          <span className={styles.hills} />
          <span className={styles.siteTitle}>{DEMO.trailsTitle}</span>
        </>
      )}
    </div>
  );
}

/**
 * Chat with the agent's tab beside it: it opens a page, asks before its first click, and after Allow clicks, types,
 * reads and answers. Where one of the two fits, the side that acts is in front.
 */
function AgentBrowser({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const composer = useRef<HTMLTextAreaElement | null>(null);
  const open = time >= AGENT.open;
  const asking = time >= AGENT.ask && time < AGENT.click;
  const front = open && !asking && time < AGENT.chat;
  const shown = Math.ceil(part(time, AGENT.answer, AGENT.answerEnd) * AGENT_ANSWER.length);
  const streaming = time >= AGENT.answer && time < AGENT.answerEnd;
  return (
    <div className={styles.fit}>
      <motion.div
        className={`${styles.stretch} ${styles.window} ${styles.agent}`}
        inert
        initial={false}
        animate={{ '--open': open ? 1 : 0, '--front': front ? 1 : 0 }}
        transition={still ? INSTANT : motionX.spring.glide}
      >
        <div className={styles.chat}>
          <div className={styles.thread}>
            <Message role="user" variant="chat">
              <MessageText text={DEMO.trailsAsk} />
            </Message>
            {open ? (
              <RowLookContext.Provider value="flush">
                <div className={styles.steps}>
                  {AGENT_STEPS.filter((step) => time >= step.at).map((step) => {
                    const id = BROWSER_TOOL_PREFIX + step.tool;
                    const entry = toolAt(time, step.at, step.end, id, step.input, step.output);
                    const browser = browserCallOf(entry);
                    return browser === null ? null : (
                      <BrowserRow
                        key={entry.id}
                        entry={entry}
                        browser={browser}
                        live={time < step.end}
                        refusal={null}
                        notAllowed={false}
                        asking={asking && step.at === AGENT.ask}
                        allowed={undefined}
                        denied={undefined}
                        temp={null}
                        last={false}
                      />
                    );
                  })}
                </div>
              </RowLookContext.Provider>
            ) : null}
            <PressIn down={pressedAt(time, AGENT.allow)} className={styles.ask}>
              <InteractionPresence>
                {asking ? (
                  <BrowserAskCard
                    key="ask"
                    interaction={AGENT_ASK}
                    position={ONE_ASK}
                    composerRef={composer}
                    onAnswer={DONE}
                  />
                ) : null}
              </InteractionPresence>
            </PressIn>
            {time >= AGENT.answer ? (
              <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
                <ChatMarkdown text={AGENT_ANSWER.slice(0, shown).join('')} streaming={streaming} links={CHAT_LINKS} />
              </Message>
            ) : null}
          </div>
        </div>
        <div className={styles.pane}>
          {open ? (
            <div className={styles.paneSurface}>
              <PeekBar locked back={false} address={<AgentAddress url={TRAILS_ORIGIN} local={false} locked />} />
              <AgentBar
                view={asking ? 'asking' : 'driving'}
                live={agentLiveAt(time)}
                nudge={0}
                onTakeOver={NOOP}
                onHandBack={NOOP}
                onStop={NOOP}
              />
              {time >= AGENT.opened ? <TrailsPage time={time} /> : null}
            </div>
          ) : null}
        </div>
      </motion.div>
    </div>
  );
}

/** ms: the key is pressed, Fill is pressed, 1Password approves, Sign in is pressed, and the next page is open. */
const SIGN_IN = {
  key: 900,
  sheet: 1060,
  fill: 2700,
  waiting: 2860,
  filled: 3500,
  submit: 4500,
  signedIn: 5000,
} as const;

const HARBOR_ORIGIN = `https://${DEMO.harborHost}`;
const HARBOR_FORM: PeekForm = {
  frame: 'main',
  origin: HARBOR_ORIGIN,
  host: DEMO.harborHost,
  kind: 'login',
  top: true,
  getForm: false,
};
const HARBOR_LOGIN: PeekLogin = {
  id: 'harbor',
  title: DEMO.harborTitle,
  username: DEMO.harborUser,
  vault: DEMO.harborVault,
  methods: { password: true, otp: false, passkey: false },
  origins: [HARBOR_ORIGIN],
  missing: false,
};
const HARBOR_MATCH: PeekMatch = { enabled: true, logins: [HARBOR_LOGIN] };
const DOTS = '•'.repeat(12);

/** The sign-in page as Peek knows it at `time`. */
function harborAt(time: number): PeekSnapshot {
  const at = { title: DEMO.harborTitle, host: DEMO.harborHost };
  const flow: PeekFlow | null =
    time >= SIGN_IN.signedIn
      ? { phase: 'signed-in', ...at }
      : time >= SIGN_IN.filled
        ? { phase: 'filled', ...at, until: 0 }
        : null;
  return {
    guest: 1,
    mainOrigin: HARBOR_ORIGIN,
    fillable: true,
    forms: time >= SIGN_IN.signedIn ? [] : [HARBOR_FORM],
    flow,
    passkey: null,
    typed: null,
  };
}

/** The example site's sign-in page, then the page after it. */
function HarborPage({ time }: { time: number }): ReactElement {
  if (time >= SIGN_IN.signedIn) {
    return (
      <div className={styles.harbor}>
        <span className={styles.harborDone}>
          <DrawnCheck size={28} />
          <span className={styles.siteTitle}>{DEMO.harborWelcome}</span>
        </span>
      </div>
    );
  }
  const filled = time >= SIGN_IN.filled;
  return (
    <div className={styles.harbor}>
      <div className={styles.harborForm}>
        <span className={styles.harborName}>
          <Anchor size={16} strokeWidth={1.75} aria-hidden="true" />
          {DEMO.harborSignIn}
        </span>
        <span className={styles.siteField}>
          {filled ? DEMO.harborUser : <span className={styles.siteHint}>{DEMO.harborEmail}</span>}
        </span>
        <span className={styles.siteField}>
          {filled ? DOTS : <span className={styles.siteHint}>{DEMO.harborPassword}</span>}
        </span>
        <Press down={pressedAt(time, SIGN_IN.submit)}>
          <span className={styles.siteButton}>{DEMO.harborSubmit}</span>
        </Press>
      </div>
    </div>
  );
}

/**
 * A sign-in page in Peek: the key in the address pill opens 1Password's sheet under the toolbar, Fill fills the two
 * fields, and the page signs in.
 */
function OnePasswordFill({ time }: { time: number }): ReactElement {
  const page = harborAt(time);
  const key = keyButtonModel(page, HARBOR_MATCH);
  const phase = time < SIGN_IN.sheet || time >= SIGN_IN.filled ? null : time < SIGN_IN.waiting ? 'asking' : 'waiting';
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.signIn}`} inert>
        <PeekBar
          locked={false}
          back={time >= SIGN_IN.signedIn}
          address={
            <PageAddress
              url={time >= SIGN_IN.signedIn ? HARBOR_ORIGIN : `${HARBOR_ORIGIN}/sign-in`}
              local={false}
              mac
              keyShown={key.visible}
              signInKey={
                key.visible ? (
                  <Press down={pressedAt(time, SIGN_IN.key)}>
                    <PeekKey
                      model={key}
                      picker={pickerModel(page, HARBOR_MATCH)}
                      open={false}
                      onOpenChange={NOOP}
                      onPress={NOOP}
                      onPick={NOOP}
                      mac
                      search={null}
                      query=""
                      onSearchAll={NOOP}
                      onQuery={NOOP}
                      onPickFound={NOOP}
                      onOpenOnePassword={NOOP}
                      onRemove={NOOP}
                      signUp={null}
                      onMake={NOOP}
                      closeFocus={NO_FOCUS}
                    />
                  </Press>
                ) : null
              }
              onEdit={NOOP}
            />
          }
        />
        <PressIn down={pressedAt(time, SIGN_IN.fill)} className={`${peekStyles.below} ${styles.sheet}`}>
          <PeekSheet
            model={phase === null ? null : sheetModel(page, HARBOR_LOGIN, HARBOR_FORM, phase, null, 'mac')}
            shown={phase ?? ''}
            live={phase === 'waiting'}
            onPrimary={NOOP}
            onCancel={NOOP}
          />
          <PeekNotice model={noticeModel(page)} onAction={NOOP} onClose={NOOP} />
          <HarborPage time={time} />
        </PressIn>
      </div>
    </div>
  );
}

/**
 * ms: Start is pressed, the engine starts, the two devices connect, the model's card comes in, Install is pressed, and
 * the download runs and ends.
 */
const ENGINE_START = {
  press: 1000,
  starting: 1160,
  connected: 2300,
  models: 2500,
  install: 3300,
  download: 3460,
  downloaded: 5300,
  ready: 5500,
} as const;

const ENGINE_OFF: ConnectProblem = {
  tone: 'warning',
  ...engineOffWords('engine-stopped', DEMO.hostName),
  start: ENGINE.host.startAction['engine-stopped'],
};

function modelAt(time: number): CatalogBuildItem {
  const here = time >= ENGINE_START.ready;
  return {
    ...DEMO.model.build,
    installed: here,
    present: here,
    heldBy: null,
    blockedByForeignDir: false,
    blocker: null,
    localRevision: null,
    localAssetsRepo: null,
    localAssetsRevision: null,
    located: null,
    listed: true,
  };
}

const DOWNLOAD: ActiveJob = {
  id: 'whats-new-download',
  kind: 'install',
  committing: false,
  cancelling: false,
  connection: 0,
  source: 'server',
  blocker: null,
};

function downloadAt(time: number, build: CatalogBuildItem): CatalogDownloadProps {
  const running = time >= ENGINE_START.download && time < ENGINE_START.ready;
  return {
    on: DEMO.hostName,
    item: build,
    updateAvailable: false,
    settling: false,
    updateSettling: false,
    job: running ? { ...DOWNLOAD, committing: time >= ENGINE_START.downloaded } : undefined,
    refused: false,
    refusedSentence: undefined,
    onInstall: DONE,
    onCleanup: DONE,
    onConfirmStarted: NOOP,
    onPlanUpdate: NEVER,
    onUpdateRefused: NOOP,
    onUpdateInPlace: DONE,
    onPlanLocate: NEVER,
    onLocate: DONE,
    onRecheck: NOOP,
    onReplaceLocated: DONE,
    onDone: NOOP,
    onError: NOOP,
    onCancelled: NOOP,
    onCancel: NOOP,
  };
}

/**
 * The Mac Studio's engine is off: Start engine and connect starts it, the host's line says it is connected, and a model
 * downloads to it from this device's Models page.
 */
function RemoteEngine({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const connected = time >= ENGINE_START.connected;
  const starting = time >= ENGINE_START.starting && !connected;
  const line = connected
    ? DEMO.connectedEngine
    : fill(DEMO.engineState, { state: engineOffState(starting ? 'engine-starting' : 'engine-stopped') });
  const build = modelAt(time);
  const totalBytes = build.sizeGb * 1e9;
  const models = time >= ENGINE_START.models;
  return (
    <div className={styles.fit}>
      <motion.div
        className={`${styles.stretch} ${styles.engine}`}
        inert
        initial={false}
        animate={{ '--open': models ? 1 : 0 }}
        transition={still ? INSTANT : motionX.spring.glide}
      >
        <div className={styles.host}>
          <ConnectorList label={DEMO.savedHosts}>
            <ConnectorRow
              name={DEMO.hostName}
              mark={<Monitor size={18} strokeWidth={1.75} />}
              line={{ text: line, tone: 'quiet' }}
              actionKey="dot"
              action={<LiveDot tone={connected ? 'success' : 'warning'} pulse={starting} size={6} label={line} />}
              detailsId="whats-new-host"
              open={false}
            />
          </ConnectorList>
          <AnimatePresence initial={false}>
            {connected ? null : (
              <motion.div
                key="off"
                className={styles.offClip}
                initial={{ height: 0, opacity: 0 }}
                animate={{ height: 'auto', opacity: 1 }}
                exit={{ height: 0, opacity: 0 }}
                transition={still ? INSTANT : motionX.spring.expand}
              >
                <div className={styles.off}>
                  <HostEngineProblem problem={ENGINE_OFF} host={DEMO.hostName} starting={starting} />
                  <Press down={pressedAt(time, ENGINE_START.press)}>
                    <Button type="button" variant="primary" size="sm" loading={starting}>
                      {ENGINE_OFF.start}
                    </Button>
                  </Press>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
        {models ? <p className={styles.where}>{fill(DEMO.installsTo, { host: DEMO.hostName })}</p> : null}
        <div className={styles.models}>
          {models ? (
            <PressIn down={pressedAt(time, ENGINE_START.install)} className={styles.model}>
              <CatalogCardView
                entry={{ label: DEMO.model.label, description: DEMO.model.description, builds: [build] }}
                chosen={build.slug}
                onChoose={NOOP}
                downloads={[downloadAt(time, build)]}
                progress={{
                  ...INITIAL_PROGRESS,
                  phase: 'running',
                  totalBytes,
                  receivedBytes: totalBytes * part(time, ENGINE_START.download, ENGINE_START.downloaded),
                }}
                starting={[]}
                onStart={NOOP}
                host={undefined}
              />
            </PressIn>
          ) : null}
        </div>
      </motion.div>
    </div>
  );
}

/** A highlight with no demo: one icon on the stage. */
export function IconTile(): ReactElement {
  return (
    <div className={styles.iconTile}>
      <Sparkles size={24} strokeWidth={1.75} aria-hidden="true" />
    </div>
  );
}

/** The demo of a highlight, as a function of the loop time; a still icon tile when it has none. */
export function demoFor(key: DemoKey | undefined): ReactNode | ((time: number) => ReactNode) {
  switch (key) {
    case 'agent-browser':
      return (time: number) => <AgentBrowser time={time} />;
    case 'onepassword-fill':
      return (time: number) => <OnePasswordFill time={time} />;
    case 'remote-engine':
      return (time: number) => <RemoteEngine time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'agent-browser':
      // The whole answer is there, and the tab is still in front where one side fits.
      return 5150;
    case 'onepassword-fill':
      return 4200;
    case 'remote-engine':
      return 4700;
    case undefined:
      return undefined;
  }
}
