// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { Monitor, ShieldCheck, Sparkles } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { ChatMarkdown } from '../components/arc-x/chat-markdown/chat-markdown';
import { Message } from '../components/arc-x/message/message';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { RowLookContext } from '../components/arc-x/row-look';
import { SourceList, type SourceItem } from '../components/arc-x/source-list/source-list';
import { StatTile } from '../components/arc-x/stat-tile/stat-tile';
import { SwapText } from '../components/arc-x/swap-text/swap-text';
import { motionTokens } from '../components/arc/motion-tokens';
import { WebRow } from '../components/chat-thread';
import { MessageText } from '../components/command-text';
import type { DemoKey } from '../lib/changelog';
import { CHAT } from '../lib/chat-strings';
import { CLOUDFLARE_PATH_TEXT, cloudflareRowView, type CloudflareState } from '../lib/remote';
import type { TranscriptEntry } from '../lib/types';
import { formatPageText, formatSearchText } from '../lib/web-result-text';
import { WEB_FETCH_TOOL, WEB_SEARCH_TOOL, webCallOf } from '../lib/web-tools';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { CloudflareActionButton, CloudflareSection, cloudflareSectionTitle } from '../pages/settings/remote-cloudflare';
import hostStyles from './host-switcher.module.css';
import styles from './whats-new-demos.module.css';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

const NOOP = (): void => {};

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

/** ms: Set up is pressed, the browser approval is open, the relay deploys, it is ready, and the laptop connects. */
const CLOUDFLARE = { press: 900, browser: 1100, deploy: 2300, ready: 3600, laptop: 4700 } as const;

const NOT_SET_UP: CloudflareState = {
  status: 'not-set-up',
  setUp: false,
  progress: null,
  hostName: null,
  accountName: null,
  auth: null,
  oauthAvailable: true,
  limitResetsAt: null,
  error: null,
  tokenTemplateUrl: '',
  accounts: [],
};

/** The host's Cloudflare state at `time`, as the desktop reports it (progress 0.5 while it deploys). */
function cloudflareAt(time: number): CloudflareState {
  if (time < CLOUDFLARE.browser) return NOT_SET_UP;
  if (time < CLOUDFLARE.deploy) return { ...NOT_SET_UP, status: 'browser' };
  if (time < CLOUDFLARE.ready) return { ...NOT_SET_UP, status: 'deploying', progress: 0.5, auth: 'oauth' };
  return { ...NOT_SET_UP, status: 'ready', setUp: true, hostName: DEMO.relayHost, auth: 'oauth' };
}

/**
 * Cloudflare: the Mac Studio's Settings › Remote row goes from Set up through the browser approval and the deploy to
 * Ready, then the laptop's saved host row says it reaches the Mac Studio through Cloudflare.
 */
function RemoteCloudflare({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const state = cloudflareAt(time);
  const view = cloudflareRowView(state, 'mac');
  return (
    <div className={styles.fit}>
      <div className={styles.cloudflare} inert>
        <CloudflareSection
          title={cloudflareSectionTitle('mac')}
          view={view}
          ready={state.status === 'ready'}
          primary={
            view.action === null ? null : (
              <Press down={pressedAt(time, CLOUDFLARE.press)}>
                <CloudflareActionButton action={view.action} pending={null} copy="idle" onAction={NOOP} />
              </Press>
            )
          }
          open={false}
          detailsId="whats-new-cloudflare"
          onToggle={NOOP}
        />
        <AnimatePresence initial={false}>
          {time >= CLOUDFLARE.laptop ? (
            <motion.div
              key="laptop"
              className={styles.laptop}
              initial={{ opacity: 0, y: still ? 0 : 16 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, transition: still ? INSTANT : { duration: motionTokens.duration.fast } }}
              transition={still ? INSTANT : motionTokens.spring.smooth}
            >
              <div className={hostStyles.hostRow}>
                <Monitor size={15} strokeWidth={1.75} className={hostStyles.rowIcon} aria-hidden="true" />
                <span className={hostStyles.rowText}>
                  <span className={hostStyles.rowName}>{DEMO.savedHostName}</span>
                  <span className={hostStyles.rowSub}>{CLOUDFLARE_PATH_TEXT}</span>
                </span>
              </div>
              <span className={styles.state}>
                <ShieldCheck size={12} strokeWidth={1.75} aria-hidden="true" />
                {DEMO.encrypted}
              </span>
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
    </div>
  );
}

/** ms: the speed counts from the old release's to the new one's. */
const SPEED = { from: 1600, to: 3200, before: 74, after: 175 } as const;
/** The spark takes a sample every 160 ms and keeps the last 12; it stops sampling once the count ends. */
const SPARK_STEP = 160;
const SPARK_POINTS = 12;

function speedAt(time: number): number {
  if (time < SPEED.from) return SPEED.before;
  if (time >= SPEED.to) return SPEED.after;
  const p = (time - SPEED.from) / (SPEED.to - SPEED.from);
  return Math.round(SPEED.before + (SPEED.after - SPEED.before) * (1 - (1 - p) ** 3));
}

function sparkAt(time: number): number[] {
  const last = Math.floor(Math.min(time, SPEED.to) / SPARK_STEP);
  const out: number[] = [];
  for (let i = last - SPARK_POINTS + 1; i <= last; i += 1) out.push(speedAt(i * SPARK_STEP));
  return out;
}

/** Writing speed on the Overview's tile: 74 tok/s on 0.0.31, then it counts to 175 on 0.0.32 and the spark rises. */
function Qwen4Speed({ time }: { time: number }): ReactElement {
  return (
    <div className={styles.fit}>
      <div className={styles.speed} inert>
        <StatTile
          label={DEMO.writingSpeed}
          value={String(speedAt(time))}
          unit={DEMO.speedUnit}
          countUp={false}
          spark={{ data: sparkAt(time), label: DEMO.speedSpark }}
          hint={DEMO.speedModel}
          footer={
            <span className={styles.version}>
              <SwapText text={time < SPEED.from ? DEMO.speedBefore : DEMO.speedAfter} />
            </span>
          }
        />
      </div>
    </div>
  );
}

/** ms: the search runs and ends, the page is read, the answer streams, and the turn ends with its sources. */
const WEB = {
  search: 900,
  searched: 1700,
  read: 2200,
  readDone: 2900,
  answer: 3400,
  answerEnd: 4300,
  done: 4600,
} as const;
/** Any fixed instant: the rows' times count from it. */
const SINCE = 1_767_225_600_000;

const SEARCH_TEXT = formatSearchText(
  'duckduckgo',
  DEMO.webSources.map((source) => ({
    title: source.title,
    url: `https://${source.host}/`,
    date: null,
    snippet: source.title,
  })),
);

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

function toolAt(time: number, at: number, end: number, name: string, input: object, output: string): ToolEntry {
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

/** A web call's row, as the thread draws it. */
function WebCallRow({ entry, live }: { entry: ToolEntry; live: boolean }): ReactElement | null {
  const web = webCallOf(entry);
  if (web === null) return null;
  return (
    <WebRow
      entry={entry}
      call={web.call}
      result={web.result}
      live={live}
      refusal={null}
      notAllowed={false}
      asking={false}
    />
  );
}

/** The words of a text, each with the white space after it. */
function words(text: string): string[] {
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

const ANSWER = words(DEMO.webAnswer);
const WORK_LINKS = { mode: 'work' } as const;
/** The sources row's chips; plain text, as the demo links nowhere. */
const SOURCES: readonly SourceItem[] = DEMO.webSources.map((source) => ({
  url: source.host,
  host: source.host,
  title: source.title,
}));

/** A Work thread: the agent searches the web with DuckDuckGo, reads a page, answers, and lists the pages it used. */
function WorkWeb({ time }: { time: number }): ReactElement {
  const search = toolAt(time, WEB.search, WEB.searched, WEB_SEARCH_TOOL, { query: DEMO.webQuery }, SEARCH_TEXT);
  const read = toolAt(
    time,
    WEB.read,
    WEB.readDone,
    WEB_FETCH_TOOL,
    { url: DEMO.webPage },
    formatPageText('direct', { url: DEMO.webPage, title: DEMO.webSources[0].title, part: null, text: DEMO.webAnswer }),
  );
  const shown =
    time < WEB.answer
      ? 0
      : Math.min(ANSWER.length, Math.ceil(((time - WEB.answer) / (WEB.answerEnd - WEB.answer)) * ANSWER.length));
  const streaming = time >= WEB.answer && time < WEB.done;
  return (
    <div className={styles.fit}>
      <div className={styles.work} inert>
        <div className={styles.thread}>
          <Message role="user" variant="chat">
            <MessageText text={DEMO.webAsk} />
          </Message>
          {time >= WEB.search ? (
            <RowLookContext.Provider value="flush">
              <div className={styles.steps}>
                <WebCallRow entry={search} live={time < WEB.searched} />
                {time >= WEB.read ? <WebCallRow entry={read} live={time < WEB.readDone} /> : null}
              </div>
            </RowLookContext.Provider>
          ) : null}
          {time >= WEB.answer ? (
            <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
              <ChatMarkdown text={ANSWER.slice(0, shown).join('')} streaming={streaming} links={WORK_LINKS} />
            </Message>
          ) : null}
          {time >= WEB.done ? <SourceList sources={SOURCES} label={CHAT.sourcesFound} /> : null}
        </div>
      </div>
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
    case 'remote-cloudflare':
      return (time: number) => <RemoteCloudflare time={time} />;
    case 'qwen4-speed':
      return (time: number) => <Qwen4Speed time={time} />;
    case 'work-web':
      return (time: number) => <WorkWeb time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'remote-cloudflare':
      return 5600;
    case 'qwen4-speed':
      return 4000;
    case 'work-web':
      return 5800;
    case undefined:
      return undefined;
  }
}
