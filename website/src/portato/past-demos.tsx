import { ChatMarkdown } from '@dashboard/components/arc-x/chat-markdown/chat-markdown';
import { CodePanel } from '@dashboard/components/arc-x/code-panel/code-panel';
import { ConnectorList, ConnectorRow } from '@dashboard/components/arc-x/connector-list/connector-list';
import { DrawnCheck } from '@dashboard/components/arc-x/drawn-check/drawn-check';
import { InteractionPresence } from '@dashboard/components/arc-x/interaction-card/interaction-card';
import { LiveDot } from '@dashboard/components/arc-x/live-dot/live-dot';
import { LoadCard } from '@dashboard/components/arc-x/load-card/load-card';
import { Message } from '@dashboard/components/arc-x/message/message';
import { ModelBadge } from '@dashboard/components/arc-x/model-badge/model-badge';
import { motionX } from '@dashboard/components/arc-x/motion/motion';
import { useStaticMotion } from '@dashboard/components/arc-x/motion/use-static-motion';
import { RouteLine } from '@dashboard/components/arc-x/route-line/route-line';
import { RowLookContext } from '@dashboard/components/arc-x/row-look';
import { ServerChips } from '@dashboard/components/arc-x/server-chip/server-chip';
import { SourceList, type SourceItem } from '@dashboard/components/arc-x/source-list/source-list';
import { StatTile } from '@dashboard/components/arc-x/stat-tile/stat-tile';
import { SwapText } from '@dashboard/components/arc-x/swap-text/swap-text';
import { Badge } from '@dashboard/components/arc/badge/badge';
import { Button } from '@dashboard/components/arc/button/button';
import {
  ExpandingButtonGroup,
  type ExpandingButtonGroupItem,
} from '@dashboard/components/arc/expanding-button-group/expanding-button-group';
import { motionTokens } from '@dashboard/components/arc/motion-tokens';
import { WebRow } from '@dashboard/components/chat-thread';
import { MessageText } from '@dashboard/components/command-text';
import { INITIAL_PROGRESS } from '@dashboard/components/download-progress';
import { HostEngineProblem } from '@dashboard/components/host-engine-problem';
import { BrowserRow } from '@dashboard/components/tool-rows';
import {
  type BrowserDid,
  formatPageText as formatBrowserPageText,
  formatReadText,
} from '@dashboard/lib/browser-result-text';
import { browserCallOf } from '@dashboard/lib/browser-tools';
import { CHAT, fill } from '@dashboard/lib/chat-strings';
import type { BrowserInteraction } from '@dashboard/lib/chat-types';
import { codeLabel } from '@dashboard/lib/code-lang';
import { ENGINE } from '@dashboard/lib/engine-strings';
import { keyButtonModel, noticeModel, pickerModel, sheetModel } from '@dashboard/lib/peek-signin-view';
import type { PeekFlow, PeekForm, PeekLogin, PeekMatch, PeekSnapshot } from '@dashboard/lib/peek-types';
import { CLOUDFLARE_PATH_TEXT, cloudflareRowView, type CloudflareState } from '@dashboard/lib/remote';
import { type ConnectProblem, engineOffState, engineOffWords } from '@dashboard/lib/remote-engine';
import type { CatalogBuildItem } from '@dashboard/lib/types';
import type { LocalServer } from '@dashboard/lib/web-address';
import { formatPageText, formatSearchText } from '@dashboard/lib/web-result-text';
import { WEB } from '@dashboard/lib/web-strings';
import { WEB_FETCH_TOOL, WEB_SEARCH_TOOL, webCallOf } from '@dashboard/lib/web-tools';
import type { AgentAction, AgentLive } from '@dashboard/lib/web-view';
import { WHATS_NEW } from '@dashboard/lib/whats-new-strings';
import { BrowserAskCard } from '@dashboard/pages/chat/browser-ask';
import { StatusBadge } from '@dashboard/pages/engine/process-section';
import { CatalogCardView } from '@dashboard/pages/models/catalog';
import type { ActiveJob, CatalogDownloadProps } from '@dashboard/pages/models/use-model-downloads';
import {
  CloudflareActionButton,
  CloudflareSection,
  cloudflareSectionTitle,
} from '@dashboard/pages/settings/remote-cloudflare';
import { AgentBar } from '@dashboard/shell/agent-bar';
import hostStyles from '@dashboard/shell/host-switcher.module.css';
import { PeekKey } from '@dashboard/shell/peek-key';
import { PeekNotice } from '@dashboard/shell/peek-notice';
import { PeekSheet } from '@dashboard/shell/peek-sheet';
import peekStyles from '@dashboard/shell/peek-signin.module.css';
import { AgentAddress, PageAddress, PeekNav } from '@dashboard/shell/peek-toolbar';
import { REMOTE_PAIR_POSTER, REMOTE_SWITCH_POSTER, RemotePair, RemoteSwitch } from '@dashboard/shell/remote-demo';
import paneStyles from '@dashboard/shell/web-pane.module.css';
import {
  INSTANT,
  NOOP,
  PressIn,
  type ToolEntry,
  part,
  pressedAt,
  toolAt,
  words,
} from '@dashboard/shell/whats-new-demos';
import app from '@dashboard/shell/whats-new-demos.module.css';
import {
  Anchor,
  AppWindow,
  ArrowUp,
  Compass,
  Globe,
  Laptop,
  Link as LinkIcon,
  Mail,
  Monitor,
  PanelRight,
  Search,
  Server,
  ShieldCheck,
  TreePine,
} from 'lucide-react';
import { AnimatePresence, animate, motion, useMotionValue, useTransform } from 'motion/react';
import { useCallback, useEffect, useRef, type ReactElement, type ReactNode } from 'react';

import { BROWSER_TOOL_PREFIX, type BrowserToolName } from '../../../packages/dashboard/src/chat/browser/args';
import type { PastDemoKey } from '../data/changelog-history';
import { PAST_DEMO } from './past-demo-strings';
import styles from './past-demos.module.css';

/*
 * The demos of past What's new highlights, and the two Peek demos of the landing page's `#more` section. The app ships
 * only its newest version's demos (packages/dashboard/ui/src/shell/whats-new-demos.tsx); these moved here as they
 * were, still drawn from the app's own components. The Remote scenes stay in the app (shell/remote-demo.tsx), which
 * Settings › Remote also plays.
 */

const DEMO = PAST_DEMO;
/** The app's demo frame, with this file's variants (`data-fill`, `data-compact`, `data-tight`). */
const PANEL = `${app.panel} ${styles.panel}`;

/** Any fixed instant: the load card's clock counts from it. */
const SINCE = 1_767_225_600_000;
/** `formatBytes` counts in 1024s, as the app's own load card does. */
const GB = 1024 ** 3;

/** The load card of the first message, as the engine reports it: the weights, then the GPU kernels, then ready. */
function WarmStart({ time }: { time: number }): ReactElement {
  const timeRef = useRef(time);
  timeRef.current = time;
  const now = useCallback(() => SINCE + timeRef.current, []);
  if (time >= 5200) {
    return (
      <div className={PANEL}>
        <div className={styles.readyRow}>
          <ModelBadge name="Inkling-2-Mini" showLogo />
          <Badge tone="success" dot size="sm">
            {DEMO.ready}
          </Badge>
        </div>
      </div>
    );
  }
  const kernels = time >= 1800;
  const steps = 50;
  const done = kernels ? Math.min(steps, Math.round(((time - 1800) / 3200) * steps)) : 0;
  return (
    <div className={PANEL} data-fill="">
      <LoadCard
        modelId="Inkling-2-Mini"
        variant="loading"
        since={SINCE}
        now={now}
        sizeBytes={Math.round(18.7 * GB)}
        progress={kernels ? { phase: 'kernels', stepsDone: done, steps } : { phase: 'weights', stepsDone: 0, steps: 0 }}
      />
    </div>
  );
}

type EnginePhase = 'running' | 'stopping' | 'stopped' | 'starting';

function enginePhase(time: number): EnginePhase {
  if (time < 1600) return 'running';
  if (time < 2600) return 'stopping';
  if (time < 4200) return 'stopped';
  if (time < 5200) return 'starting';
  return 'running';
}

/** The Engine page's header with its Start and Stop button. */
function EngineControl({ time }: { time: number }): ReactElement {
  const phase = enginePhase(time);
  const stopped = phase === 'stopped' || phase === 'starting';
  return (
    <div className={PANEL}>
      <div className={styles.engineHead}>
        <div className={styles.engineTitle}>
          <span className={styles.engineName}>{DEMO.engineTitle}</span>
          <StatusBadge status={phase === 'starting' ? 'starting' : stopped ? 'stopped' : 'running'} />
        </div>
        <Button
          tabIndex={-1}
          size="sm"
          variant={stopped ? 'primary' : 'secondary'}
          loading={phase === 'stopping' || phase === 'starting'}
        >
          {phase === 'stopping'
            ? DEMO.stopping
            : phase === 'starting'
              ? DEMO.starting
              : stopped
                ? DEMO.start
                : DEMO.stop}
        </Button>
      </div>
      <p className={styles.engineDescription}>{DEMO.engineDescription}</p>
      <div className={styles.engineRows} data-stopped={stopped || undefined}>
        <span className={styles.bar} />
        <span className={styles.bar} data-short="" />
      </div>
    </div>
  );
}

const MODELS: ReadonlyArray<{ name: string; size: string }> = [
  { name: 'Qwen3.8-27B', size: '18.6 GB' },
  { name: 'Inkling-2-Mini', size: '18.7 GB' },
  { name: 'Gemma-4-12B', size: '8.6 GB' },
];

/** The recommended models: Inkling-2-Mini moves to the top and takes the badge. */
function RecommendedModel({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const moved = time >= 1600;
  const order = moved ? [MODELS[1]!, MODELS[0]!, MODELS[2]!] : MODELS;
  return (
    <div className={PANEL}>
      <span className={styles.listHead}>{DEMO.models}</span>
      <ul className={styles.list}>
        {order.map((model, index) => (
          <motion.li
            key={model.name}
            layout={!still}
            transition={motionX.spring.travel}
            className={styles.row}
            data-first={index === 0 || undefined}
          >
            <ModelBadge name={model.name} showLogo />
            <span className={styles.rowEnd}>
              {index === 0 ? (
                <Badge tone="info" size="sm">
                  {DEMO.recommended}
                </Badge>
              ) : null}
              <span className={styles.size}>{model.size}</span>
            </span>
          </motion.li>
        ))}
      </ul>
    </div>
  );
}

/** Keyless Web Search: selecting DuckDuckGo turns on search and direct page reads right away. */
function WebSearchDuckDuckGo({ time }: { time: number }): ReactElement {
  const active = time >= 1600;
  return (
    <div className={PANEL} data-compact="">
      <div className={styles.panelHead}>
        <span className={styles.panelTitle}>
          <Globe size={14} strokeWidth={1.75} aria-hidden="true" />
          <span>{DEMO.webSearch}</span>
        </span>
        <Badge tone={active ? 'success' : 'neutral'} dot={active} size="sm">
          {active ? DEMO.on : DEMO.off}
        </Badge>
      </div>
      <ul className={styles.list}>
        <li className={styles.row} data-first={active || undefined}>
          <span className={styles.providerName}>{DEMO.duckDuckGo}</span>
          <span className={styles.rowEnd}>
            {active ? (
              <Badge tone="success" size="sm">
                {DEMO.ready}
              </Badge>
            ) : (
              <span className={styles.size}>{DEMO.noKeyNeeded}</span>
            )}
          </span>
        </li>
        <li className={styles.row}>
          <span className={styles.providerName}>{DEMO.brave}</span>
          <span className={styles.size}>{DEMO.apiKey}</span>
        </li>
        <li className={styles.row}>
          <span className={styles.providerName}>{DEMO.firecrawl}</span>
          <span className={styles.size}>{DEMO.apiKey}</span>
        </li>
      </ul>
      <p className={styles.demoNote} data-visible={active || undefined}>
        {DEMO.searchAndPages}
      </p>
    </div>
  );
}

/** Gmail route and draft confirmation: mail travels straight between device and Google, and only you can send. */
function GmailRoute({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const draftReady = time >= 2000;
  return (
    <div className={PANEL}>
      <div className={styles.routeBlock}>
        <RouteLine
          from={{ icon: <Laptop size={14} strokeWidth={1.75} />, label: WHATS_NEW.demo.thisMac }}
          to={{ icon: <Mail size={14} strokeWidth={1.75} />, label: DEMO.google }}
        />
        <p className={styles.routeNote}>{DEMO.deviceToGoogle}</p>
      </div>
      <motion.div
        className={styles.draftRow}
        initial={false}
        animate={draftReady ? { opacity: 1, y: 0 } : { opacity: 0, y: still ? 0 : 4 }}
        transition={
          still ? { duration: 0 } : { duration: motionTokens.duration.standard, ease: [...motionTokens.ease.enter] }
        }
        aria-hidden={!draftReady || undefined}
      >
        <div className={styles.draftInfo}>
          <Badge tone="info" size="sm">
            {DEMO.draftReady}
          </Badge>
          <span className={styles.draftMeta}>{DEMO.onlyYouSend}</span>
        </div>
        <Button tabIndex={-1} size="sm" variant="primary">
          {DEMO.send}
        </Button>
      </motion.div>
    </div>
  );
}

/** Qwen4-35B-A3B as the recommended default in the model list, highlighting its vision, 1M context and fast draft capabilities. */
function Qwen4Model({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const selected = time >= 1600;
  return (
    <div className={PANEL} data-tight="">
      <span className={styles.listHead}>{DEMO.models}</span>
      <ul className={styles.list}>
        <li className={styles.modelItem} data-first={selected || undefined}>
          <div className={styles.modelHead}>
            <ModelBadge name="Qwen4-35B-A3B" showLogo />
            <Badge tone="info" size="sm">
              {DEMO.recommended}
            </Badge>
          </div>
          <motion.div
            className={styles.pillsWrap}
            initial={false}
            animate={selected ? { height: 'auto', opacity: 1 } : { height: 0, opacity: 0 }}
            transition={still ? { duration: 0 } : motionX.spring.expand}
          >
            <div className={styles.pills}>
              <Badge tone="neutral" outline size="sm">
                {DEMO.vision}
              </Badge>
              <Badge tone="neutral" outline size="sm">
                {DEMO.context1m}
              </Badge>
              <Badge tone="neutral" outline size="sm">
                {DEMO.fastDraft}
              </Badge>
            </div>
          </motion.div>
        </li>
        <li className={styles.row}>
          <ModelBadge name="Inkling-2-Mini" showLogo />
          <span className={styles.size}>18.7 GB</span>
        </li>
      </ul>
    </div>
  );
}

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

type PeekKind = 'web' | 'local' | 'preview';

/** px the pane's surface travels as it comes in, as the real pane's does. */
const SLIDE = 24;

function KindIcon({ kind }: { kind: PeekKind }): ReactElement {
  const props = { size: 12, strokeWidth: 1.75, 'aria-hidden': true } as const;
  if (kind === 'local') return <Server {...props} />;
  if (kind === 'preview') return <AppWindow {...props} />;
  return <Globe {...props} />;
}

/**
 * A small window: the chat column, and Peek beside it with one tab. The pane opens as the real one does: its width on
 * the glide spring, its surface 24 px in and faded in on the smooth spring. Inert, so nothing in it can be reached.
 */
function PeekWindow({
  open,
  kind,
  title,
  chat,
  page,
}: {
  open: boolean;
  kind: PeekKind;
  title: string;
  chat: ReactNode;
  page: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  const reveal = useMotionValue(open ? 1 : 0);
  const width = useTransform(reveal, (value) => `calc(var(--pane) * ${value})`);
  useEffect(() => {
    if (still) {
      reveal.jump(open ? 1 : 0);
      return;
    }
    const controls = open
      ? animate(reveal, 1, motionX.spring.glide)
      : animate(reveal, 0, { duration: motionTokens.duration.standard, ease: motionTokens.ease.standard });
    return () => controls.stop();
  }, [open, still, reveal]);
  const surface = open
    ? {
        x: 0,
        opacity: 1,
        transition: still
          ? { duration: motionTokens.duration.fast, ease: motionTokens.ease.enter }
          : motionTokens.spring.smooth,
      }
    : {
        x: still ? 0 : SLIDE,
        opacity: 0,
        transition: { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard },
      };
  return (
    <div className={PANEL} data-window="" inert>
      <div className={styles.chat}>
        <div className={styles.chatBody}>{chat}</div>
      </div>
      <motion.div className={styles.pane} style={{ width }}>
        <motion.div className={styles.paneSurface} initial={false} animate={surface}>
          <div className={styles.paneTabs}>
            <span className={styles.paneTab}>
              <span className={styles.paneTabIcon}>
                <KindIcon kind={kind} />
              </span>
              <span className={styles.paneTabTitle}>{title}</span>
              {kind === 'local' ? <span className={styles.statusDot} /> : null}
            </span>
          </div>
          <div className={styles.page} data-kind={kind}>
            {page}
          </div>
        </motion.div>
      </motion.div>
    </div>
  );
}

const LINK_ITEMS: readonly ExpandingButtonGroupItem[] = [
  { id: 'peek', label: WEB.peek, icon: <PanelRight /> },
  { id: 'browser', label: WEB.browserFallback, icon: <Compass /> },
  { id: 'copy', label: WEB.copy, icon: <LinkIcon /> },
];

/** The link bar, as it rises over a hovered link and fades once a choice is made. */
const LINK_BAR = {
  before: { opacity: 0, y: 4, transition: INSTANT },
  shown: { opacity: 1, y: 0, transition: { duration: motionTokens.duration.fast, ease: motionTokens.ease.enter } },
  after: {
    opacity: 0,
    y: 0,
    transition: { duration: motionTokens.duration.instant, ease: motionTokens.ease.standard },
  },
} as const;

/** A docs link (a GitHub link gets its hover card instead): its link bar shows, Peek is pressed, and the page opens beside the chat. */
function PeekLinks({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const bar = time < 900 ? 'before' : time < 1900 ? 'shown' : 'after';
  return (
    <PeekWindow
      open={time >= 1900}
      kind="web"
      title={DEMO.docsTab}
      chat={
        <>
          <p className={styles.userBubble}>{DEMO.docsAsk}</p>
          <p className={styles.chatText}>{DEMO.docsAnswer}</p>
          <div className={styles.linkLine}>
            <span className={styles.chatLink}>{DEMO.docsLink}</span>
            {/* Mounted only while it shows: a still's HTML holds no hidden part (the site's mock check). */}
            <AnimatePresence initial={false}>
              {bar === 'shown' && (
                <motion.div
                  key="bar"
                  className={styles.linkBar}
                  initial={still ? false : LINK_BAR.before}
                  animate={LINK_BAR.shown}
                  exit={LINK_BAR.after}
                >
                  <span className={styles.linkHost}>{DEMO.docsHost}</span>
                  <span className={styles.linkRule} aria-hidden="true" />
                  <motion.div
                    className={styles.linkPress}
                    initial={false}
                    animate={{ '--press': pressedAt(time, 1700) ? 0.97 : 1 }}
                    transition={still ? INSTANT : motionTokens.spring.snappy}
                  >
                    <ExpandingButtonGroup
                      className={styles.linkGroup}
                      label={WEB.linkActions}
                      size="sm"
                      items={LINK_ITEMS}
                      defaultExpanded="peek"
                    />
                  </motion.div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </>
      }
      page={
        <div className={styles.prPage} aria-hidden="true">
          <span className={styles.skelTitle} />
          <span className={styles.skelLine} />
          <span className={styles.skelLine} data-width="long" />
          <span className={styles.skelLine} />
          <span className={styles.skelLine} data-width="short" />
        </div>
      }
    />
  );
}

const DEV_SERVERS: readonly LocalServer[] = [{ url: 'http://localhost:5173/', label: 'localhost:5173' }];

/** The dev server's chip opens its page; a prompt sent beside it turns the hero green on the next hot update. */
function PeekDevServer({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const ask = DEMO.heroAsk;
  const typing = time >= 2400 && time < 3600;
  const typed = typing ? ask.slice(0, Math.min(ask.length, Math.ceil(((time - 2400) / 800) * ask.length))) : '';
  const sent = time >= 3600;
  const green = time >= 4200;
  const toast = time >= 4200 && time < 5600;
  const rise = still ? 0 : motionX.reveal.rise;
  const fade = still ? INSTANT : { duration: motionTokens.duration.standard, ease: motionTokens.ease.enter };
  return (
    <PeekWindow
      open={time >= 1200}
      kind="local"
      title="localhost:5173"
      chat={
        <>
          <p className={styles.chatText}>{DEMO.serverUp}</p>
          <div className={styles.toolRow}>
            <span className={styles.toolText}>
              <span className={styles.toolName}>{DEMO.ran}</span> vp dev
            </span>
            <Press down={pressedAt(time, 1000)}>
              <ServerChips servers={DEV_SERVERS} />
            </Press>
          </div>
          <motion.p
            className={styles.userBubble}
            initial={false}
            animate={sent ? { opacity: 1, y: 0 } : { opacity: 0, y: rise }}
            transition={fade}
          >
            {ask}
          </motion.p>
          <div className={styles.composer}>
            <span className={styles.composerText} data-empty={typed === '' || undefined}>
              {typed === '' ? CHAT.placeholderReply : typed}
              {typing ? <span className={styles.caret} /> : null}
            </span>
            <Press down={pressedAt(time, 3440)}>
              <span className={styles.send} data-dim={typed === '' || undefined}>
                <ArrowUp size={12} strokeWidth={2} aria-hidden="true" />
              </span>
            </Press>
          </div>
        </>
      }
      page={
        <div className={styles.site} aria-hidden="true">
          <div className={styles.siteNav}>
            <span className={styles.siteLogo} />
            <span className={styles.siteLinks}>
              <span />
              <span />
              <span />
            </span>
          </div>
          <div className={styles.hero}>
            <HeroLayer />
            <motion.div
              className={styles.heroFade}
              initial={false}
              animate={{ opacity: green ? 1 : 0 }}
              transition={
                still ? INSTANT : { duration: motionTokens.duration.considered, ease: motionTokens.ease.standard }
              }
            >
              <HeroLayer green />
            </motion.div>
          </div>
          <div className={styles.siteCards}>
            <span />
            <span />
          </div>
          <motion.span
            className={styles.toast}
            initial={false}
            animate={toast ? { opacity: 1, y: 0 } : { opacity: 0, y: rise }}
            transition={fade}
          >
            <span className={styles.statusDot} />
            {DEMO.hotUpdated}
          </motion.span>
        </div>
      }
    />
  );
}

function HeroLayer({ green = false }: { green?: boolean }): ReactElement {
  return (
    <div className={styles.heroLayer} data-tone={green ? 'green' : undefined}>
      <span className={styles.heroHead} />
      <span className={styles.heroSub} />
      <span className={styles.heroButton} />
    </div>
  );
}

/** Its first two lines sit beside the corner's buttons, so they stay short enough to fit there whole. */
const GAME_CODE = ['<html>', '<body>', '<canvas></canvas>', '<script>', '  hop(); hop();', '</script>'].join('\n');

/** The square's lift, px: two hops on a parabola, the second at its top on the poster frame. */
function hopLift(time: number): number {
  const length = 600;
  const height = 26;
  for (const start of [2100, 3100]) {
    const p = (time - start) / length;
    if (p > 0 && p < 1) return 4 * height * p * (1 - p);
  }
  return 0;
}

/** An html block's Preview runs the page in a Peek tab: a small game whose square hops. */
function CodePreview({ time }: { time: number }): ReactElement {
  return (
    <PeekWindow
      open={time >= 1400}
      kind="preview"
      title={DEMO.gameTitle}
      chat={
        <>
          <p className={styles.chatText}>{DEMO.gameAnswer}</p>
          <CodePanel
            code={GAME_CODE}
            label={codeLabel('html')}
            language="html"
            wrap
            actions={
              <Press down={pressedAt(time, 1200)}>
                <Button tabIndex={-1} variant="ghost" size="sm">
                  <AppWindow size={16} strokeWidth={1.75} aria-hidden="true" />
                  {WEB.preview.button}
                </Button>
              </Press>
            }
          />
        </>
      }
      page={
        <div className={styles.sky} aria-hidden="true">
          <span className={styles.square} style={{ translate: `0 ${-hopLift(time)}px` }} />
        </div>
      }
    />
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
    <div className={app.fit}>
      <div className={`${styles.canvas} ${styles.cloudflare}`} inert>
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
    <div className={app.fit}>
      <div className={`${styles.canvas} ${styles.speed}`} inert>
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
const WEB_TURN = {
  search: 900,
  searched: 1700,
  read: 2200,
  readDone: 2900,
  answer: 3400,
  answerEnd: 4300,
  done: 4600,
} as const;
const SEARCH_TEXT = formatSearchText(
  'duckduckgo',
  DEMO.webSources.map((source) => ({
    title: source.title,
    url: `https://${source.host}/`,
    date: null,
    snippet: source.title,
  })),
);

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
  const search = toolAt(
    time,
    WEB_TURN.search,
    WEB_TURN.searched,
    WEB_SEARCH_TOOL,
    { query: DEMO.webQuery },
    SEARCH_TEXT,
  );
  const read = toolAt(
    time,
    WEB_TURN.read,
    WEB_TURN.readDone,
    WEB_FETCH_TOOL,
    { url: DEMO.webPage },
    formatPageText('direct', { url: DEMO.webPage, title: DEMO.webSources[0].title, part: null, text: DEMO.webAnswer }),
  );
  const shown =
    time < WEB_TURN.answer
      ? 0
      : Math.min(
          ANSWER.length,
          Math.ceil(((time - WEB_TURN.answer) / (WEB_TURN.answerEnd - WEB_TURN.answer)) * ANSWER.length),
        );
  const streaming = time >= WEB_TURN.answer && time < WEB_TURN.done;
  return (
    <div className={app.fit}>
      <div className={`${styles.canvas} ${styles.work}`} inert>
        <div className={app.thread}>
          <Message role="user" variant="chat">
            <MessageText text={DEMO.webAsk} />
          </Message>
          {time >= WEB_TURN.search ? (
            <RowLookContext.Provider value="flush">
              <div className={app.steps}>
                <WebCallRow entry={search} live={time < WEB_TURN.searched} />
                {time >= WEB_TURN.read ? <WebCallRow entry={read} live={time < WEB_TURN.readDone} /> : null}
              </div>
            </RowLookContext.Provider>
          ) : null}
          {time >= WEB_TURN.answer ? (
            <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
              <ChatMarkdown text={ANSWER.slice(0, shown).join('')} streaming={streaming} links={WORK_LINKS} />
            </Message>
          ) : null}
          {time >= WEB_TURN.done ? <SourceList sources={SOURCES} label={CHAT.sourcesFound} /> : null}
        </div>
      </div>
    </div>
  );
}

/* The 0.0.33 demos. */

const DONE = (): Promise<void> => Promise.resolve();
const NEVER = (): Promise<never> => new Promise(() => {});
const NO_FOCUS = (): null => null;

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
  return formatBrowserPageText({ did, changed: [], url, title: DEMO.trailsTitle, loading: false, part, lines: [] });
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
    <div className={styles.trailsSite}>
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
            {time >= AGENT.type && time < AGENT.read ? <span className={styles.fieldCaret} /> : null}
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
    <div className={app.fit}>
      <motion.div
        className={`${app.stretch} ${app.window} ${styles.agentCanvas}`}
        inert
        initial={false}
        animate={{ '--open': open ? 1 : 0, '--front': front ? 1 : 0 }}
        transition={still ? INSTANT : motionX.spring.glide}
      >
        <div className={styles.agentChat}>
          <div className={`${app.thread} ${styles.agentThread}`}>
            <Message role="user" variant="chat">
              <MessageText text={DEMO.trailsAsk} />
            </Message>
            {open ? (
              <RowLookContext.Provider value="flush">
                <div className={app.steps}>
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
            <PressIn down={pressedAt(time, AGENT.allow)} className={styles.agentAsk}>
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
        <div className={styles.agentPane}>
          {open ? (
            <div className={styles.agentPaneSurface}>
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
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.signInCanvas}`} inert>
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
        <PressIn down={pressedAt(time, SIGN_IN.fill)} className={`${peekStyles.below} ${styles.signInSheet}`}>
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
  ...engineOffWords('engine-stopped', WHATS_NEW.demo.hostName),
  start: ENGINE.host.startAction['engine-stopped'],
};

function modelAt(time: number): CatalogBuildItem {
  const here = time >= ENGINE_START.ready;
  return {
    ...DEMO.engineModel.build,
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
    on: WHATS_NEW.demo.hostName,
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
    <div className={app.fit}>
      <motion.div
        className={`${app.stretch} ${styles.engineCanvas}`}
        inert
        initial={false}
        animate={{ '--open': models ? 1 : 0 }}
        transition={still ? INSTANT : motionX.spring.glide}
      >
        <div className={styles.engineHost}>
          <ConnectorList label={WHATS_NEW.demo.savedHosts}>
            <ConnectorRow
              name={WHATS_NEW.demo.hostName}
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
                  <HostEngineProblem problem={ENGINE_OFF} host={WHATS_NEW.demo.hostName} starting={starting} />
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
        {models ? <p className={styles.where}>{fill(DEMO.installsTo, { host: WHATS_NEW.demo.hostName })}</p> : null}
        <div className={styles.models}>
          {models ? (
            <PressIn down={pressedAt(time, ENGINE_START.install)} className={styles.engineModel}>
              <CatalogCardView
                entry={{ label: DEMO.engineModel.label, description: DEMO.engineModel.description, builds: [build] }}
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

/** A past demo, as a function of the loop time. */
export function pastDemoFor(key: PastDemoKey): (time: number) => ReactNode {
  switch (key) {
    case 'warm-start':
      return (time: number) => <WarmStart time={time} />;
    case 'engine-control':
      return (time: number) => <EngineControl time={time} />;
    case 'recommended-model':
      return (time: number) => <RecommendedModel time={time} />;
    case 'web-search-duckduckgo':
      return (time: number) => <WebSearchDuckDuckGo time={time} />;
    case 'gmail-route':
      return (time: number) => <GmailRoute time={time} />;
    case 'qwen4-model':
      return (time: number) => <Qwen4Model time={time} />;
    case 'peek-dev-server':
      return (time: number) => <PeekDevServer time={time} />;
    case 'code-preview':
      return (time: number) => <CodePreview time={time} />;
    case 'peek-links':
      return (time: number) => <PeekLinks time={time} />;
    case 'remote-pair':
      return (time: number) => <RemotePair time={time} />;
    case 'remote-switch':
      return (time: number) => <RemoteSwitch time={time} />;
    case 'remote-cloudflare':
      return (time: number) => <RemoteCloudflare time={time} />;
    case 'qwen4-speed':
      return (time: number) => <Qwen4Speed time={time} />;
    case 'work-web':
      return (time: number) => <WorkWeb time={time} />;
    case 'agent-browser':
      return (time: number) => <AgentBrowser time={time} />;
    case 'onepassword-fill':
      return (time: number) => <OnePasswordFill time={time} />;
    case 'remote-engine':
      return (time: number) => <RemoteEngine time={time} />;
  }
}

/** The still frame of each past demo under reduced motion: the moment that shows the change. */
export function pastPosterFor(key: PastDemoKey): number {
  switch (key) {
    case 'warm-start':
      return 3600;
    case 'engine-control':
      return 3000;
    case 'recommended-model':
      return 4000;
    case 'web-search-duckduckgo':
      return 3800;
    case 'gmail-route':
      return 3800;
    case 'qwen4-model':
      return 4000;
    case 'peek-dev-server':
      return 4600;
    case 'code-preview':
      return 3400;
    case 'peek-links':
      return 3600;
    case 'remote-pair':
      return REMOTE_PAIR_POSTER;
    case 'remote-switch':
      return REMOTE_SWITCH_POSTER;
    case 'remote-cloudflare':
      return 5600;
    case 'qwen4-speed':
      return 4000;
    case 'work-web':
      return 5800;
    case 'agent-browser':
      // The whole answer is there, and the tab is still in front where one side fits.
      return 5150;
    case 'onepassword-fill':
      return 4200;
    case 'remote-engine':
      return 4700;
  }
}
