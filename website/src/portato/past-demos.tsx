import {
  type AttachmentChipItem,
  AttachmentStrip,
} from '@dashboard/components/arc-x/attachment-strip/attachment-strip';
import { ChatMarkdown } from '@dashboard/components/arc-x/chat-markdown/chat-markdown';
import { CodeField } from '@dashboard/components/arc-x/code-field/code-field';
import { CodePanel } from '@dashboard/components/arc-x/code-panel/code-panel';
import { CompactField } from '@dashboard/components/arc-x/compact-field/compact-field';
import { Composer, type ComposerNotice } from '@dashboard/components/arc-x/composer/composer';
import { ConnectorList, ConnectorRow } from '@dashboard/components/arc-x/connector-list/connector-list';
import { type DataColumn, DataTable } from '@dashboard/components/arc-x/data-table/data-table';
import { DrawnCheck } from '@dashboard/components/arc-x/drawn-check/drawn-check';
import { InteractionCard, InteractionPresence } from '@dashboard/components/arc-x/interaction-card/interaction-card';
import { LiveDot } from '@dashboard/components/arc-x/live-dot/live-dot';
import { LiveLabel } from '@dashboard/components/arc-x/live-label/live-label';
import { LoadCard } from '@dashboard/components/arc-x/load-card/load-card';
import { Message } from '@dashboard/components/arc-x/message/message';
import { ModelBadge } from '@dashboard/components/arc-x/model-badge/model-badge';
import { ModelLogo, parseModelDisplay } from '@dashboard/components/arc-x/model-badge/model-logos';
import { type ModelBaseOption, ModelPicker } from '@dashboard/components/arc-x/model-picker/model-picker';
import pickerStyles from '@dashboard/components/arc-x/model-picker/model-picker.module.css';
import { MorphLoader } from '@dashboard/components/arc-x/morph-loader/morph-loader';
import { motionX } from '@dashboard/components/arc-x/motion/motion';
import { useStaticMotion } from '@dashboard/components/arc-x/motion/use-static-motion';
import pictureStyles from '@dashboard/components/arc-x/picture-strip/picture-strip.module.css';
import { RouteLine } from '@dashboard/components/arc-x/route-line/route-line';
import { RowLookContext } from '@dashboard/components/arc-x/row-look';
import { ServerChips } from '@dashboard/components/arc-x/server-chip/server-chip';
import { SourceLink } from '@dashboard/components/arc-x/source-link/source-link';
import { SourceList, type SourceItem } from '@dashboard/components/arc-x/source-list/source-list';
import type { HighlightSpanEntry } from '@dashboard/components/arc-x/span-highlighter/span-highlighter';
import { StageSwap } from '@dashboard/components/arc-x/stage-swap/stage-swap';
import { StatGroup, StatTile } from '@dashboard/components/arc-x/stat-tile/stat-tile';
import { SwapCell } from '@dashboard/components/arc-x/swap-cell/swap-cell';
import { SwapText } from '@dashboard/components/arc-x/swap-text/swap-text';
import { Badge } from '@dashboard/components/arc/badge/badge';
import { Button } from '@dashboard/components/arc/button/button';
import dialogStyles from '@dashboard/components/arc/dialog/dialog.module.css';
import {
  ExpandingButtonGroup,
  type ExpandingButtonGroupItem,
} from '@dashboard/components/arc/expanding-button-group/expanding-button-group';
import { Input } from '@dashboard/components/arc/input/input';
import { motionTokens } from '@dashboard/components/arc/motion-tokens';
import SegmentedControl from '@dashboard/components/arc/segmented-control/segmented-control';
import { Select } from '@dashboard/components/arc/select/select';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@dashboard/components/arc/tabs/tabs';
import { WebRow } from '@dashboard/components/chat-thread';
import { MessageText } from '@dashboard/components/command-text';
import { INITIAL_PROGRESS } from '@dashboard/components/download-progress';
import { HostEngineProblem } from '@dashboard/components/host-engine-problem';
import { BrowserRow, PicturesBelowContext } from '@dashboard/components/tool-rows';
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
import {
  formatBytes,
  formatBytesParts,
  formatCount,
  formatCountNoun,
  formatPercent,
  formatRate,
} from '@dashboard/lib/format';
import { imageModelLicense, modelTitle, tookText } from '@dashboard/lib/images/families';
import { IMAGES } from '@dashboard/lib/images/strings';
import type { ImageJob, ImageTask } from '@dashboard/lib/images/types';
import { keyButtonModel, noticeModel, pickerModel, sheetModel } from '@dashboard/lib/peek-signin-view';
import type { PeekFlow, PeekForm, PeekLogin, PeekMatch, PeekSnapshot } from '@dashboard/lib/peek-types';
import { CLOUDFLARE_PATH_TEXT, cloudflareRowView, type CloudflareState, codeCells } from '@dashboard/lib/remote';
import { type ConnectProblem, engineOffState, engineOffWords } from '@dashboard/lib/remote-engine';
import { SKILLS } from '@dashboard/lib/skills-strings';
import type { PlannedSkill, SkillListItem } from '@dashboard/lib/skills-types';
import {
  type ClefAnswer,
  DEFAULT_DECISION_POLICY,
  fieldAccentColor,
  type MediaAttachment,
  type SystemOneMode,
} from '@dashboard/lib/system-one';
import type { CatalogBuildItem } from '@dashboard/lib/types';
import type { LocalServer } from '@dashboard/lib/web-address';
import { formatPageText, formatSearchText } from '@dashboard/lib/web-result-text';
import { WEB } from '@dashboard/lib/web-strings';
import { WEB_FETCH_TOOL, WEB_SEARCH_TOOL, webCallOf } from '@dashboard/lib/web-tools';
import type { AgentAction, AgentLive } from '@dashboard/lib/web-view';
import { WHATS_NEW } from '@dashboard/lib/whats-new-strings';
import { type CacheLabel, CacheNameCell, StateBadge } from '@dashboard/pages/cache/caches-table';
import cacheStyles from '@dashboard/pages/cache/caches-table.module.css';
import { BrowserAskCard } from '@dashboard/pages/chat/browser-ask';
import { ModeSwitch } from '@dashboard/pages/chat/thread-bar';
import { Exact } from '@dashboard/pages/chat/work/permission';
import { StatusBadge } from '@dashboard/pages/engine/process-section';
import { Coast } from '@dashboard/pages/images/art';
import { bytesText } from '@dashboard/pages/images/bytes';
import composerStyles from '@dashboard/pages/images/composer.module.css';
import { DrawingCanvas } from '@dashboard/pages/images/drawing-canvas';
import { LicenseNotice } from '@dashboard/pages/images/license-notice';
import cardStyles from '@dashboard/pages/images/models-drawer.module.css';
import { PartsBar } from '@dashboard/pages/images/parts-bar';
import viewStyles from '@dashboard/pages/images/picture-view.module.css';
import { DonePill, RunPill } from '@dashboard/pages/images/run-pill';
import { VersionRow } from '@dashboard/pages/images/versions';
import versionStyles from '@dashboard/pages/images/versions.module.css';
import { CatalogCardView } from '@dashboard/pages/models/catalog';
import type { ActiveJob, CatalogDownloadProps } from '@dashboard/pages/models/use-model-downloads';
import { PlannedSkillCard, PlanSummary } from '@dashboard/pages/settings/install-skill-dialog';
import {
  CloudflareActionButton,
  CloudflareSection,
  cloudflareSectionTitle,
} from '@dashboard/pages/settings/remote-cloudflare';
import { PinCodes, ScopeBadge, scopeLabel } from '@dashboard/pages/settings/remote-pairing';
import remoteStyles from '@dashboard/pages/settings/remote.module.css';
import settingsStyles from '@dashboard/pages/settings/settings.module.css';
import { SkillRow } from '@dashboard/pages/settings/skills-section';
import skillStyles from '@dashboard/pages/settings/skills.module.css';
import { AnswerList, type AnswerRow } from '@dashboard/pages/system-one/answer-pane';
import { systemOneModelBases } from '@dashboard/pages/system-one/model-options';
import { SourcePane } from '@dashboard/pages/system-one/source-pane';
import s1Styles from '@dashboard/pages/system-one/system-one.module.css';
import { AgentBar } from '@dashboard/shell/agent-bar';
import hostStyles from '@dashboard/shell/host-switcher.module.css';
import { PageSection } from '@dashboard/shell/page';
import { PeekKey } from '@dashboard/shell/peek-key';
import { PeekNotice } from '@dashboard/shell/peek-notice';
import { PeekSheet } from '@dashboard/shell/peek-sheet';
import peekStyles from '@dashboard/shell/peek-signin.module.css';
import { AgentAddress, PageAddress, PeekNav } from '@dashboard/shell/peek-toolbar';
import { REMOTE_PAIR_POSTER, REMOTE_SWITCH_POSTER, RemotePair, RemoteSwitch } from '@dashboard/shell/remote-demo';
import paneStyles from '@dashboard/shell/web-pane.module.css';
import {
  DemoWorkRow,
  INSTANT,
  NOOP,
  PressIn,
  type ToolEntry,
  part,
  pressedAt,
  toolAt,
  typedAt,
  words,
} from '@dashboard/shell/whats-new-demos';
import app from '@dashboard/shell/whats-new-demos.module.css';
import {
  Anchor,
  AppWindow,
  ArrowUp,
  Check,
  Compass,
  Cpu,
  Download,
  Globe,
  Hammer,
  Images,
  Laptop,
  Link as LinkIcon,
  Lock,
  Mail,
  MessageCircle,
  Monitor,
  PanelRight,
  Play,
  Plus,
  Search,
  Server,
  ShieldCheck,
  Smartphone,
  Square,
  TreePine,
  X,
} from 'lucide-react';
import { AnimatePresence, animate, motion, useMotionValue, useTransform } from 'motion/react';
import { type CSSProperties, Fragment, useCallback, useEffect, useRef, type ReactElement, type ReactNode } from 'react';

import { BROWSER_TOOL_PREFIX, type BrowserToolName } from '../../../packages/dashboard/src/chat/browser/args';
import type { PastDemoKey } from '../data/changelog-history';
import { AppIcon } from './past-demo-icon';
import { cabin } from './past-demo-picture';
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

/**
 * ms: Install skill is pressed and the dialog opens, the repository is typed and checked, the review lists its skills
 * and scrolls to them, Install is pressed, and the dialog closes on the longer list.
 */
const SKILLS_AT = {
  press: 500,
  open: 660,
  type: 1000,
  typed: 1800,
  check: 2050,
  checking: 2210,
  review: 2900,
  scroll: 3450,
  scrolled: 3950,
  install: 4500,
  close: 4700,
} as const;

function skillItem(name: string, description: string): SkillListItem {
  return {
    name,
    description,
    scope: 'user',
    origin: 'github',
    path: `${DEMO.skillsTarget}/${name}`,
    managed: true,
    canRemove: true,
    modifiedLocally: false,
    userInvocable: true,
    disabled: false,
  };
}

const SKILL_HAVE = skillItem(DEMO.skillHave.name, DEMO.skillHave.description);

const PLANNED: readonly PlannedSkill[] = DEMO.skillsNew.map((skill) => {
  const files = skill.files.map(([path, bytes, isScript]) => ({ path, bytes, isScript }));
  return {
    name: skill.name,
    description: skill.description,
    userInvocable: true,
    files,
    totalBytes: files.reduce((sum, file) => sum + file.bytes, 0),
    hasScripts: files.some((file) => file.isScript),
    relDir: skill.name,
    conflict: false,
    conflictManaged: false,
  };
});

/** After the install: every skill by name, as the list sorts them. */
const SKILLS_AFTER: readonly SkillListItem[] = [
  SKILL_HAVE,
  ...DEMO.skillsNew.map((skill) => skillItem(skill.name, skill.description)),
].sort((a, b) => a.name.localeCompare(b.name));

const PLAN = { sourceLabel: DEMO.skillsRepo, resolvedSha: DEMO.skillsSha, targetDir: DEMO.skillsTarget };

/** The dialog fades in over its scrim and rises into place, as Arc's dialog does. */
const DIALOG_LAYER = { hidden: { opacity: 0 }, shown: { opacity: 1 } } as const;
const DIALOG = { hidden: { y: 8, scale: 0.96 }, shown: { y: 0, scale: 1 } } as const;

function DemoSkillRow({ skill }: { skill: SkillListItem }): ReactElement {
  return (
    <SkillRow
      skill={skill}
      managedKey={skill.name}
      scope="user"
      project={null}
      updating={false}
      forceConfirmOpen={false}
      needsForceConfirm={false}
      onOpenDetails={NOOP}
      onDirectUpdate={NOOP}
      onForceConfirmOpenChange={NOOP}
      onForceUpdate={() => new Promise(() => {})}
      onForceUpdateDone={NOOP}
      onRemoved={NOOP}
    />
  );
}

/** Settings › Coding › Skills: a repository's skills are checked, reviewed and installed. */
function WorkSkills({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const open = time >= SKILLS_AT.open && time < SKILLS_AT.close;
  const installed = time >= SKILLS_AT.close;
  const review = time >= SKILLS_AT.review;
  const planning = time >= SKILLS_AT.checking && !review;
  const typed = DEMO.skillsRepo.slice(
    0,
    Math.ceil(part(time, SKILLS_AT.type, SKILLS_AT.typed) * DEMO.skillsRepo.length),
  );
  const shown = installed ? SKILLS_AFTER : [SKILL_HAVE];
  const installLabel = fill(SKILLS.install.installMany, { n: PLANNED.length });

  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.skills}`} inert>
        <div className={styles.skillsPage}>
          <PageSection
            title={SKILLS.section.title}
            actions={
              <Press down={pressedAt(time, SKILLS_AT.press)}>
                <Button type="button" variant="primary" size="sm">
                  <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
                  {SKILLS.section.install}
                </Button>
              </Press>
            }
          >
            <div className={settingsStyles.group}>
              <ul className={`${skillStyles.list} ${styles.skillsList}`}>
                <AnimatePresence initial={false}>
                  {shown.map((skill) => (
                    <motion.div
                      key={skill.name}
                      className={styles.skillsRow}
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: 'auto', opacity: 1 }}
                      transition={still ? INSTANT : motionX.spring.expand}
                    >
                      <DemoSkillRow skill={skill} />
                    </motion.div>
                  ))}
                </AnimatePresence>
              </ul>
            </div>
          </PageSection>
        </div>

        {/* A frame that starts with the dialog open (a still) draws it open, with no entrance. */}
        <AnimatePresence initial={false}>
          {open ? (
            <motion.div
              key="dialog"
              className={styles.skillsLayer}
              variants={DIALOG_LAYER}
              initial="hidden"
              animate="shown"
              exit="hidden"
              transition={still ? INSTANT : { duration: motionTokens.duration.fast }}
            >
              <motion.div
                className={styles.skillsDialog}
                variants={DIALOG}
                transition={still ? INSTANT : motionTokens.spring.smooth}
              >
                <div className={dialogStyles.header}>
                  <p className={dialogStyles.title}>{review ? SKILLS.install.titleStep2 : SKILLS.install.titleStep1}</p>
                  <span className={dialogStyles.close}>
                    <X size={16} strokeWidth={1.75} aria-hidden="true" />
                  </span>
                </div>
                <div className={styles.skillsScroll}>
                  <div
                    className={`${dialogStyles.body} ${styles.skillsBody}`}
                    style={
                      {
                        '--scroll': review
                          ? part(time, SKILLS_AT.scroll, SKILLS_AT.scrolled)
                          : part(time, SKILLS_AT.checking, SKILLS_AT.checking + 240),
                      } as CSSProperties
                    }
                  >
                    {review ? (
                      <div className={skillStyles.dialogBody}>
                        <PlanSummary plan={PLAN} />
                        <p className={skillStyles.drawerNote}>{SKILLS.install.scriptsPreviewNote}</p>
                        <div className={skillStyles.selectBar}>
                          <span className={skillStyles.metaText}>
                            {fill(SKILLS.install.selectedCount, { selected: PLANNED.length, total: PLANNED.length })}
                          </span>
                          <Button type="button" variant="ghost" size="sm">
                            {SKILLS.install.clearSelection}
                          </Button>
                        </div>
                        <div className={skillStyles.previewList}>
                          {PLANNED.map((skill) => (
                            <PlannedSkillCard key={skill.name} skill={skill} checked disabled={false} onToggle={NOOP} />
                          ))}
                        </div>
                        <div className={skillStyles.dialogFooter}>
                          <Button type="button" variant="ghost">
                            {SKILLS.install.back}
                          </Button>
                          <div className={skillStyles.footerEnd}>
                            <Press down={pressedAt(time, SKILLS_AT.install)}>
                              <Button type="button" variant="primary">
                                {installLabel}
                              </Button>
                            </Press>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className={skillStyles.dialogBody}>
                        <Tabs value="git">
                          <TabsList aria-label={SKILLS.install.tabsLabel}>
                            <TabsTrigger value="git">{SKILLS.install.tabs.git}</TabsTrigger>
                            <TabsTrigger value="local">{SKILLS.install.tabs.local}</TabsTrigger>
                            <TabsTrigger value="marketplace">{SKILLS.install.tabs.marketplace}</TabsTrigger>
                          </TabsList>
                          <TabsContent value="git">
                            <div className={skillStyles.tabPanel}>
                              <Input
                                label={SKILLS.install.gitLabel}
                                placeholder={SKILLS.install.gitPlaceholder}
                                value={typed}
                                disabled={planning}
                                readOnly
                              />
                              <div className={skillStyles.dialogFooter}>
                                <div className={skillStyles.footerEnd}>
                                  <Press down={pressedAt(time, SKILLS_AT.check)}>
                                    <Button type="button" variant="primary" disabled={planning || typed === ''}>
                                      {SKILLS.install.inspectSource}
                                    </Button>
                                  </Press>
                                </div>
                              </div>
                            </div>
                          </TabsContent>
                        </Tabs>
                        {planning ? (
                          <div className={skillStyles.planningBar} role="status">
                            <span className={skillStyles.planningStatus}>
                              <MorphLoader status="loading" size={16} />
                              <LiveLabel active>{SKILLS.install.checkingLabel}</LiveLabel>
                            </span>
                            <Button type="button" variant="ghost" size="sm">
                              {SKILLS.install.cancelCheck}
                            </Button>
                          </div>
                        ) : null}
                      </div>
                    )}
                  </div>
                </div>
              </motion.div>
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
    </div>
  );
}

/** The span of `from` in `text`, as a run cites it. */
function spanOf(text: string, from: string): [number, number] {
  const at = text.indexOf(from);
  return [at, at + from.length];
}

/** ms: the run reads the invoice, its answers land with their spans, and a row is picked and linked to its words. */
const SOURCE_AT = {
  land: 2500,
  hover: 3500,
  select: 3700,
} as const;

const INVOICE_ROWS = DEMO.invoiceFields.map((field, index) => ({
  key: field.name,
  name: field.name,
  color: fieldAccentColor(index),
  typeLabel: field.type,
  answer: {
    value: field.value,
    confidence: field.confidence,
    span: spanOf(DEMO.invoiceText, field.from),
    ...('unit' in field ? { unit: field.unit } : {}),
  },
}));

const SELECTED = INVOICE_ROWS[1]!;

const INVOICE_SPANS: readonly HighlightSpanEntry[] = INVOICE_ROWS.map((row) => ({
  field: row.key,
  color: row.color,
  confidence: row.answer.confidence,
  spans: [row.answer.span],
}));

function answerRows(
  rows: ReadonlyArray<{ key: string; name: string; color: string; typeLabel: string; answer: unknown }>,
  landed: boolean,
  description: (index: number) => string,
): AnswerRow[] {
  return rows.map((row, index) => ({
    key: row.key,
    name: row.name,
    draftIndex: null,
    color: row.color,
    typeLabel: row.typeLabel,
    description: description(index),
    warnings: [],
    answer: landed ? row.answer : undefined,
    pending: !landed,
    failed: false,
    spec: null,
  }));
}

/** The list of fields or questions as System One's right pane holds it. */
function DemoAnswers(props: {
  mode: SystemOneMode;
  rows: readonly AnswerRow[];
  landKey: string;
  active: string | null;
  selected: string | null;
}): ReactElement {
  return (
    <section className={`${s1Styles.answerPane} ${styles.s1Answers}`}>
      <header className={s1Styles.paneHead}>
        <h2 className={s1Styles.paneTitle}>{props.mode === 'decide' ? 'Questions' : 'Fields'}</h2>
      </header>
      <div className={s1Styles.paneScroll} data-link-clip="">
        <AnswerList
          mode={props.mode}
          rows={props.rows}
          fields={[]}
          clefQuestions={[]}
          fieldWarnings={{}}
          clefWarnings={{}}
          onFieldsChange={NOOP}
          onClefQuestionsChange={NOOP}
          disabled={false}
          policy={DEFAULT_DECISION_POLICY}
          held={false}
          landKey={props.landKey}
          activeKey={props.active}
          selectedKey={props.selected}
          onHoverKey={NOOP}
          onSelectKey={NOOP}
          focusInvalidNonce={0}
          onAutoDetect={NOOP}
          canAutoDetect={false}
          autoDetecting={false}
          onSaveSpec={NOOP}
        />
      </div>
    </section>
  );
}

/** System One reads an invoice beside its fields, and a picked field links to the words it came from. */
function SystemOneSource({ time }: { time: number }): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const landed = time >= SOURCE_AT.land;
  const selected = time >= SOURCE_AT.select ? SELECTED.key : null;
  const active = time >= SOURCE_AT.hover ? SELECTED.key : null;
  const rows = answerRows(INVOICE_ROWS, landed, () => '');
  const front = landed && selected === null ? 1 : 0;

  return (
    <div className={app.fit}>
      <div ref={root} className={styles.linkRoot}>
        <div
          className={`${app.stretch} ${app.window} ${styles.s1} ${styles.s1Source}`}
          style={{ '--front': front } as CSSProperties}
          inert
        >
          <SourcePane
            mode="extract"
            supportsDecisionImages={false}
            text={DEMO.invoiceText}
            onTextChange={NOOP}
            attachments={[]}
            onAttachmentsChange={NOOP}
            onClear={NOOP}
            mediaResetKey={0}
            disabled={false}
            notice={null}
            options={null}
            evidence={landed ? { key: 'run', text: DEMO.invoiceText, entries: INVOICE_SPANS } : null}
            read={{ key: landed ? 'run' : 'scan', text: DEMO.invoiceText, media: [] }}
            activeField={active}
            onHoverField={NOOP}
            onSelectField={NOOP}
            onClearSelection={NOOP}
            examples={[]}
            onPickExample={NOOP}
            scanning={!landed}
            scrollRef={scroll}
          />
          <DemoAnswers
            mode="extract"
            rows={rows}
            landKey={landed ? 'run' : 'scan'}
            active={active}
            selected={selected}
          />
        </div>
        <SourceLink root={root} link={selected === null ? null : { key: selected, color: SELECTED.color }} />
      </div>
    </div>
  );
}

/** A photo of a crushed parcel, drawn. */
const PARCEL_SVG = `<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240" viewBox="0 0 320 240"><rect width="320" height="240" fill="#d9dde3"/><rect y="178" width="320" height="62" fill="#b9bfc8"/><path d="M70 92 L196 70 L262 96 L262 186 L136 206 L70 182 Z" fill="#b98a55"/><path d="M70 92 L196 70 L262 96 L136 118 Z" fill="#d2a26a"/><path d="M136 118 L262 96 L262 186 L136 206 Z" fill="#a8783f"/><path d="M136 118 L168 132 L150 150 L176 168 L136 206" fill="none" stroke="#7a5228" stroke-width="3" stroke-linejoin="round"/><path d="M196 70 L206 104 L226 98 L236 120 L262 112" fill="#8f6230"/><path d="M103 86 L229 64 L236 67 L110 89 Z" fill="#e8d3a8"/><path d="M98 102 L122 110 L120 196 L96 188 Z" fill="#c69a63"/></svg>`;

const PARCEL: MediaAttachment = {
  id: 'parcel',
  name: DEMO.claimImage,
  contentType: 'image/svg+xml',
  sizeBytes: 184_320,
  base64: '',
  dataUrl: `data:image/svg+xml,${encodeURIComponent(PARCEL_SVG)}`,
  rotation: 0,
  kind: 'image',
};

/** ms: the photo is added to the case, Run is pressed, Clef-2 reads the photo, and the answers land. */
const CLEF_AT = {
  attach: 700,
  run: 1500,
  read: 1660,
  land: 3500,
} as const;

const CLEF_MODEL = {
  id: 'clef-2',
  name: DEMO.clefModel,
  modelType: 'clef',
  format: 'gguf',
  variant: DEMO.clefVariant,
  supportsImages: true,
  contextWindow: 262_144,
  resident: true,
  path: '',
} as const;

const CLEF_ROWS = DEMO.claimQuestions.map((question, index) => ({
  key: question.name,
  name: question.name,
  color: fieldAccentColor(index),
  typeLabel: 'yes / no',
  answer: { type: 'noul', noul: question.yes } satisfies ClefAnswer,
}));

/** Decide with Clef-2: a case photo is read and its questions answered. */
function ClefDecide({ time }: { time: number }): ReactElement {
  const running = time >= CLEF_AT.read && time < CLEF_AT.land;
  const read = time >= CLEF_AT.read;
  const landed = time >= CLEF_AT.land;
  const media = time >= CLEF_AT.attach ? [PARCEL] : [];
  const rows = answerRows(CLEF_ROWS, landed, (index) => DEMO.claimQuestions[index]!.question).map((row) =>
    read ? row : { ...row, pending: false },
  );
  const scroll = useRef<HTMLDivElement>(null);
  const bases = systemOneModelBases([CLEF_MODEL], CLEF_MODEL.id, running);

  return (
    <div className={app.fit}>
      <div
        className={`${app.stretch} ${app.window} ${styles.s1} ${styles.clef}`}
        style={{ '--front': landed ? 1 : 0 } as CSSProperties}
        inert
      >
        <div className={styles.clefBar}>
          <SegmentedControl
            label="System One mode"
            options={[
              { value: 'extract', label: 'Extract' },
              { value: 'decide', label: 'Decide' },
            ]}
            value="decide"
            onValueChange={NOOP}
          />
          <span className={styles.clefActions}>
            <ModelPicker value={CLEF_MODEL.id} bases={bases} onValueChange={NOOP} working={running} />
            {running ? (
              <Button type="button" variant="danger" size="sm">
                <Square size={12} strokeWidth={2} aria-hidden="true" />
                Cancel
              </Button>
            ) : (
              <Press down={pressedAt(time, CLEF_AT.run)}>
                <Button type="button" variant="primary" size="sm">
                  <Play size={12} strokeWidth={2} aria-hidden="true" />
                  Run
                </Button>
              </Press>
            )}
          </span>
        </div>
        <div className={styles.clefPanes}>
          <SourcePane
            mode="decide"
            supportsDecisionImages
            text=""
            onTextChange={NOOP}
            attachments={media}
            onAttachmentsChange={NOOP}
            onClear={NOOP}
            mediaResetKey={0}
            disabled={false}
            notice={null}
            options={null}
            evidence={null}
            read={read ? { key: landed ? 'run' : 'scan', text: '', media } : null}
            activeField={null}
            onHoverField={NOOP}
            onSelectField={NOOP}
            onClearSelection={NOOP}
            examples={[]}
            onPickExample={NOOP}
            scanning={running}
            scrollRef={scroll}
          />
          <DemoAnswers mode="decide" rows={rows} landKey={landed ? 'run' : 'scan'} active={null} selected={null} />
        </div>
      </div>
    </div>
  );
}

/* The 0.0.35 demos. */

/** Words of the pairing that the app's own Remote demo still has. */
const PAIR = WHATS_NEW.demo;

/**
 * ms: the words are typed and sent, the picture forms in four steps, a change is typed and sent, and the picture forms
 * again as a new version.
 */
const PICTURE_AT = {
  type: 200,
  typed: 850,
  send: 950,
  draw: 1110,
  done: 2390,
  change: 2850,
  changed: 3250,
  resend: 3350,
  redraw: 3510,
  redone: 4790,
} as const;

/** The Fast speed of 0.0.35. */
const PICTURE_STEPS = 4;
const STEP_MS = 320;
/** The canvas leaves once its noise is gone. */
const SETTLE_MS = 640;
const TOOK_MS = { create: 5000, edit: 13_000 } as const;

const DAY = cabin('day', 0);
const NIGHT = cabin('night', 0);
/** The engine's small previews get clearer with each step. */
const PREVIEWS = {
  create: [12, 7, 3, 0].map((blur) => cabin('day', blur)),
  edit: [12, 7, 3, 0].map((blur) => cabin('night', blur)),
} as const;

/** The run as the page sees it `ms` after its drawing began. */
function drawnJob(task: ImageTask, prompt: string, ms: number): ImageJob {
  const totalSteps = PICTURE_STEPS;
  const step = Math.min(totalSteps, Math.floor(ms / STEP_MS));
  const dataUrl = step === 0 ? null : (PREVIEWS[task][step - 1] ?? null);
  return {
    id: `whats-new-${task}`,
    task,
    kind: task,
    status: step === totalSteps ? 'finishing' : 'drawing',
    prompt,
    leaveOut: '',
    speed: 'fast',
    seed: null,
    width: 1664,
    height: 928,
    sourceIds: [],
    parentId: null,
    familyId: null,
    step,
    totalSteps,
    preview: dataUrl === null ? null : { dataUrl, width: 320, height: 180 },
    queuedAt: 0,
    startedAt: null,
    stepStartedAt: null,
    estimateMs: null,
  };
}

/** The Images page: words make a picture, a change makes its next version. */
function ImagesPage({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = PICTURE_AT;
  const edits = time >= at.redraw;
  const task: ImageTask = edits ? 'edit' : 'create';
  const began = edits ? at.redraw : at.draw;
  const ends = edits ? at.redone : at.done;
  const started = time >= at.draw;
  const drawing = started && time < ends;
  const prompt = edits ? DEMO.pictureChange : DEMO.picturePrompt;
  const picture = time >= at.redone ? NIGHT : DAY;
  const text =
    time < at.draw
      ? typedAt(DEMO.picturePrompt, time, at.type, at.typed)
      : time < at.redraw
        ? typedAt(DEMO.pictureChange, time, at.change, at.changed)
        : '';
  const placeholder = drawing ? IMAGES.composer.nextChange : started ? IMAGES.composer.edit : IMAGES.composer.create;
  const versions = [
    { title: IMAGES.view.original, url: DAY, from: at.draw, to: at.done, took: TOOK_MS.create },
    { title: DEMO.pictureChange, url: NIGHT, from: at.redraw, to: at.redone, took: TOOK_MS.edit },
  ].filter((version) => time >= version.from);

  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.images}`} inert>
        <div className={styles.imagesMain}>
          <div className={`${viewStyles.stage} ${styles.imagesStage}`}>
            <AnimatePresence initial={false}>
              {started ? (
                <motion.div
                  key="picture"
                  className={`${viewStyles.frame} ${styles.imagesFrame}`}
                  initial={{ opacity: 0, scale: still ? 1 : 0.97 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={still ? INSTANT : motionTokens.spring.smooth}
                >
                  {time >= at.done ? <img className={viewStyles.image} src={picture} alt="" draggable={false} /> : null}
                  {time < ends + SETTLE_MS ? (
                    <DrawingCanvas
                      key={task}
                      job={drawnJob(task, prompt, time - began)}
                      baseUrl={edits ? DAY : null}
                      settling={!drawing}
                    />
                  ) : null}
                  {drawing ? (
                    <RunPill job={drawnJob(task, prompt, time - began)} />
                  ) : time < ends + SETTLE_MS ? (
                    <DonePill elapsedMs={TOOK_MS[task]} />
                  ) : null}
                </motion.div>
              ) : (
                <motion.p
                  key="empty"
                  className={styles.imagesTitle}
                  exit={{ opacity: 0 }}
                  transition={still ? INSTANT : motionX.swap.out}
                >
                  {IMAGES.empty.title}
                </motion.p>
              )}
            </AnimatePresence>
          </div>
          <div className={composerStyles.box}>
            <div className={`${composerStyles.row} ${styles.imagesRow}`}>
              {started && !drawing ? (
                <span className={`${composerStyles.thumb} ${styles.imagesThumb}`}>
                  <img src={picture} alt="" draggable={false} />
                </span>
              ) : null}
              <textarea
                rows={1}
                className={composerStyles.field}
                aria-label={placeholder}
                placeholder={placeholder}
                value={text}
                readOnly
              />
              <Press down={pressedAt(time, at.send) || pressedAt(time, at.resend)}>
                <button
                  type="button"
                  className={composerStyles.send}
                  aria-label={drawing ? IMAGES.composer.stop : IMAGES.composer.send}
                  aria-disabled={drawing || text !== '' ? undefined : true}
                >
                  {drawing ? (
                    <span className={composerStyles.stopMark} aria-hidden="true" />
                  ) : (
                    <ArrowUp size={16} strokeWidth={1.75} aria-hidden="true" />
                  )}
                </button>
              </Press>
            </div>
          </div>
        </div>
        <div className={styles.imagesVersions}>
          {started ? <p className={versionStyles.heading}>{IMAGES.view.versions}</p> : null}
          <ol className={versionStyles.list}>
            {versions.map((version, index) => {
              const ready = time >= version.to;
              return (
                <VersionRow
                  key={version.title}
                  mark={
                    ready ? (
                      <img src={version.url} alt="" draggable={false} />
                    ) : (
                      <span className={versionStyles.blank}>
                        <LiveDot tone="success" pulse label={IMAGES.run.drawing} />
                      </span>
                    )
                  }
                  title={version.title}
                  meta={ready ? tookText(version.took) : IMAGES.run.drawing}
                  current={index === versions.length - 1}
                  onPick={NOOP}
                />
              );
            })}
          </ol>
        </div>
      </div>
    </div>
  );
}

/**
 * ms: the iPhone asks, the computer approves and shows a PIN, the iPhone types it and pairs, and then it has the
 * computer's pages while the computer lists it as a paired device.
 */
const PHONE_AT = {
  press: 500,
  ask: 660,
  open: 860,
  approve: 1700,
  pin: 1860,
  type: 2150,
  typeStep: 130,
  pair: 3100,
  pairing: 3260,
  paired: 3350,
  close: 4300,
} as const;

type PhoneStage = 'nearby' | 'asking' | 'codes' | 'paired' | 'home';
type RequestStage = 'ask' | 'pin' | 'done';

const PHONE_ORDER: Record<PhoneStage, number> = { nearby: 0, asking: 1, codes: 2, paired: 3, home: 4 };
const REQUEST_ORDER: Record<RequestStage, number> = { ask: 0, pin: 1, done: 2 };
const AREA_ICONS = [MessageCircle, Hammer, Images, Cpu] as const;

/** Portato on the iPhone (apps/ios), drawn: it has no build for the web. */
function DemoPhone({ time }: { time: number }): ReactElement {
  const at = PHONE_AT;
  const host = { host: PAIR.hostName };
  let stage: PhoneStage;
  let body: ReactElement;
  if (time < at.ask) {
    stage = 'nearby';
    body = (
      <>
        <span className={styles.phoneLabel}>{DEMO.phoneNearby}</span>
        <div className={styles.phoneCard}>
          <span className={styles.phoneHost}>
            <Monitor size={14} strokeWidth={1.75} aria-hidden="true" />
            {PAIR.hostName}
          </span>
          <Press down={pressedAt(time, at.press)}>
            <Button type="button" variant="primary" size="sm">
              {PAIR.pair}
            </Button>
          </Press>
        </div>
      </>
    );
  } else if (time < at.pin) {
    stage = 'asking';
    body = (
      <div className={styles.phoneCenter}>
        <MorphLoader status="loading" size={20} />
        <p className={styles.phoneTitle}>{fill(DEMO.phoneAsks, host)}</p>
      </div>
    );
  } else if (time < at.paired) {
    stage = 'codes';
    const typed = time < at.type ? 0 : Math.floor((time - at.type) / at.typeStep) + 1;
    body = (
      <>
        <p className={styles.phoneTitle}>{fill(DEMO.phoneEnterPin, host)}</p>
        <CodeField
          label={PAIR.pin}
          length={6}
          groups={[3, 3]}
          value={PAIR.pinDigits.slice(0, typed)}
          readOnly
          size="lg"
        />
        <CodeField
          label={PAIR.verificationCode}
          length={8}
          groups={[4, 4]}
          separator="-"
          charset="hex"
          value={codeCells(PAIR.shortCode)}
          readOnly
        />
        <Press down={pressedAt(time, at.pair)}>
          <Button type="button" variant="primary" size="sm" loading={time >= at.pairing}>
            {PAIR.pair}
          </Button>
        </Press>
      </>
    );
  } else if (time < at.close) {
    stage = 'paired';
    body = (
      <div className={styles.phoneCenter}>
        <DrawnCheck size={36} />
        <p className={styles.phoneTitle}>{fill(DEMO.phoneConnected, host)}</p>
      </div>
    );
  } else {
    stage = 'home';
    body = (
      <ul className={styles.phoneAreas}>
        {DEMO.phoneAreas.map((area, index) => {
          const Icon = AREA_ICONS[index]!;
          return (
            <li key={area} data-picked={index === 0 ? '' : undefined}>
              <Icon size={16} strokeWidth={1.75} aria-hidden="true" />
              {area}
            </li>
          );
        })}
      </ul>
    );
  }
  return (
    <div className={`${app.phone} ${styles.pairPhone}`}>
      <span className={app.phoneIsland} />
      <StageSwap stage={stage} order={PHONE_ORDER[stage]}>
        <div className={styles.phoneStage}>{body}</div>
      </StageSwap>
      <span className={app.phoneBar} />
    </div>
  );
}

/** The computer's request dialog, then the PIN it shows, then the outcome. */
function PairDialog({ time }: { time: number }): ReactElement {
  const at = PHONE_AT;
  const device = { device: DEMO.phoneName };
  const stage: RequestStage = time < at.pin ? 'ask' : time < at.paired ? 'pin' : 'done';
  const title = { ask: PAIR.wantsToPair, pin: PAIR.typeThisOn, done: PAIR.isPaired }[stage];
  return (
    <>
      <div className={dialogStyles.header}>
        <p className={dialogStyles.title}>{fill(title, device)}</p>
      </div>
      <div className={`${dialogStyles.body} ${styles.pairBody}`}>
        <StageSwap stage={stage} order={REQUEST_ORDER[stage]}>
          {stage === 'ask' ? (
            <div className={styles.pairStage}>
              <div className={styles.pairAccess}>
                <Smartphone size={20} strokeWidth={1.75} aria-hidden="true" />
                <span>{PAIR.access}</span>
                <ScopeBadge scope="control" />
              </div>
              <div className={styles.pairFooter}>
                <Button type="button" variant="ghost" size="sm">
                  {PAIR.deny}
                </Button>
                <Press down={pressedAt(time, at.approve)}>
                  <Button type="button" variant="primary" size="sm">
                    {PAIR.approve}
                  </Button>
                </Press>
              </div>
            </div>
          ) : stage === 'pin' ? (
            <PinCodes pin={PAIR.pinDigits} shortCode={PAIR.shortCode} />
          ) : (
            <div className={styles.pairAccess}>
              <DrawnCheck size={32} />
              <ScopeBadge scope="control" />
            </div>
          )}
        </StageSwap>
      </div>
    </>
  );
}

/** An iPhone pairs with the computer, beside Settings › Remote on that computer. */
function PairPhone({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = PHONE_AT;
  const paired = time >= at.paired;
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${styles.pair}`} inert>
        <DemoPhone time={time} />
        <div className={`${app.window} ${styles.pairHost}`}>
          <p className={styles.pairName}>
            <Monitor size={16} strokeWidth={1.75} aria-hidden="true" />
            {PAIR.hostName}
          </p>
          <p className={remoteStyles.subTitle}>
            {PAIR.pairedDevices} <span className={remoteStyles.subCount}>({paired ? 1 : 0})</span>
          </p>
          {paired ? (
            <ConnectorList label={PAIR.pairedDevices}>
              <ConnectorRow
                name={DEMO.phoneName}
                mark={<Smartphone size={18} strokeWidth={1.75} />}
                line={{ text: `${PAIR.online} · ${scopeLabel('control')}`, tone: 'quiet' }}
                actionKey="online"
                detailsId="whats-new-phone"
                open={false}
                action={
                  <span className={remoteStyles.rowActions}>
                    <LiveDot tone="success" label={PAIR.online} />
                  </span>
                }
              />
            </ConnectorList>
          ) : (
            <p className={remoteStyles.emptyCard}>{PAIR.noDevices}</p>
          )}

          {/* A frame that starts with the dialog open (a still) draws it open, with no entrance. */}
          <AnimatePresence initial={false}>
            {time >= at.open && time < at.close ? (
              <motion.div
                key="dialog"
                className={styles.pairLayer}
                variants={DIALOG_LAYER}
                initial="hidden"
                animate="shown"
                exit="hidden"
                transition={still ? INSTANT : { duration: motionTokens.duration.fast }}
              >
                <motion.div
                  className={styles.pairDialog}
                  variants={DIALOG}
                  transition={still ? INSTANT : motionTokens.spring.smooth}
                >
                  <PairDialog time={time} />
                </motion.div>
              </motion.div>
            ) : null}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}

/** ms: one model's cache is selected, then the shared cache; the tiles show the cache that is selected. */
const CACHE_AT = { first: 1500, second: 4000 } as const;

interface DemoCache {
  id: string;
  name: CacheLabel;
  type: string;
  bytes: number;
  objects: number;
  hits: number;
  misses: number;
  hint: string;
}

const CACHES: readonly DemoCache[] = [
  ...DEMO.modelCaches.map((cache): DemoCache => {
    const { model, namespace, objects, hits, misses } = cache;
    const limit = formatBytes(DEMO.cacheLimitGb * GB);
    return {
      id: namespace,
      name: { kind: 'state', model, namespace, label: model, engineNote: null, lock: cache.inUse ? 'held' : 'free' },
      type: 'Model state',
      bytes: cache.gb * GB,
      objects,
      hits,
      misses,
      hint: `${formatPercent(cache.gb / DEMO.cacheLimitGb)} of ${limit} limit`,
    };
  }),
  {
    id: 'paged',
    name: { kind: 'paged', label: 'Shared paged cache', engineNote: null, active: true },
    type: 'Paged',
    bytes: DEMO.pagedCache.gb * GB,
    objects: DEMO.pagedCache.objects,
    hits: DEMO.pagedCache.hits,
    misses: DEMO.pagedCache.misses,
    hint: `${formatPercent(DEMO.pagedCache.gb / DEMO.cacheLimitGb)} of ${formatBytes(DEMO.cacheLimitGb * GB)} quota`,
  },
];

const PAGED = CACHES[CACHES.length - 1]!;

function sumOf(pick: (cache: DemoCache) => number): number {
  return CACHES.reduce((sum, cache) => sum + pick(cache), 0);
}

const ALL_BYTES = sumOf((cache) => cache.bytes);
const ALL_CACHES: Omit<DemoCache, 'name' | 'type'> = {
  id: 'all',
  bytes: ALL_BYTES,
  objects: sumOf((cache) => cache.objects),
  hits: sumOf((cache) => cache.hits),
  misses: sumOf((cache) => cache.misses),
  hint: `${formatBytes(ALL_BYTES - PAGED.bytes)} model · ${formatBytes(PAGED.bytes)} paged`,
};

const SCOPES = [
  { value: ALL_CACHES.id, label: 'All caches' },
  ...CACHES.map((cache) => ({ value: cache.id, label: cache.name.label })),
];

function cacheColumns(selected: string): DataColumn<DemoCache>[] {
  return [
    {
      id: 'cache',
      header: 'Cache',
      flex: true,
      truncate: true,
      cell: (cache) => <CacheNameCell entry={cache.name} selected={cache.id === selected} />,
    },
    {
      id: 'type',
      header: 'Type',
      width: 96,
      minTableWidth: 480,
      cell: (cache) => <span className={styles.cacheType}>{cache.type}</span>,
    },
    { id: 'state', header: 'State', width: 92, minTableWidth: 440, cell: (cache) => <StateBadge entry={cache.name} /> },
    { id: 'size', header: 'Size', align: 'end', width: 88, cell: (cache) => formatBytes(cache.bytes) },
  ];
}

/** The Cache page: every disk cache in one list, and the numbers of the one that is selected. */
function CachePage({ time }: { time: number }): ReactElement {
  const at = CACHE_AT;
  const scope = time < at.first ? ALL_CACHES : time < at.second ? CACHES[0]! : PAGED;
  const usage = formatBytesParts(scope.bytes);
  const hits = formatCountNoun(scope.hits, 'hit', 'hits', formatCount);
  const misses = formatCountNoun(scope.misses, 'miss', 'misses', formatCount);
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.cache}`} inert>
        <div className={styles.cacheHead}>
          <p className={styles.cacheTitle}>Cache</p>
          <CompactField>
            <Select label="Cache" menuWidth="content" options={SCOPES} value={scope.id} onValueChange={NOOP} />
          </CompactField>
        </div>
        <StatGroup label="Disk cache">
          <StatTile label="Usage" value={usage.value} unit={usage.unit} countUp={false} hint={scope.hint} />
          <StatTile
            label="Hit rate"
            value={formatRate(scope.hits, scope.hits + scope.misses)}
            countUp={false}
            hint={`${hits} · ${misses}`}
          />
        </StatGroup>
        <DataTable
          caption="Caches"
          density="compact"
          className={cacheStyles.table}
          columns={cacheColumns(scope.id)}
          rows={CACHES}
          rowKey={(cache) => cache.id}
          rowAttrs={(cache): Record<`data-${string}`, string> =>
            cache.id === scope.id ? { 'data-selected': 'true' } : {}
          }
        />
      </div>
    </div>
  );
}

/* The 0.0.36 demos. */

/**
 * ms: the notification comes over another app, a click on it opens the request, and the command is allowed. Then the
 * computer is locked, and the end of the work shows on it and on the iPhone.
 */
const NOTIFY_AT = {
  ask: 400,
  press: 1500,
  open: 1660,
  allow: 2700,
  allowed: 2860,
  lock: 3700,
  done: 4400,
} as const;

/** A notification, drawn (the system draws the real one): it comes from the right on the computer, from the top on the phone. */
function Notice({ on, down, body }: { on: 'desk' | 'phone'; down: boolean; body: string }): ReactElement {
  const still = useStaticMotion();
  const from = still ? {} : on === 'desk' ? { x: 32 } : { y: -16 };
  return (
    <motion.div
      className={on === 'desk' ? styles.deskNotice : styles.phoneNotice}
      initial={{ opacity: 0, ...from }}
      animate={{ opacity: 1, x: 0, y: 0, scale: down ? 0.97 : 1 }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
      transition={still ? INSTANT : motionTokens.spring.smooth}
    >
      <AppIcon className={styles.noticeIcon} />
      <span className={styles.noticeText}>
        <b>{DEMO.taskTitle}</b>
        <span>{body}</span>
      </span>
    </motion.div>
  );
}

/** The Work conversation that asks: the command waits on its card, then runs. */
function TaskWindow({ time }: { time: number }): ReactElement {
  const at = NOTIFY_AT;
  const asks = time < at.allowed;
  return (
    <>
      <p className={app.taskHead}>
        <LiveDot
          tone={asks ? 'warning' : 'success'}
          pulse={time < at.done}
          size={6}
          label={asks ? DEMO.noticeRun : CHAT.workRun[0]}
        />
        {DEMO.taskTitle}
      </p>
      <div className={app.thread}>
        <RowLookContext.Provider value="flush">
          <div className={app.steps}>
            <DemoWorkRow
              folder={DEMO.taskFolder}
              entry={toolAt(time, -240, 0, 'read_file', { path: `${DEMO.taskFolder}/${DEMO.taskFile}` }, '')}
            />
            {asks ? null : (
              <DemoWorkRow
                folder={DEMO.taskFolder}
                entry={toolAt(
                  time,
                  at.allowed,
                  at.done,
                  'run_terminal_command',
                  { command: DEMO.taskCommand },
                  '12 passed',
                )}
              />
            )}
          </div>
        </RowLookContext.Provider>
        <PressIn down={pressedAt(time, at.allow)} className={styles.ask}>
          <InteractionPresence>
            {asks ? (
              <InteractionCard
                key="ask"
                title={CHAT.permRun}
                meta={`in ${DEMO.taskFolder}`}
                actions={
                  <>
                    <Button type="button" variant="secondary" size="sm">
                      {CHAT.deny}
                    </Button>
                    <Button type="button" variant="primary" size="sm">
                      {CHAT.allowOnce}
                    </Button>
                  </>
                }
              >
                <Exact label={CHAT.command} text={DEMO.taskCommand} />
              </InteractionCard>
            ) : null}
          </InteractionPresence>
        </PressIn>
      </div>
    </>
  );
}

/** Portato asks for the person over another app, and tells the iPhone about the end while the person is away. */
function Notify({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = NOTIFY_AT;
  const layer = { initial: { opacity: 0 }, animate: { opacity: 1 }, exit: { opacity: 0 } };
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${styles.notify}`} inert>
        <div className={`${app.window} ${app.desk}`}>
          <div className={styles.notes}>
            <p>{DEMO.notesApp}</p>
            <span />
            <span />
            <span />
            <span />
          </div>
          <AnimatePresence initial={false}>
            {time >= at.open ? (
              <motion.div
                key="task"
                className={`${app.window} ${styles.task}`}
                initial={still ? false : { opacity: 0, scale: 0.96, y: 8 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                transition={still ? INSTANT : motionTokens.spring.smooth}
              >
                <TaskWindow time={time} />
              </motion.div>
            ) : null}
            {time >= at.lock ? (
              <motion.div
                key="lock"
                className={styles.deskLock}
                {...layer}
                transition={still ? INSTANT : { duration: motionTokens.duration.standard }}
              >
                <Lock size={18} strokeWidth={1.75} aria-hidden="true" />
                <span>{DEMO.clock}</span>
              </motion.div>
            ) : null}
          </AnimatePresence>
          <AnimatePresence initial={false}>
            {time >= at.ask && time < at.open ? (
              <Notice key="ask" on="desk" down={pressedAt(time, at.press)} body={DEMO.noticeRun} />
            ) : time >= at.done ? (
              <Notice key="done" on="desk" down={false} body={DEMO.noticeDone} />
            ) : null}
          </AnimatePresence>
        </div>
        <div className={app.phone}>
          <span className={app.phoneIsland} />
          <p className={styles.phoneClock}>{DEMO.clock}</p>
          <AnimatePresence initial={false}>
            {time >= at.done ? <Notice key="done" on="phone" down={false} body={DEMO.noticeDone} /> : null}
          </AnimatePresence>
          <span className={app.phoneBar} />
        </div>
      </div>
    </div>
  );
}

/** ms: a video joins a question in Chat, Switch to Work takes both along, and the agent opens the file by its path. */
const FILE_AT = {
  type: 150,
  typed: 750,
  file: 1000,
  press: 2100,
  work: 2260,
  send: 3100,
  sent: 3260,
  run: 3560,
  ran: 4260,
  answer: 4460,
  answerEnd: 5060,
} as const;

const FILE_ANSWER = words(DEMO.clipAnswer);

/** Any file: Chat names the one it cannot read, and Work opens it. */
function AnyFile({ time }: { time: number }): ReactElement {
  const at = FILE_AT;
  const mode = time < at.work ? 'chat' : 'work';
  const sent = time >= at.sent;
  const chip: AttachmentChipItem = {
    id: 'clip',
    kind: 'file',
    name: DEMO.clipName,
    bytes: DEMO.clipBytes,
    path: DEMO.clipPath,
    problem: mode === 'chat' ? CHAT.attach.folderWorkOnly : undefined,
  };
  const added = time >= at.file && !sent;
  const notice: ComposerNotice | undefined =
    added && mode === 'chat'
      ? {
          tone: 'neutral',
          text: fill(CHAT.attach.fileToWork, { name: DEMO.clipName }),
          action: { label: CHAT.attach.toWork, onSelect: NOOP },
        }
      : undefined;
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * FILE_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.file}`} inert>
        <div className={styles.fileHead}>
          <ModeSwitch mode={mode} active={[]} onChange={NOOP} />
        </div>
        <div className={app.thread}>
          {sent ? (
            <Message role="user" variant="chat">
              <div className={styles.fileSent}>
                <MessageText text={DEMO.clipAsk} />
                <AttachmentStrip readOnly items={[chip]} />
              </div>
            </Message>
          ) : null}
          {time >= at.run ? (
            <RowLookContext.Provider value="flush">
              <div className={app.steps}>
                <DemoWorkRow
                  folder={null}
                  entry={toolAt(
                    time,
                    at.run,
                    at.ran,
                    'run_terminal_command',
                    { command: DEMO.clipCommand },
                    'Duration: 00:00:59',
                  )}
                />
              </div>
            </RowLookContext.Provider>
          ) : null}
          {time >= at.answer ? (
            <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
              <ChatMarkdown text={FILE_ANSWER.slice(0, shown).join('')} streaming={streaming} links={WORK_LINKS} />
            </Message>
          ) : null}
        </div>
        <PressIn down={pressedAt(time, at.press) || pressedAt(time, at.send)} className={app.box}>
          <Composer
            value={sent ? '' : typedAt(DEMO.clipAsk, time, at.type, at.typed)}
            onValueChange={NOOP}
            placeholder={sent ? CHAT.placeholderReply : CHAT.placeholderChat}
            phase={sent && time < at.answerEnd ? 'running' : 'idle'}
            blocked={notice === undefined ? undefined : CHAT.attach.blockedFileChat}
            onSend={NOOP}
            onStop={NOOP}
            notice={notice}
            attachments={added ? <AttachmentStrip items={[chip]} onRemove={NOOP} /> : null}
            tools={<ModelBadge name={PAIR.remoteModel} showLogo size="sm" />}
          />
        </PressIn>
      </div>
    </div>
  );
}

/** ms: one model takes the place of two, it is downloaded, and then the same model changes the picture. */
const MODEL_AT = {
  one: 1300,
  press: 2300,
  start: 2460,
  ready: 3800,
  typed: 4300,
  send: 4500,
  night: 4800,
} as const;

function PictureModelCard({ name, task, children }: { name: string; task: string; children?: ReactNode }) {
  return (
    <section className={`${cardStyles.card} ${styles.model}`}>
      <div className={cardStyles.head}>
        <div className={cardStyles.names}>
          <p className={cardStyles.name}>{modelTitle(name)}</p>
          <p className={cardStyles.task}>{task}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

/** The Images page's models: two became one, which makes a picture and changes it. */
function PictureModel({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = MODEL_AT;
  const words = IMAGES.drawer;
  const one = time >= at.one;
  const total = DEMO.pictureModelBytes;
  const received = Math.round(part(time, at.start, at.ready) * total);
  const ready = time >= at.ready;
  const license = imageModelLicense(DEMO.pictureModel);
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.pictures}`} inert>
        <div className={styles.picture}>
          <div className={styles.pictureArt}>
            <Coast time="day" />
            <AnimatePresence initial={false}>
              {time >= at.night ? (
                <motion.span
                  key="night"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={still ? INSTANT : { duration: motionTokens.duration.standard }}
                >
                  <Coast time="night" />
                </motion.span>
              ) : null}
            </AnimatePresence>
          </div>
          <div className={styles.pictureBox} data-off={ready ? undefined : ''}>
            <span>{typedAt(DEMO.pictureChange, time, at.ready, at.typed)}</span>
            <Press down={pressedAt(time, at.send)}>
              <span className={styles.pictureSend}>
                <ArrowUp size={12} strokeWidth={2} aria-hidden="true" />
              </span>
            </Press>
          </div>
        </div>
        <div className={styles.pictureModels}>
          <p className={styles.modelsHead}>
            {words.title}
            <span>
              <SwapText text={bytesText(one ? total : DEMO.picturesBeforeBytes)} />
            </span>
          </p>
          <StageSwap stage={one ? 'one' : 'two'} order={one ? 1 : 0}>
            <div className={styles.modelList}>
              {one ? (
                <PictureModelCard name={DEMO.pictureModel} task={words.taskUnified}>
                  {license === null ? null : <LicenseNotice license={license} variant="compact" />}
                  <div className={styles.modelFoot}>
                    {ready ? (
                      <Badge tone="success" dot size="sm">
                        {words.ready}
                      </Badge>
                    ) : time >= at.start ? (
                      <div className={styles.modelBar}>
                        <PartsBar
                          title={IMAGES.setup.bothBar}
                          note={fill(IMAGES.setup.progress, {
                            done: bytesText(received, total),
                            total: bytesText(total),
                          })}
                          value={received}
                          total={total}
                        />
                      </div>
                    ) : (
                      <Press down={pressedAt(time, at.press)}>
                        <Button type="button" size="sm">
                          <Download size={14} strokeWidth={1.75} aria-hidden="true" />
                          {fill(IMAGES.setup.download, { size: bytesText(total) })}
                        </Button>
                      </Press>
                    )}
                  </div>
                </PictureModelCard>
              ) : (
                DEMO.picturesBefore.map((model) => (
                  <PictureModelCard key={model.name} name={model.name} task={words.tasks[model.task]} />
                ))
              )}
            </div>
          </StageSwap>
        </div>
      </div>
    </div>
  );
}

/** ms: a file is read, its picture comes under the row, and the answer says what it shows. */
const SALES_AT = { run: 500, ran: 1500, picture: 1700, answer: 2900, answerEnd: 3900 } as const;

const SALES_ANSWER = words(DEMO.salesAnswer);
const SALES_PICTURE = { n: 0, mediaType: 'image/png', bytes: DEMO.salesBytes, width: 272, height: 128 } as const;
const BEST = Math.max(...DEMO.salesMonths.map((month) => month.orders));

/** The example picture, drawn: the orders of six months. */
function SalesChart(): ReactElement {
  const { width, height } = SALES_PICTURE;
  const base = 104;
  const step = (width - 32) / DEMO.salesMonths.length;
  return (
    <svg className={styles.chart} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <text x={16} y={20}>
        {DEMO.salesChart}
      </text>
      {DEMO.salesMonths.map(({ month, orders }, index) => {
        const middle = 16 + step * (index + 0.5);
        const [left, right] = [middle - 12, middle + 12];
        const top = base - (orders / BEST) * 64;
        const best = orders === BEST;
        return (
          <g key={month} data-best={best ? '' : undefined} textAnchor="middle">
            <path
              d={`M${left} ${base}V${top + 4}Q${left} ${top} ${left + 4} ${top}H${right - 4}Q${right} ${top} ${right} ${top + 4}V${base}Z`}
            />
            {best ? (
              <text x={middle} y={top - 6}>
                {orders}
              </text>
            ) : null}
            <text x={middle} y={base + 15}>
              {month}
            </text>
          </g>
        );
      })}
      <line x1={16} x2={width - 16} y1={base} y2={base} />
    </svg>
  );
}

/** Work reads a picture, and the picture stands in the thread under its row. */
function PictureInThread({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = SALES_AT;
  const entry = toolAt(time, at.run, at.ran, 'read_file', { path: `${DEMO.salesFolder}/${DEMO.salesFile}` }, '');
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * SALES_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  const { width, height } = SALES_PICTURE;
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.sales}`} inert>
        <p className={app.taskHead}>
          <LiveDot tone="success" pulse={time < at.answerEnd} size={6} label={CHAT.workRun[0]} />
          {DEMO.salesTitle}
        </p>
        <div className={`${app.thread} ${styles.shortThread}`}>
          <Message role="user" variant="chat">
            <MessageText text={DEMO.salesAsk} />
          </Message>
          {time >= at.run ? (
            <RowLookContext.Provider value="flush">
              <div className={app.steps}>
                <PicturesBelowContext.Provider value>
                  <DemoWorkRow
                    folder={DEMO.salesFolder}
                    entry={time >= at.ran ? { ...entry, pictures: [SALES_PICTURE] } : entry}
                  />
                </PicturesBelowContext.Provider>
                <AnimatePresence initial={false}>
                  {time >= at.picture ? (
                    <motion.div
                      key="picture"
                      className={styles.salesPicture}
                      initial={{ opacity: 0, y: still ? 0 : motionX.reveal.rise }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={
                        still ? INSTANT : { duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] }
                      }
                    >
                      <ul className={pictureStyles.list} data-one="sized">
                        <li className={pictureStyles.item}>
                          <span className={pictureStyles.tile} style={{ '--w': width, '--h': height } as CSSProperties}>
                            <SalesChart />
                          </span>
                        </li>
                      </ul>
                    </motion.div>
                  ) : null}
                </AnimatePresence>
              </div>
            </RowLookContext.Provider>
          ) : null}
          {time >= at.answer ? (
            <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
              <ChatMarkdown text={SALES_ANSWER.slice(0, shown).join('')} streaming={streaming} links={WORK_LINKS} />
            </Message>
          ) : null}
        </div>
      </div>
    </div>
  );
}

/** ms: a message goes to a model on the computer, the iPhone's next conversation takes that model, both are marked. */
const START_AT = {
  type: 500,
  typed: 1300,
  send: 1500,
  sent: 1660,
  same: 2400,
  dots: 2900,
  answer: 3200,
  answerEnd: 4400,
} as const;

const START_ANSWER = words(WHATS_NEW.demo.remoteAnswer);

/** A model's badge and, once `on`, the dot that says both devices have it. */
function SameModel({ on, children }: { on: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <span className={styles.sameModel}>
      {children}
      <span className={styles.modelDot}>
        <AnimatePresence initial={false}>
          {on ? (
            <motion.span
              key="dot"
              className={styles.sameModel}
              initial={{ opacity: 0, scale: still ? 1 : 0.5 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={still ? INSTANT : motionTokens.spring.snappy}
            >
              <LiveDot tone="success" size={6} label={DEMO.sameModel} />
            </motion.span>
          ) : null}
        </AnimatePresence>
      </span>
    </span>
  );
}

/** A message on the computer, and the iPhone's New screen starts on the same model. */
function StartModel({ time }: { time: number }): ReactElement {
  const at = START_AT;
  const sent = time >= at.sent;
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * START_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${styles.start}`} inert>
        <div className={`${app.window} ${app.desk} ${styles.startDesk}`}>
          {sent ? (
            <div className={`${app.thread} ${styles.shortThread}`}>
              <Message role="user" variant="chat">
                <MessageText text={WHATS_NEW.demo.remoteAsk} />
              </Message>
              {time >= at.answer ? (
                <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
                  <ChatMarkdown text={START_ANSWER.slice(0, shown).join('')} streaming={streaming} links={CHAT_LINKS} />
                </Message>
              ) : null}
            </div>
          ) : (
            <p className={styles.startHero}>
              <b>{CHAT.heroChatTitle}</b>
              {fill(CHAT.heroChatModel, { model: WHATS_NEW.demo.remoteModel, device: WHATS_NEW.demo.hostName })}
            </p>
          )}
          <PressIn down={pressedAt(time, at.send)} className={`${app.box} ${styles.modelBox}`}>
            <Composer
              value={sent ? '' : typedAt(WHATS_NEW.demo.remoteAsk, time, at.type, at.typed)}
              onValueChange={NOOP}
              placeholder={sent ? CHAT.placeholderReply : CHAT.placeholderChat}
              phase={sent && time < at.answerEnd ? 'running' : 'idle'}
              onSend={NOOP}
              onStop={NOOP}
              tools={
                <SameModel on={time >= at.dots}>
                  <ModelBadge name={WHATS_NEW.demo.remoteModel} showLogo size="sm" />
                </SameModel>
              }
            />
          </PressIn>
        </div>
        <div className={`${app.phone} ${styles.startPhone}`}>
          <span className={app.phoneIsland} />
          <p className={styles.startHero}>
            <b>{DEMO.phoneTitle}</b>
            {fill(DEMO.phoneNote, { host: WHATS_NEW.demo.hostName })}
          </p>
          <div className={styles.phoneBox}>
            <span>{DEMO.phonePrompt}</span>
            <div className={styles.phonePill}>
              <SameModel on={time >= at.dots}>
                <SwapCell
                  active={time >= at.same ? 'same' : 'own'}
                  items={{
                    own: <ModelBadge name={DEMO.phoneModel} showLogo size="sm" />,
                    same: <ModelBadge name={WHATS_NEW.demo.remoteModel} showLogo size="sm" />,
                  }}
                />
              </SameModel>
            </div>
          </div>
          <span className={app.phoneBar} />
        </div>
      </div>
    </div>
  );
}

/** ms: the model menu opens, NemoChonk is picked, and it answers a question. */
const NANO_AT = {
  open: 300,
  over: 1100,
  pick: 1500,
  picked: 1660,
  type: 2000,
  typed: 2800,
  send: 3000,
  sent: 3160,
  answer: 3600,
  answerEnd: 4700,
} as const;

const NANO_ANSWER = words(DEMO.nanoAnswer);

function oneModel(id: string): ModelBaseOption {
  return {
    base: id,
    state: 'idle',
    facts: [],
    variants: [{ id, label: id, state: 'idle', facts: [] }],
    preselect: id,
  };
}

const NANO_MODELS: readonly ModelBaseOption[] = [oneModel(WHATS_NEW.demo.remoteModel), oneModel(DEMO.nanoModel)];

/** The menu's groups: the provider and its model. */
const NANO_MENU = [
  { provider: 'Qwen', model: WHATS_NEW.demo.remoteModel },
  { provider: 'Mistral', model: DEMO.nanoModel },
] as const;

/** The model menu, drawn with its own styles: the real one opens in a layer over the page. */
function ModelMenu({ over }: { over: boolean }): ReactElement {
  return (
    <div className={pickerStyles.list}>
      {NANO_MENU.map(({ provider, model }) => {
        const shown = parseModelDisplay(model);
        return (
          <Fragment key={provider}>
            <div className={pickerStyles.groupLabel}>{provider}</div>
            <div
              className={`${pickerStyles.item} ${pickerStyles.compact}`}
              data-over={over && shown.preview ? '' : undefined}
            >
              <ModelLogo model={model} className={pickerStyles.compactMark} />
              <span className={pickerStyles.compactName}>
                <span className={pickerStyles.compactNameText}>{shown.name}</span>
                {shown.preview ? (
                  <Badge color="amber" size="sm" outline pill className={pickerStyles.previewBadge}>
                    {CHAT.modelPreview.badge}
                  </Badge>
                ) : null}
              </span>
              {shown.preview ? null : (
                <span className={pickerStyles.check}>
                  <Check aria-hidden="true" />
                </span>
              )}
            </div>
          </Fragment>
        );
      })}
    </div>
  );
}

/** Chat with NemoChonk Nano: picked in the model menu, then asked. */
function Nemochonk({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = NANO_AT;
  const picked = time >= at.picked;
  const sent = time >= at.sent;
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * NANO_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  return (
    <div className={app.fit}>
      <div className={`${app.stretch} ${app.window} ${styles.nano}`} inert>
        <p className={app.taskHead}>{CHAT.modeChat}</p>
        {sent ? (
          <div className={`${app.thread} ${styles.shortThread}`}>
            <Message role="user" variant="chat">
              <MessageText text={DEMO.nanoAsk} />
            </Message>
            {time >= at.answer ? (
              <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
                <ChatMarkdown text={NANO_ANSWER.slice(0, shown).join('')} streaming={streaming} links={CHAT_LINKS} />
              </Message>
            ) : null}
          </div>
        ) : (
          <p className={styles.startHero}>
            <b>{CHAT.heroChatTitle}</b>
          </p>
        )}
        <PressIn down={pressedAt(time, at.send)} className={`${app.box} ${styles.modelBox}`}>
          <Composer
            value={sent ? '' : typedAt(DEMO.nanoAsk, time, at.type, at.typed)}
            onValueChange={NOOP}
            placeholder={sent ? CHAT.placeholderReply : CHAT.placeholderChat}
            phase={sent && time < at.answerEnd ? 'running' : 'idle'}
            onSend={NOOP}
            onStop={NOOP}
            tools={
              <ModelPicker
                value={picked ? DEMO.nanoModel : WHATS_NEW.demo.remoteModel}
                bases={NANO_MODELS}
                onValueChange={NOOP}
              />
            }
          />
        </PressIn>
        <AnimatePresence initial={false}>
          {time >= at.open && !picked ? (
            <motion.div
              key="menu"
              className={`${pickerStyles.menu} ${pickerStyles.moreMenu} ${styles.modelMenu}`}
              // The real menu's own CSS transition would run on top of this motion.
              style={{ transition: 'none' }}
              initial={still ? false : { opacity: 0, y: 6, scale: 0.97 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
              transition={still ? INSTANT : motionTokens.spring.snappy}
            >
              <ModelMenu over={time >= at.over} />
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
    </div>
  );
}

/** A past demo, as a function of the loop time. */
export function pastDemoFor(key: PastDemoKey): (time: number) => ReactNode {
  switch (key) {
    case 'thread-pictures':
      return (time: number) => <PictureInThread time={time} />;
    case 'start-model':
      return (time: number) => <StartModel time={time} />;
    case 'nemochonk':
      return (time: number) => <Nemochonk time={time} />;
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
    case 'work-skills':
      return (time: number) => <WorkSkills time={time} />;
    case 'system-one-source':
      return (time: number) => <SystemOneSource time={time} />;
    case 'clef-decide':
      return (time: number) => <ClefDecide time={time} />;
    case 'images':
      return (time: number) => <ImagesPage time={time} />;
    case 'pair-phone':
      return (time: number) => <PairPhone time={time} />;
    case 'cache-page':
      return (time: number) => <CachePage time={time} />;
    case 'notify':
      return (time: number) => <Notify time={time} />;
    case 'any-file':
      return (time: number) => <AnyFile time={time} />;
    case 'picture-model':
      return (time: number) => <PictureModel time={time} />;
  }
}

/** The still frame of each past demo under reduced motion: the moment that shows the change. */
export function pastPosterFor(key: PastDemoKey): number {
  switch (key) {
    case 'thread-pictures':
    case 'start-model':
    case 'nemochonk':
      return 5600;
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
    case 'work-skills':
      // The list after the install: a frame in the review cuts the dialog's skill list at the stage edge.
      return 5200;
    case 'system-one-source':
      return 5200;
    case 'clef-decide':
      return 5200;
    case 'images':
      return 5800;
    case 'pair-phone':
      return 5200;
    case 'cache-page':
      return 3000;
    case 'notify':
      return 5600;
    case 'any-file':
      return 5600;
    case 'picture-model':
      return 5800;
  }
}
