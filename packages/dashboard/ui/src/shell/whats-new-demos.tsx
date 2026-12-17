// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { ArrowUp, Cpu, Hammer, Images, MessageCircle, Monitor, Smartphone, Sparkles } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { CodeField } from '../components/arc-x/code-field/code-field';
import { CompactField } from '../components/arc-x/compact-field/compact-field';
import { ConnectorList, ConnectorRow } from '../components/arc-x/connector-list/connector-list';
import { type DataColumn, DataTable } from '../components/arc-x/data-table/data-table';
import { DrawnCheck } from '../components/arc-x/drawn-check/drawn-check';
import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { MorphLoader } from '../components/arc-x/morph-loader/morph-loader';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { StageSwap } from '../components/arc-x/stage-swap/stage-swap';
import { StatGroup, StatTile } from '../components/arc-x/stat-tile/stat-tile';
import { Button } from '../components/arc/button/button';
import dialogStyles from '../components/arc/dialog/dialog.module.css';
import { motionTokens } from '../components/arc/motion-tokens';
import { Select } from '../components/arc/select/select';
import type { DemoKey } from '../lib/changelog';
import { fill } from '../lib/chat-strings';
import { formatBytes, formatBytesParts, formatCount, formatCountNoun, formatPercent, formatRate } from '../lib/format';
import { tookText } from '../lib/images/families';
import { IMAGE_STEPS } from '../lib/images/shapes';
import { IMAGES } from '../lib/images/strings';
import type { ImageJob, ImageTask } from '../lib/images/types';
import { codeCells } from '../lib/remote';
import type { TranscriptEntry } from '../lib/types';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { type CacheLabel, CacheNameCell, StateBadge } from '../pages/cache/caches-table';
import cacheStyles from '../pages/cache/caches-table.module.css';
import composerStyles from '../pages/images/composer.module.css';
import { DrawingCanvas } from '../pages/images/drawing-canvas';
import viewStyles from '../pages/images/picture-view.module.css';
import { DonePill, RunPill } from '../pages/images/run-pill';
import { VersionRow } from '../pages/images/versions';
import versionStyles from '../pages/images/versions.module.css';
import { PinCodes, ScopeBadge, scopeLabel } from '../pages/settings/remote-pairing';
import remoteStyles from '../pages/settings/remote.module.css';
import styles from './whats-new-demos.module.css';
import { cabin } from './whats-new-picture';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

export const NOOP = (): void => {};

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
export function PressIn({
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
export function part(time: number, from: number, to: number): number {
  return Math.min(1, Math.max(0, (time - from) / (to - from)));
}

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
  const totalSteps = IMAGE_STEPS[task].fast;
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

function typedAt(text: string, time: number, from: number, to: number): string {
  return text.slice(0, Math.ceil(part(time, from, to) * text.length));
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
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.images}`} inert>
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
  paired: 3350,
  close: 4300,
} as const;

type PhoneStage = 'nearby' | 'asking' | 'codes' | 'paired' | 'home';
type RequestStage = 'ask' | 'pin' | 'done';

const PHONE_ORDER: Record<PhoneStage, number> = { nearby: 0, asking: 1, codes: 2, paired: 3, home: 4 };
const REQUEST_ORDER: Record<RequestStage, number> = { ask: 0, pin: 1, done: 2 };
const AREA_ICONS = [MessageCircle, Hammer, Images, Cpu] as const;

/** The dialog fades in over its scrim and rises into place, as Arc's dialog does. */
const DIALOG_LAYER = { hidden: { opacity: 0 }, shown: { opacity: 1 } } as const;
const DIALOG = { hidden: { y: 8, scale: 0.96 }, shown: { y: 0, scale: 1 } } as const;

/** Portato on the iPhone (apps/ios), drawn: it has no build for the web. */
function DemoPhone({ time }: { time: number }): ReactElement {
  const at = PHONE_AT;
  const host = { host: DEMO.hostName };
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
            {DEMO.hostName}
          </span>
          <Press down={pressedAt(time, at.press)}>
            <Button type="button" variant="primary" size="sm">
              {DEMO.pair}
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
          label={DEMO.pin}
          length={6}
          groups={[3, 3]}
          value={DEMO.pinDigits.slice(0, typed)}
          readOnly
          size="lg"
        />
        <CodeField
          label={DEMO.verificationCode}
          length={8}
          groups={[4, 4]}
          separator="-"
          charset="hex"
          value={codeCells(DEMO.shortCode)}
          readOnly
        />
        <Press down={pressedAt(time, at.pair)}>
          <Button type="button" variant="primary" size="sm" loading={time >= at.pair + PRESS_MS}>
            {DEMO.pair}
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
    <div className={styles.phone}>
      <span className={styles.phoneIsland} />
      <StageSwap stage={stage} order={PHONE_ORDER[stage]} className={styles.phoneScreen}>
        <div className={styles.phoneStage}>{body}</div>
      </StageSwap>
      <span className={styles.phoneBar} />
    </div>
  );
}

/** The computer's request dialog, then the PIN it shows, then the outcome. */
function PairDialog({ time }: { time: number }): ReactElement {
  const at = PHONE_AT;
  const device = { device: DEMO.phoneName };
  const stage: RequestStage = time < at.pin ? 'ask' : time < at.paired ? 'pin' : 'done';
  const title = { ask: DEMO.wantsToPair, pin: DEMO.typeThisOn, done: DEMO.isPaired }[stage];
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
                <span>{DEMO.access}</span>
                <ScopeBadge scope="control" />
              </div>
              <div className={styles.pairFooter}>
                <Button type="button" variant="ghost" size="sm">
                  {DEMO.deny}
                </Button>
                <Press down={pressedAt(time, at.approve)}>
                  <Button type="button" variant="primary" size="sm">
                    {DEMO.approve}
                  </Button>
                </Press>
              </div>
            </div>
          ) : stage === 'pin' ? (
            <PinCodes pin={DEMO.pinDigits} shortCode={DEMO.shortCode} />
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
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.pair}`} inert>
        <DemoPhone time={time} />
        <div className={`${styles.window} ${styles.pairHost}`}>
          <p className={styles.pairName}>
            <Monitor size={16} strokeWidth={1.75} aria-hidden="true" />
            {DEMO.hostName}
          </p>
          <p className={remoteStyles.subTitle}>
            {DEMO.pairedDevices} <span className={remoteStyles.subCount}>({paired ? 1 : 0})</span>
          </p>
          {paired ? (
            <ConnectorList label={DEMO.pairedDevices}>
              <ConnectorRow
                name={DEMO.phoneName}
                mark={<Smartphone size={18} strokeWidth={1.75} />}
                line={{ text: `${DEMO.online} · ${scopeLabel('control')}`, tone: 'quiet' }}
                actionKey="online"
                detailsId="whats-new-phone"
                open={false}
                action={
                  <span className={remoteStyles.rowActions}>
                    <LiveDot tone="success" label={DEMO.online} />
                  </span>
                }
              />
            </ConnectorList>
          ) : (
            <p className={remoteStyles.emptyCard}>{DEMO.noDevices}</p>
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

/** `formatBytes` counts in 1024s. */
const GB = 1024 ** 3;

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
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.cache}`} inert>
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
    case 'images':
      return (time: number) => <ImagesPage time={time} />;
    case 'pair-phone':
      return (time: number) => <PairPhone time={time} />;
    case 'cache-page':
      return (time: number) => <CachePage time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'images':
      return 5800;
    case 'pair-phone':
      return 5200;
    case 'cache-page':
      return 3000;
    case undefined:
      return undefined;
  }
}
