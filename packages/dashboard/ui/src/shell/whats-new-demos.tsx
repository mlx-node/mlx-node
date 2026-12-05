import { Globe, Laptop, Mail, Sparkles } from 'lucide-react';
import { motion } from 'motion/react';
import { useCallback, useRef, type ReactElement, type ReactNode } from 'react';

import { LoadCard } from '../components/arc-x/load-card/load-card';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { RouteLine } from '../components/arc-x/route-line/route-line';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import type { DemoKey } from '../lib/changelog';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { StatusBadge } from '../pages/engine/process-section';
import styles from './whats-new-demos.module.css';

const DEMO = WHATS_NEW.demo;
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
      <div className={styles.panel}>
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
    <div className={styles.panel} data-fill="">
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
    <div className={styles.panel}>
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
    <div className={styles.panel}>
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
    <div className={styles.panel} data-compact="">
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
    <div className={styles.panel}>
      <div className={styles.routeBlock}>
        <RouteLine
          from={{ icon: <Laptop size={14} strokeWidth={1.75} />, label: DEMO.thisMac }}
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
    <div className={styles.panel} data-tight="">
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
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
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
    case undefined:
      return undefined;
  }
}
