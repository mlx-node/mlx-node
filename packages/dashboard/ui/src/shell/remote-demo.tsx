import {
  ArrowUp,
  Check,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Cloud,
  Folder,
  Globe,
  Laptop,
  Monitor,
  ShieldCheck,
  Wifi,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactElement, type ReactNode } from 'react';

import { svgId, type XY } from '../components/arc-x/chart/paths';
import { CodeField } from '../components/arc-x/code-field/code-field';
import { DrawnCheck } from '../components/arc-x/drawn-check/drawn-check';
import { TOUR_TICK } from '../components/arc-x/feature-tour/feature-tour';
import { LiveDot, type LiveDotProps } from '../components/arc-x/live-dot/live-dot';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { ModelLogo } from '../components/arc-x/model-badge/model-logos';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { StageSwap } from '../components/arc-x/stage-swap/stage-swap';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import { CHAT, fill } from '../lib/chat-strings';
import { REMOTE_HOW } from '../lib/remote-how-strings';
import { WHATS_NEW } from '../lib/whats-new-strings';
import styles from './remote-demo.module.css';

/*
 * The Remote demos: Settings › Remote on two Macs, the title-bar host switcher, and the model picker on the host's
 * engine, drawn small with example data. Each is a pure function of its time in ms. The What's new window and the How it
 * works card on Settings › Remote loop them; the website plays each once to its END frame and draws that frame without
 * script. This file is the website's too: it imports only Arc parts, motion, icons and strings, never a page or another
 * shell file.
 */

const DEMO = WHATS_NEW.demo;
const HOW = REMOTE_HOW.demo;
const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;
/** The host's pairing PIN lives this long (`PAIRING_TTL_MS` in packages/desktop/src/remote/store.ts). */
const PIN_MS = 120_000;
/** The verification code as its cells hold it, without the `-` between the groups. */
const CODE_CELLS = DEMO.shortCode.split('-').join('');

/** The still frame under reduced motion, and the frame the website rests on. */
export const REMOTE_PAIR_POSTER = 4800;
export const REMOTE_PAIR_END = 4800;
export const REMOTE_SWITCH_POSTER = 5400;
export const REMOTE_SWITCH_END = 5400;
export const REMOTE_MODELS_POSTER = 4800;
export const REMOTE_MODELS_END = 4800;
export const REMOTE_AWAY_POSTER = 4000;
export const REMOTE_AWAY_END = 6000;

/**
 * ms: the laptop asks, the Mac Studio approves and shows a PIN and its verification code, the laptop types both (one
 * character per step, the PIN first) and pairs; the line between the Macs is drawn.
 */
const PAIR = {
  press: 700,
  waiting: 860,
  ask: 1100,
  approve: 1900,
  pin: 2060,
  code: 2300,
  typeFrom: 2400,
  typeStep: 80,
  loading: 3520,
  paired: 3920,
  sealed: 4040,
} as const;

type HostStage = 'ask' | 'pin' | 'done';
type ClientStage = 'nearby' | 'code' | 'done';

const HOST_ORDER: Record<HostStage, number> = { ask: 0, pin: 1, done: 2 };
const CLIENT_ORDER: Record<ClientStage, number> = { nearby: 0, code: 1, done: 2 };

/** ms: the pill opens the switcher, Engine is picked, then a prompt runs on the host's engine. */
const SWITCH = {
  press: 800,
  open: 960,
  engine: 1900,
  loading: 2060,
  active: 2500,
  close: 2700,
  typeFrom: 3200,
  typeTo: 3440,
  send: 3500,
  sent: 3600,
  reply: 3900,
  wordsFrom: 4000,
  wordsTo: 5200,
} as const;

/**
 * ms: on the host's engine, the Work composer's model chip opens the host's models; one opens its builds, one build is
 * picked and the chip names it; the line over the composer says where the model and the folder are.
 */
const MODELS = {
  press: 600,
  open: 760,
  hover: 1280,
  expand: 1880,
  build: 2640,
  pick: 3080,
  check: 3280,
  close: 3760,
  where: 4240,
  back: 5800,
} as const;

/**
 * ms: at home the lock goes straight from the laptop to the Mac Studio. Away, the relay's path is drawn and the lock goes
 * up into the Cloudflare tile, which shows only the encrypted bytes, then down to the Mac Studio.
 */
const AWAY = {
  homeFrom: 600,
  homeTo: 1500,
  relay: 2400,
  sealed: 2640,
  clear: 3000,
  upFrom: 3200,
  upTo: 3700,
  cipherFrom: 3740,
  cipherTo: 4240,
  downFrom: 4280,
  downTo: 4660,
  arrived: 4700,
} as const;

function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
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

/**
 * States that share one grid cell, so the card never changes size: the old state fades out fast, the new one fades in
 * and rises 2 px. A state that is gone leaves the cell.
 */
function Swap({ id, className, children }: { id: string; className: string; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <AnimatePresence initial={false}>
      <motion.div
        key={id}
        className={className}
        initial={{ opacity: 0, y: still ? 0 : motionX.swap.rise }}
        animate={{ opacity: 1, y: 0, transition: still ? INSTANT : motionX.swap.in }}
        exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
      >
        {children}
      </motion.div>
    </AnimatePresence>
  );
}

/** Content that arrives once: it fades in and rises. Before that it holds its place, unseen. */
function Reveal({
  shown,
  className,
  as = 'div',
  children,
}: {
  shown: boolean;
  className: string;
  as?: 'div' | 'p';
  children: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  const Tag = as === 'p' ? motion.p : motion.div;
  return (
    <Tag
      className={className}
      initial={false}
      animate={shown ? { opacity: 1, y: 0 } : { opacity: 0, y: still ? 0 : motionX.reveal.rise }}
      transition={still ? INSTANT : { duration: motionX.reveal.duration, ease: motionX.reveal.ease }}
    >
      {children}
    </Tag>
  );
}

/** A dot and its words, the dot on the middle of the words' cap height (as Settings › Remote draws its states). */
function State({
  tone,
  pulse = false,
  text,
}: {
  tone: LiveDotProps['tone'];
  pulse?: boolean;
  text: string;
}): ReactElement {
  return (
    <span className={styles.state}>
      <span className={styles.stateDot} aria-hidden="true">
        <LiveDot tone={tone} pulse={pulse} size={6} label={text} />
      </span>
      {text}
    </span>
  );
}

function CardHead({ icon, name, end }: { icon: ReactNode; name: string; end?: ReactNode }): ReactElement {
  return (
    <div className={styles.cardHead}>
      <span className={styles.cardName}>
        {icon}
        <span>{name}</span>
      </span>
      {end !== undefined ? <span className={styles.cardEnd}>{end}</span> : null}
    </div>
  );
}

/** The line between the two Macs: dashed until they pair, then drawn solid from the laptop, sealed by a shield. */
function Wire({ paired, sealed }: { paired: boolean; sealed: boolean }): ReactElement {
  const still = useStaticMotion();
  return (
    <div className={styles.wire}>
      <span className={styles.dashed} />
      <motion.span
        className={styles.solid}
        initial={false}
        animate={{ scaleX: paired ? 1 : 0 }}
        transition={
          still
            ? INSTANT
            : paired
              ? motionX.spring.glide
              : { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard }
        }
      />
      <span className={styles.port} data-side="host" />
      <span className={styles.port} data-side="client" />
      <AnimatePresence initial={false}>
        {sealed ? (
          <motion.span
            key="seal"
            className={styles.seal}
            initial={{ opacity: 0, scale: still ? 1 : 0.6 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
            transition={still ? INSTANT : motionTokens.spring.snappy}
          >
            <ShieldCheck size={11} strokeWidth={1.75} aria-hidden="true" />
          </motion.span>
        ) : null}
      </AnimatePresence>
    </div>
  );
}

/** The outcome on both Macs: the check draws itself beside the words and the access the host granted. */
function PairedNote({ text }: { text: string }): ReactElement {
  return (
    <div className={styles.done}>
      <DrawnCheck size={24} />
      <span className={styles.doneText}>
        <span className={styles.doneTitle}>{text}</span>
        <Badge size="sm" tone="info">
          {DEMO.fullControl}
        </Badge>
      </span>
    </div>
  );
}

/** The PIN's time drains from the hairline as the demo's time passes. */
function PinHairline({ time }: { time: number }): ReactElement {
  const left = Math.max(0, 1 - (time - PAIR.pin) / PIN_MS);
  return (
    <span className={styles.track} aria-hidden="true">
      <span className={styles.trackFill} style={{ transform: `scaleX(${left})` }} />
    </span>
  );
}

/**
 * The Mac Studio's pair request dialog, over its Settings › Remote: the question, then the PIN and verification code
 * to type on the laptop, then the outcome. It rises in on the smooth spring; its stages slide.
 */
function RequestDialog({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const stage: HostStage = time < PAIR.pin ? 'ask' : time < PAIR.paired ? 'pin' : 'done';
  let body: ReactElement;
  if (stage === 'ask') {
    body = (
      <div className={styles.stage}>
        <p className={styles.dialogTitle}>{fill(DEMO.wantsToPair, { device: DEMO.clientName })}</p>
        <div className={styles.access}>
          <span className={styles.mark} aria-hidden="true">
            <Laptop size={12} strokeWidth={1.75} />
          </span>
          <span className={styles.label}>{DEMO.access}</span>
          <Badge size="sm" tone="info">
            {DEMO.fullControl}
          </Badge>
        </div>
        <div className={styles.footer}>
          <Button className={styles.button} tabIndex={-1} size="sm" variant="ghost">
            {DEMO.deny}
          </Button>
          <Press down={pressedAt(time, PAIR.approve)}>
            <Button className={styles.button} tabIndex={-1} size="sm" variant="primary">
              {DEMO.approve}
            </Button>
          </Press>
        </div>
      </div>
    );
  } else if (stage === 'pin') {
    body = (
      <div className={styles.stage}>
        <p className={styles.dialogTitle}>{fill(DEMO.typeThisOn, { device: DEMO.clientName })}</p>
        <CodeField
          className={styles.code}
          label={DEMO.pin}
          length={6}
          groups={[3, 3]}
          value={DEMO.pinDigits}
          readOnly
          size="lg"
        />
        <CodeField
          className={styles.code}
          label={DEMO.verificationCode}
          length={8}
          groups={[4, 4]}
          separator="-"
          charset="hex"
          value={CODE_CELLS}
          readOnly
        />
        <PinHairline time={time} />
      </div>
    );
  } else {
    body = <PairedNote text={fill(DEMO.isPaired, { device: DEMO.clientName })} />;
  }
  return (
    <motion.div
      className={styles.dialog}
      style={{ originY: 0 }}
      initial={
        still
          ? { opacity: 0 }
          : {
              opacity: 0,
              y: motionX.layer.in.y,
              scale: motionX.layer.in.scale,
              filter: `blur(${motionTokens.blur.subtle}px)`,
            }
      }
      animate={{ opacity: 1, y: 0, scale: 1, filter: 'blur(0px)' }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
      transition={still ? INSTANT : motionTokens.spring.smooth}
    >
      <StageSwap stage={stage} order={HOST_ORDER[stage]}>
        {body}
      </StageSwap>
    </motion.div>
  );
}

/** The laptop's Settings › Remote: Pair on the nearby Mac, the code it shows typed in, then the outcome. */
function ClientBody({ time }: { time: number }): ReactElement {
  const stage: ClientStage = time < PAIR.code ? 'nearby' : time < PAIR.paired ? 'code' : 'done';
  const typed =
    time < PAIR.typeFrom
      ? 0
      : Math.min(DEMO.pinDigits.length + CODE_CELLS.length, Math.floor((time - PAIR.typeFrom) / PAIR.typeStep) + 1);
  let body: ReactElement;
  if (stage === 'nearby') {
    body = (
      <div className={styles.stage}>
        <span className={styles.label}>{DEMO.nearbyMacs}</span>
        <div className={styles.peer}>
          <Monitor size={14} strokeWidth={1.75} className={styles.peerIcon} aria-hidden="true" />
          <span className={styles.peerName}>{DEMO.hostName}</span>
          <Press down={pressedAt(time, PAIR.press)}>
            <Button className={styles.button} tabIndex={-1} size="sm" variant="primary">
              {DEMO.pair}
            </Button>
          </Press>
          <span className={styles.peerLine}>
            {time >= PAIR.waiting ? (
              <Swap id="waiting" className={styles.layer}>
                <State tone="accent" pulse text={fill(DEMO.waitingFor, { host: DEMO.hostName })} />
              </Swap>
            ) : (
              <Swap id="address" className={styles.layer}>
                <span className={styles.address}>{DEMO.hostAddress}</span>
              </Swap>
            )}
          </span>
        </div>
      </div>
    );
  } else if (stage === 'code') {
    body = (
      <div className={styles.stage}>
        <CodeField
          className={styles.code}
          label={DEMO.pin}
          length={6}
          groups={[3, 3]}
          value={DEMO.pinDigits.slice(0, typed)}
          size="lg"
        />
        <CodeField
          className={styles.code}
          label={DEMO.verificationCode}
          length={8}
          groups={[4, 4]}
          separator="-"
          charset="hex"
          value={CODE_CELLS.slice(0, Math.max(0, typed - DEMO.pinDigits.length))}
        />
        <div className={styles.footer}>
          <Button className={styles.button} tabIndex={-1} size="sm" variant="primary" loading={time >= PAIR.loading}>
            {DEMO.pair}
          </Button>
        </div>
      </div>
    );
  } else {
    body = <PairedNote text={fill(DEMO.pairedWith, { host: DEMO.hostName })} />;
  }
  return (
    <StageSwap stage={stage} order={CLIENT_ORDER[stage]}>
      {body}
    </StageSwap>
  );
}

/**
 * Pairing: the MacBook Air asks the Mac Studio to pair; the Mac Studio approves and shows a PIN and its verification
 * code; the MacBook Air types both and pairs. The line between them turns solid, and the host lists the laptop as a
 * paired device. Settings › Remote shows this and `RemoteSwitch` too, so both and their `WHATS_NEW.demo` strings stay
 * when a new release replaces What's new's demos.
 */
export function RemotePair({ time }: { time: number }): ReactElement {
  const paired = time >= PAIR.paired;
  return (
    <div className={styles.fit}>
      <div className={styles.panel} data-pair="" inert>
        <div className={styles.pairRow}>
          <div className={styles.card} data-side="host">
            <CardHead icon={<Monitor size={14} strokeWidth={1.75} aria-hidden="true" />} name={DEMO.hostName} />
            <div className={styles.hostBody}>
              <State tone="success" text={fill(DEMO.sharing, { mode: DEMO.fullControl })} />
              <div className={styles.devices}>
                <span className={styles.label}>{DEMO.pairedDevices}</span>
                <div className={styles.cell}>
                  {paired ? (
                    <Swap id="device" className={styles.layer}>
                      <span className={styles.device}>
                        <Laptop size={12} strokeWidth={1.75} aria-hidden="true" />
                        <span className={styles.deviceName}>{DEMO.clientName}</span>
                        <span className={styles.online}>
                          <State tone="success" text={DEMO.online} />
                        </span>
                      </span>
                    </Swap>
                  ) : (
                    <Swap id="none" className={styles.layer}>
                      <span className={styles.quiet}>{DEMO.noDevices}</span>
                    </Swap>
                  )}
                </div>
              </div>
              <AnimatePresence initial={false}>
                {time >= PAIR.ask ? <RequestDialog key="request" time={time} /> : null}
              </AnimatePresence>
            </div>
          </div>
          <Wire paired={paired} sealed={time >= PAIR.sealed} />
          <div className={styles.card} data-side="client">
            <CardHead
              icon={<Laptop size={14} strokeWidth={1.75} aria-hidden="true" />}
              name={DEMO.clientName}
              end={DEMO.thisMac}
            />
            <ClientBody time={time} />
          </div>
        </div>
      </div>
    </div>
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

const ANSWER = words(DEMO.remoteAnswer);

/** Words that change in place: the old fade out fast, the new fade in and rise 2 px. */
function SwapText({ text }: { text: string }): ReactElement {
  const still = useStaticMotion();
  return (
    <span className={styles.triggerLabel}>
      <AnimatePresence mode="popLayout" initial={false}>
        <motion.span
          key={text}
          initial={{ opacity: 0, y: still ? 0 : motionX.swap.rise }}
          animate={{ opacity: 1, y: 0, transition: still ? INSTANT : motionX.swap.in }}
          exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
        >
          {text}
        </motion.span>
      </AnimatePresence>
    </span>
  );
}

/** The title-bar pill: this Mac, or the paired Mac whose engine this Mac uses, tinted. */
function HostPill({ remote, down }: { remote: boolean; down: boolean }): ReactElement {
  const label = remote ? fill(DEMO.onHostEngine, { host: DEMO.hostName }) : DEMO.thisMac;
  return (
    <Press down={down}>
      <span className={styles.trigger} data-remote={remote || undefined}>
        <LiveDot tone={remote ? 'success' : 'neutral'} pulse={remote} size={6} label={label} />
        <SwapText text={label} />
        <ChevronDown size={12} strokeWidth={1.75} className={styles.chevron} aria-hidden="true" />
      </span>
    </Press>
  );
}

/** The switcher's popover, as Arc's popover opens: from the pill's corner, on the snappy spring. */
function SwitcherPopover({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const engineOn = time >= SWITCH.active;
  return (
    <motion.div
      className={styles.popover}
      style={{ originX: 1, originY: 0 }}
      initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.96, y: -4 }}
      animate={{ opacity: 1, scale: 1, y: 0, transition: still ? INSTANT : motionTokens.spring.snappy }}
      exit={{
        opacity: 0,
        scale: still ? 1 : 0.98,
        transition: still ? INSTANT : { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard },
      }}
    >
      <div className={styles.hostRow} data-active={!engineOn || undefined}>
        <Laptop size={15} strokeWidth={1.75} className={styles.rowIcon} aria-hidden="true" />
        <span className={styles.rowText}>
          <span className={styles.rowName}>{DEMO.thisMac}</span>
          <span className={styles.rowSub}>{DEMO.localEngine}</span>
        </span>
        <motion.span
          className={styles.check}
          initial={false}
          animate={{ opacity: engineOn ? 0 : 1 }}
          transition={still ? INSTANT : { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard }}
        >
          <Check size={14} strokeWidth={2} aria-hidden="true" />
        </motion.span>
      </div>
      <p className={styles.sectionLabel}>{DEMO.savedHosts}</p>
      <div className={styles.hostRow} data-active={engineOn || undefined}>
        <Monitor size={15} strokeWidth={1.75} className={styles.rowIcon} aria-hidden="true" />
        <span className={styles.rowText}>
          <span className={styles.rowName}>{DEMO.hostName}</span>
          <span className={styles.rowSub}>{DEMO.hostAddress}</span>
        </span>
        <span className={styles.hostActions}>
          <Press down={pressedAt(time, SWITCH.engine)}>
            <Button
              className={styles.button}
              tabIndex={-1}
              size="sm"
              variant={engineOn ? 'primary' : 'secondary'}
              loading={time >= SWITCH.loading && time < SWITCH.active}
            >
              {DEMO.useEngine}
            </Button>
          </Press>
          <Button className={styles.button} tabIndex={-1} size="sm" variant="secondary">
            {DEMO.useControl}
          </Button>
        </span>
      </div>
    </motion.div>
  );
}

/**
 * Switching hosts: the title-bar pill opens the switcher, Engine is picked for the Mac Studio, and the pill says so.
 * A prompt sent from this Mac is then answered by the Mac Studio's model.
 */
export function RemoteSwitch({ time }: { time: number }): ReactElement {
  const ask = DEMO.remoteAsk;
  const typing = time >= SWITCH.typeFrom && time < SWITCH.sent;
  const typed = typing
    ? ask.slice(
        0,
        Math.min(ask.length, Math.ceil(((time - SWITCH.typeFrom) / (SWITCH.typeTo - SWITCH.typeFrom)) * ask.length)),
      )
    : '';
  const shown =
    time < SWITCH.wordsFrom
      ? 0
      : Math.min(
          ANSWER.length,
          Math.ceil(((time - SWITCH.wordsFrom) / (SWITCH.wordsTo - SWITCH.wordsFrom)) * ANSWER.length),
        );
  return (
    <div className={styles.fit}>
      <div className={styles.panel} data-window="" inert>
        <div className={styles.titleBar}>
          <span className={styles.titleText}>{DEMO.chat}</span>
          <HostPill remote={time >= SWITCH.close} down={pressedAt(time, SWITCH.press)} />
        </div>
        <div className={styles.chat}>
          <Reveal as="p" shown={time >= SWITCH.sent} className={styles.userBubble}>
            {ask}
          </Reveal>
          <Reveal shown={time >= SWITCH.reply} className={styles.reply}>
            <ModelBadge name={DEMO.remoteModel} showLogo size="sm" />
            <p className={styles.answer}>
              {ANSWER.map((word, index) => (
                <span key={index} data-unseen={index >= shown || undefined}>
                  {word}
                </span>
              ))}
            </p>
          </Reveal>
          <div className={styles.composer}>
            <span className={styles.composerText} data-empty={typed === '' || undefined}>
              {typed === '' ? CHAT.placeholderReply : typed}
              {typing && typed !== '' ? <span className={styles.caret} /> : null}
            </span>
            <Press down={pressedAt(time, SWITCH.send)}>
              <span className={styles.send} data-dim={typed === '' || undefined}>
                <ArrowUp size={12} strokeWidth={2} aria-hidden="true" />
              </span>
            </Press>
          </div>
        </div>
        <AnimatePresence initial={false}>
          {time >= SWITCH.open && time < SWITCH.close ? <SwitcherPopover key="popover" time={time} /> : null}
        </AnimatePresence>
      </div>
    </div>
  );
}

/** Where the model menu's highlight sits: the model in use, the model opened, or the build picked. */
type MenuSpot = 'current' | 'picked' | 'build';

interface SpotBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface DemoModel {
  base: string;
  quants: number;
  ctx: string;
}

/** The picker's check, its tick drawn in from the left. */
function DrawnTick(): ReactElement {
  const still = useStaticMotion();
  return (
    <svg className={styles.tick} width={12} height={12} viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <motion.path
        d="M4 12l5 5L20 6"
        stroke="currentColor"
        strokeWidth={2.5}
        strokeLinecap="round"
        strokeLinejoin="round"
        initial={still ? false : { pathLength: 0, pathSpacing: 1 }}
        animate={{ pathLength: 1, pathSpacing: 1 }}
        transition={still ? INSTANT : { duration: motionTokens.duration.standard, ease: motionTokens.ease.enter }}
      />
    </svg>
  );
}

/** A model's chevron; it turns down while the model's builds are open under it. */
function RowChevron({ open = false }: { open?: boolean }): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.span
      className={styles.rowChevron}
      initial={false}
      animate={{ rotate: open ? 90 : 0 }}
      transition={still ? INSTANT : motionTokens.spring.snappy}
    >
      <ChevronRight size={12} strokeWidth={1.75} aria-hidden="true" />
    </motion.span>
  );
}

/** One model of the host, as the model picker lists it: its mark, its name, how many builds and how much context. */
function MenuRow({ model, spot, end }: { model: DemoModel; spot?: MenuSpot; end: ReactNode }): ReactElement {
  return (
    <div className={styles.menuRow} data-spot={spot}>
      <ModelLogo model={model.base} className={styles.menuMark} />
      <span className={styles.menuName}>{model.base}</span>
      <span className={styles.menuFacts}>{fill(HOW.facts, { n: model.quants, ctx: model.ctx })}</span>
      <span className={styles.menuEnd}>{end}</span>
    </div>
  );
}

/**
 * The model picker's menu, as Arc's popover opens upward from the chip on the snappy spring. One highlight glides
 * between the rows; the opened model's builds open under it.
 */
function ModelMenu({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const listRef = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<SpotBox | null>(null);
  const expanded = time >= MODELS.expand;
  const spot: MenuSpot = time < MODELS.hover ? 'current' : time < MODELS.build ? 'picked' : 'build';
  const checked = time >= MODELS.check;
  // offset* are in the panel's own px, as the highlight's transform is, whatever the panel's zoom.
  useLayoutEffect(() => {
    const target = listRef.current?.querySelector<HTMLElement>(`[data-spot="${spot}"]`);
    if (target === null || target === undefined) return;
    setBox({ x: target.offsetLeft, y: target.offsetTop, width: target.offsetWidth, height: target.offsetHeight });
  }, [spot, expanded]);
  return (
    <motion.div
      className={styles.menu}
      style={{ originX: 0, originY: 1 }}
      initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.96, y: 4 }}
      animate={{ opacity: 1, scale: 1, y: 0, transition: still ? INSTANT : motionTokens.spring.snappy }}
      exit={{
        opacity: 0,
        scale: still ? 1 : 0.98,
        transition: still ? INSTANT : { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard },
      }}
    >
      <div ref={listRef} className={styles.menuList}>
        {box !== null ? (
          <motion.span
            className={styles.menuHighlight}
            initial={false}
            animate={{ x: box.x, y: box.y, width: box.width, height: box.height }}
            transition={still ? INSTANT : motionTokens.spring.morph}
          />
        ) : null}
        <MenuRow model={HOW.picked} spot="picked" end={<RowChevron open={expanded} />} />
        <motion.div
          className={styles.builds}
          initial={false}
          animate={expanded ? { height: 'auto', opacity: 1 } : { height: 0, opacity: 0 }}
          transition={
            still
              ? INSTANT
              : {
                  height: motionX.spring.expand,
                  opacity: { duration: motionTokens.duration.fast, delay: 0.06, ease: motionTokens.ease.enter },
                }
          }
        >
          <div className={styles.buildGrid}>
            {HOW.quants.map((quant) => {
              const picked = quant.label === HOW.variant;
              return (
                <div key={quant.label} className={styles.build} data-spot={picked ? 'build' : undefined}>
                  <Press down={picked && pressedAt(time, MODELS.pick)}>
                    <span className={styles.buildText}>
                      <span className={styles.buildName}>{quant.label}</span>
                      <span className={styles.buildSize}>{quant.size}</span>
                    </span>
                  </Press>
                  {picked ? <span className={styles.menuCheck}>{checked ? <DrawnTick /> : null}</span> : null}
                </div>
              );
            })}
            <div className={styles.build}>
              <span className={styles.buildMore}>{fill(HOW.more, { n: HOW.picked.quants - HOW.quants.length })}</span>
            </div>
          </div>
        </motion.div>
        <MenuRow
          model={HOW.current}
          spot="current"
          end={
            <>
              <motion.span
                className={styles.menuCheck}
                initial={false}
                animate={{ opacity: checked ? 0 : 1 }}
                transition={
                  still ? INSTANT : { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard }
                }
              >
                <Check size={12} strokeWidth={2} aria-hidden="true" />
              </motion.span>
              <RowChevron />
            </>
          }
        />
        <MenuRow model={HOW.other} end={<RowChevron />} />
      </div>
    </motion.div>
  );
}

/** The Work composer's model chip: the model's mark, its name, the build in muted words. */
function ModelChip({ base, open, down }: { base: string; open: boolean; down: boolean }): ReactElement {
  return (
    <Press down={down}>
      <span className={styles.modelChip} data-open={open || undefined}>
        <ModelLogo model={base} className={styles.chipMark} />
        <SwapText text={base} />
        <span className={styles.chipVariant}>{HOW.variant}</span>
        <ChevronUp size={12} strokeWidth={1.75} className={styles.chevron} aria-hidden="true" />
      </span>
    </Press>
  );
}

/**
 * The host's models on this Mac: on the Mac Studio's engine, Work's model chip lists the Mac Studio's models, one row
 * each with its builds inside. One build is picked, and the line over the composer says the model is on the Mac
 * Studio while the folder stays on this Mac.
 */
export function RemoteModels({ time }: { time: number }): ReactElement {
  const open = time >= MODELS.open && time < MODELS.close;
  const base = time >= MODELS.close && time < MODELS.back ? HOW.picked.base : HOW.current.base;
  return (
    <div className={styles.fit}>
      <div className={styles.panel} data-window="" inert>
        <div className={styles.titleBar}>
          <span className={styles.titleText}>{HOW.work}</span>
          <HostPill remote down={false} />
        </div>
        <div className={styles.work}>
          <Reveal shown={time >= MODELS.where && time < MODELS.back} className={styles.where}>
            <span className={styles.whereItem}>
              <Monitor size={12} strokeWidth={1.75} aria-hidden="true" />
              {fill(HOW.modelOn, { host: DEMO.hostName })}
            </span>
            <span className={styles.whereDot} aria-hidden="true">
              ·
            </span>
            <span className={styles.whereItem}>
              <Laptop size={12} strokeWidth={1.75} aria-hidden="true" />
              {fill(HOW.folderOn, { mac: DEMO.thisMac })}
            </span>
          </Reveal>
          <div className={styles.workComposer}>
            <span className={styles.composerText} data-empty="">
              {CHAT.placeholderWorkNone}
            </span>
            <div className={styles.chips}>
              <span className={styles.modelSlot}>
                <ModelChip base={base} open={open} down={pressedAt(time, MODELS.press)} />
                <AnimatePresence initial={false}>{open ? <ModelMenu key="menu" time={time} /> : null}</AnimatePresence>
              </span>
              <span className={styles.folderChip}>
                <Folder size={12} strokeWidth={1.75} aria-hidden="true" />
                {HOW.folder}
              </span>
              <span className={styles.send} data-dim="">
                <ArrowUp size={12} strokeWidth={2} aria-hidden="true" />
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/** The box between the two Macs, px. The direct line is at the cards' middle; the tile sits on top. */
const RELAY = { width: 100, height: 172 } as const;
const LINE_Y = RELAY.height / 2;
const TILE_HEIGHT = 20;
const HOST_END: XY = { x: 0, y: LINE_Y };
const CLIENT_END: XY = { x: RELAY.width, y: LINE_Y };
const TILE: XY = { x: RELAY.width / 2, y: TILE_HEIGHT / 2 };
const APEX: XY = { x: RELAY.width / 2, y: TILE_HEIGHT };
const CIPHER_TOP = TILE_HEIGHT + 2;
const CIPHER_HEIGHT = 40;
const LEG_SEAL_Y = 72;
const DIRECT_SEALED = 240;

function onLeg(from: XY, to: XY, y: number): XY {
  return { x: from.x + ((to.x - from.x) * (y - from.y)) / (to.y - from.y), y };
}

function segment(from: XY, to: XY): string {
  return `M${from.x} ${from.y}L${to.x} ${to.y}`;
}

const DIRECT_LINE = segment(CLIENT_END, HOST_END);
const CLIENT_LEG = segment(CLIENT_END, APEX);
const HOST_LEG = segment(APEX, HOST_END);
const DIRECT_SEAL: XY = { x: RELAY.width / 2, y: LINE_Y };
const HOST_LEG_SEAL = onLeg(APEX, HOST_END, LEG_SEAL_Y);
const CLIENT_LEG_SEAL = onLeg(APEX, CLIENT_END, LEG_SEAL_Y);

const TRIPS: readonly { key: string; from: number; to: number; points: readonly XY[] }[] = [
  { key: 'direct', from: AWAY.homeFrom, to: AWAY.homeTo, points: [CLIENT_END, HOST_END] },
  { key: 'up', from: AWAY.upFrom, to: AWAY.upTo, points: [CLIENT_END, APEX, TILE] },
  { key: 'down', from: AWAY.downFrom, to: AWAY.downTo, points: [TILE, APEX, HOST_END] },
];

function distance(from: XY, to: XY): number {
  return Math.hypot(to.x - from.x, to.y - from.y);
}

function pointAlong(points: readonly XY[], share: number): XY {
  let total = 0;
  for (let i = 1; i < points.length; i += 1) total += distance(points[i - 1], points[i]);
  let left = total * share;
  for (let i = 1; i < points.length; i += 1) {
    const from = points[i - 1];
    const to = points[i];
    const length = distance(from, to);
    if (left <= length || i === points.length - 1) {
      const t = length === 0 ? 1 : Math.min(1, left / length);
      return { x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t };
    }
    left -= length;
  }
  return points[0];
}

function lockAt(time: number): { key: string; at: XY } | null {
  const trip = TRIPS.find((item) => time >= item.from && time < item.to);
  if (trip === undefined) return null;
  const share = (time - trip.from) / (trip.to - trip.from);
  return { key: trip.key, at: pointAlong(trip.points, share * share * (3 - 2 * share)) };
}

function place(at: XY): CSSProperties {
  return { left: at.x, top: at.y };
}

function LineSeal({ at }: { at: XY }): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.span
      className={styles.relaySeal}
      style={place(at)}
      initial={{ opacity: 0, scale: still ? 1 : 0.6 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
      transition={still ? INSTANT : motionTokens.spring.snappy}
    >
      <ShieldCheck size={11} strokeWidth={1.75} aria-hidden="true" />
    </motion.span>
  );
}

/** The prompt on its way: it never shows the words. Between two demo ticks it moves in a straight line. */
function Lock({ at }: { at: XY }): ReactElement {
  const still = useStaticMotion();
  const tick = { duration: TOUR_TICK / 1000, ease: 'linear' } as const;
  return (
    <motion.span
      className={styles.lock}
      initial={{ opacity: 0, scale: still ? 1 : 0.6, x: at.x, y: at.y }}
      animate={{ opacity: 1, scale: 1, x: at.x, y: at.y }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
      transition={still ? INSTANT : { default: motionTokens.spring.snappy, x: tick, y: tick }}
    >
      <ShieldCheck size={9} strokeWidth={2} aria-hidden="true" />
    </motion.span>
  );
}

/** The legs run under the encrypted bytes, so the mask hides them there while the bytes show. */
function Relay({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const maskId = svgId(useId());
  const relay = time >= AWAY.relay;
  const cipher = time >= AWAY.cipherFrom && time < AWAY.cipherTo;
  const lock = lockAt(time);
  const draw = (drawn: boolean) =>
    still
      ? INSTANT
      : drawn
        ? motionX.spring.glide
        : { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard };
  return (
    <div className={styles.relay} style={{ width: RELAY.width }}>
      <svg
        className={styles.relayLines}
        width={RELAY.width}
        height={RELAY.height}
        viewBox={`0 0 ${RELAY.width} ${RELAY.height}`}
        aria-hidden="true"
      >
        <mask id={maskId} maskUnits="userSpaceOnUse" x={0} y={0} width={RELAY.width} height={RELAY.height}>
          <rect width={RELAY.width} height={RELAY.height} fill="white" />
          <AnimatePresence initial={false}>
            {cipher ? (
              <motion.rect
                key="cipher"
                y={APEX.y}
                width={RELAY.width}
                height={LEG_SEAL_Y - APEX.y}
                fill="black"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1, transition: still ? INSTANT : motionX.swap.in }}
                exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
              />
            ) : null}
          </AnimatePresence>
        </mask>
        <path className={styles.quietLine} d={DIRECT_LINE} />
        <motion.path
          className={styles.liveLine}
          d={DIRECT_LINE}
          initial={false}
          animate={{ pathLength: relay ? 0 : 1 }}
          transition={draw(!relay)}
        />
        <g mask={`url(#${maskId})`}>
          <path className={styles.quietLine} d={CLIENT_LEG} />
          <path className={styles.quietLine} d={HOST_LEG} />
          <motion.path
            className={styles.liveLine}
            d={CLIENT_LEG}
            initial={false}
            animate={{ pathLength: relay ? 1 : 0 }}
            transition={draw(relay)}
          />
          <motion.path
            className={styles.liveLine}
            d={HOST_LEG}
            initial={false}
            animate={{ pathLength: relay ? 1 : 0 }}
            transition={draw(relay)}
          />
        </g>
      </svg>
      <span className={styles.relayPort} style={place(HOST_END)} />
      <span className={styles.relayPort} style={place(CLIENT_END)} />
      <AnimatePresence initial={false}>
        {time >= DIRECT_SEALED && !relay ? <LineSeal key="direct" at={DIRECT_SEAL} /> : null}
        {time >= AWAY.sealed ? <LineSeal key="host-leg" at={HOST_LEG_SEAL} /> : null}
        {time >= AWAY.sealed ? <LineSeal key="client-leg" at={CLIENT_LEG_SEAL} /> : null}
      </AnimatePresence>
      <AnimatePresence initial={false}>{lock !== null ? <Lock key={lock.key} at={lock.at} /> : null}</AnimatePresence>
      <span className={styles.cloud} data-active={relay || undefined} style={{ ...place(TILE), height: TILE_HEIGHT }}>
        <Cloud size={12} strokeWidth={1.75} aria-hidden="true" />
        {HOW.cloud}
      </span>
      <AnimatePresence initial={false}>
        {cipher ? (
          <motion.span
            key="cipher"
            className={styles.cipherNote}
            style={{ left: RELAY.width / 2, top: CIPHER_TOP, height: CIPHER_HEIGHT }}
            initial={{ opacity: 0, y: still ? 0 : motionX.swap.rise }}
            animate={{ opacity: 1, y: 0, transition: still ? INSTANT : motionX.swap.in }}
            exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
          >
            <span className={styles.cipher}>{HOW.cipher}</span>
            <span className={styles.cannotRead}>{HOW.cannotRead}</span>
          </motion.span>
        ) : null}
      </AnimatePresence>
    </div>
  );
}

function ArrivedPrompt(): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.p
      className={styles.prompt}
      initial={{ opacity: 0, y: still ? 0 : motionX.reveal.rise }}
      animate={{
        opacity: 1,
        y: 0,
        transition: still ? INSTANT : { duration: motionX.reveal.duration, ease: motionX.reveal.ease },
      }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
    >
      {HOW.prompt}
    </motion.p>
  );
}

/**
 * Private on every path: on the same network the MacBook Air reaches the Mac Studio directly; away from home it goes
 * through the person's own Cloudflare relay. Either way the prompt crosses as a lock, readable only on the two Macs:
 * the relay sees encrypted bytes.
 */
export function RemoteAway({ time }: { time: number }): ReactElement {
  const relay = time >= AWAY.relay;
  const arrived = time >= AWAY.arrived ? 'relay' : time >= AWAY.homeTo && time < AWAY.clear ? 'direct' : null;
  return (
    <div className={styles.fit}>
      <div className={styles.panel} data-away="" inert>
        <div className={styles.awayRow}>
          <div className={styles.card} data-side="host">
            <CardHead icon={<Monitor size={14} strokeWidth={1.75} aria-hidden="true" />} name={DEMO.hostName} />
            <div className={styles.awayBody}>
              <State tone="success" text={fill(DEMO.sharing, { mode: DEMO.fullControl })} />
              <div className={styles.promptCell}>
                <AnimatePresence initial={false}>
                  {arrived !== null ? <ArrivedPrompt key={arrived} /> : null}
                </AnimatePresence>
              </div>
            </div>
          </div>
          <Relay time={time} />
          <div className={styles.card} data-side="client">
            <CardHead
              icon={<Laptop size={14} strokeWidth={1.75} aria-hidden="true" />}
              name={DEMO.clientName}
              end={DEMO.thisMac}
            />
            <div className={styles.awayBody}>
              <div className={styles.cell}>
                <Swap id={relay ? 'relay' : 'direct'} className={styles.layer}>
                  <span className={styles.network}>
                    {relay ? (
                      <Globe size={12} strokeWidth={1.75} aria-hidden="true" />
                    ) : (
                      <Wifi size={12} strokeWidth={1.75} aria-hidden="true" />
                    )}
                    {relay ? HOW.away : HOW.home}
                  </span>
                  <span className={styles.networkPath}>{relay ? HOW.relay : HOW.direct}</span>
                </Swap>
              </div>
              <p className={styles.prompt} data-sent="">
                {HOW.prompt}
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
