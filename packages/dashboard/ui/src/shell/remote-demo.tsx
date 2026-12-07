import { ArrowUp, Check, ChevronDown, Laptop, Monitor, ShieldCheck } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { CodeField } from '../components/arc-x/code-field/code-field';
import { DrawnCheck } from '../components/arc-x/drawn-check/drawn-check';
import { LiveDot, type LiveDotProps } from '../components/arc-x/live-dot/live-dot';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { StageSwap } from '../components/arc-x/stage-swap/stage-swap';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import { CHAT, fill } from '../lib/chat-strings';
import { WHATS_NEW } from '../lib/whats-new-strings';
import styles from './remote-demo.module.css';

/*
 * The Remote pairing demos: Settings › Remote on two Macs, and the title-bar host switcher, drawn small with example
 * data. Each is a pure function of its time in ms. The What's new window loops them; the website plays each once to
 * its END frame and draws that frame without script. This file is the website's too: it imports only Arc parts,
 * motion, icons and strings, never a page or another shell file.
 */

const DEMO = WHATS_NEW.demo;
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
          <Button tabIndex={-1} size="sm" variant="ghost">
            {DEMO.deny}
          </Button>
          <Press down={pressedAt(time, PAIR.approve)}>
            <Button tabIndex={-1} size="sm" variant="primary">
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
            <Button tabIndex={-1} size="sm" variant="primary">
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
          <Button tabIndex={-1} size="sm" variant="primary" loading={time >= PAIR.loading}>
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
 * paired device.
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

/** The title-bar pill: this Mac, or the paired Mac whose engine this Mac uses, tinted. */
function HostPill({ remote, down }: { remote: boolean; down: boolean }): ReactElement {
  const still = useStaticMotion();
  const label = remote ? fill(DEMO.onHostEngine, { host: DEMO.hostName }) : DEMO.thisMac;
  return (
    <Press down={down}>
      <span className={styles.trigger} data-remote={remote || undefined}>
        <LiveDot tone={remote ? 'success' : 'neutral'} pulse={remote} size={6} label={label} />
        <span className={styles.triggerLabel}>
          <AnimatePresence mode="popLayout" initial={false}>
            <motion.span
              key={label}
              initial={{ opacity: 0, y: still ? 0 : motionX.swap.rise }}
              animate={{ opacity: 1, y: 0, transition: still ? INSTANT : motionX.swap.in }}
              exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
            >
              {label}
            </motion.span>
          </AnimatePresence>
        </span>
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
              tabIndex={-1}
              size="sm"
              variant={engineOn ? 'primary' : 'secondary'}
              loading={time >= SWITCH.loading && time < SWITCH.active}
            >
              {DEMO.useEngine}
            </Button>
          </Press>
          <Button tabIndex={-1} size="sm" variant="secondary">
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
