import { ArrowUp, Check, ChevronDown, Laptop, Monitor, ShieldCheck } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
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
const PIN_SECONDS = 120;

/** The still frame under reduced motion, and the frame the website rests on. */
export const REMOTE_PAIR_POSTER = 4600;
export const REMOTE_PAIR_END = 4600;
export const REMOTE_SWITCH_POSTER = 5400;
export const REMOTE_SWITCH_END = 5400;

/** ms: the laptop types the PIN, checks the code and pairs; the line between the Macs is drawn. */
const PAIR = {
  typeFrom: 900,
  typeStep: 200,
  code: 2300,
  press: 2900,
  loading: 3060,
  paired: 3600,
  host: 3800,
  sealed: 3900,
} as const;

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

function twoDigits(value: number): string {
  return value < 10 ? `0${value}` : String(value);
}

/** The host's countdown, as Settings › Remote words it, ticking down by the seconds of the demo. */
function expiresText(time: number): string {
  const left = Math.max(0, PIN_SECONDS - Math.floor(time / 1000));
  return fill(DEMO.expiresIn, { m: Math.floor(left / 60), s: twoDigits(left % 60) });
}

/** The PIN as the host shows it: two groups of three digits. */
function groupedPin(): string {
  return `${DEMO.pinDigits.slice(0, 3)} ${DEMO.pinDigits.slice(3)}`;
}

function CardHead({ icon, name, end }: { icon: ReactNode; name: string; end: ReactNode }): ReactElement {
  return (
    <div className={styles.cardHead}>
      <span className={styles.cardName}>
        {icon}
        <span>{name}</span>
      </span>
      <span className={styles.cardEnd}>{end}</span>
    </div>
  );
}

/** One slot of the PIN field: its digit rises in as it is typed; the next empty slot has the focus border. */
function PinSlot({ digit, typed, focus }: { digit: string; typed: boolean; focus: boolean }): ReactElement {
  const still = useStaticMotion();
  return (
    <span className={styles.slot} data-focus={focus || undefined}>
      <AnimatePresence initial={false}>
        {typed ? (
          <motion.span
            key="digit"
            initial={{ opacity: 0, y: still ? 0 : 2 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, transition: INSTANT }}
            transition={still ? INSTANT : { duration: motionTokens.duration.fast, ease: motionTokens.ease.enter }}
          >
            {digit}
          </motion.span>
        ) : null}
      </AnimatePresence>
    </span>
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

/**
 * Pairing: the Mac Studio shares and shows its PIN and code; the MacBook Air types the PIN, sees the same code and
 * pairs. The line between them turns solid, and the host lists the laptop as a paired device.
 */
export function RemotePair({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const digits = DEMO.pinDigits;
  const typed =
    time < PAIR.typeFrom ? 0 : Math.min(digits.length, Math.floor((time - PAIR.typeFrom) / PAIR.typeStep) + 1);
  const paired = time >= PAIR.paired;
  return (
    <div className={styles.fit}>
      <div className={styles.panel} data-pair="" inert>
        <div className={styles.pairRow}>
          <div className={styles.card} data-side="host">
            <CardHead
              icon={<Monitor size={14} strokeWidth={1.75} aria-hidden="true" />}
              name={DEMO.hostName}
              end={
                <>
                  <LiveDot tone="accent" size={6} label={DEMO.sharing} />
                  {DEMO.sharing}
                </>
              }
            />
            <div className={styles.cell}>
              {time < PAIR.host ? (
                <Swap id="pin" className={styles.layer}>
                  <span className={styles.label}>{DEMO.pairingPin}</span>
                  <span className={styles.pinCode}>{groupedPin()}</span>
                  <span className={styles.meta}>
                    <span>{fill(DEMO.code, { code: DEMO.shortCode })}</span>
                    <span>{expiresText(time)}</span>
                  </span>
                </Swap>
              ) : (
                <Swap id="devices" className={styles.layer}>
                  <span className={styles.label}>{DEMO.pairedDevices}</span>
                  <span className={styles.device}>
                    <span className={styles.deviceId}>
                      <Laptop size={12} strokeWidth={1.75} aria-hidden="true" />
                      <span className={styles.deviceName}>{DEMO.clientName}</span>
                    </span>
                    <span className={styles.online}>
                      <LiveDot tone="success" size={6} label={DEMO.online} />
                      {DEMO.online}
                    </span>
                  </span>
                </Swap>
              )}
            </div>
          </div>
          <Wire paired={paired} sealed={time >= PAIR.sealed} />
          <div className={styles.card} data-side="client">
            <CardHead
              icon={<Laptop size={14} strokeWidth={1.75} aria-hidden="true" />}
              name={DEMO.clientName}
              end={DEMO.thisMac}
            />
            <div className={styles.layer}>
              <span className={styles.label}>{DEMO.pin}</span>
              <span className={styles.slots}>
                {Array.from({ length: digits.length }, (_, index) => (
                  <PinSlot key={index} digit={digits.charAt(index)} typed={index < typed} focus={index === typed} />
                ))}
              </span>
              <div className={styles.confirmRow}>
                <Reveal shown={time >= PAIR.code} className={styles.codeMatch}>
                  <span>{fill(DEMO.code, { code: DEMO.shortCode })}</span>
                  <Check size={12} strokeWidth={2} aria-hidden="true" />
                </Reveal>
                <span className={styles.action}>
                  <AnimatePresence initial={false}>
                    {paired ? (
                      <motion.span
                        key="paired"
                        className={styles.actionLayer}
                        initial={{ opacity: 0, scale: still ? 1 : 0.96 }}
                        animate={{ opacity: 1, scale: 1 }}
                        exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
                        transition={still ? INSTANT : motionX.spring.morph}
                      >
                        <span className={styles.paired}>
                          <LiveDot tone="success" size={6} label={DEMO.paired} />
                          {DEMO.paired}
                        </span>
                      </motion.span>
                    ) : (
                      <motion.span
                        key="pair"
                        className={styles.actionLayer}
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 1, transition: still ? INSTANT : motionX.swap.in }}
                        exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
                      >
                        <Press down={pressedAt(time, PAIR.press)}>
                          <Button
                            tabIndex={-1}
                            size="sm"
                            variant="primary"
                            loading={time >= PAIR.loading && time < PAIR.paired}
                          >
                            {DEMO.pair}
                          </Button>
                        </Press>
                      </motion.span>
                    )}
                  </AnimatePresence>
                </span>
              </div>
            </div>
          </div>
        </div>
        <Reveal as="p" shown={time >= PAIR.sealed} className={styles.note}>
          {fill(DEMO.pairNote, { group: DEMO.pqGroup })}
        </Reveal>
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
