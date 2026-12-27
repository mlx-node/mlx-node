// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { AudioLines, Check, Mic, Sparkles, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type ReactElement, type ReactNode } from 'react';

import { Composer } from '../components/arc-x/composer/composer';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { LiveLabel } from '../components/arc-x/live-label/live-label';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { RECORDING_TICK, RecordingBar } from '../components/arc-x/recording-bar/recording-bar';
import { StageSwap } from '../components/arc-x/stage-swap/stage-swap';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import { WorkRow } from '../components/tool-rows';
import type { DemoKey } from '../lib/changelog';
import { CHAT } from '../lib/chat-strings';
import type { TranscriptEntry } from '../lib/types';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { workCallOf } from '../lib/work-tools';
import styles from './whats-new-demos.module.css';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

export const NOOP = (): void => {};

/** A press, a short scale on the snappy spring: `down` shrinks the buttons that `className` gives `scale: var(--press)`. */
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

/** What is typed of `text` at `time`, from `from` to `to`. */
export function typedAt(text: string, time: number, from: number, to: number): string {
  return text.slice(0, Math.ceil(part(time, from, to) * text.length));
}

/** A Work row as the thread draws it. */
export function DemoWorkRow({ entry, folder }: { entry: ToolEntry; folder: string | null }): ReactElement | null {
  const call = workCallOf(entry, folder);
  if (call === null) return null;
  return (
    <WorkRow
      entry={entry}
      call={call}
      live={entry.status === 'in_progress'}
      temp={null}
      folder={folder}
      asking={false}
    />
  );
}

/** ms: the microphone is pressed, words are said, cleaned up, checked and put in the box. */
const VOICE_AT = {
  press: 400,
  open: 560,
  finish: 2700,
  heard: 2860,
  said: 3300,
  text: 4200,
  insert: 4900,
  landed: 5060,
} as const;

const VOICE_STEPS = ['record', 'work', 'review'];

/** The loudness of one sample of the demo's voice, 0 to 1: syllables inside words. */
function voiceLevel(sample: number): number {
  if (sample < 0) return 0;
  return 0.12 + 0.88 * Math.abs(Math.sin(sample * 0.83)) * Math.abs(Math.sin(sample * 0.19 + 0.7));
}

/** The same between two samples, so the wave glides on the tour's clock. */
function voiceLevelAt(sample: number): number {
  const from = Math.floor(sample);
  return voiceLevel(from) + (voiceLevel(from + 1) - voiceLevel(from)) * (sample - from);
}

/** Words said into the composer: the real recording bar over the real message box. */
function VoiceInput({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = VOICE_AT;
  const voice = CHAT.voice;
  const now = (time - at.open) / RECORDING_TICK;
  const step = time < at.heard ? 'record' : time < at.text ? 'work' : 'review';
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.voice}`} inert>
        <AnimatePresence initial={false}>
          {time >= at.open && time < at.landed ? (
            <motion.div
              key="panel"
              className={styles.voicePanel}
              initial={still ? false : { opacity: 0, y: 5, scale: 0.97 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, transition: still ? INSTANT : { duration: motionTokens.duration.instant } }}
              transition={still ? INSTANT : motionTokens.spring.snappy}
            >
              <p className={styles.voiceHead}>
                <AudioLines size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>{voice.label}</span>
                <X size={16} strokeWidth={1.75} aria-hidden="true" />
              </p>
              <StageSwap stage={step} order={VOICE_STEPS.indexOf(step)}>
                {step === 'record' ? (
                  <PressIn down={pressedAt(time, at.finish)} className={styles.voiceRecord}>
                    <RecordingBar
                      level={null}
                      sampleAt={(ago) => voiceLevelAt(now - ago)}
                      elapsed={time - at.open}
                      cancelLabel={voice.cancel}
                      finishLabel={voice.finish}
                      onCancel={NOOP}
                      onFinish={NOOP}
                    />
                    <p className={styles.voiceNote}>{voice.speak}</p>
                  </PressIn>
                ) : step === 'work' ? (
                  <div className={styles.voiceStep}>
                    {time >= at.said ? (
                      <p className={styles.voiceWords}>
                        <span>{voice.said}</span>
                        {DEMO.voiceSaid}
                      </p>
                    ) : null}
                    <LiveLabel active>{time >= at.said ? voice.cleaning : voice.recognizing}</LiveLabel>
                  </div>
                ) : (
                  <PressIn down={pressedAt(time, at.insert)} className={styles.voiceStep}>
                    <p className={styles.voiceWords} data-field="">
                      {DEMO.voiceText}
                    </p>
                    <Button size="sm">
                      <Check size={14} aria-hidden="true" />
                      {voice.insert}
                    </Button>
                  </PressIn>
                )}
              </StageSwap>
            </motion.div>
          ) : null}
        </AnimatePresence>
        <Composer
          value={time >= at.landed ? DEMO.voiceText : ''}
          onValueChange={NOOP}
          placeholder={CHAT.placeholderChat}
          phase="idle"
          onSend={NOOP}
          onStop={NOOP}
          tools={<ModelBadge name={DEMO.remoteModel} showLogo size="sm" />}
          voice={
            <PressIn down={pressedAt(time, at.press)} className={styles.voiceMic}>
              <IconButton label={voice.label} size="md" tooltip={false} icon={<Mic size={17} aria-hidden="true" />} />
            </PressIn>
          }
        />
      </div>
    </div>
  );
}

/** The demo of a highlight, as a function of the loop time; a still icon when it has none. */
export function demoFor(key: DemoKey | undefined): ReactNode | ((time: number) => ReactNode) {
  if (key === 'voice-input') return (time: number) => <VoiceInput time={time} />;
  return (
    <div className={styles.iconTile}>
      <Sparkles size={24} strokeWidth={1.75} aria-hidden="true" />
    </div>
  );
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  return key === 'voice-input' ? 4600 : undefined;
}
