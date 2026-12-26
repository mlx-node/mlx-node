// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { Mic, Sparkles } from 'lucide-react';
import { motion } from 'motion/react';
import { type ReactElement, type ReactNode } from 'react';

import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { motionTokens } from '../components/arc/motion-tokens';
import { WorkRow } from '../components/tool-rows';
import type { DemoKey } from '../lib/changelog';
import type { TranscriptEntry } from '../lib/types';
import { workCallOf } from '../lib/work-tools';
import styles from './whats-new-demos.module.css';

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

/** A still icon for highlights without a walkthrough. */
export function demoFor(key: DemoKey | undefined): ReactNode | ((time: number) => ReactNode) {
  const Icon = key === 'voice-input' ? Mic : Sparkles;
  return (
    <div className={styles.iconTile}>
      <Icon size={24} strokeWidth={1.75} aria-hidden="true" />
    </div>
  );
}

export function posterFor(_key: DemoKey | undefined): number | undefined {
  return undefined;
}
