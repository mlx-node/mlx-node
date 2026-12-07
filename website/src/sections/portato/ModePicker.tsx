import { motionX } from '@dashboard/components/arc-x/motion/motion';
import { useStaticMotion } from '@dashboard/components/arc-x/motion/use-static-motion';
import { motionTokens } from '@dashboard/components/arc/motion-tokens';
import SegmentedControl, { type Segment } from '@dashboard/components/arc/segmented-control/segmented-control';
import type { PermissionMode } from '@dashboard/lib/chat-types';
import settings from '@dashboard/pages/settings/settings.module.css';
import { AnimatePresence, animate, motion, type AnimationPlaybackControls, type Transition } from 'motion/react';
import { useLayoutEffect, useRef, useState } from 'react';

import {
  EXAMPLE_ATTRIBUTE,
  EXAMPLES_ATTRIBUTE,
  MODE_ICONS,
  MODE_TONES,
  MODES,
  modeName,
  modeNote,
  PERMISSION_LABEL,
} from '../../portato/permission-modes';
import { LIVE_ATTRIBUTE } from '../../portato/portal.site';
import { IslandIds } from '../../ui/IslandIds';
import '../../portato/portato.css';
import styles from './ModePicker.module.css';

const OPTIONS: Segment[] = MODES.map((mode) => ({
  value: mode,
  label: modeName(mode),
  accessory: (
    <span className={settings.segmentIcon} aria-hidden="true">
      {MODE_ICONS[mode]}
    </span>
  ),
}));

/** The note under the control, as DefaultModePanel in the app's Settings › Coding: height and text move together. */
function ModePanel({ mode }: { mode: PermissionMode }) {
  const still = useStaticMotion();
  const inner = useRef<HTMLDivElement | null>(null);
  const [height, setHeight] = useState<number | null>(null);
  useLayoutEffect(() => {
    const node = inner.current;
    if (node === null) return;
    const measure = (): void => setHeight(node.offsetHeight);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  const swap: Transition = still
    ? { duration: 0 }
    : { duration: motionX.swap.in.duration, ease: [...motionX.swap.in.ease] };
  return (
    <motion.div
      className={settings.modePanel}
      data-tone={MODE_TONES[mode]}
      initial={false}
      animate={height === null ? undefined : { height }}
      transition={still ? { duration: 0 } : motionTokens.spring.smooth}
    >
      <div ref={inner} className={settings.modePanelInner} aria-live="polite">
        <AnimatePresence mode="popLayout" initial={false}>
          <motion.div
            key={mode}
            className={settings.modePanelLine}
            initial={{ opacity: 0, y: still ? 0 : motionX.reveal.rise }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, transition: still ? { duration: 0 } : { duration: motionX.swap.out.duration } }}
            transition={swap}
          >
            <span className={settings.modePanelIcon} aria-hidden="true">
              {MODE_ICONS[mode]}
            </span>
            <p className={settings.modePanelText}>{modeNote(mode)}</p>
          </motion.div>
        </AnimatePresence>
      </div>
    </motion.div>
  );
}

/** Room for the frames' shadow while the box clips its height. */
const SHADOW_ROOM = '16px';

/**
 * Shows `mode`'s example of the edit (ModeExamples.tsx, server HTML beside the picker): the outgoing one fades, the
 * new one fades in with a small rise, and the box's height follows on the smooth spring. Reduced motion: at once.
 */
function showExample(mode: PermissionMode, still: boolean, running: AnimationPlaybackControls[]): void {
  const box = document.querySelector<HTMLElement>(`[${EXAMPLES_ATTRIBUTE}]`);
  if (box === null) return;
  for (const controls of running.splice(0)) controls.stop();
  const frames = [...box.querySelectorAll<HTMLElement>(`[${EXAMPLE_ATTRIBUTE}]`)];
  const next = frames.find((frame) => frame.getAttribute(EXAMPLE_ATTRIBUTE) === mode);
  if (next === undefined) return;
  const from = box.getBoundingClientRect().height;
  const leaving = still ? [] : frames.filter((frame) => frame !== next && !frame.hidden);
  for (const frame of frames) {
    frame.style.opacity = '';
    frame.style.transform = '';
    frame.hidden = frame !== next && !leaving.includes(frame);
  }
  box.style.height = '';
  box.style.overflow = '';
  if (still || leaving.length === 0) return;
  const to = next.getBoundingClientRect().height;
  box.style.height = `${from}px`;
  box.style.overflow = 'clip';
  box.style.overflowClipMargin = SHADOW_ROOM;
  const height = animate(box, { height: [from, to] }, motionTokens.spring.smooth);
  void height.then(() => {
    box.style.height = '';
    box.style.overflow = '';
  });
  const out = animate(leaving, { opacity: [1, 0] }, { duration: motionX.swap.out.duration });
  void out.then(() => {
    for (const frame of leaving) {
      frame.hidden = true;
      frame.style.opacity = '';
    }
  });
  const rise = animate(
    next,
    { opacity: [0, 1], y: [motionX.reveal.rise, 0] },
    { duration: motionX.swap.in.duration, ease: [...motionX.swap.in.ease] },
  );
  running.push(height, out, rise);
}

/**
 * The permission modes of Work, with the app's own control and note from Settings › Coding, inside a live `.portato`
 * scope so the app's styles and motion apply. It changes nothing but the note and the example of the edit beside it.
 * Starts on Ask, as a new conversation does. Without JavaScript the section shows the three modes as a list instead
 * (ChatWork.tsx), and the example shows Ask.
 */
export default function ModePicker() {
  const [mode, setMode] = useState<PermissionMode>('ask');
  const still = useStaticMotion();
  const running = useRef<AnimationPlaybackControls[]>([]);
  return (
    <IslandIds name="mode-picker">
      <div className={`portato ${styles.picker}`} {...{ [LIVE_ATTRIBUTE]: '' }} data-js-only="">
        <div className={settings.modeControl} data-tone={MODE_TONES[mode]}>
          <SegmentedControl
            label={PERMISSION_LABEL}
            options={OPTIONS}
            value={mode}
            onValueChange={(value) => {
              const next = MODES.find((item) => item === value);
              if (next === undefined) return;
              setMode(next);
              showExample(next, still, running.current);
            }}
          />
        </div>
        <ModePanel mode={mode} />
      </div>
    </IslandIds>
  );
}
