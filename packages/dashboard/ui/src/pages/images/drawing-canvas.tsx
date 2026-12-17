import { useInView, usePageInView } from 'motion/react';
import { useEffect, useLayoutEffect, useRef, type ReactElement } from 'react';

import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import type { ImageJob } from '../../lib/images/types';
import styles from './drawing.module.css';
import { NoisePainter } from './noise-painter';

export interface DrawingCanvasProps {
  /** The run as it was last seen. */
  job: ImageJob;
  /** The picture the run changes. */
  baseUrl: string | null;
  /** The new picture lies under the canvas: the noise goes away, then `onSettled`. */
  settling?: boolean;
  onSettled?: () => void;
}

/** The run's preview under its noise. It draws only while the page is visible, the canvas in view and motion allowed. */
export function DrawingCanvas({ job, baseUrl, settling = false, onSettled }: DrawingCanvasProps): ReactElement {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const painter = useRef<NoisePainter | null>(null);
  painter.current ??= new NoisePainter();
  const still = useStaticMotion();
  const inView = useInView(ref);
  const pageVisible = usePageInView();
  const running = !still && inView && pageVisible;
  const done = useRef(onSettled);
  done.current = onSettled;

  const share = job.totalSteps > 0 ? job.step / job.totalSteps : 0;
  const drawing = job.status === 'drawing' || job.status === 'finishing';
  const preview = job.preview?.dataUrl ?? null;

  const once = (): void => {
    if (ref.current !== null) painter.current?.paint(ref.current, performance.now(), true);
  };

  useEffect(() => painter.current?.setBase(baseUrl), [baseUrl]);

  useLayoutEffect(() => {
    painter.current?.setState({ share, drawing });
    if (still) once();
  }, [share, drawing, still]);

  useEffect(() => {
    if (preview === null) return;
    painter.current?.setPreview(preview, () => {
      if (still) once();
    });
  }, [preview, still]);

  useEffect(() => {
    if (!settling) return;
    // With no motion, or with nobody to see it, the picture is simply there.
    if (running) painter.current?.settle();
    else done.current?.();
  }, [settling, running]);

  useEffect(() => {
    if (!running) {
      once();
      return;
    }
    let frame = 0;
    let tick = -1;
    const loop = (now: number): void => {
      frame = requestAnimationFrame(loop);
      const next = Math.floor((now * motionX.orb.rate) / 1000);
      if (next === tick || ref.current === null || painter.current === null) return;
      tick = next;
      painter.current.paint(ref.current, now, false);
      if (!painter.current.settled(now)) return;
      cancelAnimationFrame(frame);
      done.current?.();
    };
    frame = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(frame);
  }, [running]);

  return <canvas ref={ref} className={styles.canvas} aria-hidden="true" />;
}
