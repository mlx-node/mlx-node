import {
  animate,
  motion,
  useInView,
  useMotionValue,
  useMotionValueEvent,
  usePageInView,
  useTransform,
  type AnimationPlaybackControls,
} from 'motion/react';
import { useEffect, useMemo, useRef, useState, type ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './morph-loader.module.css';
import { LOADER_SHAPES, mixSegment, segmentPath, turnShape, type LoaderStatus, type Segment } from './shapes';

export interface MorphLoaderProps {
  status: LoaderStatus;
  /** px. Default 14. */
  size?: 14 | 16 | 20;
  /** Accessible name. Omit when a word next to it says the status (then the glyph is aria-hidden). */
  label?: string;
  /** 'loading' only. False: the arcs stand still (a record of running work, not work seen right now). Default true. */
  spinning?: boolean;
  /** The caller may set `color` for pending / loading; success and error keep their tones. */
  className?: string;
}

const QUARTER = 90;

/** One stroke that turns from its last shape into `target` on the morph spring, `delay` seconds after the first. It mounts drawing `start`. */
function MorphStroke({ start, target, delay }: { start: Segment; target: Segment; delay: number }): ReactElement {
  const progress = useMotionValue(1);
  const from = useRef(start);
  const to = useRef(start);
  const d = useTransform(progress, (t) => segmentPath(mixSegment(from.current, to.current, t)));

  useEffect(() => {
    if (to.current !== target) {
      from.current = mixSegment(from.current, to.current, progress.get());
      to.current = target;
      progress.jump(0);
    }
    // A morph cut short by an effect re-run (StrictMode mounts twice) resumes instead of freezing between shapes.
    if (progress.get() >= 1) return;
    const controls = animate(progress, 1, { ...motionX.spring.morph, delay });
    return () => controls.stop();
  }, [target, delay, progress]);

  return <motion.path d={d} />;
}

/** A check or a cross that mounted settled: nothing moves, so it watches neither the viewport nor the page. */
function StillLoader({ status, size = 14, label, className }: MorphLoaderProps): ReactElement {
  const labelled = label !== undefined && label.length > 0;
  return (
    <svg
      className={cn(styles.root, className)}
      viewBox="0 0 24 24"
      width={size}
      height={size}
      data-status={status}
      role={labelled ? 'img' : undefined}
      aria-label={labelled ? label : undefined}
      aria-hidden={labelled ? undefined : true}
    >
      <g>
        {LOADER_SHAPES[status].map((segment, index) => (
          <path key={index} d={segmentPath(segment)} />
        ))}
      </g>
    </svg>
  );
}

/**
 * The ring that ends in a check or a cross. Always four strokes, so the shapes morph instead of swapping. One that
 * mounts settled draws the still glyph until its status moves again.
 */
export function MorphLoader(props: MorphLoaderProps): ReactElement {
  const [still, setStill] = useState<{ status: LoaderStatus | null; from?: LoaderStatus }>(() => ({
    status: props.status === 'success' || props.status === 'error' ? props.status : null,
  }));
  if (still.status !== null && still.status !== props.status) setStill({ status: null, from: still.status });
  if (still.status !== null && still.status === props.status) return <StillLoader {...props} />;
  return <LiveLoader {...props} from={still.from} />;
}

/** `from`: the shape a still glyph drew before its status moved; the first draw morphs from it. */
function LiveLoader({
  status,
  size = 14,
  label,
  spinning = true,
  className,
  from,
}: MorphLoaderProps & { from?: LoaderStatus }): ReactElement {
  const staticMotion = useStaticMotion();
  const svgRef = useRef<SVGSVGElement | null>(null);
  const groupRef = useRef<SVGGElement | null>(null);
  const inView = useInView(svgRef);
  const pageVisible = usePageInView();
  const angle = useMotionValue(0);
  const [quarters, setQuarters] = useState(0);
  const turning = !staticMotion && status === 'loading' && spinning && inView && pageVisible;

  useMotionValueEvent(angle, 'change', (deg) => {
    groupRef.current?.setAttribute('transform', `rotate(${deg} 12 12)`);
  });

  useEffect(() => {
    if (staticMotion) return;
    let controls: AnimationPlaybackControls | undefined;
    if (turning) {
      const start = angle.get();
      controls = animate(angle, start + 360, { duration: motionX.spin, ease: 'linear', repeat: Infinity });
    } else if (status !== 'loading') {
      const current = angle.get();
      const rest = Math.ceil(current / QUARTER) * QUARTER;
      setQuarters(Math.round(rest / QUARTER));
      if (rest !== current) controls = animate(angle, rest, motionX.spring.morph);
    }
    return () => controls?.stop();
  }, [turning, status, staticMotion, angle]);

  const targets = useMemo(() => turnShape(LOADER_SHAPES[status], quarters), [status, quarters]);
  // Plain paths until the drawn shape first changes; the morph then starts from the shape these paths drew.
  const [drawn, setDrawn] = useState({ status: from ?? status, quarters, morph: false });
  if (!drawn.morph && (drawn.status !== status || drawn.quarters !== quarters)) {
    setDrawn(staticMotion ? { status, quarters, morph: false } : { ...drawn, morph: true });
  }
  const starts = useMemo(() => turnShape(LOADER_SHAPES[drawn.status], drawn.quarters), [drawn.status, drawn.quarters]);
  const labelled = label !== undefined && label.length > 0;

  return (
    <svg
      ref={svgRef}
      className={cn(styles.root, className)}
      viewBox="0 0 24 24"
      width={size}
      height={size}
      data-status={status}
      role={labelled ? 'img' : undefined}
      aria-label={labelled ? label : undefined}
      aria-hidden={labelled ? undefined : true}
    >
      {staticMotion ? (
        <g>
          {LOADER_SHAPES[status].map((segment, index) => (
            <path key={index} d={segmentPath(segment)} />
          ))}
        </g>
      ) : (
        <g ref={groupRef}>
          {targets.map((segment, index) =>
            drawn.morph ? (
              <MorphStroke
                key={index}
                start={starts[index]}
                target={segment}
                delay={index * motionTokens.stagger.item}
              />
            ) : (
              <path key={index} d={segmentPath(segment)} />
            ),
          )}
        </g>
      )}
    </svg>
  );
}
