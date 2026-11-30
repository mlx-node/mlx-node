import { useEffect, useLayoutEffect, useState, type CSSProperties, type ReactElement } from 'react';

import { TextShimmer } from '../../arc/text-shimmer/text-shimmer';
import shimmer from '../../arc/text-shimmer/text-shimmer.module.css';
import { useRichMotion } from '../motion/use-entrance';
import { SwapText } from '../swap-text/swap-text';
import styles from './live-label.module.css';

export interface LiveLabelProps {
  /** The label only; icons, counts and timers go beside it. */
  children: string;
  /** True only while the latest data reports this work as running. */
  active: boolean;
  /** Default 'span'. */
  as?: 'span' | 'div' | 'p';
  className?: string;
}

/** Long enough for every TextShimmer motion after a change: the band gliding off, the settle and a new label's width spring. */
const SETTLE_MS = 1_000;

// Arc TextShimmer's shimmerImage(0, 1), its paint at rest; any other paint changes the label's colour when it wakes.
const REST_BASE = 'color-mix(in oklab, var(--ts-highlight) 100.0%, var(--ts-base))';
const REST_STOPS = [
  ['0.0%', '-4.400em'],
  ['50.0%', '-3.300em'],
  ['90.0%', '-2.640em'],
  ['100.0%', '-2.200em'],
  ['90.0%', '-1.760em'],
  ['50.0%', '-1.100em'],
  ['0.0%', '0.000em'],
] as const;
const REST_PAINT: CSSProperties = {
  backgroundImage: `linear-gradient(90deg, ${REST_BASE}, ${REST_STOPS.map(([mix, at]) => `color-mix(in oklab, var(--ts-highlight) ${mix}, ${REST_BASE}) calc(0.00% + ${at})`).join(', ')}, ${REST_BASE})`,
};

/** 'wake': TextShimmer is mounted with the resting props for one commit, so a change from rest animates as it did on a mounted one. */
type Phase = 'rest' | 'wake' | 'live';

/** The one place that mounts Arc TextShimmer: a label of work that is running now. At rest it is TextShimmer's markup, without the motion. */
export function LiveLabel({ children, active, as = 'span', className }: LiveLabelProps): ReactElement {
  const rich = useRichMotion();
  const [phase, setPhase] = useState<Phase>(active ? 'live' : 'rest');
  const [restText, setRestText] = useState(children);
  if (rich && phase === 'rest' && (active || children !== restText)) setPhase('wake');

  useLayoutEffect(() => {
    if (phase === 'wake') setPhase('live');
  }, [phase]);

  useEffect(() => {
    if (phase !== 'live' || active) return;
    const timer = setTimeout(() => {
      setRestText(children);
      setPhase('rest');
    }, SETTLE_MS);
    return () => clearTimeout(timer);
  }, [phase, active, children]);

  const Tag = as;
  if (!rich) {
    return (
      <Tag className={className}>
        <SwapText text={children} />
      </Tag>
    );
  }
  const shimmerClass = className === undefined ? styles.shimmer : `${styles.shimmer} ${className}`;
  if (phase === 'rest') {
    return (
      <Tag className={`${shimmer.shimmer} ${shimmerClass}`} data-state="idle">
        <span className={shimmer.stage}>
          <span className={shimmer.label} style={REST_PAINT}>
            {children}
          </span>
        </span>
      </Tag>
    );
  }
  return (
    <TextShimmer as={as} className={shimmerClass} active={phase === 'live' && active}>
      {phase === 'wake' ? restText : children}
    </TextShimmer>
  );
}
