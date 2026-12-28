import { motion } from 'motion/react';
import { type ReactElement, useState } from 'react';

import { CodeField } from '../../components/arc-x/code-field/code-field';
import { LiveDot, type LiveDotProps } from '../../components/arc-x/live-dot/live-dot';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import { Badge } from '../../components/arc/badge/badge';
import { useNow } from '../../components/wait-clock';
import { codeCells, formatMinSec, PAIRING_PIN_TTL_MS, type RemoteScope, secondsLeft } from '../../lib/remote';
import styles from './remote-pairing.module.css';

/** The countdown turns to warning at this many seconds left. */
const WARN_SECONDS = 20;

export function scopeLabel(scope: RemoteScope): string {
  return scope === 'control' ? 'Full control' : 'Engine only';
}

/** Full control reads as info, Engine only as neutral, wherever a paired device's access shows. */
export function ScopeBadge({ scope, label = scopeLabel(scope) }: { scope: RemoteScope; label?: string }): ReactElement {
  return (
    <Badge size="sm" tone={scope === 'control' ? 'info' : 'neutral'}>
      {label}
    </Badge>
  );
}

/** A status dot before a line that may wrap; the dot sits on the middle of the first line's cap height. */
export function DotLine({
  tone,
  pulse = false,
  text,
  className,
}: {
  tone: LiveDotProps['tone'];
  pulse?: boolean;
  text: string;
  className?: string;
}): ReactElement {
  return (
    <p className={className === undefined ? styles.dotLine : `${styles.dotLine} ${className}`}>
      <span className={styles.dot} aria-hidden="true">
        <LiveDot tone={tone} pulse={pulse} size={6} label={text} />
      </span>
      <span>{text}</span>
    </p>
  );
}

/** The PIN and the verification code as the other device must type them, in read-only cells. */
export function PinCodes({ pin, shortCode }: { pin: string; shortCode: string }): ReactElement {
  return (
    <div className={styles.codes}>
      <CodeField label="PIN" length={6} groups={[3, 3]} value={pin} readOnly size="lg" />
      <CodeField
        label="Verification code"
        length={8}
        groups={[4, 4]}
        separator="-"
        charset="hex"
        value={codeCells(shortCode)}
        readOnly
        size="md"
      />
    </div>
  );
}

/** The hairline drains linearly from the time left at mount to empty at `expiresAt`. */
function Drain({ expiresAt }: { expiresAt: number }): ReactElement {
  const [start] = useState(() => {
    const left = Math.max(0, expiresAt - Date.now());
    return { scale: Math.min(1, left / PAIRING_PIN_TTL_MS), seconds: left / 1000 };
  });
  return (
    <motion.span
      className={styles.fill}
      initial={{ scaleX: start.scale }}
      animate={{ scaleX: 0 }}
      transition={{ duration: start.seconds, ease: 'linear' }}
    />
  );
}

/** A 2 px hairline across the card that empties as the PIN runs out, and `Expires in m:ss`; both warn near the end. */
export function PinCountdown({ expiresAt }: { expiresAt: number }): ReactElement {
  const still = useStaticMotion();
  const now = useNow(true);
  const left = secondsLeft(expiresAt, now);
  return (
    <div className={styles.countdown} data-warn={left <= WARN_SECONDS ? '' : undefined}>
      <span className={styles.track} aria-hidden="true">
        {still ? (
          <motion.span
            className={styles.fill}
            initial={false}
            animate={{ scaleX: Math.min(1, (left * 1000) / PAIRING_PIN_TTL_MS) }}
            transition={{ duration: 0 }}
          />
        ) : (
          <Drain key={expiresAt} expiresAt={expiresAt} />
        )}
      </span>
      <span className={styles.time}>
        Expires in <SwapText text={formatMinSec(left)} granularity="char" />
      </span>
    </div>
  );
}
