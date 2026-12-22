import {
  Cloud,
  CloudFog,
  CloudLightning,
  CloudRain,
  CloudSnow,
  CloudSun,
  Droplet,
  Sun,
  Wind,
  type LucideIcon,
} from 'lucide-react';
import { motion } from 'motion/react';
import type { ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { motionTokens } from '../../arc/motion-tokens';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { RangeTrack } from '../range-bar/range-track';
import styles from './day-forecast.module.css';
import { daySpans, type DayRange } from './scale';

export type Sky = keyof typeof CHAT.genui.skies;

export interface ForecastDay extends DayRange {
  id: string;
  label: string;
  sky?: Sky;
  /** 0 to 100. */
  rain?: number;
  /** Seconds until it comes in; undefined: it stands there. */
  delay?: number;
}

export interface DayForecastProps {
  days: readonly ForecastDay[];
  /** A temperature in its place: "-3°C". */
  format: (value: number) => string;
}

const ICONS: Readonly<Record<Sky, LucideIcon>> = {
  sun: Sun,
  partly: CloudSun,
  cloud: Cloud,
  fog: CloudFog,
  rain: CloudRain,
  storm: CloudLightning,
  snow: CloudSnow,
  wind: Wind,
};

function wordsOf(day: ForecastDay, format: (value: number) => string): string {
  const { low, high, sky, rain } = day;
  const ends = [low, high].flatMap((value) => (value === null ? [] : [format(value)]));
  return [
    day.label,
    sky === undefined ? undefined : CHAT.genui.skies[sky],
    ends.length === 2 ? fill(CHAT.genui.lowHigh, { low: ends[0], high: ends[1] }) : ends[0],
    rain === undefined ? undefined : fill(CHAT.genui.rainOf, { rain }),
  ]
    .filter((word) => word !== undefined)
    .join(', ');
}

/** Days under each other: the sky, the rain, and a bar from the low to the high on the scale all days share. */
export function DayForecast({ days, format }: DayForecastProps): ReactElement {
  const still = useStaticMotion();
  const spans = daySpans(days);
  const skies = days.some((day) => day.sky !== undefined);
  const rains = days.some((day) => day.rain !== undefined);
  const lows = days.some((day) => day.low !== null);
  const columns = [
    'fit-content(40%)',
    skies ? 'auto' : '',
    rains ? 'auto' : '',
    lows ? 'auto' : '',
    'minmax(40px, 1fr)',
    'auto',
  ];
  return (
    <ul className={styles.root} style={{ gridTemplateColumns: columns.filter((column) => column !== '').join(' ') }}>
      {days.map((day, index) => {
        const span = spans[index];
        const Icon = day.sky === undefined ? undefined : ICONS[day.sky];
        const comes = day.delay !== undefined;
        return (
          <motion.li
            key={day.id}
            className={styles.day}
            initial={
              comes
                ? still
                  ? { opacity: 0 }
                  : { opacity: 0, y: motionX.reveal.rise, filter: `blur(${motionTokens.blur.soft}px)` }
                : false
            }
            animate={{ opacity: 1, y: 0, filter: 'blur(0px)', transitionEnd: { filter: 'none' } }}
            transition={
              still
                ? { duration: motionTokens.duration.instant }
                : { ...motionTokens.spring.smooth, delay: day.delay ?? 0 }
            }
          >
            <span className={styles.srOnly}>{wordsOf(day, format)}</span>
            <span className={styles.label} aria-hidden="true">
              {day.label}
            </span>
            {skies ? (
              <span className={styles.sky} aria-hidden="true">
                {Icon === undefined ? null : <Icon size={16} strokeWidth={1.75} />}
              </span>
            ) : null}
            {rains ? (
              <span className={styles.rain} aria-hidden="true">
                {day.rain === undefined ? null : (
                  <>
                    <Droplet size={12} strokeWidth={1.75} />
                    {`${String(day.rain)}%`}
                  </>
                )}
              </span>
            ) : null}
            {lows ? (
              <span className={styles.low} aria-hidden="true">
                {day.low === null ? null : format(day.low)}
              </span>
            ) : null}
            <span className={styles.bar} aria-hidden="true">
              {span === null ? null : (
                <RangeTrack from={span.from} to={span.to} origin={comes ? (span.from + span.to) / 2 : undefined} />
              )}
            </span>
            <span className={styles.high} aria-hidden="true">
              {day.high === null ? null : format(day.high)}
            </span>
          </motion.li>
        );
      })}
    </ul>
  );
}
