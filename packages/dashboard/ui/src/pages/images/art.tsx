/** Small drawings for the pages that have no picture to show yet. Their colors are tokens, so both themes fit. */

import type { ReactElement } from 'react';

import styles from './art.module.css';

const TRUNKS = [
  { x: 12, w: 9 },
  { x: 33, w: 6 },
  { x: 84, w: 7 },
  { x: 102, w: 10 },
] as const;

function Poster(): ReactElement {
  return (
    <g>
      <rect className={styles.posterSky} width="120" height="120" />
      <circle className={styles.posterSun} cx="60" cy="46" r="27" />
      <path className={styles.posterBack} d="M0 78q22-16 44-6t40-4 36-2v54H0z" />
      {TRUNKS.map(({ x, w }) => (
        <g key={x}>
          <rect className={styles.bark} x={x} width={w} height="104" />
          <path
            className={styles.barkMark}
            d={`M${x} 18h${w * 0.5}v2h-${w * 0.5}zM${x + w * 0.4} 37h${w * 0.6}v2h-${w * 0.6}zM${x} 58h${w * 0.6}v2h-${w * 0.6}zM${x + w * 0.5} 80h${w * 0.5}v2h-${w * 0.5}z`}
          />
        </g>
      ))}
      <path className={styles.foxBack} d="M76 102c13 1 17-9 14-20 9 9 9 27-8 30z" />
      <path className={styles.fox} d="M44 110c0-18 5-28 16-28s18 12 18 28z" />
      <path className={styles.fox} d="M43 62l7 8h18l7-8 2 16-18 17-18-17z" />
      <path className={styles.foxFace} d="M47 83l12 12 12-12-7-1-5 5-5-5z" />
      <circle className={styles.ink} cx="53" cy="79" r="1.6" />
      <circle className={styles.ink} cx="65" cy="79" r="1.6" />
      <circle className={styles.ink} cx="59" cy="93" r="2" />
      <path className={styles.posterFront} d="M0 104q28-9 60 0t60-2v18H0z" />
    </g>
  );
}

interface Block {
  x: number;
  y: number;
  h: number;
  tone: 'a' | 'b' | 'c';
}

const BLOCKS: readonly Block[] = [
  { x: 60, y: 46, h: 30, tone: 'b' },
  { x: 36, y: 60, h: 38, tone: 'a' },
  { x: 84, y: 60, h: 22, tone: 'c' },
  { x: 60, y: 74, h: 18, tone: 'a' },
  { x: 36, y: 88, h: 12, tone: 'c' },
  { x: 84, y: 88, h: 26, tone: 'b' },
];

function City(): ReactElement {
  return (
    <g>
      <rect className={styles.night} width="120" height="120" />
      <path className={styles.ground} d="M60 32l54 32-54 32L6 64z" />
      <path className={styles.groundSide} d="M6 64l54 32v10L6 74zM114 64L60 96v10l54-32z" />
      {BLOCKS.map(({ x, y, h, tone }) => (
        <g key={`${x}-${y}`} transform={`translate(${x} ${y - h})`} data-tone={tone} className={styles.block}>
          <path className={styles.roof} d="M0-11l19 11L0 11-19 0z" />
          <path className={styles.left} d={`M-19 0L0 11v${h}L-19 ${h}z`} />
          <path className={styles.right} d={`M19 0L0 11v${h}L19 ${h}z`} />
          <path
            className={styles.lit}
            d={`M-14 ${8 + h * 0.2}l5 3v5l-5-3zM-7 ${12 + h * 0.2}l4 2.4v5l-4-2.4zM5 ${13 + h * 0.25}l9-5.4v4l-9 5.4z`}
          />
        </g>
      ))}
      <path className={styles.rain} d="M16 10l-4 14M38 4l-4 14M78 8l-4 14M104 14l-4 14M24 92l-4 14M98 94l-4 14" />
    </g>
  );
}

function Product(): ReactElement {
  return (
    <g>
      <rect className={styles.studio} width="120" height="120" />
      <path className={styles.studioFloor} d="M0 84h120v36H0z" />
      <ellipse className={styles.shade} cx="60" cy="100" rx="38" ry="5" />
      <path className={styles.leg} d="M36 88h4l-2 12h-3zM80 88h4l1 12h-3z" />
      <path className={styles.chairBack} d="M33 66c-3-26 6-36 27-36s30 10 27 36z" />
      <path className={styles.chairFold} d="M47 34c-4 9-4 22-2 32M73 34c4 9 4 22 2 32M60 31v35" />
      <rect className={styles.chairSeat} x="34" y="62" width="52" height="16" rx="7" />
      <path
        className={styles.chairArm}
        d="M24 62c0-9 15-9 15 0v28H29c-4 0-5-3-5-6zM96 62c0-9-15-9-15 0v28h10c4 0 5-3 5-6z"
      />
      <path className={styles.chairBack} d="M39 76h42v14H39z" />
    </g>
  );
}

function Ramen(): ReactElement {
  return (
    <g>
      <rect className={styles.slate} width="120" height="120" />
      <path className={styles.sticks} d="M98 6l6 1-12 108-5-1zM110 8l5 1-11 108-5-1z" />
      <circle className={styles.shade} cx="53" cy="64" r="45" />
      <circle className={styles.bowl} cx="52" cy="60" r="45" />
      <circle className={styles.broth} cx="52" cy="60" r="38" />
      <path
        className={styles.noodles}
        d="M22 66c9-9 15 8 24-1s15 7 24-2 12 2 16-1M24 75c9-8 14 7 22 0s14 6 22-2 9 2 13 0M29 84c8-7 13 6 20 0s13 4 20-3"
      />
      <path className={styles.nori} d="M58 24l22 9-6 20-22-8z" />
      <g className={styles.egg}>
        <circle cx="36" cy="46" r="12" />
        <circle className={styles.yolk} cx="37" cy="47" r="6" />
        <circle cx="68" cy="63" r="12" />
        <circle className={styles.yolk} cx="67" cy="64" r="6" />
      </g>
      <g className={styles.onion}>
        <circle cx="47" cy="66" r="3" />
        <circle cx="52" cy="59" r="2.6" />
        <circle cx="45" cy="75" r="2.6" />
        <circle cx="55" cy="72" r="3" />
        <circle cx="39" cy="68" r="2.4" />
      </g>
    </g>
  );
}

const ART: Record<string, () => ReactElement> = { poster: Poster, city: City, product: Product, ramen: Ramen };

export function StarterArt({ id }: { id: string }): ReactElement | null {
  const Drawing = ART[id];
  if (Drawing === undefined) return null;
  return (
    <svg className={styles.art} viewBox="0 0 120 120" aria-hidden="true">
      <Drawing />
    </svg>
  );
}

/** A lighthouse on a coast. `time` changes its light, as an edit does. */
export function Coast({ time }: { time: 'day' | 'night' }): ReactElement {
  return (
    <svg
      className={styles.coast}
      data-time={time}
      viewBox="0 0 560 248"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
    >
      <rect className={styles.sky} width="560" height="248" />
      <circle className={styles.orb} cx="112" cy="66" r="24" />
      {time === 'night' ? (
        <path
          className={styles.stars}
          d="M44 34h2v2h-2zM182 28h2v2h-2zM226 70h2v2h-2zM68 112h2v2h-2zM282 40h2v2h-2zM470 32h2v2h-2zM518 78h2v2h-2zM160 98h2v2h-2zM330 84h2v2h-2zM436 108h2v2h-2z"
        />
      ) : (
        <path
          className={styles.cloud}
          d="M196 62c4-14 24-14 28-2 10-4 20 4 18 12h-58c-2-6 4-12 12-10zM452 44c4-12 20-12 24-2 8-4 18 4 16 10h-50c-2-6 4-10 10-8z"
        />
      )}
      <path className={styles.far} d="M0 168q70-30 150-12t130 2v20H0z" />
      <path className={styles.sea} d="M0 170h560v78H0z" />
      <path className={styles.wave} d="M0 190q35-8 70 0t70 0 70 0 70 0M0 212q35-8 70 0t70 0 70 0 70 0 70 0" />
      {time === 'night' ? <path className={styles.beam} d="M392 63L0 8v86z" /> : null}
      <path className={styles.cliff} d="M280 248q20-52 64-62 18-28 62-30 54-2 84 14 40 4 70 20v58z" />
      <path
        className={styles.cliffTop}
        d="M340 187q22-30 66-31 54-2 84 14 40 4 70 20v8q-40-14-76-14-40-12-80-10-38 2-64 13z"
      />
      <path className={styles.tower} d="M380 160l6-80h24l6 80z" />
      <path className={styles.band} d="M383.600 112h28.800l1.600 20h-32z" />
      <rect className={styles.lamp} x="387" y="54" width="22" height="20" rx="2" />
      <path className={styles.cap} d="M383 54q15-18 30 0zM381 74h34v6h-34z" />
      <path className={styles.house} d="M424 160v-22h46v22z" />
      <path className={styles.roofline} d="M418 140l29-18 29 18z" />
      <path className={styles.window} d="M434 146h9v9h-9zM452 146h9v9h-9z" />
    </svg>
  );
}
