import { Pause, Play } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { HEAD_ATTRIBUTE, PLAYING_ATTRIBUTE, READY_ATTRIBUTE, SCORE_ATTRIBUTE } from './play';
import styles from './ScorePlay.module.css';

/** rest: the whole day stands. ready: its notes go quiet. playing: the line goes over the staves. */
type State = 'rest' | 'ready' | 'playing';

const REST_MS = 4000;
/** As long as the notes take to go quiet (Score.module.css). */
const READY_MS = 500;

/**
 * Plays the hero's score again and again while it is in view, with a rest between two days. The stylesheet moves
 * everything (Score.module.css); this sets two attributes on the figure. Out of view it waits, and the button stops it.
 * With reduced motion nothing plays and there is no button.
 */
export default function ScorePlay() {
  const [state, setState] = useState<State>('ready');
  const [on, setOn] = useState(true);
  const [near, setNear] = useState(false);
  const [able, setAble] = useState(true);
  const anchor = useRef<HTMLDivElement | null>(null);
  const runs = able && on && near;

  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const apply = (): void => {
      setAble(!query.matches);
      if (query.matches) setState('ready');
    };
    apply();
    query.addEventListener('change', apply);
    return () => query.removeEventListener('change', apply);
  }, []);

  useEffect(() => {
    const figure = anchor.current?.closest(`[${SCORE_ATTRIBUTE}]`);
    const head = figure?.querySelector(`[${HEAD_ATTRIBUTE}]`);
    if (figure === null || figure === undefined || head === null || head === undefined) return;
    const end = (): void => setState('rest');
    head.addEventListener('animationend', end);
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        if (entry === undefined) return;
        if (!entry.isIntersecting) setNear(false);
        else if (entry.intersectionRatio >= 0.35) setNear(true);
      },
      { threshold: [0, 0.35] },
    );
    observer.observe(figure);
    return () => {
      observer.disconnect();
      head.removeEventListener('animationend', end);
    };
  }, []);

  useEffect(() => {
    if (!runs || state === 'playing') return;
    const timer =
      state === 'rest' ? setTimeout(() => setState('ready'), REST_MS) : setTimeout(() => setState('playing'), READY_MS);
    return () => clearTimeout(timer);
  }, [runs, state]);

  useEffect(() => {
    const figure = anchor.current?.closest(`[${SCORE_ATTRIBUTE}]`);
    if (figure === null || figure === undefined) return;
    figure.toggleAttribute(READY_ATTRIBUTE, runs && state === 'ready');
    if (state === 'playing') figure.setAttribute(PLAYING_ATTRIBUTE, runs ? '' : 'paused');
    else figure.removeAttribute(PLAYING_ATTRIBUTE);
  }, [runs, state]);

  const press = (): void => {
    setOn(!on);
    if (!on && state === 'rest') setState('ready');
  };

  return (
    <div ref={anchor} className={styles.root} data-js-only="" hidden={!able}>
      <button
        type="button"
        className={styles.button}
        onClick={press}
        aria-label={on ? 'Pause the day' : 'Play the day'}
      >
        {on ? (
          <Pause size={14} fill="currentColor" strokeWidth={0} aria-hidden="true" />
        ) : (
          <Play size={14} fill="currentColor" strokeWidth={0} aria-hidden="true" />
        )}
        {on ? 'Pause' : 'Play'}
      </button>
    </div>
  );
}
