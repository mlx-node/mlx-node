import { Pause, Play } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import { HEAD_ATTRIBUTE, PLAYING_ATTRIBUTE, SCORE_ATTRIBUTE } from './play';
import styles from './ScorePlay.module.css';

type State = 'rest' | 'playing' | 'paused';

/**
 * Plays the hero's score once when it comes into view, and again on a press. The stylesheet moves everything
 * (Score.module.css); this sets one attribute on the figure and takes it away when the line has gone over the staves.
 * With reduced motion nothing plays and there is no button.
 */
export default function ScorePlay() {
  const [state, setState] = useState<State>('rest');
  const [able, setAble] = useState(true);
  const anchor = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const apply = (): void => {
      setAble(!query.matches);
      if (query.matches) setState('rest');
    };
    apply();
    query.addEventListener('change', apply);
    return () => query.removeEventListener('change', apply);
  }, []);

  useEffect(() => {
    const figure = anchor.current?.closest(`[${SCORE_ATTRIBUTE}]`);
    const head = figure?.querySelector(`[${HEAD_ATTRIBUTE}]`);
    if (figure === null || figure === undefined || head === null || head === undefined) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const end = (): void => setState('rest');
    head.addEventListener('animationend', end);
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return;
        observer.disconnect();
        setState('playing');
      },
      { threshold: 0.35 },
    );
    observer.observe(figure);
    return () => {
      observer.disconnect();
      head.removeEventListener('animationend', end);
    };
  }, []);

  useEffect(() => {
    const figure = anchor.current?.closest(`[${SCORE_ATTRIBUTE}]`);
    if (figure === null || figure === undefined) return;
    if (state === 'rest') figure.removeAttribute(PLAYING_ATTRIBUTE);
    else figure.setAttribute(PLAYING_ATTRIBUTE, state === 'paused' ? 'paused' : '');
  }, [state]);

  const playing = state === 'playing';
  return (
    <div ref={anchor} className={styles.root} data-js-only="" hidden={!able}>
      <button
        type="button"
        className={styles.button}
        onClick={() => setState(playing ? 'paused' : 'playing')}
        aria-label={playing ? 'Pause the day' : 'Play the day'}
      >
        {playing ? (
          <Pause size={14} fill="currentColor" strokeWidth={0} aria-hidden="true" />
        ) : (
          <Play size={14} fill="currentColor" strokeWidth={0} aria-hidden="true" />
        )}
        {playing ? 'Pause' : 'Play'}
      </button>
    </div>
  );
}
