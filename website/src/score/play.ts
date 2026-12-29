/** On the score's figure (Score.tsx); the island in it (ScorePlay.tsx) finds the figure by it. */
export const SCORE_ATTRIBUTE = 'data-score';
/** On the figure while the day plays: '' plays, 'paused' waits. Without it every note is shown, at rest. */
export const PLAYING_ATTRIBUTE = 'data-playing';
/** On the figure for the moment before the day plays, while its notes go quiet. */
export const READY_ATTRIBUTE = 'data-ready';
/** On the line that goes over the staves. Its animation is the clock: it ends when the day ends. */
export const HEAD_ATTRIBUTE = 'data-score-head';
/** On the place of the models. While the day plays, each turn of its animation loads the next one. */
export const MODELS_ATTRIBUTE = 'data-score-models';
/** On the model that is loaded, and on the one that just left. */
export const NOW_ATTRIBUTE = 'data-now';
export const WAS_ATTRIBUTE = 'data-was';
