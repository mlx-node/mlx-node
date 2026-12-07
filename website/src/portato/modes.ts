/**
 * The hero's picture holds the Chat and the Work window (ModesFigure, server HTML) and one switch between them
 * (sections/HeroModes, an island). These names join the two.
 */
export type FigureMode = 'chat' | 'work';

export const FIGURE_MODES: readonly FigureMode[] = ['chat', 'work'];

/** On the figure. */
export const MODES_ATTRIBUTE = 'data-hero-modes';
/** On each window, valued with its mode. */
export const VIEW_ATTRIBUTE = 'data-mode-view';
/** On each caption, valued with its mode. */
export const CAPTION_ATTRIBUTE = 'data-mode-caption';
/** On a window or caption that is not shown: hidden, but it keeps its room, so the figure never changes height. */
export const OFF_ATTRIBUTE = 'data-off';
