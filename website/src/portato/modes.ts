/**
 * One picture holds the Chat and the Work window (ModesFigure, server HTML) and one switch between them
 * (sections/portato/ModesSwitch, an island). These names join the two.
 */
export type FigureMode = 'chat' | 'work';

export const FIGURE_MODES: readonly FigureMode[] = ['chat', 'work'];

/** On the figure. */
export const MODES_ATTRIBUTE = 'data-modes';
/** On each window, valued with its mode. */
export const VIEW_ATTRIBUTE = 'data-mode-view';
/**
 * On the Work view while it is shown: its command is allowed and the run ends, once. It also lets the app's own CSS
 * move inside the windows (portato.css stops every animation elsewhere).
 */
export const PLAY_ATTRIBUTE = 'data-portato-play';
/** On each caption, valued with its mode. */
export const CAPTION_ATTRIBUTE = 'data-mode-caption';
/** On a window or caption that is not shown: hidden, but it keeps its room, so the figure never changes height. */
export const OFF_ATTRIBUTE = 'data-off';

/**
 * The picture's scene in its own CSS px: the window (its sidebar closed to the icons) and the phone beside it. The page
 * scales the scene as a whole.
 */
export const SCENE = { window: 1000, gap: 34, phone: 366, width: 1400 } as const;
