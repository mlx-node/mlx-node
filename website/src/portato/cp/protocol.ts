// What the /portato embed (PanelTour) and the frame page (PanelViews) agree on. No app code and no data here: the
// embed ships in the page's own script.
// The tour asks for a view and a form in the frame's hash. The frame answers with two events on its iframe element:
// `cp-view` (detail: the CpView a navigation inside went to) and `cp-size`.
export type CpView = 'overview' | 'metrics' | 'speed' | 'speculation' | 'session' | 'models' | 'engine';
export type CpForm = 'window' | 'page';

/** In the order of the app's sidebar: Overview, the three Metrics tabs, a session, Models, Engine. */
export const CP_VIEWS: readonly CpView[] = [
  'overview',
  'metrics',
  'speed',
  'speculation',
  'session',
  'models',
  'engine',
];

/**
 * The `cp-size` event's detail (frame to tour, on the iframe element): the drawn height of the view the frame shows,
 * in the frame's CSS px, at the layout width the frame had then.
 */
export interface CpSize {
  view: CpView;
  form: CpForm;
  width: number;
  height: number;
  /**
   * The height follows something the reader or the tour did a moment ago (a switch, a press, a resize, the first
   * layout), not the replay.
   */
  settling: boolean;
}

/**
 * The window's layout width: 1280 for every view, so the title bar and the sidebar keep their size across a switch.
 * The Engine page needs it (its live strip of seven figures and its loaded-models table fit a page of 1,016 px and
 * more, measured in Chromium), and the Models table cuts its model names to a few letters in anything narrower. At
 * 840 px of box width or more the window is shown.
 */
export const WINDOW_WIDTH = 1280;
export const WINDOW_FROM = 840;
/**
 * The page alone: at most this wide (unless the view needs more), and never narrower than each view's widest row needs
 * (nothing is cut).
 */
export const PAGE_MAX = 720;
export const PAGE_MIN: Record<CpView, number> = {
  overview: 480,
  metrics: 656,
  speed: 600,
  speculation: 600,
  session: 624,
  models: 400,
  engine: 1016,
};

/**
 * Heights measured in Chromium on 2026-12-01 (window form at its width, page form at each view's minimum width), each
 * the tallest of one loop of the live replay: the box's height until the frame reports its own.
 */
export const HEIGHT_GUESS: Record<CpForm, Record<CpView, number>> = {
  window: { overview: 1784, metrics: 1396, speed: 1678, speculation: 936, session: 1802, models: 1773, engine: 3227 },
  page: { overview: 2652, metrics: 1477, speed: 2708, speculation: 1309, session: 2565, models: 3059, engine: 3173 },
};
/**
 * A live row that comes and goes changes a page's height by at most 40 px (the Overview alone, 27 px on Engine;
 * measured with HEIGHT_GUESS). The tour does not let the box fall by less than this with the replay, so the page
 * around the frame does not move with it.
 */
export const HEIGHT_SLACK = 64;

export function isCpView(value: string | null): value is CpView {
  return CP_VIEWS.some((view) => view === value);
}

export function cpHash(view: CpView, form: CpForm): string {
  return `#view=${view}&frame=${form}`;
}

/** The view and form a hash asks for; an unknown value reads as the default (Overview, window). */
export function readHash(hash: string): { view: CpView; form: CpForm } {
  const params = new URLSearchParams(hash.startsWith('#') ? hash.slice(1) : hash);
  const view = params.get('view');
  return { view: isCpView(view) ? view : 'overview', form: params.get('frame') === 'page' ? 'page' : 'window' };
}
