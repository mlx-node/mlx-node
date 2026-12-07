// What the tour on / (PanelTour) and the frame page (PanelViews) agree on. No app code and no data here: the tour
// ships in the page's own script.
// The tour asks for a view and a form in the frame's hash. The frame answers with two events on its iframe element:
// `cp-view` (detail: the CpView a navigation inside went to) and `cp-drawn` (detail: the CpView the frame draws now;
// a swap takes a moment).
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
 * The window's layout width: 1280 for every view, so the title bar and the sidebar keep their size across a switch.
 * The Engine page needs it (its live strip of seven figures and its loaded-models table fit a page of 1,016 px and
 * more, measured in Chromium), and the Models table cuts its model names to a few letters in anything narrower. At
 * 840 px of box width or more the window is shown.
 */
export const WINDOW_WIDTH = 1280;
export const WINDOW_FROM = 840;
/**
 * The window's layout height: the Speculation page's own height, so the window fits one screen. A taller page scrolls
 * inside the window, as in the app.
 */
export const WINDOW_HEIGHT = 936;
/**
 * The page alone is shown at this height for its shown width, at most PAGE_HEIGHT_MAX px of the site: less than a
 * phone's screen. It scrolls inside. PanelTour.module.css holds the same two numbers for the box before it is measured.
 */
export const PAGE_TALL = 1.4;
export const PAGE_HEIGHT_MAX = 640;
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
