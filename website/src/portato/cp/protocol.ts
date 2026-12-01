// What the /portato embed (PanelTour) and the frame page (PanelViews) agree on. No app code and no data here: the
// embed ships in the page's own script.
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

/** The `cp-size` event's detail: the drawn height of one view in one form, in the frame's CSS px. */
export interface CpSize {
  view: CpView;
  form: CpForm;
  height: number;
}

/** The window's layout width, as MockFigure's; at 840 px of box width or more the window is shown. */
export const WINDOW_WIDTH = 1120;
export const WINDOW_FROM = 840;
/**
 * The Engine page needs a wider window: its live strip of seven figures and its loaded-models table fit a page of
 * 1,016 px and more (measured in Chromium), so in a 1120 window they scroll sideways inside the picture. A 1280 window
 * holds them. In a 1120 window the Models table cuts its model names to a few letters; 1280 shows them.
 */
const WINDOW_WIDE: Partial<Record<CpView, number>> = { engine: 1280, models: 1280 };
export function windowWidth(view: CpView): number {
  return WINDOW_WIDE[view] ?? WINDOW_WIDTH;
}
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

/** Heights measured in Chromium on 2026-12-01 (window form at its width, page form at each view's minimum width):
 * the box's height until the frame reports its own. */
export const HEIGHT_GUESS: Record<CpForm, Record<CpView, number>> = {
  window: { overview: 1763, metrics: 1396, speed: 1739, speculation: 966, session: 1849, models: 1773, engine: 3227 },
  page: { overview: 2652, metrics: 1477, speed: 2708, speculation: 1309, session: 2565, models: 3059, engine: 3173 },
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
