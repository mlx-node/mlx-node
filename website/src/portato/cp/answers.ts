// The data of the Control Panel pictures (src/data/control-panel.json, made by scripts/make-control-panel-mock.ts)
// with every time moved into the visitor's zone, and the answer each API path of the app gets from it.
import data from '@/data/control-panel.json';

import { toLocal } from './clock';

const TIME_MIN = 1.5e12;
const TIME_MAX = 2e12;

function isIsoTime(text: string): boolean {
  return text.length === 24 && text[10] === 'T' && text.endsWith('Z') && !Number.isNaN(Date.parse(text));
}

/**
 * A runtime process key, `<startedAt>-<pid>` (the app's `procKeyOf`), with its start moved like every other time, so
 * the Engine page still finds the live process in its history.
 */
function localProcKey(key: string): string {
  const cut = key.indexOf('-');
  const started = Number(key.slice(0, cut));
  return cut <= 0 || !Number.isFinite(started) ? key : `${String(toLocal(started))}${key.slice(cut)}`;
}

/** A copy with every time (an epoch-ms sized number, an ISO time text) moved into the visitor's zone. */
function localized<T>(value: T): T {
  if (typeof value === 'number') return (value > TIME_MIN && value < TIME_MAX ? toLocal(value) : value) as T;
  if (typeof value === 'string')
    return (isIsoTime(value) ? new Date(toLocal(Date.parse(value))).toISOString() : value) as T;
  if (Array.isArray(value)) return value.map((item) => localized(item)) as T;
  if (typeof value === 'object' && value !== null) {
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value))
      out[key] = key === 'procKey' && typeof item === 'string' ? localProcKey(item) : localized(item);
    return out as T;
  }
  return value;
}

export const cp = localized(data);

const DAY = 86_400_000;

/** The answer of one API path, or undefined when the mock has none. */
export function answer(path: string): unknown {
  const mark = path.indexOf('?');
  const route = mark === -1 ? path : path.slice(0, mark);
  const query = new URLSearchParams(mark === -1 ? '' : path.slice(mark + 1));
  const span = Number(query.get('to')) - Number(query.get('from'));
  // The pages ask for 24 hours (Overview), 7 days (Metrics) and 30 days (Models).
  const week = span > 2 * DAY;
  const month = span > 8 * DAY;
  switch (route) {
    case '/metrics/token-activity':
      return cp.tokenActivity;
    case '/metrics/summary':
      return month ? cp.summary30d : week ? cp.summary7d : cp.summary24h;
    case '/metrics/timeseries':
      if (query.get('bucket') === 'hour') return cp.hourlyByModel;
      if (month) return cp.dailyByModel30d;
      return query.get('groupBy') === 'none' ? cp.dailyAll : cp.dailyByModel;
    case '/metrics/distributions':
      return cp.distributions7d;
    case '/metrics/speculative':
      return cp.speculative7d;
    case '/metrics/turns':
      // Overview's latest turns, or the Speed tab's scatter (answered calls only).
      return query.get('outcome') === 'ok' ? cp.scatter7d : cp.latestTurns;
    case '/metrics/models':
      return cp.metricsModels;
    case '/models':
      return cp.models;
    case '/catalog':
      return cp.catalog;
    case '/catalog/updates':
      return cp.catalogUpdates;
    case '/host':
      return cp.host;
    case '/runtime/series':
      return cp.runtimeSeries;
    case '/cache':
      return cp.cache;
    case '/downloads':
      return cp.downloads;
    default:
      break;
  }
  const session = `/sessions/${cp.meta.sessionId}`;
  if (route === session) return cp.session;
  if (route === `${session}/timeline`) return cp.timeline;
  return undefined;
}
