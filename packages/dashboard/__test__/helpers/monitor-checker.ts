/** A checker of the monitors on fakes: a local site, no search provider, a clock the test moves. */

import type { HttpTextReply } from '../../src/chat/web/http.js';
import { LocalMonitorChecker, type MonitorCheckerOptions } from '../../src/personal/monitor/checker.js';
import type { SearchProviders } from '../../src/personal/monitor/search.js';
import type { MonitorLook } from '../../src/personal/ports.js';

export const START = Date.parse('2026-12-22T08:00:00Z');

export interface Clock {
  now: number;
}

export const NO_PROVIDERS: SearchProviders = {
  settled: () => Promise.resolve(),
  resolveLinked: () => Promise.resolve(),
  chatWeb: () => ({ searchProvider: 'none', searchKey: '', fetchProvider: 'none', fetchKey: '' }),
  markKeyCheck: () => {},
};

export function checkerOf(
  clock: Clock,
  options: Partial<MonitorCheckerOptions> & Pick<MonitorCheckerOptions, 'request'>,
): LocalMonitorChecker {
  return new LocalMonitorChecker({
    providers: NO_PROVIDERS,
    budget: { take: () => null },
    folderRules: { home: '/nowhere', refused: [] },
    now: () => clock.now,
    online: () => Promise.resolve(true),
    ...options,
  });
}

export const signal = (): AbortSignal => new AbortController().signal;

/** The look when it has this type; else the test fails with what came instead. */
export function as<T extends MonitorLook['type']>(type: T, look: MonitorLook): Extract<MonitorLook, { type: T }> {
  if (look.type !== type) throw new Error(`expected ${type}, got ${JSON.stringify(look)}`);
  return look as Extract<MonitorLook, { type: T }>;
}

/** A transport that answers from a table of whole addresses, for what a local server cannot be: https. */
export function scripted(
  table: Record<string, { status?: number; location?: string; text?: string }>,
): NonNullable<MonitorCheckerOptions['request']> & { asked: string[] } {
  const asked: string[] = [];
  const request = ({ url }: { url: URL }): Promise<HttpTextReply> => {
    asked.push(url.href);
    const { status = 200, location = null, text = '' } = table[url.href] ?? { status: 404 };
    return Promise.resolve({
      kind: 'response',
      status,
      text,
      contentType: 'text/html',
      headers: { location, etag: null, lastModified: null, retryAfter: null, contentEncoding: null },
    });
  };
  return Object.assign(request, { asked });
}
