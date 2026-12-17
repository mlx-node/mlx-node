import type { CloudContext } from 'void';
import { env } from 'void/env';

import { OldRows } from '../../src/push/counter';
import { ProviderTokens } from '../../src/push/provider-token';
import type { PushDeps } from '../../src/push/service';

/** One for the isolate: both routes and every request share the signed tokens. */
const tokens = new ProviderTokens();
const oldRows = new OldRows();

export function pushDeps(c: CloudContext): PushDeps {
  return {
    secrets: env,
    db: c.env.DB,
    oldRows,
    tokens,
    // A Worker's fetch refuses to run as a method of another object.
    fetch: (url, init) => fetch(url, init),
    now: () => Date.now(),
    later: (work) => c.executionCtx.waitUntil(work),
  };
}
