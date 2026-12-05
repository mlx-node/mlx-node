/**
 * Nothing writes under the data folder after `runtime.close()` resolves. A session route that 404s answers before the
 * redaction needles are known, and the needles start the providers service, whose first step installs the Chat skill
 * into `chat/plugins/` through a temp folder. Before close waited for that step, a test's `rmSync` of the folder could
 * race it and fail with ENOTEMPTY (seen in api-sessions.test.ts). A slow key store holds the step back here, so it
 * starts after the route answered and after close began.
 */

import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { KeyedProviderId } from '../src/chat/providers/types.js';
import { createDashboardRuntime } from '../src/runtime.js';

class SlowKeys extends MemorySecretStore {
  override async get(id: KeyedProviderId): Promise<string | null> {
    await new Promise((resolve) => setTimeout(resolve, 150));
    return super.get(id);
  }
}

const roots: string[] = [];

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function tree(dir: string): string[] {
  return existsSync(dir) ? readdirSync(dir, { recursive: true }).map(String).sort() : [];
}

describe('runtime.close()', () => {
  it('waits for the skill sync a read route started, so nothing writes after it', async () => {
    const base = mkdtempSync(join(tmpdir(), 'dash-close-'));
    roots.push(base);
    mkdirSync(join(base, 'agent-home'));
    const runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      tracesDir: join(base, 'traces'),
      modelsDir: join(base, 'models'),
      agentHome: join(base, 'agent-home'),
      chat: { tempRoots: [], root: join(base, 'chat'), readEndpoint: async () => null, secrets: new SlowKeys() },
    });
    const reply = await runtime.call({ method: 'GET', path: '/api/sessions/01a20000-0000-7000-8000-000000000099' });
    expect(reply.ok).toBe(false);
    expect(tree(join(base, 'chat', 'plugins'))).toEqual([]);

    await runtime.close();
    const atClose = tree(join(base, 'chat'));
    expect(atClose).toContain(join('plugins', 'chat-web'));
    await new Promise((resolve) => setTimeout(resolve, 600));
    expect(tree(join(base, 'chat'))).toEqual(atClose);
  });
});
