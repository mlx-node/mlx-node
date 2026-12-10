/**
 * A model downloaded while the app runs, on the real agent binary (`MLX_AGENT_E2E_BIN`) with a scripted engine and no
 * model. The agent reads `/v1/models` once and keeps it in `models_cache.json` of its home; a later start with the same
 * address and token takes that copy without a request. The host starts a new agent for the new model, which lists it.
 * Skipped without the variable.
 */

import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import { AgentHostError } from '../src/chat/agent/agent-host.js';
import { AGENT_ARGS } from '../src/chat/agent/profiles.js';
import { webServerScript } from '../src/chat/service.js';
import type { ChatMode } from '../src/chat/types.js';
import { endpointModel, fakeHost, memoryProviders, noProviders, type FakeHost } from './helpers/chat-fake.js';
import { startScriptedEngine, type ModelReply, type ScriptedEngine } from './helpers/scripted-engine.js';

const BIN = process.env.MLX_AGENT_E2E_BIN;
const OLD = 'qwen3.5-4b';
const NEW = 'gemma-4-12b';

async function withAgent(
  mode: ChatMode,
  models: string[],
  run: (fake: FakeHost, engine: ScriptedEngine, serve: (models: string[]) => void) => Promise<void>,
): Promise<void> {
  const outer = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-e2e-new-model-')));
  const agentTmp = join(outer, 'tmp');
  mkdirSync(agentTmp);
  const rows = (names: string[]) => names.map((id) => ({ id, contextWindow: 262_144 }));
  let engine: ScriptedEngine | null = null;
  let real: FakeHost | null = null;
  real = await fakeHost('chat-harness', {
    mode,
    providers: noProviders(),
    launch: { command: BIN!, args: [...AGENT_ARGS], source: 'env', tag: null, versionVerified: false },
    startEngine: async () => {
      engine = await startScriptedEngine(rows(models), (q): ModelReply =>
        q.tools.length === 1 && q.tools[0] === 'session_title'
          ? { blocks: [{ type: 'tool_use', name: 'session_title', input: { session_title: 'New model' } }] }
          : { blocks: [{ type: 'text', text: 'Hello.' }] },
      );
      return engine;
    },
    env: { TMPDIR: `${agentTmp}/` },
    // Chat's guard wants its one server ready, and its one skill below.
    webServer: { command: process.execPath, script: webServerScript() },
    endpointModels: models.map((id) => endpointModel(id, `/models/${id}`)),
    sessionDir: (id) =>
      real === null
        ? null
        : (new AgentSessionsReader({ agentHome: real.agentHome }).scan().sessions.get(id)?.dir ?? null),
  });
  const fake = real;
  try {
    expect(await memoryProviders(fake.paths).chatSkillReady()).toBe(true);
    await run(fake, engine!, (names) => {
      engine!.models.splice(0, engine!.models.length, ...rows(names));
      fake.endpoint.current = {
        ...fake.endpoint.current!,
        models: names.map((id) => endpointModel(id, `/models/${id}`)),
      };
    });
  } finally {
    await fake.close();
    rmSync(outer, { recursive: true, force: true });
  }
}

describe.skipIf(BIN === undefined)('A new model on the real agent', () => {
  it.each(['chat', 'work'] as const)(
    '%s: an open conversation set to it answers with it',
    async (mode) => {
      await withAgent(mode, [OLD], async (fake, engine, serve) => {
        const cwd = mode === 'work' ? { cwd: fake.project } : {};
        const send = async (id: string, modelId: string) =>
          (await fake.host.startTurn(id, 'hi', { modelId, ...cwd }).done).outcome;
        const answeredBy = (): unknown[] =>
          engine.modelRequests.filter((q) => !q.tools.includes('session_title')).map((q) => q.body.model);
        const listed = (): string[] => fake.host.models()!.map((m) => m.modelId);

        const { sessionId: id } = await fake.host.createSession({ modelId: OLD, ...cwd });
        expect(await send(id, OLD)).toBe('completed');
        expect(existsSync(join(mode === 'chat' ? fake.paths.chatAgent : fake.agentHome, 'models_cache.json'))).toBe(
          true,
        );

        serve([OLD, NEW]);
        expect(listed()).toEqual([OLD]);
        await fake.host.setModel(id, NEW);
        expect(await send(id, NEW)).toBe('completed');
        expect(listed()).toEqual(expect.arrayContaining([OLD, NEW]));
        expect(answeredBy()).toEqual([OLD, NEW]);

        const { sessionId: other } = await fake.host.createSession({ modelId: NEW, ...cwd });
        expect(await send(other, NEW)).toBe('completed');
        expect(answeredBy()).toEqual([OLD, NEW, NEW]);
      });
    },
    120_000,
  );

  it.each(['chat', 'work'] as const)(
    '%s: no model at all is said so, and the first one works',
    async (mode) => {
      await withAgent(mode, [], async (fake, _engine, serve) => {
        const cwd = mode === 'work' ? { cwd: fake.project } : {};
        const failed = await fake.host.createSession({ modelId: NEW, ...cwd }).catch((error: unknown) => error);
        expect(failed).toBeInstanceOf(AgentHostError);
        expect((failed as AgentHostError).code).toBe('no-models');
        serve([NEW]);
        const { sessionId: id } = await fake.host.createSession({ modelId: NEW, ...cwd });
        expect((await fake.host.startTurn(id, 'hi', { modelId: NEW, ...cwd }).done).outcome).toBe('completed');
      });
    },
    120_000,
  );
});
