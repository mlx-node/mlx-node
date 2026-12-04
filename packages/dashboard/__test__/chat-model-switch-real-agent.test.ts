/**
 * Model switches on the real agent binary (`MLX_AGENT_E2E_BIN`) with a scripted engine and no model. The agent
 * restores a session's stored model on `session/load` (`session_setup.rs` reads `_meta.modelId` in `session/new` only),
 * so a model picked while the session is cold is set after the load, and the turn runs on it. The first prompt after a
 * switch carries the model note as its last block: the model reads it inside its user message, the stored transcript
 * shows no chip for it, and the stored prompts tell a host with no memory of the session which model was told last.
 * Skipped without the variable.
 */

import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import { parseUpdates, promptModels } from '../src/agent-sessions/transcript.js';
import { AGENT_ARGS } from '../src/chat/agent/profiles.js';
import { MODEL_NOTE_MARKER } from '../src/chat/attachment-rule.js';
import { endpointModel, fakeHost, noProviders, type FakeHost } from './helpers/chat-fake.js';
import { startScriptedEngine, type ModelReply, type ScriptedEngine } from './helpers/scripted-engine.js';

const BIN = process.env.MLX_AGENT_E2E_BIN;
const FIRST = 'qwen3.5-4b';
const NEXT = 'qwen3.5-9b';
const MODELS: readonly string[] = [FIRST, NEXT];

describe.skipIf(BIN === undefined)('Model switches on the real agent', () => {
  it('a cold switch runs on the new model; the note goes once per switch and never shows', async () => {
    const outer = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-e2e-switch-')));
    const agentTmp = join(outer, 'tmp');
    mkdirSync(agentTmp);
    let engine: ScriptedEngine | null = null;
    let real: FakeHost | null = null;
    const dirOf = (id: string): string | null =>
      real === null
        ? null
        : (new AgentSessionsReader({ agentHome: real.agentHome }).scan().sessions.get(id)?.dir ?? null);
    real = await fakeHost('chat-harness', {
      mode: 'work',
      providers: noProviders(),
      launch: { command: BIN!, args: [...AGENT_ARGS], source: 'env', tag: null, versionVerified: false },
      startEngine: async () => {
        engine = await startScriptedEngine(
          MODELS.map((id) => ({ id, contextWindow: 262_144 })),
          (q): ModelReply =>
            q.tools.length === 1 && q.tools[0] === 'session_title'
              ? { blocks: [{ type: 'tool_use', name: 'session_title', input: { session_title: 'Switch probe' } }] }
              : { blocks: [{ type: 'text', text: 'Hello.' }] },
        );
        return engine;
      },
      env: { TMPDIR: `${agentTmp}/` },
      endpointModels: MODELS.map((id) => endpointModel(id, `/models/${id}`)),
      sessionDir: dirOf,
    });
    const fake = real;
    try {
      const cwd = { cwd: fake.project };
      const send = async (id: string, text: string, modelId: string): Promise<void> => {
        expect((await fake.host.startTurn(id, text, { modelId, ...cwd }).done).outcome).toBe('completed');
      };
      /** Per main model call, in order: its model, and whether its last message holds the note. */
      const calls = () =>
        engine!.modelRequests
          .filter((q) => MODELS.includes(String(q.body.model)) && !q.tools.includes('session_title'))
          .map((q) => [q.body.model, JSON.stringify(q.messages.at(-1)).includes(MODEL_NOTE_MARKER)]);

      const { sessionId: id } = await fake.host.createSession({ modelId: FIRST, ...cwd });
      await send(id, 'one', FIRST);
      await fake.host.setModel(id, NEXT);
      await send(id, 'two', NEXT);
      await send(id, 'three', NEXT);
      await fake.host.restart();
      expect(fake.host.isHot(id)).toBe(false);
      await send(id, 'four', FIRST);
      expect(fake.host.sessionModel(id)).toBe(FIRST);
      await fake.host.restart();
      fake.host.forgetSession(id);
      await send(id, 'five', FIRST);
      expect(calls()).toEqual([
        [FIRST, false],
        [NEXT, true],
        [NEXT, false],
        [FIRST, true],
        [FIRST, false],
      ]);

      const stored = readFileSync(join(dirOf(id)!, 'updates.jsonl'), 'utf8');
      expect(promptModels(stored)).toEqual({ start: FIRST, heard: FIRST });
      const users = parseUpdates(stored).transcript.filter((e) => e.kind === 'user');
      expect(users.map((e) => (e.kind === 'user' ? [e.text, e.attachments ?? []] : null))).toEqual(
        ['one', 'two', 'three', 'four', 'five'].map((text) => [text, []]),
      );
    } finally {
      await fake.close();
      rmSync(outer, { recursive: true, force: true });
    }
  }, 120_000);
});
