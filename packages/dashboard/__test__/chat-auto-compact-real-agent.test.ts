/**
 * An auto-compact limit on the real agent binary (`MLX_AGENT_E2E_BIN`) with a scripted engine and no model: the agent
 * asks its model list with the limits, takes each row's own threshold, and compacts there. The query is on its model
 * calls too, and it still sends pictures and thinking levels. Skipped without the variable.
 */

import { mkdirSync, mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';

import { describe, expect, it } from 'vite-plus/test';

import { AGENT_ARGS } from '../src/chat/agent/profiles.js';
import { endpointModel, fakeHost, noProviders, until } from './helpers/chat-fake.js';
import { startScriptedEngine, type ModelReply, type ScriptedEngine } from './helpers/scripted-engine.js';

const BIN = process.env.MLX_AGENT_E2E_BIN;
const LARGE = 'qwen3.5-4b-4bit';
const MIDDLE = 'qwen3.5-4b';
const OTHER = 'gemma-4-12b';
/** Two quants of one model; its name needs escapes in a URL. */
const SHARED = "Qwen's 3.5 & 4B";
const LIMIT = 200 * 1024;
/** Past 200K of a 256K window, and under the agent's own 85%. */
const FULL = 210_000;
const PROMPT = 'Limit probe: what is in this?';

/** A plain grey PNG of 64 x 64. */
function png(): string {
  const chunk = (type: string, data: Buffer): Buffer => {
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const ends = Buffer.alloc(8);
    ends.writeUInt32BE(data.length, 0);
    ends.writeUInt32BE(crc32(body), 4);
    return Buffer.concat([ends.subarray(0, 4), body, ends.subarray(4)]);
  };
  const header = Buffer.from([0, 0, 0, 64, 0, 0, 0, 64, 8, 0, 0, 0, 0]);
  const rows = Buffer.alloc(64 * 65, 128);
  for (let y = 0; y < 64; y += 1) rows[y * 65] = 0;
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return Buffer.concat([
    signature,
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(rows)),
    chunk('IEND', Buffer.alloc(0)),
  ]).toString('base64');
}

describe.skipIf(BIN === undefined)('An auto-compact limit on the real agent', () => {
  it.each([
    { limits: { [SHARED.toLowerCase()]: LIMIT }, percents: [19, 78, 85], compacts: true },
    { limits: {}, percents: [85, 85, 85], compacts: false },
  ])(
    '$limits: thresholds $percents',
    async ({ limits, percents, compacts }) => {
      const outer = realpathSync(mkdtempSync(join(tmpdir(), 'mlx-e2e-limit-')));
      const agentTmp = join(outer, 'tmp');
      mkdirSync(agentTmp);
      let engine: ScriptedEngine | null = null;
      const windows = { [LARGE]: 1_048_576, [MIDDLE]: 262_144, [OTHER]: 262_144 };
      const names = Object.keys(windows);
      const real = await fakeHost('chat-harness', {
        mode: 'work',
        providers: noProviders(),
        launch: { command: BIN!, args: [...AGENT_ARGS], source: 'env', tag: null, versionVerified: false },
        startEngine: async () => {
          engine = await startScriptedEngine(
            Object.entries(windows).map(([id, contextWindow]) => ({
              id,
              base: id === OTHER ? OTHER : SHARED,
              contextWindow,
              supportsImages: true,
              reasoningEfforts: [
                { value: 'low', label: 'Low' },
                { value: 'high', label: 'High', default: true },
              ],
            })),
            (q): ModelReply =>
              q.tools.length === 1 && q.tools[0] === 'session_title'
                ? { blocks: [{ type: 'tool_use', name: 'session_title', input: { session_title: 'Limit probe' } }] }
                : { blocks: [{ type: 'text', text: 'A picture.' }], inputTokens: FULL },
          );
          return engine;
        },
        env: { TMPDIR: `${agentTmp}/` },
        endpointModels: names.map((id) => endpointModel(id, `/models/${id}`)),
        autoCompactTokens: limits,
      });
      try {
        const cwd = { cwd: real.project };
        const thresholds: unknown[] = [];
        let middle = '';
        for (const modelId of names) {
          const { sessionId } = await real.host.createSession({ modelId, ...cwd });
          if (modelId === MIDDLE) middle = sessionId;
          thresholds.push((await real.host.contextInfo(sessionId))?.autoCompactThresholdPercent);
        }
        expect(thresholds).toEqual(percents);

        const send = async (text: string, pictures: Parameters<typeof real.host.startTurn>[3] = []) =>
          (await real.host.startTurn(middle, text, { modelId: MIDDLE, ...cwd }, pictures).done).outcome;
        expect(await send(PROMPT, [{ kind: 'image', mediaType: 'image/png', data: png() }])).toBe('completed');
        const main = engine!.modelRequests.filter((q) => JSON.stringify(q.body.messages).includes(PROMPT));
        const first = main.find((q) => q.tools.length > 1)!;
        expect(JSON.stringify(first.body.messages)).toContain('"type":"image"');
        expect(first.body.extra_body).toEqual({ reasoning_effort: 'high' });
        expect(engine!.strays).toEqual([]);

        expect(await send('And now?')).toBe('completed');
        const runs = (): number => real.events.compactions.filter((c) => c.compaction !== null).length;
        if (compacts) await until(() => runs() > 0, 10_000);
        else expect(runs()).toBe(0);
      } finally {
        await real.close();
        rmSync(outer, { recursive: true, force: true });
      }
    },
    120_000,
  );
});
