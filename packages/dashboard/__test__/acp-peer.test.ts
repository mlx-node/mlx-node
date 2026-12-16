/**
 * The in-process agent of the chat tests (`helpers/acp-peer.ts`) takes no more than `fake-agent.mjs` does: a session
 * only in the process that started or loaded it, and string ids only.
 */

import { realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';

import { describe, expect, it } from 'vite-plus/test';

import { AcpPeer } from './helpers/acp-peer.js';
import type { Json } from './helpers/chat-fake.js';

/** A process of `agent`, driven by hand: `call` resolves with the reply to its request. */
function start(agent: AcpPeer, env: Record<string, string> = {}) {
  const proc = agent.spawn({ command: agent.launch.command, args: [], env, cwd: '/' });
  const replies = new Map<number, (reply: Json) => void>();
  let next = 0;
  let buffer = '';
  proc.stdout!.setEncoding('utf8');
  proc.stdout!.on('data', (chunk: string) => {
    buffer += chunk;
    for (let nl = buffer.indexOf('\n'); nl !== -1; nl = buffer.indexOf('\n')) {
      const message = JSON.parse(buffer.slice(0, nl)) as Json;
      buffer = buffer.slice(nl + 1);
      if (message.method === undefined) replies.get(message.id as number)?.(message);
    }
  });
  return {
    call: (method: string, params: Json): Promise<Json> =>
      new Promise((resolve) => {
        const id = ++next;
        replies.set(id, resolve);
        proc.stdin!.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
      }),
    stop: (): void => {
      proc.stdin!.end();
    },
  };
}

const cwd = realpathSync(tmpdir());
const text = (words: string): Json[] => [{ type: 'text', text: words }];

describe('AcpPeer, as a fresh fake-agent.mjs', () => {
  it('knows a session in a new process only after its session/load', async () => {
    const agent = new AcpPeer();
    const first = start(agent);
    const sessionId = ((await first.call('session/new', { cwd, mcpServers: [] })).result as Json).sessionId;
    first.stop();

    const second = start(agent);
    expect((await second.call('_x.ai/commands/list', { sessionId })).error).toMatchObject({ code: -32600 });
    expect((await second.call('session/prompt', { sessionId, prompt: text('early') })).error).toMatchObject({
      code: -32602,
    });
    expect((await second.call('session/load', { sessionId, cwd, mcpServers: [] })).error).toBeUndefined();
    expect((await second.call('_x.ai/commands/list', { sessionId })).result).toMatchObject({
      commands: expect.any(Array),
    });
    const answer = second.call('session/prompt', { sessionId, prompt: text('after the load') });
    const prompt = await agent.prompt();
    expect(prompt.text).toBe('after the load');
    prompt.end();
    expect((await answer).result).toMatchObject({ stopReason: 'end_turn' });
    second.stop();
  });

  it('names a session or a subagent only by a string id', async () => {
    const agent = new AcpPeer();
    const proc = start(agent, { GROK_ACTIVE_AGENT_MESSAGES: '1' });
    const sessionId = ((await proc.call('session/new', { cwd, mcpServers: [] })).result as Json).sessionId;
    expect((await proc.call('_x.ai/commands/list', { sessionId: [sessionId] })).error).toMatchObject({ code: -32600 });
    const answer = proc.call('session/prompt', { sessionId, prompt: text('go') });
    const prompt = await agent.prompt();
    prompt.helper('helper-1');
    const agentAddress = 'addr-helper-1';
    const content = text('Skip the tests folder.');
    const message = (params: Json): Promise<unknown> =>
      proc
        .call('_x.ai/subagent/message', { content, ...params })
        .then((reply) => ((reply.result as Json).result as Json).kind);
    expect(await message({ sessionId: [sessionId], agentAddress })).toBe('rejected');
    expect(await message({ sessionId, agentAddress: [agentAddress] })).toBe('rejected');
    expect(await message({ sessionId, agentAddress })).toBe('accepted');
    prompt.end();
    await answer;
    proc.stop();
  });
});
