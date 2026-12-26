import { once } from 'node:events';
import { createServer } from 'node:http';
import { text } from 'node:stream/consumers';

import { expect, it, vi } from 'vite-plus/test';

import type { ApiRequest, MainApiContext } from '../src/api/context.js';
import { handleDictation, handleDictationModels } from '../src/api/handlers/dictation.js';
import { pcmWav } from '../ui/src/pages/chat/dictation-audio.js';

const request = (body: unknown): ApiRequest => ({
  method: 'POST',
  query: new URLSearchParams(),
  path: '/api/dictation',
  params: {},
  body,
});

it('blocks peers and remote engines before loading any speech data', async () => {
  const dictationEndpoint = vi.fn();
  const ctx = { dictationEndpoint } as unknown as MainApiContext;
  await expect(handleDictation(ctx, { ...request({}), peer: true })).rejects.toMatchObject({ status: 403 });
  const remote = {
    dictationEndpoint,
    remoteFeed: { current: () => ({ active: { mode: 'remote-engine' } }) },
  } as unknown as MainApiContext;
  await expect(handleDictationModels(remote, request(null))).rejects.toMatchObject({ status: 403 });
  expect(dictationEndpoint).not.toHaveBeenCalled();
});

it('sends the WAV and Voxt prompt only to the local engine and never returns its token', async () => {
  const calls: { path: string; auth?: string | string[]; body: string }[] = [];
  const server = createServer(async (req, res) => {
    calls.push({ path: req.url!, auth: req.headers['x-api-key'], body: await text(req) });
    res.setHeader('content-type', 'application/json');
    if (req.url === '/v1/models')
      res.end(
        JSON.stringify({
          data: [
            { id: 'speech', task: 'asr' },
            { id: 'voice', task: 'tts' },
          ],
        }),
      );
    else if (req.url === '/v1/audio/transcriptions')
      res.end(JSON.stringify({ text: 'um Monday', finish_reason: 'stop' }));
    else res.end(JSON.stringify({ status: 'completed', output_text: '<output>Monday.</output>' }));
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const address = server.address();
    if (!address || typeof address === 'string') throw new Error('Missing test server');
    const ctx = {
      dictationEndpoint: async () => ({
        url: 'http://127.0.0.1:' + address.port,
        token: 'test-secret',
        models: [{ name: 'writer' }],
      }),
    } as unknown as MainApiContext;
    expect(await handleDictationModels(ctx, request(null))).toEqual({ models: ['speech'] });
    const audio = Buffer.from(pcmWav(new Float32Array([-1, 0, 1])));
    expect(audio.readUInt32LE(24)).toBe(16000);
    expect(audio.readInt16LE(44)).toBe(-32768);
    expect(audio.readInt16LE(48)).toBe(32767);
    const body = {
      task: 'transcribe',
      model: 'writer',
      asr: 'speech',
      wav: audio.toString('base64'),
      terms: 'MLX=em el ex',
    };
    expect(await handleDictation(ctx, request(body))).toEqual({ text: 'Monday.', warnings: [] });
    expect(calls.map((c) => c.path)).toEqual(['/v1/models', '/v1/audio/transcriptions', '/v1/responses']);
    expect(calls.every((c) => c.auth === 'test-secret')).toBe(true);
    expect(calls[1].body).toContain('RIFF');
    const completion = JSON.parse(calls[2].body);
    expect(completion.store).toBe(false);
    expect(completion.input[0].content).toContain('MLX (heard as: em el ex)');
    expect(completion.input[1].content).toContain('um Monday');
    await expect(handleDictation(ctx, request({ ...body, model: 'missing' }))).rejects.toMatchObject({ status: 400 });
    expect(calls).toHaveLength(3);
  } finally {
    server.close();
    await once(server, 'close');
  }
});
