import { once } from 'node:events';
import { createServer } from 'node:http';
import { text } from 'node:stream/consumers';
import { fileURLToPath } from 'node:url';

import { afterEach, expect, it, vi } from 'vite-plus/test';

import { run } from '../src/commands/dictate.js';

vi.mock('@mlx-node/asr', () => ({}));

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

it('previews a prompt without a server, native addon or model', async () => {
  const output = vi.spyOn(console, 'log').mockImplementation(() => {});
  await run(['--print-prompt', '--text', 'shorter', '--rewrite', '--selection', 'my draft']);
  const messages = JSON.parse(output.mock.calls[0][0]);
  expect(messages[1].content).toContain('<selected_text>\nmy draft');
  await expect(run(['--print-prompt', '--mic', 'model'])).rejects.toThrow('text');
  await expect(run(['--wav', 'missing', '--raw'])).rejects.toThrow('--asr');
});

it('sends the WAV and transcript to the respective authenticated mlx serve endpoints', async () => {
  const output = vi.spyOn(console, 'log').mockImplementation(() => {});
  vi.stubEnv('MLX_SERVER_AUTH_TOKEN', 'test-token');
  const calls: { path?: string; auth?: string; body: string }[] = [];
  const server = createServer(async (req, res) => {
    calls.push({ path: req.url, auth: req.headers.authorization, body: await text(req) });
    res.setHeader('content-type', 'application/json');
    res.end(
      JSON.stringify(
        req.url === '/v1/audio/transcriptions'
          ? { text: 'um test', finish_reason: 'stop' }
          : { status: 'completed', output_text: '<output>Test.</output>' },
      ),
    );
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const address = server.address();
    if (!address || typeof address === 'string') throw new Error('No test server');
    await run([
      '--port',
      String(address.port),
      '--wav',
      fileURLToPath(new URL('../../../examples/audio-ask-16k.wav', import.meta.url)),
      '--asr',
      'speech',
      '-m',
      'writer',
      '--term',
      'MLX=em el ex',
    ]);
    expect(calls.map((c) => c.path)).toEqual(['/v1/audio/transcriptions', '/v1/responses']);
    expect(calls.every((c) => c.auth === 'Bearer test-token')).toBe(true);
    expect(calls[0].body).toContain('RIFF');
    expect(calls[0].body).toContain('speech');
    const request = JSON.parse(calls[1].body);
    expect(request).toMatchObject({ model: 'writer', store: false, reasoning: { effort: 'none' } });
    expect(request.input[0].content).toContain('MLX (heard as: em el ex)');
    expect(request.input[1].content).toContain('um test');
    expect(output).toHaveBeenCalledWith('Test.');
  } finally {
    server.close();
    await once(server, 'close');
  }
});
