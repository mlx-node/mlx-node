import { runDictation, type DictationInput } from '@mlx-node/asr/dictation';

import { servesChatModel, type InferenceEndpoint } from '../../chat/agent/endpoint.js';
import { engineUrl } from '../../chat/agent/select-model.js';
import { requireBody, type ApiRequest, type MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

async function localEngine(ctx: MainApiContext, req: ApiRequest): Promise<InferenceEndpoint> {
  const local = () => (ctx.remoteFeed?.current()?.active.mode ?? 'local') === 'local';
  if (req.peer || !local()) throw ApiError.forbidden('Switch to the local engine to use dictation.');
  const engine = await ctx.dictationEndpoint?.();
  if (!engine || !local()) throw ApiError.unavailable('Start the local engine to use dictation.');
  return engine;
}

async function callEngine(engine: InferenceEndpoint, path: string, signal?: AbortSignal, body?: string | FormData) {
  const url = engineUrl(engine.url, path);
  if (!url) throw ApiError.unavailable('The local engine is unavailable.');
  const headers = new Headers({ 'x-api-key': engine.token });
  if (typeof body === 'string') headers.set('content-type', 'application/json');
  const response = await fetch(url, {
    method: body === undefined ? 'GET' : 'POST',
    headers,
    body,
    signal,
    redirect: 'error',
  });
  if (!response.ok) {
    await response.body?.cancel();
    throw ApiError.unavailable('The engine could not complete this request. Check your models and try again.');
  }
  return (await response.json()) as Record<string, unknown>;
}

export async function handleDictationModels(ctx: MainApiContext, req: ApiRequest) {
  const engine = await localEngine(ctx, req);
  const { data } = await callEngine(engine, '/v1/models', req.signal);
  if (!Array.isArray(data)) throw ApiError.unavailable('Could not list speech models.');
  return { models: data.filter((m) => m?.task === 'asr' && typeof m.id === 'string').map((m): string => m.id) };
}

export async function handleDictation(ctx: MainApiContext, req: ApiRequest) {
  const engine = await localEngine(ctx, req);
  const body = requireBody(req);
  if (!body || typeof body !== 'object' || Array.isArray(body))
    throw ApiError.badRequest('Expected dictation settings.');
  const fields = body as Record<string, unknown>;
  function field(name: string, max: number): string {
    const value = fields[name] ?? '';
    if (typeof value !== 'string') throw ApiError.badRequest('Invalid dictation setting.');
    if (value.length > max) throw ApiError.payloadTooLarge('Shorten the recording or text and try again.');
    return value.trim();
  }

  const task = field('task', 16);
  const model = field('model', 512);
  const asr = field('asr', 512);
  const wav = field('wav', 5_200_000); // Two minutes of 16 kHz mono PCM16 in base64.
  const selection = field('selection', 100_000);
  const targetLanguage = field('targetLanguage', 64);
  let text = field('text', 100_000);
  const settings = {
    mainLanguage: field('mainLanguage', 64),
    taskPrompt: field('rules', 8000),
    glossary: field('terms', 4000)
      .split('\n')
      .map((line) => {
        const [term, ...aliases] = line.split('=');
        return { term, aliases };
      }),
  };
  if (task !== 'transcribe' && task !== 'translate' && task !== 'rewrite') throw ApiError.badRequest('Unknown task.');
  if (task === 'translate' && !targetLanguage) throw ApiError.badRequest('Choose a translation language.');
  if (!model && task !== 'transcribe') throw ApiError.badRequest('Choose a text model first.');
  if (model && !servesChatModel(engine, model)) throw ApiError.badRequest('Choose an installed text model.');
  if (wav) {
    if (!asr || text) throw ApiError.badRequest('A recording needs a speech model and no typed instruction.');
    const form = new FormData();
    form.set('model', asr);
    form.set('file', new Blob([Buffer.from(wav, 'base64')], { type: 'audio/wav' }), 'dictation.wav');
    const result = await callEngine(engine, '/v1/audio/transcriptions', req.signal, form);
    if (result.finish_reason === 'length')
      throw ApiError.unprocessable('The recording was cut short. Try a shorter clip.');
    text = typeof result.text === 'string' ? result.text.trim() : '';
  }
  if (!text) throw ApiError.unprocessable('No speech or text was found.');
  if (!model) return { text, warnings: [] };

  const input: DictationInput =
    task === 'rewrite'
      ? { ...settings, task, instruction: text, selection, polishInstruction: !!wav }
      : task === 'translate'
        ? { ...settings, task, text, selected: !wav, targetLanguage }
        : { ...settings, task, text, structure: fields.structure === true };
  try {
    const result = await runDictation(input, async (messages) => {
      req.signal?.throwIfAborted();
      const reply = await callEngine(
        engine,
        '/v1/responses',
        req.signal,
        JSON.stringify({
          model,
          input: messages,
          store: false,
          reasoning: { effort: 'none' },
          temperature: 0,
        }),
      );
      if (reply.status !== 'completed' || typeof reply.output_text !== 'string') {
        throw ApiError.unprocessable('Incomplete model response.');
      }
      return reply.output_text;
    });
    req.signal?.throwIfAborted();
    if (!result.text.trim()) throw ApiError.unprocessable('No meaningful text was found.');
    return {
      text: result.text,
      warnings: result.warnings.length ? ['Some speech could not be cleaned up. Review the original words.'] : [],
    };
  } catch (error) {
    if (error instanceof ApiError || req.signal?.aborted) throw error;
    throw ApiError.unprocessable('The model did not return a usable answer. Try again.');
  }
}
