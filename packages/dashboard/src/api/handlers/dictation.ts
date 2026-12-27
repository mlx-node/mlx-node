/**
 * Voice input: speech to words, then words to clean, translated or rewritten text. Two calls, so the page still has the
 * clip and the words when one of them fails. Both go to this computer's own engine and nowhere else.
 */

import {
  hasSpeech,
  recognizerPrompt,
  replaceAliases,
  runDictation,
  type DictationInput,
  type DictationTerm,
  type DictationWarning,
} from '@mlx-node/asr/dictation';

import { servesChatModel, type InferenceEndpoint } from '../../chat/agent/endpoint.js';
import { askEngine } from '../../chat/agent/select-model.js';
import { requireBody, type ApiRequest, type MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

/** Two minutes of 16 kHz mono PCM16 WAV in base64 are 5,120,060. */
const WAV_MAX = 5_200_000;
const TEXT_MAX = 100_000;
/** The one speech family of the engine that answers 400 to a prompt. */
const NO_PROMPT_FAMILY = 'cohere_asr_v2';
const ENGINE_TEXT_MAX = 300;
/** The reason of a clip that no speech model can read. The page (`dictation-panel.tsx`) offers no second try for it. */
const SILENT_CLIP = 'silent-clip';

async function localEngine(ctx: MainApiContext, req: ApiRequest): Promise<InferenceEndpoint> {
  if (req.peer) throw ApiError.forbidden('Voice input is not available from a connected device.');
  const local = () => (ctx.remoteFeed?.current()?.active.mode ?? 'local') === 'local';
  const wrongEngine = () => ApiError.forbidden('Voice input needs the local engine. Switch to it and try again.');
  if (!local()) throw wrongEngine();
  const engine = await ctx.dictationEndpoint?.();
  if (!local()) throw wrongEngine();
  if (!engine) throw ApiError.unavailable('Start the local engine to use voice input.');
  return engine;
}

/** Words that fit one short line for a person. */
function isPlainLine(text: string): boolean {
  if (text === '' || text.length > ENGINE_TEXT_MAX) return false;
  for (let at = 0; at < text.length; at += 1) {
    const code = text.charCodeAt(at);
    if (code < 0x20 || code === 0x7f) return false;
  }
  return true;
}

function refusal(status: number, json: Record<string, unknown> | null, token: string): ApiError {
  if (status === 429 || status === 503) return ApiError.unavailable('The local engine is busy. Try again in a moment.');
  if (status === 401 || status === 403) {
    return ApiError.unavailable('The local engine refused this app. Restart the engine and try again.');
  }
  if (status >= 400 && status < 500) {
    const { code, message } = (json?.error ?? {}) as { code?: unknown; message?: unknown };
    const text = typeof message === 'string' ? message.trim() : '';
    // These two carry token and buffer numbers for a program; a native one has its code only in front of the message.
    const is = (name: string) => code === name || text.startsWith(`${name}:`);
    if (is('context_length_exceeded')) {
      return ApiError.payloadTooLarge('This is too long for the model. Shorten it and try again.');
    }
    if (is('capacity_exhausted')) {
      return ApiError.unavailable('There is not enough free memory for this model. Try a smaller one.');
    }
    if (isPlainLine(text) && !text.includes(token)) return ApiError.badRequest(text);
  }
  return ApiError.unavailable('The local engine could not do this. Check your models and try again.');
}

async function ask(
  engine: InferenceEndpoint,
  path: string,
  signal?: AbortSignal,
  payload?: { type: string; bytes: string | Buffer },
): Promise<Record<string, unknown>> {
  const reply = await askEngine(engine, path, { payload, signal });
  // The reason is an `AbortError`: `runDictation` ends at it instead of keeping the original words.
  signal?.throwIfAborted();
  if (typeof reply === 'string') {
    throw ApiError.unavailable('The local engine did not answer. Start it and try again.');
  }
  if (reply.status === 200 && reply.json !== null) return reply.json;
  throw refusal(reply.status, reply.json, engine.token);
}

/** The page asked to stop: it shows nothing, and a log shows words instead of an abort reason. */
async function untilCancelled<T>(req: ApiRequest, work: () => Promise<T>): Promise<T> {
  try {
    return await work();
  } catch (error) {
    if (req.signal?.aborted) throw new ApiError('E_BAD_REQUEST', 'Voice input was cancelled.', 'aborted');
    throw error;
  }
}

interface SpeechModel {
  id: string;
  takesPrompt: boolean;
}

async function speechModels(engine: InferenceEndpoint, signal?: AbortSignal): Promise<SpeechModel[]> {
  const { data } = await ask(engine, '/v1/models', signal);
  if (!Array.isArray(data)) throw ApiError.unavailable('Could not list the speech models.');
  const models: SpeechModel[] = [];
  for (const row of data as unknown[]) {
    if (typeof row !== 'object' || row === null) continue;
    const { id, task, capabilities } = row as { id?: unknown; task?: unknown; capabilities?: { family?: unknown } };
    if (task === 'asr' && typeof id === 'string') {
      models.push({ id, takesPrompt: capabilities?.family !== NO_PROMPT_FAMILY });
    }
  }
  return models;
}

interface Fields {
  text(name: string, max: number): string;
  flag(name: string): boolean;
}

function fieldsOf(req: ApiRequest): Fields {
  const body = requireBody(req);
  if (!body || typeof body !== 'object' || Array.isArray(body)) throw ApiError.badRequest('Expected voice settings.');
  const fields = body as Record<string, unknown>;
  const invalid = (name: string) => ApiError.badRequest(`Invalid voice setting "${name}".`);
  return {
    text(name, max) {
      const value = fields[name] ?? '';
      if (typeof value !== 'string') throw invalid(name);
      if (value.length > max) throw ApiError.payloadTooLarge('Shorten the recording or text and try again.');
      return value.trim();
    },
    flag(name) {
      const value = fields[name] ?? false;
      if (typeof value !== 'boolean') throw invalid(name);
      return value;
    },
  };
}

/** One word a line, with what the speech model hears in its place: `MLX=em el ex`. */
function readTerms(text: string): DictationTerm[] {
  const terms: DictationTerm[] = [];
  for (const line of text.split('\n')) {
    const [term = '', ...aliases] = line.split('=').map((part) => part.trim());
    if (term !== '') terms.push({ term, aliases: aliases.filter((alias) => alias !== '') });
  }
  return terms;
}

export async function handleDictationModels(ctx: MainApiContext, req: ApiRequest): Promise<{ models: string[] }> {
  const engine = await localEngine(ctx, req);
  return untilCancelled(req, async () => ({ models: (await speechModels(engine, req.signal)).map(({ id }) => id) }));
}

export async function handleDictationTranscribe(ctx: MainApiContext, req: ApiRequest): Promise<{ text: string }> {
  const engine = await localEngine(ctx, req);
  const fields = fieldsOf(req);
  const asr = fields.text('asr', 512);
  const wav = fields.text('wav', WAV_MAX);
  const terms = readTerms(fields.text('terms', 4000));
  if (!asr) throw ApiError.badRequest('Choose a speech model first.');
  if (!wav) throw ApiError.badRequest('Record something first.');
  const clip = Buffer.from(wav, 'base64');
  const noSpeech = 'No speech was found. Try again.';
  if (!hasSpeech(clip)) throw new ApiError('E_UNPROCESSABLE', noSpeech, SILENT_CLIP);
  return untilCancelled(req, async () => {
    // Asked before the upload: a server that refuses without reading it closes the socket, and its answer is lost.
    const model = (await speechModels(engine, req.signal)).find(({ id }) => id === asr);
    if (model === undefined) throw ApiError.badRequest('Choose an installed speech model.');
    const form = new FormData();
    form.set('model', asr);
    const prompt = model.takesPrompt ? recognizerPrompt(terms) : undefined;
    if (prompt !== undefined) form.set('prompt', prompt);
    form.set('file', new Blob([clip], { type: 'audio/wav' }), 'dictation.wav');
    const encoded = new Response(form);
    const result = await ask(engine, '/v1/audio/transcriptions', req.signal, {
      type: encoded.headers.get('content-type')!,
      bytes: Buffer.from(await encoded.arrayBuffer()),
    });
    if (result.finish_reason === 'length') {
      throw ApiError.unprocessable('The speech model stopped before the end. Try another one or a shorter clip.');
    }
    const text = typeof result.text === 'string' ? replaceAliases(result.text, terms).trim() : '';
    if (!text) throw ApiError.unprocessable(noSpeech);
    return { text };
  });
}

export async function handleDictation(
  ctx: MainApiContext,
  req: ApiRequest,
): Promise<{ text: string; warnings: DictationWarning['code'][] }> {
  const engine = await localEngine(ctx, req);
  const fields = fieldsOf(req);
  const task = fields.text('task', 16);
  const model = fields.text('model', 512);
  const text = fields.text('text', TEXT_MAX);
  const spoken = fields.flag('spoken');
  const targetLanguage = fields.text('targetLanguage', 64);
  const rules = fields.text('rules', 8000);
  const settings = {
    mainLanguage: fields.text('mainLanguage', 64),
    glossary: readTerms(fields.text('terms', 4000)),
    ...(rules ? { scene: { appName: 'Portato', prompt: rules } } : {}),
  };
  let input: DictationInput;
  if (task === 'transcribe') {
    input = { ...settings, task, text, structure: fields.flag('structure') };
  } else if (task === 'translate') {
    if (!targetLanguage) throw ApiError.badRequest('Choose a translation language.');
    input = { ...settings, task, text, selected: !spoken, targetLanguage };
  } else if (task === 'rewrite') {
    const selection = fields.text('selection', TEXT_MAX);
    input = { ...settings, task, instruction: text, selection, polishInstruction: spoken };
  } else throw ApiError.badRequest('Unknown task.');
  if (!model) throw ApiError.badRequest('Choose a text model first.');
  if (!servesChatModel(engine, model)) throw ApiError.badRequest('Choose an installed text model.');
  if (!text) throw ApiError.badRequest('There is no text to work on.');

  return untilCancelled(req, async () => {
    try {
      const result = await runDictation(input, async (messages, { maxTokens }) => {
        const reply = await ask(engine, '/v1/responses', req.signal, {
          type: 'application/json',
          bytes: JSON.stringify({
            model,
            input: messages,
            store: false,
            reasoning: { effort: 'none' },
            temperature: 0,
            // The engine lowers a limit above the room that the prompt leaves; it never refuses one.
            max_output_tokens: maxTokens,
          }),
        });
        if (reply.status === 'incomplete') {
          throw ApiError.unprocessable('The answer was cut before its end. Try a shorter text.');
        }
        if (reply.status !== 'completed' || typeof reply.output_text !== 'string') {
          throw ApiError.unavailable('The local engine could not do this. Check your models and try again.');
        }
        return reply.output_text;
      });
      if (!result.text.trim()) throw ApiError.unprocessable('No words are left after the clean-up. Try again.');
      return { text: result.text, warnings: [...new Set(result.warnings.map(({ code }) => code))] };
    } catch (error) {
      if (error instanceof ApiError || req.signal?.aborted) throw error;
      throw ApiError.unprocessable('The model did not return a usable answer. Try again.');
    }
  });
}
