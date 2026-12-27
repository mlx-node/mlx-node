import { readFile } from 'node:fs/promises';
import { request } from 'node:http';
import { text as readText } from 'node:stream/consumers';
import { setImmediate as nextTurn } from 'node:timers/promises';
import { parseArgs } from 'node:util';

import {
  composeDictation,
  hasSpeech,
  recognizerPrompt,
  replaceAliases,
  runDictation,
  type DictationInput,
  type DictationResult,
  type DictationTerm,
} from '@mlx-node/asr/dictation';

const help = `Use Voxt's dictation, translation and writing prompts with mlx serve.

  mlx dictate -m MODEL [--text TEXT | --wav FILE --asr MODEL | --mic PATH]
  mlx dictate -m MODEL --translate LANGUAGE [--selected]
  mlx dictate -m MODEL --rewrite [--selection TEXT]

Input defaults to stdin. For rewrite the input is the instruction.
  -m, --model NAME     Text model on mlx serve
  --port NUMBER        Local mlx serve port (default 8080, uses MLX_SERVER_AUTH_TOKEN)
  --mic PATH           Record until Enter using local Qwen3-ASR weights on macOS
  --wav FILE           Send WAV to the server's --asr model
  --raw                Only transcribe, skipping text inference
  --translate CODE     Translate speech or --selected text into this language
  --rewrite            Edit --selection or write from scratch
  --language CODE      Main language for prompts (default en, zh/yue use Chinese)
  --structure          Allow paragraphs and lists in dictation (not with --translate or --rewrite)
  --term WORD[=ALIAS]  A word to spell this way, and what is heard in its place (repeatable)
  --rules FILE         Use a custom Voxt system prompt from a UTF-8 file
  --print-prompt       Print the messages for text input without running models
  --json               Include warnings and a generated title when available
  -h, --help           Show help`;

/** A full sentence for the user: `mlx` prints it without a stack. */
export class DictateError extends Error {
  override name = 'DictateError';
}

function fail(message: string): never {
  throw new DictateError(message);
}

/** The one speech family of the server that answers 400 to a prompt. */
const NO_PROMPT_FAMILY = 'cohere_asr_v2';

interface Payload {
  type: string;
  bytes: string | Buffer;
}

/**
 * One call to `mlx serve`, with no time limit: it sends its headers only after the model load and the whole answer, and
 * `fetch` gives up after 300 s without headers.
 */
async function serve(port: number, path: string, payload?: Payload): Promise<Record<string, unknown>> {
  const token = process.env.MLX_SERVER_AUTH_TOKEN;
  const { status, body } = await new Promise<{ status: number; body: string }>((resolve, reject) => {
    const req = request({
      host: '127.0.0.1',
      port,
      path: '/v1/' + path,
      method: payload ? 'POST' : 'GET',
      agent: false,
      headers: {
        ...(token ? { authorization: 'Bearer ' + token } : {}),
        ...(payload ? { 'content-type': payload.type, 'content-length': Buffer.byteLength(payload.bytes) } : {}),
      },
    });
    req.on('error', (error: NodeJS.ErrnoException) =>
      reject(
        new DictateError(
          error.code === 'ECONNREFUSED'
            ? `Nothing answers on port ${port}. Start the server first: mlx serve --port ${port}`
            : `mlx serve closed the connection before it answered (${error.code ?? error.message}).`,
        ),
      ),
    );
    req.on('response', (res) => {
      readText(res).then(
        (body) => resolve({ status: res.statusCode ?? 0, body }),
        () => reject(new DictateError('mlx serve stopped in the middle of its answer.')),
      );
    });
    req.end(payload?.bytes);
  });
  let json: unknown;
  try {
    json = JSON.parse(body);
  } catch {
    // The status below says what is known.
  }
  const answer = typeof json === 'object' && json !== null ? (json as Record<string, unknown>) : {};
  if (status === 200 && json !== undefined) return answer;
  if (status === 401) fail('mlx serve refused the token. Set MLX_SERVER_AUTH_TOKEN to the token of the server.');
  const { message } = (answer.error ?? {}) as { message?: unknown };
  return fail(`mlx serve answered HTTP ${status}` + (typeof message === 'string' && message ? ': ' + message : '.'));
}

async function transcribe(port: number, wav: string, asr: string, terms: readonly DictationTerm[]): Promise<string> {
  const clip = await readFile(wav);
  if (!hasSpeech(clip)) return '';
  // Asked before the upload: a server that refuses without reading it closes the socket, and its answer is lost.
  const { data } = await serve(port, 'models');
  const rows = (Array.isArray(data) ? data : []) as { id: string; task?: string; capabilities?: { family?: string } }[];
  const speech = rows.filter(({ task }) => task === 'asr');
  const model = speech.find(({ id }) => id === asr);
  if (!model) {
    const names = speech.map(({ id }) => id).join(', ');
    fail(`mlx serve has no speech model "${asr}". ` + (names ? `It has: ${names}` : 'It has none.'));
  }
  const form = new FormData();
  form.set('model', asr);
  const prompt = model.capabilities?.family === NO_PROMPT_FAMILY ? undefined : recognizerPrompt(terms);
  if (prompt !== undefined) form.set('prompt', prompt);
  form.set('file', new Blob([clip], { type: 'audio/wav' }), 'recording.wav');
  const encoded = new Response(form);
  const result = await serve(port, 'audio/transcriptions', {
    type: encoded.headers.get('content-type')!,
    bytes: Buffer.from(await encoded.arrayBuffer()),
  });
  if (typeof result.text !== 'string') fail('mlx serve sent no transcript.');
  if (result.finish_reason === 'length') fail('The transcript was cut before its end. Use a shorter recording.');
  return result.text;
}

async function record(path: string): Promise<{ text: string; cut: boolean }> {
  const { stdin } = process;
  if (!stdin.isTTY) fail('--mic needs an interactive terminal');
  const { Qwen3AsrModel, startRealtimeTranscription } = await import('@mlx-node/asr');
  const { promise: finished, resolve: finish } = Promise.withResolvers<void>();
  let recording = false;
  const onLine = () => {
    if (recording) finish();
  };
  // Read from here on: an Enter pressed while the model loads would wait in the terminal and end the recording at once.
  stdin.on('data', onLine);
  stdin.once('end', finish);
  try {
    const model = await Qwen3AsrModel.load(path);
    try {
      const session = await startRealtimeTranscription(model, {
        onResult: () => {}, // Only a final result is safe to send for cleanup.
        onError: () => finish(),
      });
      await nextTurn();
      recording = true;
      console.error('Listening on ' + session.deviceName + '. Press Enter to finish.');
      await finished;
      const { result, capture } = await session.stop();
      if (capture.droppedFrames > 0) {
        console.error('The model was too slow for the microphone. Some sound is lost, and words may be missing.');
      }
      return { text: result.text, cut: result.reachedMaxTokens };
    } finally {
      await model.dispose();
    }
  } finally {
    stdin.off('data', onLine);
    stdin.off('end', finish);
    stdin.pause();
  }
}

/** `WORD[=ALIAS]`, with more aliases after more `=`. */
function readTerm(value: string): DictationTerm {
  const [term = '', ...aliases] = value.split('=').map((part) => part.trim());
  if (!term) fail('Expected --term WORD[=ALIAS]');
  return { term, aliases: aliases.filter(Boolean) };
}

export async function run(args: string[]): Promise<void> {
  const { values: v } = parseArgs({
    args,
    options: {
      help: { type: 'boolean', short: 'h' },
      model: { type: 'string', short: 'm' },
      port: { type: 'string', default: '8080' },
      wav: { type: 'string' },
      asr: { type: 'string' },
      mic: { type: 'string' },
      text: { type: 'string' },
      raw: { type: 'boolean' },
      translate: { type: 'string' },
      selected: { type: 'boolean' },
      rewrite: { type: 'boolean' },
      selection: { type: 'string' },
      language: { type: 'string' },
      structure: { type: 'boolean' },
      term: { type: 'string', multiple: true },
      rules: { type: 'string' },
      'print-prompt': { type: 'boolean' },
      json: { type: 'boolean' },
    },
  });
  if (v.help) return console.log(help);
  const preview = v['print-prompt'];
  const port = Number(v.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) fail('Invalid --port');
  if ([v.text, v.wav, v.mic].filter((x) => x !== undefined).length > 1) fail('Choose --text, --wav or --mic');
  if (!!v.wav !== !!v.asr) fail('--wav and --asr must be used together');
  if (v.translate !== undefined && (!v.translate.trim() || v.rewrite)) fail('Use --translate CODE without --rewrite');
  if (v.selected && (!v.translate || v.mic || v.wav)) fail('--selected needs --translate with text input');
  if (v.selection !== undefined && !v.rewrite) fail('--selection needs --rewrite');
  if (v.structure && (v.translate !== undefined || v.rewrite)) fail('--structure is for dictation only');
  if (v.raw && (v.translate || v.rewrite || preview)) fail('--raw is for transcription only');
  if (preview && (v.mic || v.wav)) fail('--print-prompt only accepts text');
  if (!v.model?.trim() && !preview && !v.raw) fail('Pass --model NAME, --raw or --print-prompt');
  if (v.text === undefined && !v.mic && !v.wav && process.stdin.isTTY)
    fail('Provide text on stdin or use --text, --wav or --mic');

  const terms = (v.term ?? []).map(readTerm);
  const settings = {
    mainLanguage: v.language,
    taskPrompt: v.rules ? await readFile(v.rules, 'utf8') : undefined,
    glossary: terms,
  };

  const recorded = !!(v.wav || v.mic);
  let text: string;
  let cut = false;
  if (v.wav && v.asr) text = await transcribe(port, v.wav, v.asr, terms);
  else if (v.mic) ({ text, cut } = await record(v.mic));
  else text = v.text ?? (await readText(process.stdin));
  // Text for dictation or translation stands for speech too, unless --selected says that it was written.
  if (recorded || (!v.rewrite && !v.selected)) text = replaceAliases(text, terms);
  if (!text.trim()) fail(recorded ? 'No speech was found.' : 'The input is empty.');

  const input: DictationInput = v.translate
    ? { ...settings, task: 'translate', text, targetLanguage: v.translate, selected: v.selected }
    : v.rewrite
      ? { ...settings, task: 'rewrite', instruction: text, selection: v.selection, polishInstruction: recorded }
      : { ...settings, task: 'transcribe', text, structure: v.structure };
  if (preview) return console.log(JSON.stringify(composeDictation(input), null, 2));

  let result: DictationResult;
  let failed = false;
  try {
    if (cut) fail('The speech model stopped before the end, so the last words are missing.');
    result = v.raw
      ? { text, warnings: [] }
      : await runDictation(input, async (messages, { maxTokens }) => {
          const reply = await serve(port, 'responses', {
            type: 'application/json',
            bytes: JSON.stringify({
              model: v.model,
              input: messages,
              store: false,
              reasoning: { effort: 'none' },
              temperature: 0,
              max_output_tokens: maxTokens,
            }),
          });
          if (reply.status === 'incomplete') fail('The answer of the model was cut before its end.');
          if (reply.status !== 'completed' || typeof reply.output_text !== 'string') fail('The model gave no answer.');
          return reply.output_text;
        });
  } catch (error) {
    // Nobody can say the same words again.
    if (!recorded) throw error;
    failed = true;
    process.exitCode = 1;
    const message = error instanceof Error ? error.message : String(error);
    result = { text, warnings: [{ code: 'kept-original', message: 'Only the recognized words are left. ' + message }] };
  }
  if (!v.json || failed) for (const { message } of result.warnings) console.error(message);
  console.log(v.json ? JSON.stringify(result) : result.text);
}
