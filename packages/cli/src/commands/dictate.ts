import { openAsBlob } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { text as readText } from 'node:stream/consumers';
import { parseArgs } from 'node:util';

import { composeDictation, runDictation, type DictationInput, type DictationSettings } from '@mlx-node/asr/dictation';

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
  --structure          Allow paragraphs and lists in dictation
  --term WORD[=ALIAS]  Personal spelling and optional mishearing (repeatable)
  --rules FILE         Use a custom Voxt system prompt from a UTF-8 file
  --print-prompt       Print the messages for text input without running models
  --json               Include warnings and a generated title when available
  -h, --help           Show help`;

async function record(path: string): Promise<string> {
  if (!process.stdin.isTTY) throw new Error('--mic needs an interactive terminal');
  const { Qwen3AsrModel, startRealtimeTranscription } = await import('@mlx-node/asr');
  const model = await Qwen3AsrModel.load(path);
  try {
    const { promise, resolve } = Promise.withResolvers<void>();
    const session = await startRealtimeTranscription(model, {
      onResult: () => {}, // Only a final result is safe to send for cleanup.
      onError: () => resolve(),
    });
    const stop = () => resolve();
    try {
      console.error('Listening on ' + session.deviceName + '. Press Enter to finish.');
      process.stdin.once('data', stop);
      process.stdin.once('end', stop);
      await promise;
    } finally {
      process.stdin.off('data', stop);
      process.stdin.off('end', stop);
      process.stdin.pause();
    }
    const { result } = await session.stop();
    if (result.reachedMaxTokens) throw new Error('Incomplete microphone transcript');
    return result.text;
  } finally {
    await model.dispose();
  }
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
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid --port');
  if ([v.text, v.wav, v.mic].filter((x) => x !== undefined).length > 1)
    throw new Error('Choose --text, --wav or --mic');
  if (!!v.wav !== !!v.asr) throw new Error('--wav and --asr must be used together');
  if (v.translate !== undefined && (!v.translate.trim() || v.rewrite))
    throw new Error('Use --translate CODE without --rewrite');
  if (v.selected && (!v.translate || v.mic || v.wav)) throw new Error('--selected needs --translate with text input');
  if (v.selection !== undefined && !v.rewrite) throw new Error('--selection needs --rewrite');
  if (v.raw && (v.translate || v.rewrite || preview)) throw new Error('--raw is for transcription only');
  if (preview && (v.mic || v.wav)) throw new Error('--print-prompt only accepts text');
  if (!v.model?.trim() && !preview && !v.raw) throw new Error('Pass --model NAME, --raw or --print-prompt');
  if (v.text === undefined && !v.mic && !v.wav && process.stdin.isTTY)
    throw new Error('Provide text on stdin or use --text, --wav or --mic');

  const settings: DictationSettings = {
    mainLanguage: v.language,
    taskPrompt: v.rules ? await readFile(v.rules, 'utf8') : undefined,
    glossary: v.term?.map((value) => {
      const [term, ...aliases] = value.split('=');
      if (!term.trim()) throw new Error('Expected --term WORD[=ALIAS]');
      return { term, aliases };
    }),
  };
  async function post(path: string, body: FormData | string) {
    const headers = new Headers();
    if (typeof body === 'string') headers.set('content-type', 'application/json');
    if (process.env.MLX_SERVER_AUTH_TOKEN) headers.set('authorization', 'Bearer ' + process.env.MLX_SERVER_AUTH_TOKEN);
    const response = await fetch('http://127.0.0.1:' + port + '/v1/' + path, {
      method: 'POST',
      body,
      headers,
      redirect: 'error',
    });
    if (!response.ok) throw new Error('mlx serve ' + path + ' returned HTTP ' + response.status);
    return (await response.json()) as Record<string, unknown>;
  }

  let text: string;
  if (v.wav && v.asr) {
    const body = new FormData();
    body.set('model', v.asr);
    body.set('file', await openAsBlob(v.wav, { type: 'audio/wav' }), 'recording.wav');
    const result = await post('audio/transcriptions', body);
    if (typeof result.text !== 'string' || result.finish_reason === 'length')
      throw new Error('Missing or incomplete ASR transcript');
    text = result.text;
  } else if (v.mic) text = await record(v.mic);
  else text = v.text ?? (await readText(process.stdin));

  const input: DictationInput = v.translate
    ? { ...settings, task: 'translate', text, targetLanguage: v.translate, selected: v.selected }
    : v.rewrite
      ? {
          ...settings,
          task: 'rewrite',
          instruction: text,
          selection: v.selection,
          polishInstruction: !!(v.mic || v.wav),
        }
      : { ...settings, task: 'transcribe', text, structure: v.structure };
  if (preview) return console.log(JSON.stringify(composeDictation(input), null, 2));
  const result = v.raw
    ? { text, warnings: [] }
    : await runDictation(input, async (messages) => {
        const response = await post(
          'responses',
          JSON.stringify({
            model: v.model,
            input: messages,
            store: false,
            reasoning: { effort: 'none' },
            temperature: 0,
          }),
        );
        if (response.status !== 'completed' || typeof response.output_text !== 'string')
          throw new Error('Missing or incomplete model reply');
        return response.output_text;
      });
  if (v.json) console.log(JSON.stringify(result));
  else {
    for (const warning of result.warnings) console.error(warning);
    console.log(result.text);
  }
}
