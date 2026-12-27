# @mlx-node/asr

Local Qwen3-ASR transcription and realtime meeting capture on Apple Silicon.

## Convert the Hugging Face checkpoint

Use [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf),
which has the Transformers layout required by this loader. The older
`Qwen/Qwen3-ASR-1.7B` repository has a different `thinker_config` layout.

For the fastest tested decoder path, pack the Qwen text model as MXFP4. The
audio encoder and multimodal projector deliberately remain BF16 so speech
features are not quantized:

```bash
yarn mlx convert \
  -i .cache/models/qwen3-asr-1.7b-hf \
  -o .cache/models/qwen3-asr-1.7b-mlx-mxfp4 \
  -d bfloat16 \
  -q --q-mode mxfp4
```

Use a dense conversion when weight fidelity or quantization comparisons matter
more than decode throughput:

```bash
yarn mlx convert \
  -i .cache/models/qwen3-asr-1.7b-hf \
  -o .cache/models/qwen3-asr-1.7b-mlx \
  -d bfloat16
```

The converter detects `model_type: "qwen3_asr"`, canonicalizes the checkpoint
keys, and converts the three audio convolutions to MLX layout. Packed
conversions support uniform affine, MXFP4, and MXFP8 text weights; recipe-based
or per-layer quantization is rejected.

## Offline transcription

```typescript
import { Qwen3AsrModel } from '@mlx-node/asr';

const model = await Qwen3AsrModel.load('.cache/models/qwen3-asr-1.7b-mlx-mxfp4');
const pcm = new Float32Array(/* mono PCM samples */);
const result = await model.transcribe(pcm, {
  sampleRate: 16_000,
  language: 'en', // omit for language detection
});

console.log(result.text, result.realTimeFactor);
```

`transcribe()` accepts mono floating-point PCM at any positive sample rate and
resamples it to the model's native 16 kHz input.

For cancellation, use `const task = model.startTranscription(pcm, options)` and
await `task.result()`. Call `task.cancel()` on disconnect, then still await the
result (which rejects on cancellation) before releasing any inference lock.
`model.dispose()` waits for native shutdown and releases its weights explicitly.
Rolling streams provide `cancel()` and an awaitable `dispose()` as well. Metal
work stops cooperatively at the next safe checkpoint, not instantaneously.

The existing `transcribe()` API remains available. Input, prompt and requested
output tokens must fit the checkpoint context. For WAV upload, streaming revision
events and shared HTTP authentication, see [audio serving](../../docs/serve-audio.md).

## Streaming manually supplied audio

```typescript
const stream = await model.createStream({
  sampleRate: 48_000,
  chunkSeconds: 2,
  provisionalTokens: 5,
  unfixedChunks: 2,
  maxTokens: 32,
});

for await (const pcmChunk of yourAudioSource) {
  const revision = await stream.feed(pcmChunk);
  if (revision) {
    process.stdout.write(`\r${revision.stableText}\x1b[2m${revision.provisionalText}\x1b[0m`);
  }
}

const final = await stream.finish();
console.log(`\n${final.text}`);
```

Streaming follows Qwen's official rolling policy: every 2 seconds it feeds the
previous raw transcript minus the last 5 tokens back to the model. The first 2
chunks are decoded without transcript conditioning. `stableText` is the
current fixed frontier; render each result as a complete revision because a
later hypothesis can still move that frontier. The next revision may replace
`provisionalText`.

The audio tower itself is not causal. To keep long meetings realtime, completed
8-second local-attention windows are encoded once and cached. The stream keeps
the latest four completed windows plus the current partial window (less than 40
seconds total), bounds the decoder's transcript prefix to 150 tokens, and
reuses KV state through the longest unchanged audio prefix. These bounds keep
memory and per-revision work approximately constant. If `reachedMaxTokens` is
true, the continuation exhausted its 32-token budget and the current
provisional suffix is worth flagging for review. Repeated-token and stalled
decode guards automatically discard a degenerate provisional tail and
re-anchor the next chunk with fresh bounded audio context.

## Realtime meeting capture

`startMeetingTranscription()` captures the local microphone and the Mac's
system/output audio by default. Revisions are kept on separate source-tagged
tracks because the two devices have independent clocks and represent different
speakers.

```typescript
import { Qwen3AsrModel, qwen3AsrAudioDevices, startMeetingTranscription } from '@mlx-node/asr';

console.table(qwen3AsrAudioDevices());

const model = await Qwen3AsrModel.load('.cache/models/qwen3-asr-1.7b-mlx-mxfp4');
const meeting = await startMeetingTranscription(model, {
  stream: { chunkSeconds: 2, provisionalTokens: 5, unfixedChunks: 2, maxTokens: 32 },
  microphone: { feedMilliseconds: 100, ringSeconds: 10 },
  systemAudio: {
    feedMilliseconds: 100,
    ringSeconds: 10,
    // Optional: capture selected apps instead of all system output.
    // applicationBundleIds: ['us.zoom.xos', 'com.microsoft.teams2'],
  },
  onResult({ source, result }) {
    console.log(`[${source}] ${result.stableText}${result.provisionalText}`);
  },
  onError({ source, error }) {
    console.error(`[${source}]`, error);
  },
});

process.once('SIGINT', async () => {
  const final = await meeting.stop();
  console.log('local:', final.microphone?.result.text);
  console.log('remote:', final.systemAudio?.result.text);
});
```

Set either `microphone: false` or `systemAudio: false` for a single-track
session. The lower-level `startRealtimeTranscription()` API remains available
when you want to own exactly one source; its `capture.source` defaults to
`Qwen3AsrCaptureSource.Microphone`.

The native Core Audio callbacks only write packed mono float samples into
bounded single-producer/single-consumer rings. Resampling and MLX inference run
outside the realtime callbacks. Each capture automatically binds its ASR stream
to the selected device's actual sample rate. `feedMilliseconds` controls how
often capture drains into the model buffer; `chunkSeconds` controls the
transcription update cadence.

Packaged macOS hosts must include both `NSMicrophoneUsageDescription` and
`NSAudioCaptureUsageDescription` in `Info.plist`. macOS prompts separately for
microphone and system-audio permission. System capture uses a private Core
Audio tap and does not mute normal speaker playback.

## Dictation workflow

`@mlx-node/asr/dictation` ports [Voxt's composer](https://github.com/sgl-project/sglang-omni/tree/65c629ec2a9f6b066f6b2af86d4562b8fbb6007b/Voxt/internal/compose)
and works without loading the native addon. Use `composeDictation(input)`
to inspect one request or `runDictation(input, complete)` to handle splitting,
cleanup, translation retries and rewrite answers. The callback receives ordered
chat messages and `{ maxTokens }`, and returns the model's final text. For the
CLI, see [`mlx dictate`](../../docs/cli.md#mlx-dictate).

```ts
import {
  recognizerLanguage,
  recognizerPrompt,
  runDictation,
  writeHeard,
  type DictationCompletion,
} from '@mlx-node/asr/dictation';

const complete: DictationCompletion = async (input, { maxTokens }) => {
  const response = await fetch('http://127.0.0.1:8080/v1/responses', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: 'qwen3-0.6b',
      input,
      max_output_tokens: maxTokens,
      store: false,
      reasoning: { effort: 'none' },
    }),
  });
  if (!response.ok) throw new Error('Server returned ' + response.status);
  const result = await response.json();
  if (result.status !== 'completed') throw new Error('Incomplete reply');
  return result.output_text;
};

const speaker = { mainLanguage: 'zh-Hant', glossary: [{ term: 'MLX', aliases: ['em el ex'] }] };
const heard = await model.transcribe(pcm, {
  sampleRate: 16_000,
  language: recognizerLanguage(speaker.mainLanguage),
  prompt: recognizerPrompt(speaker.glossary),
});
const result = await runDictation(
  {
    ...speaker,
    task: 'transcribe',
    text: await writeHeard(heard.text, speaker),
    scene: { appName: 'Messages', prompt: 'Keep it conversational.' },
  },
  complete,
);
console.log(result.text, result.warnings);
```

- `transcribe` splits long input at sentence, clause and word boundaries
  (default 300 words), separates sentences that switch between CJK and other
  scripts, and joins the parts with the white space the source had there.
  Supply `before` for already cleaned context when processing successive
  finalized blocks.
- `translate` takes `text` and `targetLanguage`: a code such as `zh-Hans`, or an
  English name such as `Chinese`. Set `selected: true` for written text. An
  answer that looks untranslated gets one stricter retry.
- `rewrite` takes an `instruction`, optional `selection`, `typed` context and
  `previous` turns. Use `polishInstruction: true` for a spoken instruction.
  A new answer without source text may include a `title`.
- Every reply is read the same way: a leading `<think>` block, repeated request
  tags, a preamble around a clean-up and quotes around a whole clean-up or
  translation are dropped, unless your text has them itself.
- `recognizerPrompt(glossary)` is the prompt that tells the speech model the
  terms, at most 4,096 characters. `recognizerLanguage(mainLanguage)` is the
  language to name to it: only Chinese, Cantonese, Japanese and Korean, which
  Qwen3-ASR often takes for English. `transcriptionForm(wav, model, speaker)`
  puts both in the body of a `/v1/audio/transcriptions` request.
- `writeHeard(text, speaker)` writes Chinese in Traditional characters when the
  main language is `zh-Hant` or `yue`, and then each term for its aliases, before
  any text model. `replaceAliases(text, glossary)` does only the second step.
- `hasSpeech(wav)` is false for a PCM16 WAV without anything that can be speech.
  Ask it before the speech model, which answers such a clip with words nobody
  said or with the terms of its prompt.
- `maxTokens` is at least 4,096, or 32,768 for `rewrite`, and grows with the text,
  so it only ends a model that repeats itself. Reject in the callback when the
  answer was cut short.
- Keep speech and selections in their input fields. Only pass trusted settings
  as `dictionary`, `glossary`, `scene` or `taskPrompt`. The latter replaces the
  built-in task rules and supports `{{USER_MAIN_LANGUAGE}}`, `{{USER_OTHER_LANGUAGES}}`,
  `{{TARGET_LANGUAGE}}`, `{{APP_NAME}}` and `{{#if APP_NAME}}…{{/if}}`. Rules in
  `scene` add to the built-in prompt instead.
  Transcription still adds cleanup and its example unless `cleanup: false`.

`runDictation` rejects when the model failed for every part, when a translation
clearly did not happen, and when an answer is empty. Otherwise it returns the
text with `warnings`, each with a `code` and a plain `message`:

| Code                   | Meaning                                                                           |
| ---------------------- | --------------------------------------------------------------------------------- |
| `kept-original`        | A part, or the spoken instruction, keeps its words: the model failed or lost them |
| `maybe-not-translated` | The answer still looks like the source after the stricter retry                   |

A transcript that only held fillers gives an empty `text`.

See [NOTICE](NOTICE) and [LICENSE-Voxt](LICENSE-Voxt) for attribution and license.
