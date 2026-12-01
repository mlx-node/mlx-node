/**
 * Every code sample of the site, written once. The landing tabs render them with Arc code-block; the docs pages and
 * the README carry the same text in a fence after a `<!-- sample: <id> -->` comment, and scripts/check-samples.mjs
 * fails the build when a fence differs from this file.
 *
 * Each sample is in the shape the repo formatter gives TypeScript inside a markdown fence (print width 120, single
 * quotes, a blank line between node: imports and package imports), so a commit never rewrites a fence.
 * A bash sample has no `#` comment and no `//` outside quotes: Arc code-block lexes every language as JavaScript.
 */
export type SampleId =
  | 'S0'
  | 'S0b'
  | 'S1'
  | 'S1b'
  | 'S1c'
  | 'S2'
  | 'S3'
  | 'S4'
  | 'S4b'
  | 'S5'
  | 'S6'
  | 'S7'
  | 'S8'
  | 'S9'
  | 'S10'
  | 'S10b'
  | 'S11'
  | 'S12';

export interface Sample {
  id: SampleId;
  filename: string;
  language: 'bash' | 'ts';
  code: string;
  /** Every package the sample imports. The install line shown with the sample names each one. */
  install: `@mlx-node/${string}`[];
  /** The sample this one continues: it uses that sample's variables, so the type check runs the two as one file. */
  continues?: SampleId;
}

export const samples: Record<SampleId, Sample> = {
  S0: {
    id: 'S0',
    filename: 'terminal',
    language: 'bash',
    install: ['@mlx-node/cli'],
    code: `mlx download model --model Qwen/Qwen3-0.6B
mlx serve --port 8080
mlx agent
mlx launch claude`,
  },
  S0b: {
    id: 'S0b',
    // The quotes and line breaks are for a macOS or Linux shell, not PowerShell or cmd.
    filename: 'request, macOS and Linux shell',
    language: 'bash',
    install: ['@mlx-node/cli'],
    code: `mlx serve --port 8080
curl 'http://127.0.0.1:8080/v1/responses' \\
  -H 'content-type: application/json' \\
  -d '{"model":"qwen3-0.6b","input":"Write a haiku about TypeScript."}'`,
  },
  S1: {
    id: 'S1',
    filename: 'chat.ts',
    language: 'ts',
    install: ['@mlx-node/lm'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { loadSession } from '@mlx-node/lm';

const session = await loadSession(join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b'));
const opts = { config: { reasoningEffort: 'none' } };

const first = await session.send('Write a haiku about TypeScript.', opts);
console.log(first.text);

const followUp = await session.send('Make it shorter.', opts);
console.log(followUp.text);`,
  },
  S1b: {
    id: 'S1b',
    filename: 'stream.ts',
    language: 'ts',
    install: ['@mlx-node/lm'],
    continues: 'S1',
    code: `for await (const event of session.sendStream('Make it shorter.', opts)) {
  if (!event.done) process.stdout.write(event.text);
}`,
  },
  S1c: {
    id: 'S1c',
    filename: 'system.ts',
    language: 'ts',
    install: ['@mlx-node/lm'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { ChatSession, Qwen3Model } from '@mlx-node/lm';

const model = await Qwen3Model.load(join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b'));
const session = new ChatSession(model, { system: 'Answer in one sentence.' });

const reply = await session.send('What is MLX?', { config: { reasoningEffort: 'none' } });
console.log(reply.text);`,
  },
  S2: {
    id: 'S2',
    filename: 'tools.ts',
    language: 'ts',
    install: ['@mlx-node/lm'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { createToolDefinition, loadSession } from '@mlx-node/lm';

const weather = createToolDefinition(
  'get_weather',
  'Get weather for a city',
  { city: { type: 'string', description: 'City name' } },
  ['city'],
);

const session = await loadSession(join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b'));
const r = await session.send('Weather in Tokyo?', { config: { tools: [weather] } });
const call = r.toolCalls.find((c) => c.status === 'ok');
if (call) {
  const next = await session.sendToolResult(call.id, JSON.stringify({ tempC: 21 }), {
    config: { tools: [weather] },
  });
  console.log(next.text);
}`,
  },
  S3: {
    id: 'S3',
    filename: 'vision.ts',
    language: 'ts',
    install: ['@mlx-node/lm'],
    code: `import { readFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

import { loadSession } from '@mlx-node/lm';

const modelDir = join(homedir(), '.mlx-node', 'models', 'qwen3.8-27b-gguf');
const session = await loadSession(join(modelDir, 'Qwen3.8-27B-UD-Q4_K_XL.gguf'));
const reply = await session.send('What is in this photo?', {
  images: [await readFile('photo.jpg')],
});
console.log(reply.text);`,
  },
  S4: {
    id: 'S4',
    filename: 'ocr.ts',
    language: 'ts',
    install: ['@mlx-node/vlm'],
    code: `import { readFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

import { VLModel } from '@mlx-node/vlm';

const ocr = await VLModel.load(join(homedir(), '.mlx-node', 'models', 'paddleocr-vl'));
console.log(await ocr.ocr(await readFile('page.png')));`,
  },
  S4b: {
    id: 'S4b',
    filename: 'receipt.ts',
    language: 'ts',
    install: ['@mlx-node/vlm', '@mlx-node/lm'],
    code: `import { readFile } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

import { ChatSession } from '@mlx-node/lm';
import { QianfanOCRModel } from '@mlx-node/vlm';

const models = join(homedir(), '.mlx-node', 'models');
const model = await QianfanOCRModel.load(join(models, 'qianfan-ocr'));
const session = new ChatSession(model);

const first = await session.send('Extract the text from this receipt.', {
  images: [await readFile('receipt.jpg')],
});
console.log(first.text);

const total = await session.send('What is the total price?');
console.log(total.text);`,
  },
  S5: {
    id: 'S5',
    filename: 'transcribe.ts',
    language: 'ts',
    install: ['@mlx-node/asr', '@mlx-node/tts'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { Qwen3AsrModel } from '@mlx-node/asr';
import { readWav } from '@mlx-node/tts';

// A mono WAV file. transcribe() resamples it to 16 kHz.
const { samples, sampleRate } = await readWav('recording.wav');

const models = join(homedir(), '.mlx-node', 'models');
const asr = await Qwen3AsrModel.load(join(models, 'qwen3-asr-1.7b-mlx-mxfp4'));
const { text } = await asr.transcribe(samples, { sampleRate });
console.log(text);
await asr.dispose();`,
  },
  S6: {
    id: 'S6',
    filename: 'speak.ts',
    language: 'ts',
    install: ['@mlx-node/tts'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { loadTtsModel, WavWriter } from '@mlx-node/tts';

const models = join(homedir(), '.mlx-node', 'models');
const model = await loadTtsModel(join(models, 'qwen3-tts-12hz-0.6b-customvoice'));
const wav = await WavWriter.open('hello.wav', model.capabilities.sampleRate);
try {
  const speech = model.synthesizeStream('Hello from mlx-node.', { voice: 'vivian' });
  for await (const chunk of speech) {
    await wav.write(chunk);
  }
} finally {
  await wav.close();
  await model.dispose();
}`,
  },
  S7: {
    id: 'S7',
    filename: 'rerank.ts',
    language: 'ts',
    install: ['@mlx-node/rerank'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { loadReranker } from '@mlx-node/rerank';

const models = join(homedir(), '.mlx-node', 'models');
const reranker = await loadReranker(join(models, 'jina-reranker-v3.5-mlx'));
try {
  const { results } = await reranker.rerank({
    query: 'What is unified memory?',
    documents: ['CPU and GPU share a memory pool.', 'A city park.'],
    topN: 1,
  });
  console.log(results[0]); // { index, relevanceScore }
} finally {
  await reranker.dispose();
}`,
  },
  S8: {
    id: 'S8',
    filename: 'embed.ts',
    language: 'ts',
    install: ['@mlx-node/lm'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { HarrierModel } from '@mlx-node/lm';

const models = join(homedir(), '.mlx-node', 'models');
const embedder = await HarrierModel.load(join(models, 'harrier'));
const vec = (await embedder.encode('unified memory on Apple Silicon')).toFloat32();
console.log(vec.length);`,
  },
  S9: {
    id: 'S9',
    filename: 'redact.ts',
    language: 'ts',
    install: ['@mlx-node/privacy'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { PrivacyFilter } from '@mlx-node/privacy';

const models = join(homedir(), '.mlx-node', 'models');
const pf = await PrivacyFilter.load(join(models, 'privacy-filter'));
const { redacted } = await pf.redact('Email alice@example.com or call +1 555 0100.');
console.log(redacted); // labels like [private_email], [private_phone]`,
  },
  S10: {
    id: 'S10',
    filename: 'train.ts',
    language: 'ts',
    install: ['@mlx-node/trl'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { GRPOTrainer, loadLocalGsm8kDataset } from '@mlx-node/trl';
import { extractGsm8kAnswer, extractXmlAnswer } from '@mlx-node/trl';

// 1 when the <answer> tag holds the dataset's answer ("$" signs ignored), else 0.
function score(text: string, answer: string | null) {
  return extractXmlAnswer(text)?.replaceAll('$', '') === answer ? 1 : 0;
}

const trainer = await GRPOTrainer.create({
  modelPath: join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b'),
  outputDir: 'outputs/grpo',
  groupSize: 4,
  lossType: 'grpo',
  enableThinking: false,
  rewardFunction: (outputs, answer: string | null) => {
    return outputs.map(({ completion }) => score(completion.text, answer));
  },
});
for (const { prompt, metadata } of await loadLocalGsm8kDataset('train', { limit: 100 })) {
  const answer = extractGsm8kAnswer(String(metadata?.raw_answer));
  const { step, meanReward } = await trainer.trainStep([prompt], answer);
  console.log({ step, meanReward });
}
await trainer.saveCheckpoint('final');`,
  },
  S10b: {
    id: 'S10b',
    filename: 'sft.ts',
    language: 'ts',
    install: ['@mlx-node/trl'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { SFTTrainer } from '@mlx-node/trl';

const trainer = await SFTTrainer.create({
  modelName: join(homedir(), '.mlx-node', 'models', 'qwen3-0.6b'),
  outputDir: 'outputs/sft',
  numEpochs: 1,
});
await trainer.train('data/sft.jsonl');`,
  },
  S11: {
    id: 'S11',
    filename: 'host.ts',
    language: 'ts',
    install: ['@mlx-node/server'],
    code: `import { createInferenceHost } from '@mlx-node/server/host';

// Finds the models in ~/.mlx-node/models and listens on 127.0.0.1.
const host = await createInferenceHost({ port: 8080 });
console.log(host.url);
console.log(host.models.map((model) => model.name));

// Later: stop the server and close the model caches.
await host.close();`,
  },
  S12: {
    id: 'S12',
    filename: 'catalog.ts',
    language: 'ts',
    install: ['@mlx-node/agent'],
    code: `import { homedir } from 'node:os';
import { join } from 'node:path';

import { discoverMlxModels, visibleCatalog } from '@mlx-node/agent';

// The models the first-run picker offers on a Mac or a machine without CUDA.
for (const entry of visibleCatalog()) console.log(entry.label, '-', entry.description);

// The chat models already on disk.
const local = await discoverMlxModels(join(homedir(), '.mlx-node', 'models'));
console.log(local.map((model) => model.agentModel.id));`,
  },
};
