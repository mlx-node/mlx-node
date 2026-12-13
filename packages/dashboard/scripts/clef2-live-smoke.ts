/** Opt-in Clef-2 check through Decide's payload builder, job service and the real loopback inference host. */
import { randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';

import { getRuntimeCapabilities } from '@mlx-node/lm';
import { createInferenceHost } from '@mlx-node/server/host';

import { SystemOneService, type SystemOneJobSnapshot } from '../src/systemone.js';
import {
  buildClefPayload,
  createEmptyClefQuestion,
  isClefResult,
  type MediaAttachment,
} from '../ui/src/lib/system-one.js';

function solidPngBytes(width: number, height: number, rgb: readonly [number, number, number]): Buffer {
  const chunk = (type: string, data: Buffer): Buffer => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length, 0);
    const body = Buffer.concat([Buffer.from(type, 'ascii'), data]);
    const crc = Buffer.alloc(4);
    crc.writeUInt32BE(crc32(body) >>> 0, 0);
    return Buffer.concat([length, body, crc]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8; // 8-bit depth
  header[9] = 2; // RGB
  const rows: Buffer[] = [];
  for (let y = 0; y < height; y += 1) {
    const row = Buffer.alloc(1 + width * 3);
    for (let x = 0; x < width; x += 1) {
      row[1 + x * 3] = rgb[0];
      row[2 + x * 3] = rgb[1];
      row[3 + x * 3] = rgb[2];
    }
    rows.push(row);
  }
  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  return Buffer.concat([
    signature,
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(Buffer.concat(rows))),
    chunk('IEND', Buffer.alloc(0)),
  ]);
}

function makeSyntheticRedPngAttachment(): MediaAttachment {
  const bytes = solidPngBytes(32, 32, [220, 20, 20]);
  const base64 = bytes.toString('base64');
  return {
    id: 'smoke-red-png',
    name: 'red.png',
    contentType: 'image/png',
    sizeBytes: bytes.length,
    base64,
    dataUrl: `data:image/png;base64,${base64}`,
    rotation: 0,
    kind: 'image',
  };
}

async function runDecideJob(
  service: SystemOneService,
  model: string,
  payload: Record<string, unknown>,
): Promise<{ job: SystemOneJobSnapshot; elapsedMs: number }> {
  const start = performance.now();
  const { jobId } = await service.run({ model, mode: 'decide', payload, skipHistory: true });
  const { promise, resolve: finish } = Promise.withResolvers<SystemOneJobSnapshot>();
  const stop = service.watch(jobId, (s) => {
    if (s.status !== 'running') finish(s);
  });
  try {
    const job = await promise;
    const elapsedMs = Math.round(performance.now() - start);
    return { job, elapsedMs };
  } finally {
    stop();
  }
}

const [dir, model, count = '2'] = process.argv.slice(2);
const runs = Number(count);
if (!dir || !model || !Number.isSafeInteger(runs) || runs < 1) {
  throw new Error('Usage: oxnode packages/dashboard/scripts/clef2-live-smoke.ts <models-dir> <model> [runs]');
}

const token = randomUUID();
const host = await createInferenceHost({
  host: '127.0.0.1',
  port: 0,
  authToken: token,
  modelsDir: resolve(dir),
  model,
  persistPagedCache: { flag: false, byDefault: false },
});
let service: SystemOneService | undefined;

try {
  service = new SystemOneService({
    modelsDir: host.modelsDir,
    readEndpoint: async () => ({ version: 1, pid: process.pid, url: host.url, token, models: [] }),
    historyPath: join(tmpdir(), `clef-2-${randomUUID()}.json`),
  });
  const selected = (await service.state()).models.find((m) => m.id === model);
  if (selected?.modelType !== 'clef' || !selected.supportsImages) {
    throw new Error(`Expected a multimodal Clef-2 decision model, got ${model}`);
  }
  console.log(JSON.stringify({ model, backend: getRuntimeCapabilities().backend, url: host.url }));
  const questions = [createEmptyClefQuestion('noul', 'correct')];
  for (let run = 1; run <= runs; run++) {
    const resident = host.health().models.resident.includes(model);
    const payload = buildClefPayload({ stateText: '2+2=4', questions });
    const { job, elapsedMs } = await runDecideJob(service, model, payload);
    if (job.status !== 'done') throw new Error(job.error ?? job.status);
    if (job.result?.model !== model || !isClefResult(job.result)) throw new Error('Unexpected decision response');
    const { answers, usage } = job.result;
    const answer = answers.correct;
    if (answer?.type !== 'noul' || !(answer.noul > 0.5 && answer.noul <= 1) || usage?.output_tokens !== 0) {
      throw new Error(`Unexpected Clef-2 answer: ${JSON.stringify(job.result)}`);
    }
    const load = host.health().lastLoad;
    const loadMs = resident ? 0 : load?.ok && load.label === model ? load.finishedAt - load.startedAt : null;
    console.log(JSON.stringify({ run, resident, elapsedMs, jobMs: job.elapsedMs, loadMs, answer, usage }));
  }

  const imageQuestion = createEmptyClefQuestion('noul', 'red_image');
  imageQuestion.instructions = 'Is the attached image predominantly red?';
  const imagePayload = buildClefPayload({
    stateText: 'Evaluate the attached image.',
    questions: [imageQuestion],
    attachments: [makeSyntheticRedPngAttachment()],
  });
  const { job: imageJob, elapsedMs: imageElapsedMs } = await runDecideJob(service, model, imagePayload);
  if (imageJob.status !== 'done') throw new Error(imageJob.error ?? imageJob.status);
  if (imageJob.result?.model !== model || !isClefResult(imageJob.result)) {
    throw new Error('Unexpected multimodal decision response');
  }
  const imageAnswer = imageJob.result.answers.red_image;
  if (
    imageAnswer?.type !== 'noul' ||
    !(imageAnswer.noul > 0.5 && imageAnswer.noul <= 1) ||
    imageJob.result.usage?.output_tokens !== 0
  ) {
    throw new Error(`Unexpected Clef-2 image answer: ${JSON.stringify(imageJob.result)}`);
  }
  console.log(
    JSON.stringify({
      run: 'image',
      elapsedMs: imageElapsedMs,
      jobMs: imageJob.elapsedMs,
      answer: imageAnswer,
      usage: imageJob.result.usage,
    }),
  );
} finally {
  try {
    await service?.close();
  } finally {
    await host.close();
  }
}
