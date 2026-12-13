/** Opt-in Clef-2 check through Decide's payload builder, job service and the real loopback inference host. */
import { randomUUID } from 'node:crypto';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

import { getRuntimeCapabilities } from '@mlx-node/lm';
import { createInferenceHost } from '@mlx-node/server/host';

import { SystemOneService, type SystemOneJobSnapshot } from '../src/systemone.js';
import { buildClefPayload, createEmptyClefQuestion, isClefResult } from '../ui/src/lib/system-one.js';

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
const service = new SystemOneService({
  modelsDir: host.modelsDir,
  readEndpoint: async () => ({ version: 1, pid: process.pid, url: host.url, token, models: [] }),
  historyPath: join(tmpdir(), `clef-2-${randomUUID()}.json`),
});

try {
  const selected = (await service.state()).models.find((m) => m.id === model);
  if (selected?.modelType !== 'clef' || !selected.supportsImages) {
    throw new Error(`Expected a multimodal Clef-2 decision model, got ${model}`);
  }
  console.log(JSON.stringify({ model, backend: getRuntimeCapabilities().backend, url: host.url }));
  const questions = [createEmptyClefQuestion('noul', 'correct')];
  for (let run = 1; run <= runs; run++) {
    const resident = host.health().models.resident.includes(model);
    const start = performance.now();
    const payload = buildClefPayload({ stateText: '2+2=4', questions });
    const { jobId } = await service.run({ model, mode: 'decide', payload, skipHistory: true });
    const { promise, resolve: finish } = Promise.withResolvers<SystemOneJobSnapshot>();
    const stop = service.watch(jobId, (s) => {
      if (s.status !== 'running') finish(s);
    });
    const job = await promise;
    const elapsedMs = Math.round(performance.now() - start);
    stop();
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
} finally {
  await service.close();
  await host.close();
}
