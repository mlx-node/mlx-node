/**
 * The transport thread's part of an export: every key and token the app can know of (they are always redacted), this
 * computer's names, and the setup facts. The worker gets them in the scan call and keeps them with the snapshot.
 */

import { open, stat } from 'node:fs/promises';
import { join } from 'node:path';

import { machineFacts } from '../chat/agent/about.js';
import { needleList } from '../chat/redact.js';
import type { ExportHostInput } from './export.js';
import type { ScrubSystem } from './scrub.js';

/** Environment variables that hold a GitHub or Hugging Face token. */
const TOKEN_ENV = ['GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN'];
const TOKEN_FILE_MAX = 4096;
/** Shorter values are not taken as needles: they would cut plain words. */
const NEEDLE_MIN = 8;

export interface ExportHostDeps {
  /** Provider keys (current and retired) and the inference token. */
  needles: () => Promise<readonly string[]>;
  /** The GitHub CLI token the app holds now, if any. */
  githubToken: () => string | null;
  /** The environment Work's agent gets: its token variables count. */
  env: NodeJS.ProcessEnv;
  home: string;
  names: ScrubSystem;
  version: string;
  /** The Chat host's models and agent version; null when it does not answer. */
  chatState: () => Promise<{
    agent: { tag: string | null };
    models: Array<{ id: string; format: string; variant: string; family: string | null; contextTokens: number | null }>;
  } | null>;
}

/** The Hugging Face token file (`HF_TOKEN_PATH`, else `$HF_HOME/token`, else `~/.cache/huggingface/token`). */
async function huggingFaceToken(env: NodeJS.ProcessEnv, home: string): Promise<string | null> {
  const path = env.HF_TOKEN_PATH ?? join(env.HF_HOME ?? join(home, '.cache', 'huggingface'), 'token');
  try {
    // Opening a FIFO would hold a libuv pool thread for good.
    if (!(await stat(path)).isFile()) return null;
    const handle = await open(path, 'r');
    try {
      const info = await handle.stat();
      if (!info.isFile() || info.size > TOKEN_FILE_MAX) return null;
      const buffer = Buffer.alloc(info.size);
      await handle.read(buffer, 0, info.size, 0);
      const token = buffer.toString('utf8').trim();
      return token.length > 0 ? token : null;
    } finally {
      await handle.close();
    }
  } catch {
    return null;
  }
}

export async function exportHostInput(deps: ExportHostDeps): Promise<ExportHostInput> {
  const [needles, hf, state] = await Promise.all([
    deps.needles().catch(() => [] as readonly string[]),
    huggingFaceToken(deps.env, deps.home),
    deps.chatState().catch(() => null),
  ]);
  const all = [...needles];
  const gh = deps.githubToken();
  if (gh !== null) all.push(gh);
  if (hf !== null) all.push(hf);
  for (const name of TOKEN_ENV) {
    const value = deps.env[name];
    if (value !== undefined) all.push(value.trim());
  }
  const machine = machineFacts();
  return {
    needles: needleList(all.filter((n) => n.length >= NEEDLE_MIN)),
    names: deps.names,
    setup: {
      portato: deps.version,
      platform: machine.platform,
      release: machine.release,
      arch: machine.arch,
      chip: machine.chip,
      memoryBytes: machine.memoryBytes,
      agent: state?.agent.tag ?? null,
      models: (state?.models ?? []).map((m) => ({
        id: m.id,
        format: m.format,
        variant: m.variant,
        family: m.family,
        contextTokens: m.contextTokens,
      })),
    },
  };
}
