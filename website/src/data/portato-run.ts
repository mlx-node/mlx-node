// The data Portato's own components draw on the site, recorded from real Portato runs on an M5 Max: the PDF statement
// chat with Qwen4-35B-A3B (2026-12-16, the app's chat service on a scratch home, the page sent as one picture), the
// other Chat parts with Qwen3.8-27B (the capture of 2026-11-30, the letter photo chat of 2026-12-01), Work with
// Inkling-2-Mini (the owner's session of 2026-11-26 that fixed the CI of woff-build PR #91). Nothing here is invented;
// the card statement the PDF chat reads and the city letter in the photo are made-up ones. The Work session's speeds and times are scaled to the current engine (PR #456).
//
// - `conversations` and `catalog` come from portato-run.json, which scripts/record-portato-run.ts writes from
//   the runs' session files with the app's own session reader. Never edit the JSON by hand; run the script again. Its
//   header names the patches it applies (thought times, the fields it drops, the folder, the engine speed).
// - The speed tiles, the speculation chart and the Memory card take ready strings or whole percents, so their values
//   are the page text of the run's Metrics and Engine captures, copied here.
// - The Memory card's parts and the catalog card's free disk take bytes, and the capture kept only the printed text.
//   Each byte value below is chosen so the app's `formatBytes` (1024 based) and the bar's own percent print exactly
//   the recorded figure.
//
// Node loads this module too (check-numbers): imports from aliases are types only.
import type { PermissionMark } from '@dashboard/lib/chat-types';
import type { CatalogItem, TranscriptEntry, TurnMetric } from '@dashboard/lib/types';

import data from './portato-run.json' with { type: 'json' };

const GIB = 2 ** 30;
const MIB = 2 ** 20;

export const run = {
  date: '2026-11-30',
  machine: { chip: 'Apple M5 Max', short: 'M5 Max', memory: '128 GB' },
  model: {
    name: 'Qwen3.8-27B',
    checkpoint: 'Qwen3.8-27B-UD-Q4_K_XL',
    folder: 'qwen3.8-27b-gguf',
    quant: 'UD-Q4_K_XL',
    thinking: 'High',
    contextWindow: 262_144,
  },
  engine: { port: 55011, models: 1 },
  /** Every tok/s figure a mock prints. check-numbers allows them inside a mock and nowhere else. */
  speeds: ['233', '66.7', '84.5', '74.6', '94.9'],
} as const;

/** The model of the PDF statement chat, as its message box draws it. */
export const pdfModel = {
  name: 'Qwen4-35B-A3B',
  checkpoint: 'Qwen4-35B-A3B-UD-Q6_K',
  folder: 'qwen4-35b-a3b-gguf-ud-q6_k',
  quant: 'UD-Q6_K',
  thinking: 'High',
  contextWindow: 1_048_576,
} as const;

/** The Work session's model, as its message box draws it (the app's `modelBases()` row of the loaded model). */
export const workModel = {
  name: 'Inkling-2-Mini',
  checkpoint: 'Inkling-2-Mini-UD-Q4_K_M',
  folder: 'inkling-2-mini-gguf-ud-q4_k_m',
  quant: 'UD-Q4_K_M',
  thinking: 'High',
  contextWindow: 1_048_576,
} as const;

export interface RecordedConversation {
  id: string;
  title: string;
  mode: 'chat' | 'work';
  entries: readonly TranscriptEntry[];
  turns: readonly TurnMetric[];
  /** The conversation's context in tokens: the composer's ring. */
  contextUsed: number;
  /** The list row's time. */
  updatedAt: number;
  /** The capture's clock for this picture: "just now", "1m ago", "3m ago" in the list. */
  now: number;
}

export interface RecordedWork extends RecordedConversation {
  folder: '~/workspace/github/woff-build';
  model: typeof workModel.checkpoint;
  /** The permission mode the run's calls were allowed in. */
  permissionMode: 'bypass';
  /** The "allowed" marks of the calls the slice and `open` hold. */
  marks: readonly PermissionMark[];
  /** The call the bento shows open, its output under it: the `git diff` of turn 1, outside the slice. */
  open: Extract<TranscriptEntry, { kind: 'tool' }>;
}

const recorded = data as unknown as {
  conversations: {
    pdf: RecordedConversation;
    letter: RecordedConversation;
    work: RecordedWork;
  };
  catalog: CatalogItem;
};

export const conversations = recorded.conversations;

/** The catalog entry of the run's model, as the Models page listed it: XL installed, M not, DFlash2 added. */
export const catalog: CatalogItem = recorded.catalog;

/** Metrics, Speed tab (metrics-speed-light.txt). */
export const speedTiles = [
  { label: 'First token', value: '538', unit: 'ms', hint: 'median of 15 turns' },
  { label: 'Decode speed', value: '84.5', unit: 'tok/s', hint: 'median per turn 74.6' },
] as const;

/** Metrics, Speculation tab (metrics-speculation-light.txt). */
export const speculation = {
  series: 'Qwen3.8-27B-UD-Q4_K_XL',
  /** Percent of drafts kept at positions 1 to 7. */
  acceptance: [88, 72, 60, 48, 40, 33, 29],
  footnote: '521 cycles',
  draftsPerCycle: { value: '3.70', hint: 'mean draft depth 7.0' },
} as const;

/**
 * Engine page, Memory card (engine-t4-light.txt, the shipped try). Prints: Total 29.1 GB, MLX active 29.0 GB 27%,
 * MLX cache 92.5 MB <1%, Peak 30.5 GB, Wired limit 108 GB, Process RSS 2.3 GB, Physical RAM 128 GB, Apple M5 Max,
 * Block pool capacity 277 MB.
 */
export const memory = {
  active: 29.0 * GIB,
  cache: 92.5 * MIB,
  peak: 30.5 * GIB,
  wiredLimit: 108 * GIB,
  rss: Math.round(2.3 * GIB),
  totalMemBytes: 128 * GIB,
  chip: 'Apple M5 Max',
  poolBytes: 277 * MIB,
  pools: 1,
} as const;

/** Models page (models-light.txt): "284 GB free", in the app's 1024-based `formatBytes`. */
export const disk = { freeBytes: 284 * GIB } as const;

/** The sidebar's status line: "Inference running", ":55011 · 1 model". */
export const shell = {
  status: {
    engine: 'running',
    primary: { port: 55011, modelCount: 1, inFlight: 0 },
    runningDownloads: 0,
    connected: true,
    chat: { running: 0, waiting: 0 },
  },
} as const;
