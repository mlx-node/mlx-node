/**
 * Pure TypeScript (addon-free) core for Qwen-Image-2.1 Prompt Enhancer (`PE-T2I` & `PE-I2I`).
 *
 * Mirrors upstream `QwenLM/Qwen-Image-2.1` (`pe_core.py` and `pipeline_qwenimage21.py`):
 * task profiles, official system prompts, `<think>` splitting, JSON answer parsing, and
 * canvas dimension resolution from `wh_ratio` / `ratio_follow`.
 */
import { readFileSync, statSync } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { dirname, join } from 'node:path';

import { PROMPT_REWRITE_SYSTEM_PROMPT_EDIT, PROMPT_REWRITE_SYSTEM_PROMPT_T2I } from './prompt-rewrite-prompts.js';

export { PROMPT_REWRITE_SYSTEM_PROMPT_EDIT, PROMPT_REWRITE_SYSTEM_PROMPT_T2I };

/** Prompt rewriting task, matching {@link ImageTask}. */
export type PromptRewriteTask = 'create' | 'edit';

/** Official embedded system prompts keyed by task. */
export const PROMPT_REWRITE_SYSTEM_PROMPTS = {
  create: PROMPT_REWRITE_SYSTEM_PROMPT_T2I,
  edit: PROMPT_REWRITE_SYSTEM_PROMPT_EDIT,
} as const satisfies Record<PromptRewriteTask, string>;

/** Production sampling and contract profile for a prompt-rewriting task. */
export interface PromptRewriteProfile {
  readonly task: PromptRewriteTask;
  readonly temperature: number;
  readonly topP: number;
  readonly topK: number;
  readonly minP: number;
  readonly presencePenalty: number;
  readonly presenceContextSize: number;
  readonly maxNewTokens: number;
  readonly imageMaxPixels?: number;
  readonly takesImages: boolean;
  readonly hasRatioFollow: boolean;
}

/** Official Qwen-Image-2.1 PE inference profiles (`pe_core.py:PROFILES`). */
export const PROMPT_REWRITE_PROFILES = {
  create: {
    task: 'create',
    temperature: 1.0,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 1.5,
    presenceContextSize: 16256,
    maxNewTokens: 16256,
    takesImages: false,
    hasRatioFollow: false,
  },
  edit: {
    task: 'edit',
    temperature: 1.0,
    topP: 0.95,
    topK: 20,
    minP: 0,
    presencePenalty: 0,
    presenceContextSize: 20,
    maxNewTokens: 24000,
    imageMaxPixels: 1024 * 1024,
    takesImages: true,
    hasRatioFollow: true,
  },
} as const satisfies Record<PromptRewriteTask, PromptRewriteProfile>;

/** Return the production inference profile for `task`. */
export function getPromptRewriteProfile(task: PromptRewriteTask): PromptRewriteProfile {
  return PROMPT_REWRITE_PROFILES[task];
}

/**
 * Resolve the system prompt for `task`: prefers a non-empty `system_prompt.txt` shipped
 * inside `modelPath` (when a directory) or beside `modelPath` (when a file), falling back
 * to the embedded official prompt.
 */
export function resolvePromptRewriteSystemPrompt(task: PromptRewriteTask, modelPath?: string): string {
  if (modelPath) {
    let dir: string;
    try {
      dir = statSync(modelPath).isDirectory() ? modelPath : dirname(modelPath);
    } catch {
      dir = dirname(modelPath);
    }
    const candidate = join(dir, 'system_prompt.txt');
    try {
      if (statSync(candidate).isFile()) {
        const content = readFileSync(candidate, 'utf8').trim();
        if (content.length > 0) return content;
      }
    } catch {
      // Fall back to the embedded official prompt.
    }
  }
  return PROMPT_REWRITE_SYSTEM_PROMPTS[task];
}

/**
 * Async variant of {@link resolvePromptRewriteSystemPrompt}: prefers a non-empty
 * `system_prompt.txt` shipped inside `modelPath` (when a directory) or beside `modelPath`
 * (when a file), falling back to the embedded official prompt without blocking the event loop.
 */
export async function resolvePromptRewriteSystemPromptAsync(
  task: PromptRewriteTask,
  modelPath?: string,
): Promise<string> {
  if (modelPath) {
    let dir: string;
    try {
      dir = (await stat(modelPath)).isDirectory() ? modelPath : dirname(modelPath);
    } catch {
      dir = dirname(modelPath);
    }
    const candidate = join(dir, 'system_prompt.txt');
    try {
      if ((await stat(candidate)).isFile()) {
        const content = (await readFile(candidate, 'utf8')).trim();
        if (content.length > 0) return content;
      }
    } catch {
      // Fall back to the embedded official prompt.
    }
  }
  return PROMPT_REWRITE_SYSTEM_PROMPTS[task];
}

export interface SplitThinkingResult {
  thinking: string;
  answer: string;
}

/**
 * Split a decoded generation into `{ thinking, answer }` (`pe_core.py:split_thinking`).
 *
 * The chat template pre-fills `<think>\n` before generation, so decoded text normally
 * starts inside the thinking block and closes it with `</think>`.
 */
export function splitThinking(text: string): SplitThinkingResult {
  const closeIdx = text.indexOf('</think>');
  if (closeIdx !== -1) {
    let think = text.slice(0, closeIdx);
    const answer = text.slice(closeIdx + '</think>'.length);
    const openIdx = think.indexOf('<think>');
    if (openIdx !== -1) {
      think = think.slice(openIdx + '<think>'.length);
    }
    return { thinking: think.trim(), answer: answer.trim() };
  }
  const openIdx = text.indexOf('<think>');
  if (openIdx !== -1) {
    // Unterminated thinking block — generation hit the token budget.
    return { thinking: text.slice(openIdx + '<think>'.length).trim(), answer: '' };
  }
  return { thinking: '', answer: text.trim() };
}

/** Return every balanced top-level `{...}` span in `answer`, ignoring braces inside JSON strings. */
function balancedJsonSpans(answer: string): string[] {
  const spans: string[] = [];
  let depth = 0;
  let start = -1;
  let inStr = false;
  let escaped = false;
  for (let i = 0; i < answer.length; i += 1) {
    const ch = answer[i]!;
    if (inStr) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inStr = false;
      }
      continue;
    }
    if (ch === '"') {
      inStr = true;
    } else if (ch === '{') {
      if (depth === 0) start = i;
      depth += 1;
    } else if (ch === '}' && depth > 0) {
      depth -= 1;
      if (depth === 0 && start >= 0) {
        spans.push(answer.slice(start, i + 1));
      }
    }
  }
  return spans;
}

/**
 * Lightweight JSON repair fallback for nearly-valid JSON emitted by the rewriter:
 * - removes trailing commas before `}` or `]` outside string literals;
 * - escapes raw unescaped `\n`, `\r`, and `\t` inside string literals.
 */
function repairJsonCandidate(candidate: string): string {
  let out = '';
  let inStr = false;
  let escaped = false;
  const len = candidate.length;

  for (let i = 0; i < len; i += 1) {
    const ch = candidate[i]!;
    if (inStr) {
      if (escaped) {
        out += ch;
        escaped = false;
      } else if (ch === '\\') {
        out += ch;
        escaped = true;
      } else if (ch === '"') {
        out += ch;
        inStr = false;
      } else if (ch === '\n') {
        out += '\\n';
      } else if (ch === '\r') {
        out += '\\r';
      } else if (ch === '\t') {
        out += '\\t';
      } else {
        out += ch;
      }
      continue;
    }

    if (ch === '"') {
      inStr = true;
      out += ch;
    } else if (ch === ',') {
      let j = i + 1;
      while (j < len) {
        const next = candidate[j]!;
        if (next === ' ' || next === '\t' || next === '\n' || next === '\r') {
          j += 1;
        } else {
          break;
        }
      }
      const next = j < len ? candidate[j] : undefined;
      if (next !== '}' && next !== ']') {
        out += ch;
      }
    } else {
      out += ch;
    }
  }
  return out;
}

function parseJsonObject(candidate: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(candidate);
    if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    try {
      const parsed: unknown = JSON.parse(repairJsonCandidate(candidate));
      if (typeof parsed === 'object' && parsed !== null && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
      return null;
    } catch {
      return null;
    }
  }
}

function readTrimmedScalar(value: unknown): string {
  if (typeof value === 'string') return value.trim();
  if (typeof value === 'number' || typeof value === 'boolean') return String(value).trim();
  return '';
}

export interface ParsedRewriteAnswer {
  rewrittenPrompt: string;
  whRatio: string;
  ratioFollow: string;
  parseOk: boolean;
}

/**
 * Parse the rewriter's answer section into `{ rewrittenPrompt, whRatio, ratioFollow, parseOk }`
 * (`pe_core.py:parse_answer`).
 *
 * Scans balanced top-level `{...}` spans last-first, accepts both `rewritten_prompt` and the
 * upstream `rewrited_prompt` typo, strips `ratioFollow` on `create`, and falls back to the
 * raw trimmed answer with `parseOk: false` on failure.
 */
export function parseRewriteAnswer(answer: string, task: PromptRewriteTask): ParsedRewriteAnswer {
  const trimmed = (answer || '').trim();
  const profile = PROMPT_REWRITE_PROFILES[task];
  const spans = balancedJsonSpans(trimmed);

  for (let i = spans.length - 1; i >= 0; i -= 1) {
    const obj = parseJsonObject(spans[i]!);
    if (obj === null) continue;

    const rawRewritten =
      typeof obj.rewritten_prompt === 'string' && obj.rewritten_prompt.trim().length > 0
        ? obj.rewritten_prompt
        : typeof obj.rewrited_prompt === 'string' && obj.rewrited_prompt.trim().length > 0
          ? obj.rewrited_prompt
          : undefined;
    if (rawRewritten === undefined) continue;

    const whRatio = readTrimmedScalar(obj.wh_ratio);
    const ratioFollow = profile.hasRatioFollow ? readTrimmedScalar(obj.ratio_follow) : '';

    return {
      rewrittenPrompt: rawRewritten.trim(),
      whRatio,
      ratioFollow,
      parseOk: true,
    };
  }

  return {
    rewrittenPrompt: trimmed,
    whRatio: '',
    ratioFollow: '',
    parseOk: false,
  };
}

/** Official 2K `[width, height]` preset table for Qwen-Image-2.1 (multiples of 32). */
export const QWEN_IMAGE_2K_SIZES = {
  '1:1': [2048, 2048],
  '16:9': [2752, 1536],
  '9:16': [1536, 2752],
  '4:3': [2400, 1792],
  '3:4': [1792, 2400],
  '3:2': [2528, 1696],
  '2:3': [1696, 2528],
} as const satisfies Record<string, readonly [width: number, height: number]>;

const MIN_REWRITE_DIM = 256;
const MAX_REWRITE_DIM = 4096;

function clampMultipleOf32(value: number): number {
  return Math.min(MAX_REWRITE_DIM, Math.max(MIN_REWRITE_DIM, Math.round(value / 32) * 32));
}

export interface RewriteSize {
  width: number;
  height: number;
}

/**
 * Compute multiple-of-32 dimensions matching `targetArea` and aspect `ratio`,
 * clamped to `[256, 4096]` (`pipeline_qwenimage21.py:calculate_dimensions`).
 */
export function calculateDimensions(targetArea: number, ratio: number): RewriteSize {
  const rawWidth = Math.sqrt(targetArea * ratio);
  const rawHeight = rawWidth / ratio;
  return {
    width: clampMultipleOf32(rawWidth),
    height: clampMultipleOf32(rawHeight),
  };
}

export interface ResolveRewriteSizeOptions {
  whRatio?: string;
  ratioFollow?: string;
  sourceDimensions?: ReadonlyArray<{ width: number; height: number }>;
  targetResolution?: number;
}

/**
 * Resolve canvas dimensions `{ width, height }` from `ratioFollow` (`"<image1>"`, ...)
 * or `whRatio` (e.g. `"16:9"`, `"3:2"`, `"21:9"`).
 *
 * Uses the exact official 2K preset table when `targetResolution === 2048` and `whRatio`
 * matches one of the 7 official 2K ratios; otherwise computes multiple-of-32 dimensions
 * around `targetResolution * targetResolution` (default `targetResolution = 1024`).
 */
export function resolveRewriteSize(options: ResolveRewriteSizeOptions): RewriteSize | undefined {
  const targetResolution = options.targetResolution ?? 1024;
  if (!Number.isFinite(targetResolution) || targetResolution <= 0) return undefined;
  const targetArea = targetResolution * targetResolution;

  const ratioFollow = options.ratioFollow?.trim() ?? '';
  if (ratioFollow.length > 0) {
    const match = /^<image(\d+)>$/i.exec(ratioFollow);
    if (match !== null) {
      const index = Number(match[1]);
      const source =
        Number.isSafeInteger(index) && index >= 1 && options.sourceDimensions !== undefined
          ? options.sourceDimensions[index - 1]
          : undefined;
      if (
        source !== undefined &&
        Number.isFinite(source.width) &&
        Number.isFinite(source.height) &&
        source.width > 0 &&
        source.height > 0
      ) {
        return calculateDimensions(targetArea, source.width / source.height);
      }
    }
  }

  const whRatio = options.whRatio?.trim() ?? '';
  if (whRatio.length > 0) {
    if (targetResolution === 2048 && Object.hasOwn(QWEN_IMAGE_2K_SIZES, whRatio)) {
      const [width, height] = QWEN_IMAGE_2K_SIZES[whRatio as keyof typeof QWEN_IMAGE_2K_SIZES];
      return { width, height };
    }
    const ratioMatch = /^(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)$/.exec(whRatio);
    if (ratioMatch !== null) {
      const w = Number(ratioMatch[1]);
      const h = Number(ratioMatch[2]);
      if (Number.isFinite(w) && Number.isFinite(h) && w > 0 && h > 0) {
        return calculateDimensions(targetArea, w / h);
      }
    }
  }

  return undefined;
}
