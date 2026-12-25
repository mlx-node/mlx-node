/**
 * Runtime wrapper for Qwen-Image-2.1 Prompt Enhancer (`PE-T2I` & `PE-I2I`) backed by
 * {@link Qwen35Model} from `@mlx-node/core`.
 */
import {
  Qwen35Model,
  type ChatConfig,
  type ChatMessage,
  type ChatResult,
  type Qwen35LoadOptions,
} from '@mlx-node/core';

import {
  PROMPT_REWRITE_PROFILES,
  parseRewriteAnswer,
  resolvePromptRewriteSystemPromptAsync,
  splitThinking,
  type PromptRewriteProfile,
  type PromptRewriteTask,
} from './prompt-rewrite.js';

/** Default deadline for flushing queued persistent SSD prefix cache writes before disposal. */
const CLOSE_CACHE_FLUSH_MS = 6_000;

export interface LoadPromptRewriterOptions {
  task: PromptRewriteTask;
  /** Path to a GGUF file or safetensors checkpoint directory. */
  modelPath: string;
  /** Explicit vision projector GGUF path for a PE-I2I GGUF load; avoids sibling auto-discovery ties. */
  mmprojPath?: string;
  /** Explicit system prompt override; defaults to `resolvePromptRewriteSystemPromptAsync(task, modelPath)`. */
  systemPrompt?: string;
  /**
   * Optional context token limit passed to `Qwen35Model.load` (defaults to `32768`).
   * Pass `null` to omit `maxContextTokens` so the native memory plan sizes context dynamically within budget.
   */
  maxContextTokens?: number | null;
  /** Optional process-wide memory budget ceiling in bytes passed to `Qwen35Model.load`. */
  maxMemoryBytes?: number;
  /** Optional SSD cache size (`--max-cache-disk`: `'auto'`, decimal byte count, or `'0'` to disable) forwarded to `Qwen35Model.load`. */
  cacheDisk?: string;
  /** Optional paged KV / state disk cache persistence switch forwarded to `Qwen35Model.load`. */
  persistPagedCache?: boolean;
  /** Optional persistent cache root directory (`--cache-dir`) forwarded to `Qwen35Model.load`. */
  cacheDir?: string;
}

export interface RewritePromptOptions {
  prompt: string;
  /** Encoded reference images (PNG/JPEG/WebP). Required for `edit`, disallowed for `create`. */
  images?: ReadonlyArray<Buffer | Uint8Array>;
  /** Stops an in-flight rewrite cooperatively; rejects with the signal's reason. */
  signal?: AbortSignal;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  presencePenalty?: number;
  maxNewTokens?: number;
  systemPrompt?: string;
  imageMaxPixels?: number;
}

export interface RewritePromptResult {
  rawPrompt: string;
  rewrittenPrompt: string;
  thinking: string;
  whRatio: string;
  ratioFollow: string;
  parseOk: boolean;
  durationMs: number;
}

async function runRewriterTurn(
  model: Qwen35Model,
  messages: ChatMessage[],
  config: ChatConfig,
  signal?: AbortSignal,
): Promise<ChatResult> {
  signal?.throwIfAborted();
  if (signal === undefined) {
    return model.chatSessionStart(messages, config);
  }
  const call = await model.beginChatSessionStart(messages, config);
  let cancelled = false;
  const cancelOnce = (): void => {
    if (cancelled) return;
    cancelled = true;
    call.cancel();
  };
  signal.addEventListener('abort', cancelOnce, { once: true });
  if (signal.aborted) cancelOnce();
  try {
    return await call.result();
  } catch (error) {
    signal.throwIfAborted();
    throw error;
  } finally {
    signal.removeEventListener('abort', cancelOnce);
  }
}

/** Loaded Qwen-Image-2.1 Prompt Enhancer (`PE-T2I` or `PE-I2I`). */
export class QwenPromptRewriter {
  readonly task: PromptRewriteTask;
  readonly modelPath: string;
  readonly systemPrompt: string;
  private readonly model: Qwen35Model;
  private disposed = false;

  private constructor(task: PromptRewriteTask, modelPath: string, systemPrompt: string, model: Qwen35Model) {
    this.task = task;
    this.modelPath = modelPath;
    this.systemPrompt = systemPrompt;
    this.model = model;
  }

  /** Load a Qwen-Image-2.1 prompt rewriter checkpoint (GGUF file or safetensors directory). */
  static async load(options: LoadPromptRewriterOptions): Promise<QwenPromptRewriter> {
    const disableVision = options.task === 'create';
    const maxContextTokens = options.maxContextTokens === null ? undefined : (options.maxContextTokens ?? 32768);
    const loadOptions: Qwen35LoadOptions = {
      ...(disableVision ? { disableVision: true } : {}),
      ...(maxContextTokens !== undefined ? { maxContextTokens } : {}),
      ...(options.maxMemoryBytes !== undefined ? { maxMemoryBytes: options.maxMemoryBytes } : {}),
      ...(options.mmprojPath !== undefined ? { mmprojPath: options.mmprojPath } : {}),
      ...(options.cacheDisk !== undefined ? { cacheDisk: options.cacheDisk } : {}),
      ...(options.persistPagedCache !== undefined ? { persistPagedCache: options.persistPagedCache } : {}),
      ...(options.cacheDir !== undefined ? { cacheDir: options.cacheDir } : {}),
    };
    const model = await Qwen35Model.load(options.modelPath, loadOptions);

    if (options.task === 'edit' && typeof model.supportsImages === 'function' && !model.supportsImages()) {
      if (typeof model.closeCache === 'function') {
        await model.closeCache(Date.now() + 1_000).catch(() => {});
      }
      await model.dispose().catch(() => {});
      throw new Error(
        `Prompt rewriter for "edit" requires vision weights (sibling mmproj projector or safetensors vision encoder), but "${options.modelPath}" loaded without image support.`,
      );
    }

    const explicitPrompt = options.systemPrompt?.trim();
    const systemPrompt =
      explicitPrompt && explicitPrompt.length > 0
        ? explicitPrompt
        : await resolvePromptRewriteSystemPromptAsync(options.task, options.modelPath);

    return new QwenPromptRewriter(options.task, options.modelPath, systemPrompt, model);
  }

  /** Rewrite a user prompt (and source images for `edit`) using the official PE profile. */
  async rewrite(options: RewritePromptOptions): Promise<RewritePromptResult> {
    const profile: PromptRewriteProfile = PROMPT_REWRITE_PROFILES[this.task];
    const images = options.images ?? [];

    if (!profile.takesImages && images.length > 0) {
      throw new Error(
        `Prompt rewriter task "create" does not accept input images (got ${images.length}). Use task "edit" for image inputs.`,
      );
    }
    if (profile.takesImages && images.length === 0) {
      throw new Error('Prompt rewriter task "edit" requires at least one input image.');
    }

    const explicitPrompt = options.systemPrompt?.trim();
    const systemPrompt = explicitPrompt && explicitPrompt.length > 0 ? explicitPrompt : this.systemPrompt;

    const userMessage: ChatMessage = {
      role: 'user',
      content: options.prompt,
      ...(profile.takesImages ? { images: Array.from(images) } : {}),
    };
    const messages: ChatMessage[] = [{ role: 'system', content: systemPrompt }, userMessage];

    const config: ChatConfig = {
      reasoningEffort: 'high',
      reuseCache: true,
      thinkingCycleGuard: true,
      includeReasoning: true,
      temperature: options.temperature ?? profile.temperature,
      topP: options.topP ?? profile.topP,
      topK: options.topK ?? profile.topK,
      minP: options.minP ?? profile.minP,
      presencePenalty: options.presencePenalty ?? profile.presencePenalty,
      presenceContextSize: profile.presenceContextSize,
      maxNewTokens: options.maxNewTokens ?? profile.maxNewTokens,
      ...(this.task === 'edit'
        ? {
            multimodalContentOrder: 'imagesThenText' as const,
            imageMaxPixels: options.imageMaxPixels ?? profile.imageMaxPixels,
          }
        : {}),
    };

    const startedAt = Date.now();
    const result = await runRewriterTurn(this.model, messages, config, options.signal);
    const durationMs = Date.now() - startedAt;

    let thinking = (result.thinking ?? '').trim();
    let answer = (result.text ?? '').trim();

    if (thinking.length === 0 && (answer.includes('</think>') || answer.includes('<think>'))) {
      const split = splitThinking(answer);
      thinking = split.thinking;
      answer = split.answer;
    } else if (
      thinking.length === 0 &&
      result.rawText &&
      (result.rawText.includes('</think>') || result.rawText.includes('<think>'))
    ) {
      const split = splitThinking(result.rawText);
      thinking = split.thinking;
      if (answer.length === 0) {
        answer = split.answer;
      }
    }

    const parsed = parseRewriteAnswer(answer, this.task);
    const hasRewritten = parsed.rewrittenPrompt.length > 0;

    return {
      rawPrompt: options.prompt,
      rewrittenPrompt: hasRewritten ? parsed.rewrittenPrompt : options.prompt,
      thinking,
      whRatio: hasRewritten ? parsed.whRatio : '',
      ratioFollow: hasRewritten ? parsed.ratioFollow : '',
      parseOk: hasRewritten ? parsed.parseOk : false,
      durationMs,
    };
  }

  /** Flush and close any open persistent/temporary SSD prefix cache within `deadlineMs` (epoch ms). */
  async closeCache(deadlineMs = Date.now() + CLOSE_CACHE_FLUSH_MS): Promise<boolean> {
    if (this.disposed || typeof this.model.closeCache !== 'function') return true;
    const remaining = Math.max(0, deadlineMs - Date.now());
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([
        this.model.closeCache(deadlineMs),
        new Promise<false>((resolve) => {
          timer = setTimeout(() => resolve(false), remaining);
          timer.unref?.();
        }),
      ]);
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  /** Flush any open SSD prefix cache, then free the underlying model weights, caches, and native model thread. */
  async dispose(): Promise<void> {
    await this.closeCache();
    this.disposed = true;
    await this.model.dispose();
  }
}

/** Load a Qwen-Image-2.1 prompt rewriter (`PE-T2I` or `PE-I2I`). */
export function loadPromptRewriter(options: LoadPromptRewriterOptions): Promise<QwenPromptRewriter> {
  return QwenPromptRewriter.load(options);
}

/** Rewrite an image prompt using a loaded {@link QwenPromptRewriter}. */
export function rewriteImagePrompt(
  rewriter: QwenPromptRewriter,
  options: RewritePromptOptions,
): Promise<RewritePromptResult> {
  return rewriter.rewrite(options);
}
