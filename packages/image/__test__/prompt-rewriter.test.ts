import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

const mockModel = vi.hoisted(() => ({
  load: vi.fn(),
  supportsImages: vi.fn(() => true),
  chatSessionStart: vi.fn(),
  beginChatSessionStart: vi.fn(),
  closeCache: vi.fn(async (_deadlineMs: number) => true),
  dispose: vi.fn(async () => {}),
}));

vi.mock('@mlx-node/core', () => ({
  Qwen35Model: {
    load: (...args: unknown[]) => mockModel.load(...args),
  },
}));

import { PROMPT_REWRITE_SYSTEM_PROMPT_EDIT, PROMPT_REWRITE_SYSTEM_PROMPT_T2I } from '../src/prompt-rewrite.js';
import { loadPromptRewriter, rewriteImagePrompt } from '../src/prompt-rewriter.js';

function fakeModelInstance(overrides: Partial<typeof mockModel> = {}) {
  return {
    supportsImages: overrides.supportsImages ?? mockModel.supportsImages,
    chatSessionStart: overrides.chatSessionStart ?? mockModel.chatSessionStart,
    beginChatSessionStart: overrides.beginChatSessionStart ?? mockModel.beginChatSessionStart,
    closeCache: overrides.closeCache ?? mockModel.closeCache,
    dispose: overrides.dispose ?? mockModel.dispose,
  };
}

const tempDirs: string[] = [];

afterEach(async () => {
  mockModel.load.mockReset();
  mockModel.supportsImages.mockReset();
  mockModel.supportsImages.mockReturnValue(true);
  mockModel.chatSessionStart.mockReset();
  mockModel.beginChatSessionStart.mockReset();
  mockModel.closeCache.mockReset();
  mockModel.closeCache.mockResolvedValue(true);
  mockModel.dispose.mockReset();
  mockModel.dispose.mockResolvedValue(undefined);
  await Promise.all(tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })));
});

describe('QwenPromptRewriter', () => {
  it('runs create rewrite with official T2I profile and parses result.thinking + result.text', async () => {
    mockModel.load.mockResolvedValue(fakeModelInstance());
    mockModel.chatSessionStart.mockResolvedValue({
      thinking: 'Plan the lighting and composition.',
      text: '{"rewritten_prompt": "A wide photorealistic scene of a quiet harbor.", "wh_ratio": "3:2"}',
      rawText:
        '<think>Plan the lighting and composition.</think>{"rewritten_prompt": "A wide photorealistic scene of a quiet harbor.", "wh_ratio": "3:2"}',
    });

    const rewriter = await loadPromptRewriter({
      task: 'create',
      modelPath: '/models/Qwen-Image-2.1-PE-T2I-Q8_0.gguf',
      maxContextTokens: 32768,
      maxMemoryBytes: 12 * 1024 ** 3,
    });

    expect(mockModel.load).toHaveBeenCalledWith('/models/Qwen-Image-2.1-PE-T2I-Q8_0.gguf', {
      disableVision: true,
      maxContextTokens: 32768,
      maxMemoryBytes: 12 * 1024 ** 3,
    });

    const res = await rewriteImagePrompt(rewriter, { prompt: 'quiet harbor' });
    expect(res).toMatchObject({
      rawPrompt: 'quiet harbor',
      rewrittenPrompt: 'A wide photorealistic scene of a quiet harbor.',
      thinking: 'Plan the lighting and composition.',
      whRatio: '3:2',
      ratioFollow: '',
      parseOk: true,
    });
    expect(res.durationMs).toBeGreaterThanOrEqual(0);

    expect(mockModel.chatSessionStart).toHaveBeenCalledWith(
      [
        { role: 'system', content: PROMPT_REWRITE_SYSTEM_PROMPT_T2I },
        { role: 'user', content: 'quiet harbor' },
      ],
      {
        reasoningEffort: 'high',
        reuseCache: true,
        thinkingCycleGuard: true,
        includeReasoning: true,
        temperature: 1.0,
        topP: 0.95,
        topK: 20,
        minP: 0,
        presencePenalty: 1.5,
        presenceContextSize: 16256,
        maxNewTokens: 16256,
      },
    );

    await rewriter.dispose();
    expect(mockModel.dispose).toHaveBeenCalledTimes(1);
  });

  it('rejects non-empty images on create and empty images on edit', async () => {
    mockModel.load.mockResolvedValue(fakeModelInstance());

    const createRewriter = await loadPromptRewriter({ task: 'create', modelPath: '/models/t2i.gguf' });
    expect(mockModel.load).toHaveBeenLastCalledWith('/models/t2i.gguf', {
      disableVision: true,
      maxContextTokens: 32768,
    });
    await expect(createRewriter.rewrite({ prompt: 'a cat', images: [Buffer.from([1, 2, 3])] })).rejects.toThrow(
      /create.*does not accept input images/i,
    );

    const editRewriter = await loadPromptRewriter({ task: 'edit', modelPath: '/models/i2i.gguf' });
    expect(mockModel.load).toHaveBeenLastCalledWith('/models/i2i.gguf', {
      maxContextTokens: 32768,
    });
    await expect(editRewriter.rewrite({ prompt: 'make sky blue' })).rejects.toThrow(
      /edit.*requires at least one input image/i,
    );
  });

  it('runs edit rewrite with imagesThenText and imageMaxPixels=1048576', async () => {
    mockModel.load.mockResolvedValue(fakeModelInstance());
    mockModel.chatSessionStart.mockResolvedValue({
      thinking: '',
      text: '<think>Analyze image 1.</think>\n{"rewritten_prompt": "Change the sky to sunset orange.", "wh_ratio": "", "ratio_follow": "<image1>"}',
      rawText:
        '<think>Analyze image 1.</think>\n{"rewritten_prompt": "Change the sky to sunset orange.", "wh_ratio": "", "ratio_follow": "<image1>"}',
    });

    const rewriter = await loadPromptRewriter({
      task: 'edit',
      modelPath: '/models/i2i.gguf',
      mmprojPath: '/models/mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf',
      maxMemoryBytes: 14 * 1024 ** 3,
    });
    expect(mockModel.load).toHaveBeenCalledWith('/models/i2i.gguf', {
      maxContextTokens: 32768,
      maxMemoryBytes: 14 * 1024 ** 3,
      mmprojPath: '/models/mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf',
    });
    const img = Buffer.from([0x89, 0x50, 0x4e, 0x47]);
    const res = await rewriter.rewrite({ prompt: 'sunset sky', images: [img] });

    expect(res).toMatchObject({
      rawPrompt: 'sunset sky',
      rewrittenPrompt: 'Change the sky to sunset orange.',
      thinking: 'Analyze image 1.',
      whRatio: '',
      ratioFollow: '<image1>',
      parseOk: true,
    });

    expect(mockModel.chatSessionStart).toHaveBeenCalledWith(
      [
        { role: 'system', content: PROMPT_REWRITE_SYSTEM_PROMPT_EDIT },
        { role: 'user', content: 'sunset sky', images: [img] },
      ],
      {
        reasoningEffort: 'high',
        reuseCache: true,
        thinkingCycleGuard: true,
        includeReasoning: true,
        temperature: 1.0,
        topP: 0.95,
        topK: 20,
        minP: 0,
        presencePenalty: 0,
        presenceContextSize: 20,
        maxNewTokens: 24000,
        multimodalContentOrder: 'imagesThenText',
        imageMaxPixels: 1024 * 1024,
      },
    );
  });

  it('falls back to rawPrompt with parseOk=false when truncated inside <think>', async () => {
    mockModel.load.mockResolvedValue(fakeModelInstance());
    mockModel.chatSessionStart.mockResolvedValue({
      thinking: 'Truncated thought that never finished...',
      text: '',
      rawText: '<think>Truncated thought that never finished...',
    });

    const rewriter = await loadPromptRewriter({ task: 'create', modelPath: '/models/t2i.gguf' });
    const res = await rewriter.rewrite({ prompt: 'a mountain cabin' });

    expect(res).toMatchObject({
      rawPrompt: 'a mountain cabin',
      rewrittenPrompt: 'a mountain cabin',
      thinking: 'Truncated thought that never finished...',
      whRatio: '',
      ratioFollow: '',
      parseOk: false,
    });
  });

  it('fails fast and disposes when edit rewriter loads without vision support', async () => {
    mockModel.supportsImages.mockReturnValue(false);
    mockModel.load.mockResolvedValue(fakeModelInstance());

    await expect(loadPromptRewriter({ task: 'edit', modelPath: '/models/i2i.gguf' })).rejects.toThrow(
      /requires vision weights/i,
    );
    expect(mockModel.dispose).toHaveBeenCalledTimes(1);
  });

  it('cancels an in-flight rewrite cleanly via AbortSignal and beginChatSessionStart', async () => {
    const cancel = vi.fn();
    let rejectResult!: (err: Error) => void;
    mockModel.load.mockResolvedValue(fakeModelInstance());
    mockModel.beginChatSessionStart.mockResolvedValue({
      cancel: () => {
        cancel();
        rejectResult(new Error('chat session cancelled'));
      },
      result: () =>
        new Promise((_, reject) => {
          rejectResult = reject;
        }),
    });

    const rewriter = await loadPromptRewriter({ task: 'create', modelPath: '/models/t2i.gguf' });
    const controller = new AbortController();
    const promise = rewriter.rewrite({ prompt: 'aborted prompt', signal: controller.signal });

    await vi.waitFor(() => {
      expect(mockModel.beginChatSessionStart).toHaveBeenCalledTimes(1);
    });
    const reason = new Error('user aborted');
    controller.abort(reason);

    await expect(promise).rejects.toBe(reason);
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it('forwards cacheDisk, persistPagedCache, cacheDir, and dynamic maxContextTokens: null to Qwen35Model.load', async () => {
    mockModel.load.mockResolvedValue(fakeModelInstance());
    const dir = await mkdtemp(join(tmpdir(), 'pe-rewriter-'));
    tempDirs.push(dir);
    await writeFile(join(dir, 'system_prompt.txt'), 'Disk custom system prompt');
    const ggufPath = join(dir, 'Qwen-Image-2.1-PE-T2I-Q8_0.gguf');
    const fourGiB = String(4 * 1024 ** 3);

    const rewriter = await loadPromptRewriter({
      task: 'create',
      modelPath: ggufPath,
      maxContextTokens: null,
      maxMemoryBytes: 15 * 1024 ** 3,
      cacheDisk: fourGiB,
      persistPagedCache: true,
      cacheDir: '/var/cache/mlx-pe',
    });

    expect(mockModel.load).toHaveBeenCalledWith(ggufPath, {
      disableVision: true,
      maxMemoryBytes: 15 * 1024 ** 3,
      cacheDisk: fourGiB,
      persistPagedCache: true,
      cacheDir: '/var/cache/mlx-pe',
    });
    expect(rewriter.systemPrompt).toBe('Disk custom system prompt');

    // cacheDisk: '0' disables the SSD tier completely when forwarded alongside persistPagedCache: false.
    mockModel.load.mockResolvedValueOnce(fakeModelInstance());
    await loadPromptRewriter({
      task: 'create',
      modelPath: ggufPath,
      cacheDisk: '0',
      persistPagedCache: false,
    });
    expect(mockModel.load).toHaveBeenLastCalledWith(ggufPath, {
      disableVision: true,
      maxContextTokens: 32768,
      cacheDisk: '0',
      persistPagedCache: false,
    });
  });

  it('flushes closeCache before dispose and still disposes if closeCache fails', async () => {
    const order: string[] = [];
    const closeCache = vi.fn(async (deadlineMs: number) => {
      expect(deadlineMs).toBeGreaterThan(Date.now() - 100);
      order.push('closeCache');
      return true;
    });
    const dispose = vi.fn(async () => {
      order.push('dispose');
    });
    mockModel.load.mockResolvedValue(fakeModelInstance({ closeCache, dispose }));

    const rewriter = await loadPromptRewriter({ task: 'create', modelPath: '/models/t2i.gguf' });
    await rewriter.dispose();
    expect(order).toEqual(['closeCache', 'dispose']);

    // Even if closeCache throws, dispose still releases native resources.
    const failingClose = vi.fn(async () => {
      throw new Error('disk full');
    });
    const disposeAfterFail = vi.fn(async () => {});
    mockModel.load.mockResolvedValue(fakeModelInstance({ closeCache: failingClose, dispose: disposeAfterFail }));
    const rewriter2 = await loadPromptRewriter({ task: 'create', modelPath: '/models/t2i.gguf' });
    await rewriter2.dispose();
    expect(failingClose).toHaveBeenCalledTimes(1);
    expect(disposeAfterFail).toHaveBeenCalledTimes(1);
  });
});
