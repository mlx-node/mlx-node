import { describe, expect, it } from 'vite-plus/test';

import { planGgufProjectors } from '../src/commands/download-model-helpers.js';

describe('planGgufProjectors — hy_v4_flash', () => {
  it('selects mmproj-Hy4-flash-bf16.gguf automatically from the repo root for flat Hy4-flash shards', () => {
    const target = ['Hy4-flash-Q4_K_M-00001-of-00002.gguf', 'Hy4-flash-Q4_K_M-00002-of-00002.gguf'];
    const repo = [...target, 'mmproj-Hy4-flash-bf16.gguf', 'mmproj-Hy4-flash-f16.gguf', 'hy4-flash_dfly_Q8_0.gguf'];

    expect(planGgufProjectors([target], ['hy_v4_flash'], repo, target)).toEqual({
      add: [{ path: 'mmproj-Hy4-flash-bf16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });

    // Already selected -> nothing added.
    expect(planGgufProjectors([target], ['hy_v4_flash'], repo, [...target, 'mmproj-Hy4-flash-bf16.gguf'])).toEqual({
      add: [],
      without: [],
      conflicts: [],
    });
  });

  it('falls back to the parent folder for variant-subfolder Hy4-flash shards and fails closed on ties', () => {
    const target = ['Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf', 'Q4_K_M/Hy4-flash-Q4_K_M-00002-of-00002.gguf'];
    const repo = [...target, 'mmproj-Hy4-flash-bf16.gguf'];

    expect(planGgufProjectors([target], ['hy_v4_flash'], repo, target)).toEqual({
      add: [{ path: 'mmproj-Hy4-flash-bf16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });

    // Sibling projector wins over parent projector.
    expect(
      planGgufProjectors([target], ['hy_v4_flash'], [...repo, 'Q4_K_M/mmproj-Hy4-flash-f16.gguf'], target),
    ).toEqual({
      add: [{ path: 'Q4_K_M/mmproj-Hy4-flash-f16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });

    // Tied same-tier parent projectors fail closed.
    expect(
      planGgufProjectors([target], ['hy_v4_flash'], [...target, 'mmproj-a-bf16.gguf', 'mmproj-b-BF16.gguf'], target),
    ).toEqual({
      add: [],
      without: [{ weight: target[0], tied: ['mmproj-a-bf16.gguf', 'mmproj-b-BF16.gguf'], unranked: [] }],
      conflicts: [],
    });

    // Unranked Q8_0 projector is reported as unranked, never silently paired.
    expect(planGgufProjectors([target], ['hy_v4_flash'], [...target, 'mmproj-Hy4-flash-q8_0.gguf'], target)).toEqual({
      add: [],
      without: [{ weight: target[0], tied: [], unranked: ['mmproj-Hy4-flash-q8_0.gguf'] }],
      conflicts: [],
    });
  });
});
