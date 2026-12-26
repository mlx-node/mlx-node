import { join } from 'node:path';

import { describe, expect, it, vi } from 'vite-plus/test';

import { runFirstRunWizard } from '../src/commands/agent/wizard.js';

const GIB = 2 ** 30;
const MODELS_DIR = '/tmp/test-models';

describe('runFirstRunWizard', () => {
  it('downloads both the chosen Inkling-2-Mini build and its autoInstall DFlash2 companion', async () => {
    const downloads: string[][] = [];
    const logs: string[] = [];
    const select = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockResolvedValueOnce('Inkling-2-Mini')
      .mockResolvedValueOnce('UD-Q4_K_M');

    const slug = await runFirstRunWizard({
      io: { select, isTTY: true, log: (line) => logs.push(line) },
      download: async (argv) => {
        downloads.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 64 * GIB,
    });

    expect(slug).toBe('inkling-2-mini-gguf-ud-q4_k_m');
    expect(downloads).toEqual([
      [
        '-m',
        'unsloth/Inkling-2-Mini-GGUF',
        '-g',
        '*UD-Q4_K_M.gguf',
        '-g',
        'mmproj-BF16.gguf',
        '-g',
        'dspark-Inkling-2-Mini-Q8_0.gguf',
        '--assets-repo',
        'thinkingmachines/Inkling-2-Mini',
        '--complete',
        '-o',
        join(MODELS_DIR, 'inkling-2-mini-gguf-ud-q4_k_m'),
      ],
      ['-m', 'incoai/Inkling-2-Mini-DFlash2', '--complete', '-o', join(MODELS_DIR, 'inkling-2-mini-dflash2')],
    ]);
    expect(logs.some((line) => line.includes('Inkling-2-Mini DFlash2'))).toBe(true);
  });

  it('downloads both the chosen Qwen3.8-27B build and its autoInstall DFlash2 companion', async () => {
    const downloads: string[][] = [];
    const logs: string[] = [];
    const select = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockResolvedValueOnce('Qwen3.8-27B')
      .mockResolvedValueOnce('UD-Q4_K_XL');

    const slug = await runFirstRunWizard({
      io: { select, isTTY: true, log: (line) => logs.push(line) },
      download: async (argv) => {
        downloads.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 64 * GIB,
    });

    expect(slug).toBe('qwen3.8-27b-gguf');
    expect(downloads).toEqual([
      [
        '-m',
        'unsloth/Qwen3.8-27B-GGUF',
        '-g',
        '*UD-Q4_K_XL*',
        '-g',
        'config.json',
        '-g',
        'mmproj-BF16.gguf',
        '--assets-repo',
        'Qwen/Qwen3.8-27B',
        '--complete',
        '-o',
        join(MODELS_DIR, 'qwen3.8-27b-gguf'),
      ],
      ['-m', 'z-lab/Qwen3.8-27B-DFlash2', '--complete', '-o', join(MODELS_DIR, 'qwen3.8-27b-dflash2')],
    ]);
    expect(logs.some((line) => line.includes('DFlash2'))).toBe(true);
  });

  it('downloads both the chosen Hy4-flash build and its autoInstall DFly2-B6 companion on darwin', async () => {
    const downloads: string[][] = [];
    const logs: string[] = [];
    const select = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockResolvedValueOnce('Hy4-flash');

    const slug = await runFirstRunWizard({
      io: { select, isTTY: true, log: (line) => logs.push(line) },
      download: async (argv) => {
        downloads.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 128 * GIB,
      platform: 'darwin',
    });

    expect(slug).toBe('hy4-flash-gguf');
    expect(downloads).toEqual([
      [
        '-m',
        'AngelSlim/Hy4-flash-GGUF',
        '-g',
        'Hy4-flash-Q4_K_M-*',
        '-g',
        'mmproj-Hy4-flash-bf16.gguf',
        '--assets-repo',
        'tencent/Hy4-flash',
        '--complete',
        '-o',
        join(MODELS_DIR, 'hy4-flash-gguf'),
      ],
      ['-m', 'AngelSlim/Hy4-flash-DFly2-B6', '--complete', '-o', join(MODELS_DIR, 'hy4-flash-dfly2-b6')],
    ]);
    expect(logs.some((line) => line.includes('Hy4-flash DFly2-B6'))).toBe(true);
  });

  it('downloads only the chosen build for models without a companion draft', async () => {
    const downloads: string[][] = [];
    const select = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockResolvedValueOnce('Qwen3.8-Flash-Next');

    const slug = await runFirstRunWizard({
      io: { select, isTTY: true, log: () => {} },
      download: async (argv) => {
        downloads.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 128 * GIB,
      platform: 'darwin',
    });

    expect(slug).toBe('qwen3.8-flash-next-gguf');
    expect(downloads).toHaveLength(1);
    expect(downloads[0]).toContain('unsloth/Qwen3.8-Flash-Next-GGUF');
  });

  it('continues with Inkling-2-Mini and logs a retry hint if the companion download fails', async () => {
    const logs: string[] = [];
    const select = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockResolvedValueOnce('Inkling-2-Mini')
      .mockResolvedValueOnce('Original');
    const download = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error('network reset'));

    const slug = await runFirstRunWizard({
      io: { select, isTTY: true, log: (line) => logs.push(line) },
      download,
      modelsDir: MODELS_DIR,
      totalMemBytes: 64 * GIB,
    });

    expect(slug).toBe('inkling-2-mini');
    expect(download).toHaveBeenCalledTimes(2);
    expect(logs.some((line) => line.includes('Warning:') && line.includes('incoai/Inkling-2-Mini-DFlash2'))).toBe(true);
  });

  it('chains the autoInstall companion in the non-TTY hint for entries with autoInstall drafts only', async () => {
    const err = await runFirstRunWizard({
      io: { select: vi.fn(), isTTY: false, log: () => {} },
      download: vi.fn(),
      modelsDir: MODELS_DIR,
      totalMemBytes: 128 * GIB,
      platform: 'darwin',
    }).catch((e: unknown) => e as Error);

    expect(err).toBeInstanceOf(Error);
    if (!(err instanceof Error)) return;
    const quotedOut = (slug: string): string => {
      const p = join(MODELS_DIR, slug);
      return /^[A-Za-z0-9@%+=:,./_-]+$/.test(p) ? p : `'${p.replaceAll("'", String.raw`'\''`)}'`;
    };
    expect(err.message).toContain(
      `&& mlx download model -m z-lab/Qwen3.8-27B-DFlash2 --complete -o ${quotedOut('qwen3.8-27b-dflash2')}`,
    );
    expect(err.message).toContain(
      `&& mlx download model -m incoai/Inkling-2-Mini-DFlash2 --complete -o ${quotedOut('inkling-2-mini-dflash2')}`,
    );
    expect(err.message).toContain(
      `&& mlx download model -m RadixArk/Qwen4-35B-A3B-Dflash2 --complete -o ${quotedOut('qwen4-35b-a3b-dflash2')}`,
    );
    expect(err.message).toContain(
      `&& mlx download model -m AngelSlim/Hy4-flash-DFly2-B6 --complete -o ${quotedOut('hy4-flash-dfly2-b6')}`,
    );
    const lines = err.message.split('\n');
    const qwen4Line = lines.find((line) => line.includes('unsloth/Qwen4-35B-A3B-GGUF'));
    const flashNextLine = lines.find((line) => line.includes('unsloth/Qwen3.8-Flash-Next-GGUF'));
    const hy4Line = lines.find((line) => line.includes('AngelSlim/Hy4-flash-GGUF'));
    expect(qwen4Line).toBeDefined();
    expect(qwen4Line).toContain('qwen4-35b-a3b-gguf-ud-q6_k');
    expect(qwen4Line).toContain('*UD-Q6_K-*.gguf');
    expect(qwen4Line).toContain(' && ');
    expect(qwen4Line).toContain('RadixArk/Qwen4-35B-A3B-Dflash2');
    expect(flashNextLine).toBeDefined();
    expect(flashNextLine).not.toContain(' && ');
    expect(hy4Line).toBeDefined();
    expect(hy4Line).toContain(' && ');
    expect(hy4Line).toContain('AngelSlim/Hy4-flash-DFly2-B6');
  });

  it('offers Hy4-flash SPARK-4Bit builds (and omits darwin Q4_K_M) on win32 and linux Spark hosts', async () => {
    const cases: Array<
      readonly [NodeJS.Platform, { backend: string; totalMemoryBytes: number; isUnifiedMemory: boolean }]
    > = [
      ['win32', { backend: 'cuda', totalMemoryBytes: 102 * GIB, isUnifiedMemory: true }],
      ['linux', { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true }],
    ];
    for (const [platform, gpu] of cases) {
      const seenChoices: string[] = [];
      const seenBuilds: string[] = [];
      const downloads: string[][] = [];
      const select = vi
        .fn<
          ({
            message,
            choices,
          }: {
            message: string;
            choices: Array<{ name: string; value: string }>;
          }) => Promise<string>
        >()
        .mockImplementationOnce(async ({ choices }) => {
          seenChoices.push(...choices.map((c) => c.value));
          return 'Hy4-flash';
        })
        .mockImplementationOnce(async ({ choices }) => {
          seenBuilds.push(...choices.map((c) => c.value));
          return 'SPARK-4Bit';
        });

      const slug = await runFirstRunWizard({
        io: { select, isTTY: true, log: () => {} },
        download: async (argv) => {
          downloads.push(argv);
        },
        modelsDir: MODELS_DIR,
        totalMemBytes: 128 * GIB,
        platform,
        gpu,
      });
      expect(slug, platform).toBe('hy4-flash-gguf-spark-4bit');
      expect(seenChoices, platform).toEqual([
        'Qwen4-35B-A3B',
        'Inkling-2-Mini',
        'Qwen3.8-27B',
        'Muse-Glimmer-1.5-30B',
        'Qwen3.8-Flash-Next',
        'Hy4-flash',
      ]);
      expect(seenBuilds, platform).toEqual(['SPARK-4Bit', 'SPARK-4Bit-Fast']);
      expect(downloads, platform).toEqual([
        [
          '-m',
          'AngelSlim/Hy4-flash-GGUF',
          '-g',
          'Hy4-flash-SPARK-4Bit.gguf',
          '-g',
          'mmproj-Hy4-flash-bf16.gguf',
          '--assets-repo',
          'tencent/Hy4-flash',
          '--complete',
          '-o',
          join(MODELS_DIR, 'hy4-flash-gguf-spark-4bit'),
        ],
        ['-m', 'AngelSlim/Hy4-flash-DFly2-B6', '--complete', '-o', join(MODELS_DIR, 'hy4-flash-dfly2-b6')],
      ]);

      const err = await runFirstRunWizard({
        io: { select: vi.fn(), isTTY: false, log: () => {} },
        download: vi.fn(),
        modelsDir: MODELS_DIR,
        totalMemBytes: 128 * GIB,
        platform,
        gpu,
      }).catch((e: unknown) => e as Error);
      expect(err).toBeInstanceOf(Error);
      if (!(err instanceof Error)) return;
      expect(err.message).toContain('Hy4-flash-SPARK-4Bit.gguf');
      expect(err.message).not.toContain('*Q4_K_M*');
      expect(err.message).toContain('AngelSlim/Hy4-flash-DFly2-B6');
      expect(err.message).toContain('Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8');
      expect(err.message).toContain('RadixArk/Qwen4-35B-A3B-Dflash2');
      expect(err.message).toContain('unsloth/Qwen3.8-Flash-Next-GGUF');
    }
  });

  it('omits Hy4-flash and Qwen4-35B-A3B on win32 and linux when GPU is a 24 GiB discrete CUDA card, CPU-only, or unknown', async () => {
    const unsupportedGpus = [
      ['24 GiB discrete CUDA', { backend: 'cuda', totalMemoryBytes: 24 * GIB }],
      ['CPU-only 128 GiB', { backend: 'cpu', totalMemoryBytes: 128 * GIB }],
      ['missing GPU info', undefined],
    ] as const;
    for (const platform of ['win32', 'linux'] as const) {
      for (const [label, gpu] of unsupportedGpus) {
        const seenChoices: string[] = [];
        const select = vi
          .fn<
            ({
              message,
              choices,
            }: {
              message: string;
              choices: Array<{ name: string; value: string }>;
            }) => Promise<string>
          >()
          .mockImplementationOnce(async ({ choices }) => {
            seenChoices.push(...choices.map((c) => c.value));
            return 'Qwen3.8-Flash-Next';
          });

        await runFirstRunWizard({
          io: { select, isTTY: true, log: () => {} },
          download: async () => {},
          modelsDir: MODELS_DIR,
          totalMemBytes: 128 * GIB,
          platform,
          gpu,
        });
        expect(seenChoices, `${platform} ${label}`).toEqual(
          label === '24 GiB discrete CUDA'
            ? ['Inkling-2-Mini', 'Qwen3.8-27B', 'Muse-Glimmer-1.5-30B', 'Qwen3.8-Flash-Next']
            : ['Inkling-2-Mini', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next'],
        );

        const err = await runFirstRunWizard({
          io: { select: vi.fn(), isTTY: false, log: () => {} },
          download: vi.fn(),
          modelsDir: MODELS_DIR,
          totalMemBytes: 128 * GIB,
          platform,
          gpu,
        }).catch((e: unknown) => e as Error);
        expect(err).toBeInstanceOf(Error);
        if (!(err instanceof Error)) return;
        expect(err.message, `${platform} ${label}`).not.toContain('AngelSlim/Hy4-flash-GGUF');
        expect(err.message, `${platform} ${label}`).not.toContain('unsloth/Qwen4-35B-A3B-GGUF');
        expect(err.message, `${platform} ${label}`).not.toContain('RadixArk/Qwen4-35B-A3B-Dflash2');
        expect(err.message, `${platform} ${label}`).not.toContain('Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8');
        expect(err.message, `${platform} ${label}`).toContain('unsloth/Qwen3.8-Flash-Next-GGUF');
      }
    }
  });

  it('offers Qwen4-35B-A3B as recommended default on darwin (>=32 GiB), hides UD-Q6_K below 64 GiB, and shows both builds at >=64 GiB', async () => {
    const darwin32Choices: Array<{ name: string; value: string }> = [];
    const downloads32: string[][] = [];
    const logs32: string[] = [];
    const select32 = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockImplementationOnce(async ({ choices }) => {
        darwin32Choices.push(...choices);
        return choices[0]!.value;
      });

    const slug32 = await runFirstRunWizard({
      io: { select: select32, isTTY: true, log: (line) => logs32.push(line) },
      download: async (argv) => {
        downloads32.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 32 * GIB,
      platform: 'darwin',
    });
    expect(darwin32Choices.map((c) => c.value)).toEqual([
      'Qwen4-35B-A3B',
      'Inkling-2-Mini',
      'Qwen3.8-27B',
      'Muse-Glimmer-1.5-30B',
    ]);
    expect(darwin32Choices[0]!.name).toContain('~47.4 GB');
    expect(darwin32Choices[0]!.name).toContain('recommended default');
    expect(select32).toHaveBeenCalledTimes(1);
    expect(slug32).toBe('qwen4-35b-a3b-gguf');
    expect(downloads32).toEqual([
      [
        '-m',
        'unsloth/Qwen4-35B-A3B-GGUF',
        '-g',
        '*UD-Q4_K_XL-00001-of-00002.gguf',
        '-g',
        'engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file',
        '-g',
        'mmproj-BF16.gguf',
        '--assets-repo',
        'Qwen/Qwen4-35B-A3B',
        '--complete',
        '-o',
        join(MODELS_DIR, 'qwen4-35b-a3b-gguf'),
      ],
      ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', join(MODELS_DIR, 'qwen4-35b-a3b-dflash2')],
    ]);
    expect(logs32.some((line) => line.includes('Qwen4-35B-A3B DFlash2'))).toBe(true);

    // At 64 GiB darwin, Qwen4-35B-A3B offers both UD-Q6_K (recommended first) and UD-Q4_K_XL.
    const darwin64Builds: Array<{ name: string; value: string }> = [];
    const downloads64: string[][] = [];
    const select64 = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockImplementationOnce(async ({ choices }) => choices[0]!.value)
      .mockImplementationOnce(async ({ choices }) => {
        darwin64Builds.push(...choices);
        return choices[0]!.value;
      });
    const slug64 = await runFirstRunWizard({
      io: { select: select64, isTTY: true, log: () => {} },
      download: async (argv) => {
        downloads64.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 64 * GIB,
      platform: 'darwin',
    });
    expect(darwin64Builds).toEqual([
      { name: 'UD-Q6_K (~51.9 GB) — Unsloth GGUF · Recommended', value: 'UD-Q6_K' },
      { name: 'UD-Q4_K_XL (~47.4 GB) — Unsloth GGUF', value: 'UD-Q4_K_XL' },
    ]);
    expect(slug64).toBe('qwen4-35b-a3b-gguf-ud-q6_k');
    expect(downloads64).toEqual([
      [
        '-m',
        'unsloth/Qwen4-35B-A3B-GGUF',
        '-g',
        '*UD-Q6_K-*.gguf',
        '-g',
        'mmproj-BF16.gguf',
        '--assets-repo',
        'Qwen/Qwen4-35B-A3B',
        '--complete',
        '-o',
        join(MODELS_DIR, 'qwen4-35b-a3b-gguf-ud-q6_k'),
      ],
      ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', join(MODELS_DIR, 'qwen4-35b-a3b-dflash2')],
    ]);

    // At 24 GiB darwin, Inkling-2-Mini becomes the fallback recommended default.
    const darwin24Choices: Array<{ name: string; value: string }> = [];
    const select24 = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockImplementationOnce(async ({ choices }) => {
        darwin24Choices.push(...choices);
        return choices[0]!.value;
      })
      .mockImplementationOnce(async ({ choices }) => choices[0]!.value);
    const slug24 = await runFirstRunWizard({
      io: { select: select24, isTTY: true, log: () => {} },
      download: async () => {},
      modelsDir: MODELS_DIR,
      totalMemBytes: 24 * GIB,
      platform: 'darwin',
    });
    expect(slug24).toBe('inkling-2-mini-gguf-ud-q4_k_m');
    expect(darwin24Choices.map((c) => c.value)).toEqual(['Inkling-2-Mini', 'Qwen3.8-27B', 'Muse-Glimmer-1.5-30B']);
    expect(darwin24Choices[0]!.name).toContain('recommended default');
  });

  it('offers Qwen4-35B-A3B on discrete CUDA (UD-Q6_K at >=64 GiB, UD-Q4_K_XL at 32-63 GiB) and promotes NVFP4-MXFP8 on Spark', async () => {
    for (const platform of ['win32', 'linux'] as const) {
      // On Windows/Linux with >=64 GiB RAM + >=32 GiB discrete CUDA GPU, UD-Q6_K is first, with UD-Q4_K_XL and NVFP4-MXFP8 selectable.
      const discreteBuilds: string[] = [];
      const discreteDownloads: string[][] = [];
      const discreteSelect = vi
        .fn<
          ({
            message,
            choices,
          }: {
            message: string;
            choices: Array<{ name: string; value: string }>;
          }) => Promise<string>
        >()
        .mockImplementationOnce(async () => 'Qwen4-35B-A3B')
        .mockImplementationOnce(async ({ choices }) => {
          discreteBuilds.push(...choices.map((c) => c.value));
          return choices[0]!.value;
        });

      const q6Slug = await runFirstRunWizard({
        io: { select: discreteSelect, isTTY: true, log: () => {} },
        download: async (argv) => {
          discreteDownloads.push(argv);
        },
        modelsDir: MODELS_DIR,
        totalMemBytes: 64 * GIB,
        platform,
        gpu: { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: false },
      });
      expect(discreteBuilds, `${platform} discrete 64 GiB`).toEqual(['UD-Q6_K', 'UD-Q4_K_XL', 'NVFP4-MXFP8']);
      expect(q6Slug, `${platform} discrete 64 GiB`).toBe('qwen4-35b-a3b-gguf-ud-q6_k');
      expect(discreteDownloads, `${platform} discrete 64 GiB`).toEqual([
        [
          '-m',
          'unsloth/Qwen4-35B-A3B-GGUF',
          '-g',
          '*UD-Q6_K-*.gguf',
          '-g',
          'mmproj-BF16.gguf',
          '--assets-repo',
          'Qwen/Qwen4-35B-A3B',
          '--complete',
          '-o',
          join(MODELS_DIR, 'qwen4-35b-a3b-gguf-ud-q6_k'),
        ],
        ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', join(MODELS_DIR, 'qwen4-35b-a3b-dflash2')],
      ]);

      // At 32 GiB RAM + 32 GiB discrete CUDA, UD-Q6_K is gated out by minMemoryGb: 64, leaving UD-Q4_K_XL and NVFP4-MXFP8.
      const discrete32Builds: string[] = [];
      const discrete32Select = vi
        .fn<
          ({
            message,
            choices,
          }: {
            message: string;
            choices: Array<{ name: string; value: string }>;
          }) => Promise<string>
        >()
        .mockImplementationOnce(async () => 'Qwen4-35B-A3B')
        .mockImplementationOnce(async ({ choices }) => {
          discrete32Builds.push(...choices.map((c) => c.value));
          return choices[0]!.value;
        });

      const q4Slug = await runFirstRunWizard({
        io: { select: discrete32Select, isTTY: true, log: () => {} },
        download: async () => {},
        modelsDir: MODELS_DIR,
        totalMemBytes: 32 * GIB,
        platform,
        gpu: { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: false },
      });
      expect(discrete32Builds, `${platform} discrete 32 GiB`).toEqual(['UD-Q4_K_XL', 'NVFP4-MXFP8']);
      expect(q4Slug, `${platform} discrete 32 GiB`).toBe('qwen4-35b-a3b-gguf');

      // On Windows/Linux unified-memory CUDA (DGX Spark / RTX Spark), NVFP4-MXFP8 is promoted to builds[0]
      // while UD-Q6_K and UD-Q4_K_XL remain selectable choices.
      const sparkBuilds: string[] = [];
      const sparkDownloads: string[][] = [];
      const sparkSelect = vi
        .fn<
          ({
            message,
            choices,
          }: {
            message: string;
            choices: Array<{ name: string; value: string }>;
          }) => Promise<string>
        >()
        .mockImplementationOnce(async ({ choices }) => {
          expect(choices[0]!.value, `${platform} spark default model`).toBe('Qwen4-35B-A3B');
          expect(choices[0]!.name, `${platform} spark default size`).toContain('~45.1 GB');
          return choices[0]!.value;
        })
        .mockImplementationOnce(async ({ choices }) => {
          sparkBuilds.push(...choices.map((c) => c.value));
          return choices[0]!.value;
        });

      const nvfp4Slug = await runFirstRunWizard({
        io: { select: sparkSelect, isTTY: true, log: () => {} },
        download: async (argv) => {
          sparkDownloads.push(argv);
        },
        modelsDir: MODELS_DIR,
        totalMemBytes: 128 * GIB,
        platform,
        gpu: { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true },
      });
      expect(sparkBuilds, `${platform} spark`).toEqual(['NVFP4-MXFP8', 'UD-Q6_K', 'UD-Q4_K_XL']);
      expect(nvfp4Slug, `${platform} spark`).toBe('qwen4-35b-a3b-nvfp4-mxfp8');
      expect(sparkDownloads, `${platform} spark`).toEqual([
        [
          '-m',
          'Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8',
          '--complete',
          '-o',
          join(MODELS_DIR, 'qwen4-35b-a3b-nvfp4-mxfp8'),
        ],
        ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', join(MODELS_DIR, 'qwen4-35b-a3b-dflash2')],
      ]);

      // At 32 GiB RAM + 32 GiB unified CUDA, UD-Q6_K is gated out while NVFP4-MXFP8 remains default ahead of UD-Q4_K_XL.
      const spark32Builds: string[] = [];
      const spark32Select = vi
        .fn<
          ({
            message,
            choices,
          }: {
            message: string;
            choices: Array<{ name: string; value: string }>;
          }) => Promise<string>
        >()
        .mockImplementationOnce(async () => 'Qwen4-35B-A3B')
        .mockImplementationOnce(async ({ choices }) => {
          spark32Builds.push(...choices.map((c) => c.value));
          return choices[0]!.value;
        });
      const spark32Slug = await runFirstRunWizard({
        io: { select: spark32Select, isTTY: true, log: () => {} },
        download: async () => {},
        modelsDir: MODELS_DIR,
        totalMemBytes: 32 * GIB,
        platform,
        gpu: { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: true },
      });
      expect(spark32Builds, `${platform} spark 32 GiB`).toEqual(['NVFP4-MXFP8', 'UD-Q4_K_XL']);
      expect(spark32Slug, `${platform} spark 32 GiB`).toBe('qwen4-35b-a3b-nvfp4-mxfp8');
    }
  });

  it('defaults Muse-Glimmer-1.5-30B to NVFP4 + NVFP4-assistant on Spark and UD-Q4_K_XL (without external assistant) on darwin', async () => {
    for (const [platform, gpu] of [
      ['win32', { backend: 'cuda', totalMemoryBytes: 102 * GIB, isUnifiedMemory: true }],
      ['linux', { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true }],
    ] as const) {
      const seenBuilds: string[] = [];
      const downloads: string[][] = [];
      const select = vi
        .fn<
          ({
            message,
            choices,
          }: {
            message: string;
            choices: Array<{ name: string; value: string }>;
          }) => Promise<string>
        >()
        .mockResolvedValueOnce('Muse-Glimmer-1.5-30B')
        .mockImplementationOnce(async ({ choices }) => {
          seenBuilds.push(...choices.map((c) => c.value));
          return choices[0]!.value;
        });

      const slug = await runFirstRunWizard({
        io: { select, isTTY: true, log: () => {} },
        download: async (argv) => {
          downloads.push(argv);
        },
        modelsDir: MODELS_DIR,
        totalMemBytes: 128 * GIB,
        platform,
        gpu,
      });

      expect(seenBuilds, `${platform} spark`).toEqual(['NVFP4', 'UD-Q4_K_XL']);
      expect(slug, `${platform} spark`).toBe('muse-glimmer-1.5-30b-nvfp4');
      expect(downloads, `${platform} spark`).toEqual([
        [
          '-m',
          'meta-models/Muse-Glimmer-1.5-30B-NVFP4',
          '--complete',
          '-o',
          join(MODELS_DIR, 'muse-glimmer-1.5-30b-nvfp4'),
        ],
        [
          '-m',
          'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
          '--complete',
          '-o',
          join(MODELS_DIR, 'muse-glimmer-1.5-30b-nvfp4-assistant'),
        ],
      ]);
    }

    // On macOS darwin, only UD-Q4_K_XL is offered (no second prompt) and the CUDA-only NVFP4 assistant is omitted.
    const darwinDownloads: string[][] = [];
    const darwinSelect = vi
      .fn<
        ({ message, choices }: { message: string; choices: Array<{ name: string; value: string }> }) => Promise<string>
      >()
      .mockResolvedValueOnce('Muse-Glimmer-1.5-30B');
    const darwinSlug = await runFirstRunWizard({
      io: { select: darwinSelect, isTTY: true, log: () => {} },
      download: async (argv) => {
        darwinDownloads.push(argv);
      },
      modelsDir: MODELS_DIR,
      totalMemBytes: 32 * GIB,
      platform: 'darwin',
    });
    expect(darwinSelect).toHaveBeenCalledTimes(1);
    expect(darwinSlug).toBe('muse-glimmer-1.5-30b-gguf');
    expect(darwinDownloads).toEqual([
      [
        '-m',
        'unsloth/Muse-Glimmer-1.5-30B-GGUF',
        '-g',
        'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
        '-g',
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
        '--assets-repo',
        'meta-models/Muse-Glimmer-1.5-30B',
        '--complete',
        '-o',
        join(MODELS_DIR, 'muse-glimmer-1.5-30b-gguf'),
      ],
    ]);
  });
});
