import { execFileSync } from 'node:child_process';
import { join } from 'node:path';

import {
  type CatalogEntry,
  catalogBuildRepo,
  catalogBuildSlug,
  catalogDraftSlug,
  MODEL_CATALOG,
  visibleCatalog,
} from '@mlx-node/agent';
import { describe, expect, it } from 'vite-plus/test';

import { runFirstRunWizard, type WizardIO } from '../../packages/cli/src/commands/agent/wizard.js';

/**
 * Parse a rendered command's argument string with a REAL POSIX shell and
 * return the words it would hand the program (NUL-delimited so embedded
 * newlines can't confuse the split). This is the ground truth for "does
 * the copy-pasteable hint reconstruct the intended argv".
 */
function shellSplit(renderedArgs: string): string[] {
  const out = execFileSync('/bin/sh', ['-c', `printf '%s\\0' ${renderedArgs}`]);
  const words = out.toString('utf8').split('\0');
  words.pop(); // printf leaves a trailing NUL → one empty tail element
  return words;
}

/** The models dir every wizard run below is given. */
const MODELS_DIR = '/custom/models';

const GIB = 2 ** 30;
/** RAM at which all six chat models are offered (Flash Next and Hy4-flash need 96 GiB). */
const LARGE_MAC = 128 * GIB;
/** RAM at which Qwen4-35B-A3B (UD-Q6_K + UD-Q4_K_XL), Inkling-2-Mini, Qwen3.8-27B, and Muse-Glimmer-1.5-30B are offered. */
const SMALL_MAC = 64 * GIB;
/** RAM at which Qwen4-35B-A3B is offered with ONLY UD-Q4_K_XL (below UD-Q6_K's 64 GiB floor). */
const MAC_32 = 32 * GIB;

/** The platform-resolved repo of the first build of `entry`, the build the non-TTY hint names. */
function repoOf(entry: CatalogEntry, platform: NodeJS.Platform = 'darwin'): string {
  return catalogBuildRepo(entry.builds[0], platform);
}

/** The argv of the first build of `entry`, built from the catalog fields, for the non-TTY hint round trips. */
function expectedArgv(
  entry: CatalogEntry,
  modelsDir: string = MODELS_DIR,
  platform: NodeJS.Platform = 'darwin',
): string[] {
  const build = entry.builds[0];
  const argv = ['-m', repoOf(entry, platform)];
  for (const glob of build.globs ?? []) argv.push('-g', glob);
  if (build.assetsRepo !== undefined) argv.push('--assets-repo', build.assetsRepo);
  argv.push('--complete');
  argv.push('-o', join(modelsDir, catalogBuildSlug(build, platform)));
  return argv;
}

/** The chained argv list rendered on one non-TTY hint line (model, plus auto-installed draft when configured). */
function expectedHintArgvs(
  entry: CatalogEntry,
  modelsDir: string = MODELS_DIR,
  platform: NodeJS.Platform = 'darwin',
): string[][] {
  const argvs = [expectedArgv(entry, modelsDir, platform)];
  if (entry.draft?.autoInstall === true) {
    argvs.push(['-m', entry.draft.hfRepo, '--complete', '-o', join(modelsDir, catalogDraftSlug(entry.draft))]);
  }
  return argvs;
}

interface SelectCall {
  message: string;
  choices: Array<{ name: string; value: string }>;
}

/**
 * A scripted terminal: each question takes the next of `answers`; a question past the end takes the first choice,
 * which is what Enter picks in `@inquirer/prompts` `select`.
 */
function makeIO(overrides: Partial<WizardIO> & { answers?: string[] } = {}): {
  io: WizardIO;
  selectCalls: SelectCall[];
  logs: string[];
} {
  const selectCalls: SelectCall[] = [];
  const logs: string[] = [];
  const answers = [...(overrides.answers ?? [])];
  const io: WizardIO = {
    isTTY: overrides.isTTY ?? true,
    log: (line) => logs.push(line),
    select:
      overrides.select ??
      (async (opts) => {
        selectCalls.push(opts);
        return answers.shift() ?? opts.choices[0]!.value;
      }),
  };
  return { io, selectCalls, logs };
}

function makeDownload(): { download: (argv: string[]) => Promise<unknown>; calls: string[][] } {
  const calls: string[][] = [];
  return {
    download: async (argv) => {
      calls.push(argv);
      return undefined;
    },
    calls,
  };
}

describe('runFirstRunWizard', () => {
  it('offers the visible chat models with the default first and the first build size on each line', async () => {
    const { io, selectCalls } = makeIO();
    const { download } = makeDownload();

    await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC, platform: 'darwin' });

    const question = selectCalls[0]!;
    expect(question.message).toBe('Model to download');
    expect(question.choices.map((c) => c.value)).toEqual([
      'Qwen4-35B-A3B',
      'Inkling-2-Mini',
      'Qwen3.8-27B',
      'Muse-Glimmer-1.5-30B',
      'Qwen3.8-Flash-Next',
      'Hy4-flash',
    ]);
    expect(question.choices.map((c) => c.name)).toEqual([
      'Qwen4-35B-A3B (~51.9 GB) — 35B MoE (3B active) with vision and DFlash2 draft, reads 780K words — recommended default',
      'Inkling-2-Mini (~20.2 GB) — Looped MoE with vision and DFlash2 draft, reads 780K words',
      'Qwen3.8-27B (~18.6 GB) — Dense 27B with vision and DFlash2 draft',
      'Muse-Glimmer-1.5-30B (~17.6 GB) — Dense 30B with DFlash2 speculative decoding',
      'Qwen3.8-Flash-Next (~112.2 GB) — 125B MoE, 512 experts streamed from SSD',
      'Hy4-flash (~169.4 GB) — 512-expert MoE streamed from SSD, reads 190K words',
    ]);

    // Hidden entries are never offered (the catalog must actually carry one
    // for this assertion to mean anything).
    const hidden = MODEL_CATALOG.filter((e) => e.hidden);
    expect(hidden.length).toBeGreaterThan(0);
    for (const entry of hidden) {
      expect(question.choices.map((c) => c.value)).not.toContain(entry.label);
    }
  });

  it('offers only the models that fit the memory and platform it is given', async () => {
    const { io, selectCalls } = makeIO();
    const { download } = makeDownload();

    await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: SMALL_MAC, platform: 'darwin' });
    expect(selectCalls[0]!.choices.map((c) => c.value)).toEqual([
      'Qwen4-35B-A3B',
      'Inkling-2-Mini',
      'Qwen3.8-27B',
      'Muse-Glimmer-1.5-30B',
    ]);
    expect(selectCalls[0]!.choices[0]!.name).toContain('Qwen4-35B-A3B (~51.9 GB)');

    const { io: mac32Io, selectCalls: mac32Calls } = makeIO();
    await runFirstRunWizard({
      io: mac32Io,
      download,
      modelsDir: MODELS_DIR,
      totalMemBytes: MAC_32,
      platform: 'darwin',
    });
    expect(mac32Calls[0]!.choices.map((c) => c.value)).toEqual([
      'Qwen4-35B-A3B',
      'Inkling-2-Mini',
      'Qwen3.8-27B',
      'Muse-Glimmer-1.5-30B',
    ]);
    expect(mac32Calls[0]!.choices[0]!.name).toContain('Qwen4-35B-A3B (~47.4 GB)');

    const { io: smallIo, selectCalls: smallSelectCalls } = makeIO();
    await runFirstRunWizard({
      io: smallIo,
      download,
      modelsDir: MODELS_DIR,
      totalMemBytes: 24 * GIB,
      platform: 'darwin',
    });
    expect(smallSelectCalls[0]!.choices.map((c) => c.value)).toEqual([
      'Inkling-2-Mini',
      'Qwen3.8-27B',
      'Muse-Glimmer-1.5-30B',
    ]);
    expect(smallSelectCalls[0]!.choices[0]!.name).toBe(
      'Inkling-2-Mini (~17.7 GB) — Looped MoE with vision and DFlash2 draft, reads 780K words — recommended default',
    );

    for (const platform of ['linux', 'win32'] as const) {
      const { io: sparkIo, selectCalls: sparkCalls } = makeIO();
      await runFirstRunWizard({
        io: sparkIo,
        download,
        modelsDir: MODELS_DIR,
        totalMemBytes: LARGE_MAC,
        platform,
        gpu: { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true },
      });
      expect(
        sparkCalls[0]!.choices.map((c) => c.value),
        `${platform} spark`,
      ).toEqual([
        'Qwen4-35B-A3B',
        'Inkling-2-Mini',
        'Qwen3.8-27B',
        'Muse-Glimmer-1.5-30B',
        'Qwen3.8-Flash-Next',
        'Hy4-flash',
      ]);
      expect(sparkCalls[0]!.choices[0]!.name, `${platform} spark`).toContain('Qwen4-35B-A3B (~45.1 GB)');
      expect(sparkCalls[0]!.choices[3]!.name, `${platform} spark`).toContain('Muse-Glimmer-1.5-30B (~17.4 GB)');

      const { io: cpuIo, selectCalls: cpuCalls } = makeIO();
      await runFirstRunWizard({
        io: cpuIo,
        download,
        modelsDir: MODELS_DIR,
        totalMemBytes: LARGE_MAC,
        platform,
        gpu: { backend: 'cpu', totalMemoryBytes: 128 * GIB },
      });
      expect(
        cpuCalls[0]!.choices.map((c) => c.value),
        `${platform} cpu`,
      ).not.toContain('Qwen4-35B-A3B');
      expect(
        cpuCalls[0]!.choices.map((c) => c.value),
        `${platform} cpu`,
      ).not.toContain('Muse-Glimmer-1.5-30B');
      expect(cpuCalls[0]!.choices[0]!.value, `${platform} cpu`).toBe('Inkling-2-Mini');
      expect(cpuCalls[0]!.choices[0]!.name, `${platform} cpu`).toBe(
        'Inkling-2-Mini (~20.2 GB) — Looped MoE with vision and DFlash2 draft, reads 780K words — recommended default',
      );
    }
  });

  it('Enter, Enter installs the first build (UD-Q6_K) of the default model on darwin >= 64 GiB', async () => {
    const { io, selectCalls } = makeIO();
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({
      io,
      download,
      modelsDir: MODELS_DIR,
      totalMemBytes: LARGE_MAC,
      platform: 'darwin',
    });

    expect(selectCalls.map((call) => call.message)).toEqual(['Model to download', 'Build of Qwen4-35B-A3B']);
    expect(selectCalls[1]!.choices).toEqual([
      { name: 'UD-Q6_K (~51.9 GB) — Unsloth GGUF · Recommended', value: 'UD-Q6_K' },
      { name: 'UD-Q4_K_XL (~47.4 GB) — Unsloth GGUF', value: 'UD-Q4_K_XL' },
    ]);
    expect(folder).toBe('qwen4-35b-a3b-gguf-ud-q6_k');
    expect(calls).toEqual([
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
        '/custom/models/qwen4-35b-a3b-gguf-ud-q6_k',
      ],
      ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', '/custom/models/qwen4-35b-a3b-dflash2'],
    ]);
  });

  it('allows choosing Qwen4-35B-A3B UD-Q4_K_XL explicitly on darwin >= 64 GiB', async () => {
    const { io } = makeIO({ answers: ['Qwen4-35B-A3B', 'UD-Q4_K_XL'] });
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({
      io,
      download,
      modelsDir: MODELS_DIR,
      totalMemBytes: SMALL_MAC,
      platform: 'darwin',
    });

    expect(folder).toBe('qwen4-35b-a3b-gguf');
    expect(calls).toEqual([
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
        '/custom/models/qwen4-35b-a3b-gguf',
      ],
      ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', '/custom/models/qwen4-35b-a3b-dflash2'],
    ]);
  });

  it('installs Qwen3.8-27B UD-Q4_K_M to its own folder with its own glob', async () => {
    const { io } = makeIO({ answers: ['Qwen3.8-27B', 'UD-Q4_K_M'] });
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC });

    expect(folder).toBe('qwen3.8-27b-gguf-ud-q4_k_m');
    expect(calls).toEqual([
      [
        '-m',
        'unsloth/Qwen3.8-27B-GGUF',
        '-g',
        '*UD-Q4_K_M*',
        '-g',
        'config.json',
        '-g',
        'mmproj-BF16.gguf',
        '--assets-repo',
        'Qwen/Qwen3.8-27B',
        '--complete',
        '-o',
        '/custom/models/qwen3.8-27b-gguf-ud-q4_k_m',
      ],
      ['-m', 'z-lab/Qwen3.8-27B-DFlash2', '--complete', '-o', '/custom/models/qwen3.8-27b-dflash2'],
    ]);
  });

  it('asks Inkling-2-Mini for one of its three builds, first build first', async () => {
    const { io, selectCalls } = makeIO({ answers: ['Inkling-2-Mini'] });
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC });

    expect(selectCalls.map((call) => call.message)).toEqual(['Model to download', 'Build of Inkling-2-Mini']);
    expect(selectCalls[1]!.choices).toEqual([
      {
        name: 'Original (~20.2 GB) — Thinking Machines · NVFP4 + MXFP8 · Recommended from 48 GB',
        value: 'Original',
      },
      { name: 'UD-Q4_K_M (~17.7 GB) — Unsloth GGUF', value: 'UD-Q4_K_M' },
      { name: 'UD-Q4_K_XL (~18.7 GB) — Unsloth GGUF · 1 GB larger', value: 'UD-Q4_K_XL' },
    ]);
    expect(folder).toBe('inkling-2-mini');
    expect(calls).toEqual([
      ['-m', 'thinkingmachines/Inkling-2-Mini', '--complete', '-o', '/custom/models/inkling-2-mini'],
      ['-m', 'incoai/Inkling-2-Mini-DFlash2', '--complete', '-o', '/custom/models/inkling-2-mini-dflash2'],
    ]);
  });

  it('installs Inkling-2-Mini UD-Q4_K_M with a weight glob that ends in .gguf', async () => {
    const { io } = makeIO({ answers: ['Inkling-2-Mini', 'UD-Q4_K_M'] });
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC });

    expect(folder).toBe('inkling-2-mini-gguf-ud-q4_k_m');
    expect(calls).toEqual([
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
        '/custom/models/inkling-2-mini-gguf-ud-q4_k_m',
      ],
      ['-m', 'incoai/Inkling-2-Mini-DFlash2', '--complete', '-o', '/custom/models/inkling-2-mini-dflash2'],
    ]);
  });

  it('installs Inkling-2-Mini Original from its own repository with no globs and no assets repo', async () => {
    const { io } = makeIO({ answers: ['Inkling-2-Mini', 'Original'] });
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC });

    expect(folder).toBe('inkling-2-mini');
    expect(calls).toEqual([
      ['-m', 'thinkingmachines/Inkling-2-Mini', '--complete', '-o', '/custom/models/inkling-2-mini'],
      ['-m', 'incoai/Inkling-2-Mini-DFlash2', '--complete', '-o', '/custom/models/inkling-2-mini-dflash2'],
    ]);
  });

  it('skips build prompt on darwin 32-63 GiB (only UD-Q4_K_XL offered) and installs Qwen4-35B-A3B with its DFlash2 companion', async () => {
    for (const mem of [MAC_32, 63 * GIB]) {
      const { io, selectCalls } = makeIO();
      const { download, calls } = makeDownload();

      const folder = await runFirstRunWizard({
        io,
        download,
        modelsDir: '/other/models',
        totalMemBytes: mem,
        platform: 'darwin',
      });

      expect(
        selectCalls.map((call) => call.message),
        `${mem}`,
      ).toEqual(['Model to download']);
      expect(folder, `${mem}`).toBe('qwen4-35b-a3b-gguf');
      expect(calls, `${mem}`).toEqual([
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
          '/other/models/qwen4-35b-a3b-gguf',
        ],
        ['-m', 'RadixArk/Qwen4-35B-A3B-Dflash2', '--complete', '-o', '/other/models/qwen4-35b-a3b-dflash2'],
      ]);
    }
  });

  it('asks a one-build model one question', async () => {
    const { io, selectCalls } = makeIO({ answers: ['Hy4-flash'] });
    const { download, calls } = makeDownload();

    const folder = await runFirstRunWizard({
      io,
      download,
      modelsDir: '/other/models',
      totalMemBytes: LARGE_MAC,
      platform: 'darwin',
    });

    expect(selectCalls.map((call) => call.message)).toEqual(['Model to download']);
    expect(folder).toBe('hy4-flash-gguf');
    expect(calls).toEqual([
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
        '/other/models/hy4-flash-gguf',
      ],
      ['-m', 'AngelSlim/Hy4-flash-DFly2-B6', '--complete', '-o', '/other/models/hy4-flash-dfly2-b6'],
    ]);
  });

  it('refuses a build answer that is not a build of the model and downloads nothing', async () => {
    const { io } = makeIO({ answers: ['Qwen3.8-27B', 'Q8_0'] });
    const { download, calls } = makeDownload();

    await expect(runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC })).rejects.toThrow(
      'Wizard choice "Q8_0" is not a build of Qwen3.8-27B',
    );
    expect(calls).toHaveLength(0);
  });

  it('throws without prompting or downloading when not a TTY', async () => {
    const { io, selectCalls } = makeIO({ isTTY: false });
    const { download, calls } = makeDownload();

    await expect(runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC })).rejects.toThrow(
      /mlx download model/,
    );

    // The hint must list every offered repo so headless users can copy a command.
    try {
      await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC, platform: 'darwin' });
      expect.unreachable('wizard must throw without a TTY');
    } catch (error) {
      const message = (error as Error).message;
      for (const entry of visibleCatalog(LARGE_MAC, 'darwin')) {
        expect(message).toContain(repoOf(entry));
      }
    }

    expect(selectCalls).toHaveLength(0);
    expect(calls).toHaveLength(0);
  });

  it('pins the non-TTY hint commands to modelsDir exactly like the interactive download', async () => {
    const { io } = makeIO({ isTTY: false });
    const { download, calls } = makeDownload();

    try {
      await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: LARGE_MAC, platform: 'darwin' });
      expect.unreachable('wizard must throw without a TTY');
    } catch (error) {
      const message = (error as Error).message;
      for (const entry of visibleCatalog(LARGE_MAC, 'darwin')) {
        const line = message.split('\n').find((l) => l.includes(repoOf(entry)))!;
        expect(line).toBeDefined();
        const commands = line.trim().split(' && ');
        // The hint must reconstruct the interactive argv(s) exactly — including
        // globs, assets repo, and any auto-installed companion draft command.
        expect(
          commands.map((cmd) => {
            expect(cmd.startsWith('mlx download model ')).toBe(true);
            return shellSplit(cmd.slice('mlx download model '.length));
          }),
        ).toEqual(expectedHintArgvs(entry));
      }
    }
    expect(calls).toHaveLength(0);
  });

  it('shell-quotes hint elements so a models dir with spaces and metacharacters survives copy-paste', async () => {
    // Space, single quote, `$`, `;` and `&` in one path. Deliberately
    // harmless commands after the metacharacters: if quoting regresses,
    // the real /bin/sh below would EXECUTE them.
    const modelsDir = `/tmp/My Models/it's;echo x&$HOME`;
    const { io } = makeIO({ isTTY: false });
    const { download, calls } = makeDownload();

    let message = '';
    try {
      await runFirstRunWizard({ io, download, modelsDir, totalMemBytes: LARGE_MAC, platform: 'darwin' });
      expect.unreachable('wizard must throw without a TTY');
    } catch (error) {
      message = (error as Error).message;
    }

    for (const entry of visibleCatalog(LARGE_MAC, 'darwin')) {
      const slug = catalogBuildSlug(entry.builds[0], 'darwin');
      const line = message.split('\n').find((l) => l.includes(repoOf(entry, 'darwin')));
      expect(line).toBeDefined();
      const commands = line!.trim().split(' && ');
      // Round-trip: a real POSIX shell parses each displayed command back
      // into EXACTLY the argv the interactive path would pass — globs as
      // single words, one `-o` word, `$HOME` unexpanded, `;`/`&` inert.
      expect(
        commands.map((cmd) => {
          expect(cmd.startsWith('mlx download model ')).toBe(true);
          return shellSplit(cmd.slice('mlx download model '.length));
        }),
      ).toEqual(expectedHintArgvs(entry, modelsDir, 'darwin'));
      // Known-correct quoted form: safe words bare, unsafe -o value
      // single-quoted with the embedded quote escaped as '\''.
      expect(line).toContain(`-o '/tmp/My Models/it'\\''s;echo x&$HOME/${slug}'`);
      if (entry.draft?.autoInstall === true) {
        expect(line).toContain(`-o '/tmp/My Models/it'\\''s;echo x&$HOME/${catalogDraftSlug(entry.draft)}'`);
      }
    }
    expect(calls).toHaveLength(0);
  });

  it('renders plain safe paths unquoted (round-trips too) and selects UD-Q6_K at >=64 GiB vs UD-Q4_K_XL at 32-63 GiB', async () => {
    const { io } = makeIO({ isTTY: false });
    const { download } = makeDownload();

    for (const [mem, expectedSlug, expectedGlob] of [
      [LARGE_MAC, 'qwen4-35b-a3b-gguf-ud-q6_k', '*UD-Q6_K-*.gguf'],
      [MAC_32, 'qwen4-35b-a3b-gguf', '*UD-Q4_K_XL-00001-of-00002.gguf'],
    ] as const) {
      try {
        await runFirstRunWizard({ io, download, modelsDir: MODELS_DIR, totalMemBytes: mem, platform: 'darwin' });
        expect.unreachable('wizard must throw without a TTY');
      } catch (error) {
        const message = (error as Error).message;
        const entry = visibleCatalog(mem, 'darwin')[0]!;
        expect(entry.label).toBe('Qwen4-35B-A3B');
        const slug = catalogBuildSlug(entry.builds[0], 'darwin');
        expect(slug).toBe(expectedSlug);
        // Safe paths stay readable: the -o value renders unquoted...
        expect(message).toContain(`-o /custom/models/${slug}`);
        expect(message).toContain(expectedGlob);
        if (entry.draft?.autoInstall === true) {
          expect(message).toContain(`-o /custom/models/${catalogDraftSlug(entry.draft)}`);
        }
        // ...and the whole line still parses back to the intended argv(s).
        const line = message.split('\n').find((l) => l.includes(repoOf(entry, 'darwin')))!;
        const commands = line.trim().split(' && ');
        expect(
          commands.map((cmd) => {
            expect(cmd.startsWith('mlx download model ')).toBe(true);
            return shellSplit(cmd.slice('mlx download model '.length));
          }),
        ).toEqual(expectedHintArgvs(entry, MODELS_DIR, 'darwin'));
      }
    }
  });
});
