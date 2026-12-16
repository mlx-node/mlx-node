/**
 * Validation tests for `mlx convert` argument checks on GGUF input.
 *
 * The regression this guards against: `--q-mode sym8` with a .gguf input used
 * to pass CLI validation and only fail later inside the native GGUF backend
 * ("Invalid quant_mode 'sym8': must be 'affine', 'mxfp8', 'mxfp4', or
 * 'nvfp4'"). The CLI must reject sym8 for GGUF upfront, before any tensor
 * loading.
 *
 * `@mlx-node/core` is mocked so the native addon is never loaded and no
 * conversion runs; `process.exit` is mocked to throw so the test proves
 * validation halts before reaching the (mocked) native call.
 */
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, it, expect, vi, beforeEach, afterEach } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({
  convertModel: vi.fn(async () => ({ numTensors: 0, numParameters: 0, outputPath: '', tensorNames: [] })),
  convertForeignWeights: vi.fn(() => ({})),
  preflightMuseDflashGguf: vi.fn(() => {}),
  convertGgufToSafetensors: vi.fn(async () => ({
    numTensors: 0,
    numParameters: 0,
    sourceFormat: 'gguf',
    outputPath: '',
    tensorNames: [],
  })),
}));

import { convertModel, convertForeignWeights, convertGgufToSafetensors, preflightMuseDflashGguf } from '@mlx-node/core';

import { run as runConvert } from '../src/commands/convert.js';

let tmp: string;
let ggufPath: string;

beforeEach(() => {
  vi.clearAllMocks();
  tmp = mkdtempSync(join(tmpdir(), 'mlx-convert-cmd-'));
  ggufPath = join(tmp, 'model.gguf');
  writeFileSync(ggufPath, '');
});

afterEach(() => {
  vi.restoreAllMocks();
  rmSync(tmp, { recursive: true, force: true });
});

describe('mlx convert GGUF validation', () => {
  it('rejects --q-mode sym8 for .gguf input upfront instead of failing in the native backend', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);

    await expect(
      runConvert(['--input', ggufPath, '--output', join(tmp, 'out'), '--quantize', '--q-mode', 'sym8']),
    ).rejects.toThrow('process.exit(1)');

    const errors = errSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(errors).toContain('--q-mode sym8 is not supported for GGUF input');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
  });

  it('rejects --gguf-kquant combined with re-quantization for .gguf input upfront', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);

    await expect(
      runConvert(['--input', ggufPath, '--output', join(tmp, 'out'), '--gguf-kquant', '--quantize']),
    ).rejects.toThrow('process.exit(1)');

    const errors = errSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(errors).toContain('--gguf-kquant cannot be combined with re-quantization');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
  });

  // The `.gguf` branch returns before the flag is read again, so this used to
  // exit 0 having silently ignored an argument the user passed.
  it('rejects --gguf-kquant for SafeTensors input instead of ignoring it', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);

    const stDir = join(tmp, 'st-in');
    mkdirSync(stDir, { recursive: true });
    writeFileSync(join(stDir, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));

    await expect(runConvert(['--input', stDir, '--output', join(tmp, 'out'), '--gguf-kquant'])).rejects.toThrow(
      'process.exit(1)',
    );

    const errors = errSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(errors).toContain('--gguf-kquant applies only to GGUF input');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
  });

  it('rejects --draft for SafeTensors input instead of silently ignoring it', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    const stDir = join(tmp, 'st-in');
    const draftPath = join(tmp, 'draft.gguf');
    mkdirSync(stDir, { recursive: true });
    writeFileSync(join(stDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
    writeFileSync(draftPath, '');

    await expect(runConvert(['--input', stDir, '--output', join(tmp, 'out'), '--draft', draftPath])).rejects.toThrow(
      'process.exit(1)',
    );

    const errors = errSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(errors).toContain('--draft is only supported when --input is a GGUF file');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertModel).not.toHaveBeenCalled();
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
  });

  it('rejects --gguf-kquant combined with --imatrix-path for .gguf input upfront', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const _exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);

    // ggufPath is an existing .gguf file, so it clears the imatrix
    // existence/extension checks and reaches the K-quant import guard — proving
    // the guard fires on --imatrix-path, a trigger distinct from --quantize.
    await expect(
      runConvert(['--input', ggufPath, '--output', join(tmp, 'out'), '--gguf-kquant', '--imatrix-path', ggufPath]),
    ).rejects.toThrow('process.exit(1)');

    const errors = errSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(errors).toContain('--gguf-kquant cannot be combined with re-quantization');
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
  });

  it('forwards importKQuants when --gguf-kquant is used without re-quantization', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});

    await runConvert(['--input', ggufPath, '--output', join(tmp, 'out'), '--gguf-kquant']);

    expect(convertGgufToSafetensors).toHaveBeenCalledTimes(1);
    expect(convertGgufToSafetensors).toHaveBeenCalledWith(
      expect.objectContaining({ importKQuants: true, quantize: false }),
    );
  });

  it('removes a stale Muse DFlash sidecar after a successful target-only conversion', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const outputDir = join(tmp, 'out');
    mkdirSync(outputDir);
    const staleDraft = join(outputDir, 'draft.safetensors');
    const preservedExtra = join(outputDir, 'keep.txt');
    writeFileSync(staleDraft, 'stale draft');
    writeFileSync(preservedExtra, 'keep me');
    vi.mocked(convertGgufToSafetensors).mockImplementationOnce(async (options) => {
      writeFileSync(join(options.outputDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
      return {
        numTensors: 1,
        numParameters: 1,
        sourceFormat: 'Q4_K',
        outputPath: options.outputDir,
        tensorNames: ['weight'],
      };
    });

    await runConvert(['--input', ggufPath, '--output', outputDir, '--gguf-kquant']);

    expect(existsSync(staleDraft)).toBe(false);
    expect(readFileSync(preservedExtra, 'utf-8')).toBe('keep me');
  });

  it('leaves an existing Muse output untouched when the staged draft payload is corrupt', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    const outputDir = join(tmp, 'out');
    const draftPath = join(tmp, 'draft.gguf');
    mkdirSync(outputDir);
    writeFileSync(draftPath, 'header followed by a truncated payload');
    const sentinels = {
      'model.safetensors': 'previous model',
      'config.json': '{"model_type":"muse_glimmer","dflash_config":{"block_size":16}}',
      'draft.safetensors': 'previous draft',
    } as const;
    for (const [name, value] of Object.entries(sentinels)) writeFileSync(join(outputDir, name), value);

    vi.mocked(convertGgufToSafetensors)
      .mockImplementationOnce(async (options) => {
        writeFileSync(join(options.outputDir, 'model.safetensors'), 'new staged model');
        writeFileSync(join(options.outputDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
        return {
          numTensors: 1,
          numParameters: 1,
          sourceFormat: 'Q4_K',
          outputPath: options.outputDir,
          tensorNames: ['weight'],
        };
      })
      .mockRejectedValueOnce(new Error('unexpected EOF in DFlash tensor payload'));

    await expect(runConvert(['--input', ggufPath, '--output', outputDir, '--draft', draftPath])).rejects.toThrow(
      'process.exit(1)',
    );

    for (const [name, value] of Object.entries(sentinels)) {
      expect(readFileSync(join(outputDir, name), 'utf-8')).toBe(value);
    }
    expect(readdirSync(tmp).some((name) => name.startsWith('.mlx-convert-stage-'))).toBe(false);
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it('preflights --draft before the primary conversion can mutate the output', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    const configDir = join(tmp, 'hf-config');
    const draftPath = join(tmp, 'not-dflash.gguf');
    mkdirSync(configDir);
    writeFileSync(join(configDir, 'config.json'), '{}');
    writeFileSync(draftPath, '');
    vi.mocked(preflightMuseDflashGguf).mockImplementationOnce(() => {
      throw new Error('requires a DFlash GGUF');
    });

    await expect(
      runConvert(['--input', ggufPath, '--output', join(tmp, 'out'), '--config-dir', configDir, '--draft', draftPath]),
    ).rejects.toThrow('process.exit(1)');

    expect(preflightMuseDflashGguf).toHaveBeenCalledWith(draftPath, configDir);
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it('rejects --config-dir when the path is not a directory', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    const configFile = join(tmp, 'config.json');
    writeFileSync(configFile, '{}');

    await expect(
      runConvert(['--input', ggufPath, '--output', join(tmp, 'out'), '--config-dir', configFile]),
    ).rejects.toThrow('process.exit(1)');

    const errors = errSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(errors).toContain('--config-dir must point to a directory');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertGgufToSafetensors).not.toHaveBeenCalled();
  });

  it('forwards --config-dir to both the main and mmproj GGUF conversions', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const configDir = join(tmp, 'hf-config');
    const mmprojPath = join(tmp, 'mmproj.gguf');
    mkdirSync(configDir);
    writeFileSync(mmprojPath, '');

    await runConvert([
      '--input',
      ggufPath,
      '--output',
      join(tmp, 'out'),
      '--config-dir',
      configDir,
      '--mmproj',
      mmprojPath,
    ]);

    const mock = vi.mocked(convertGgufToSafetensors);
    expect(mock).toHaveBeenCalledTimes(2);
    expect(mock).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        inputPath: ggufPath,
        dtype: 'bfloat16',
        quantize: false,
        configSourceDir: configDir,
        vlmKeyPrefix: true,
      }),
    );
    expect(mock).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        inputPath: mmprojPath,
        dtype: 'bfloat16',
        quantize: false,
        configSourceDir: configDir,
        outputFilename: 'vision.safetensors',
      }),
    );
  });
});

describe('mlx convert model-type auto-detection', () => {
  // Drive run() against a synthetic config.json (no --model-type) and read back
  // the modelType handed to the mocked native convertModel. This guards the
  // gemma4_unified pass-through: collapsing it to 'gemma4' would dead-code the
  // native recipe_for("gemma4_unified") arm and misroute gemma-QAT unified
  // checkpoints into the E2B-only prequantized importer.
  const detectModelTypeFromConfig = async (config: Record<string, unknown>): Promise<unknown> => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);

    const inputDir = mkdtempSync(join(tmpdir(), 'mlx-convert-detect-in-'));
    writeFileSync(join(inputDir, 'config.json'), JSON.stringify(config));
    const outputDir = join(tmp, 'out');

    await runConvert(['--input', inputDir, '--output', outputDir]);

    const mock = vi.mocked(convertModel);
    expect(mock).toHaveBeenCalledTimes(1);
    const opts = mock.mock.calls[0]![0] as { modelType?: unknown };
    rmSync(inputDir, { recursive: true, force: true });
    return opts.modelType;
  };

  const detectModelType = async (configModelType: string): Promise<unknown> =>
    detectModelTypeFromConfig({ model_type: configModelType });

  it("passes 'gemma4_unified' through unchanged (does NOT collapse to 'gemma4')", async () => {
    expect(await detectModelType('gemma4_unified')).toBe('gemma4_unified');
  });

  it("collapses 'gemma4' to 'gemma4'", async () => {
    expect(await detectModelType('gemma4')).toBe('gemma4');
  });

  it("collapses 'gemma4_text' to 'gemma4'", async () => {
    expect(await detectModelType('gemma4_text')).toBe('gemma4');
  });

  it("passes 'muse_glimmer' through unchanged", async () => {
    expect(await detectModelType('muse_glimmer')).toBe('muse_glimmer');
  });

  it.each(['internvl_chat', 'qianfan-ocr'])(
    "canonicalizes Qianfan raw model_type '%s' to 'qianfan-ocr'",
    async (rawModelType) => {
      expect(await detectModelType(rawModelType)).toBe('qianfan-ocr');
    },
  );

  it('forwards auto-detected Qianfan to the native dense-only quantization guard when -m is omitted', async () => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const inputDir = mkdtempSync(join(tmpdir(), 'mlx-convert-qianfan-quant-'));
    writeFileSync(join(inputDir, 'config.json'), JSON.stringify({ model_type: 'internvl_chat' }));

    await runConvert(['--input', inputDir, '--output', join(tmp, 'out'), '--quantize', '--q-mode', 'mxfp4']);

    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(
      expect.objectContaining({
        modelType: 'qianfan-ocr',
        quantize: true,
        quantMode: 'mxfp4',
      }),
    );
    rmSync(inputDir, { recursive: true, force: true });
  });

  it("detects an architecture-only unified config (no model_type) as 'gemma4_unified'", async () => {
    // Mirrors the runtime loader: a config with no `model_type` but with
    // `architectures: ['Gemma4UnifiedForConditionalGeneration']` must resolve
    // to 'gemma4_unified' so Gemma4Recipe::sanitize runs. Without the
    // converter arm, modelType would stay undefined and the output would be
    // unloadable.
    expect(await detectModelTypeFromConfig({ architectures: ['Gemma4UnifiedForConditionalGeneration'] })).toBe(
      'gemma4_unified',
    );
  });

  it("detects an architecture-only Nemotron config (no model_type) as 'nemotron_h'", async () => {
    expect(await detectModelTypeFromConfig({ architectures: ['NemotronHForCausalLM'] })).toBe('nemotron_h');
  });

  it('the Nemotron architecture beats a stale recognized model_type', async () => {
    // The architecture is authoritative (native parser + runtime registry):
    // a Nemotron checkpoint carrying a stale-but-recognized model_type must
    // not route to another family's sanitizer.
    expect(
      await detectModelTypeFromConfig({
        model_type: 'qwen3_5',
        architectures: ['NemotronHForCausalLM'],
      }),
    ).toBe('nemotron_h');
  });
});

describe('mlx convert foreign-weight quantization validation', () => {
  it.each([
    ['pp-lcnet-ori', ['--q-recipe', 'unsloth', '--q-mxfp']],
    ['uvdoc', ['--q-recipe', 'unsloth', '--q-mode', 'nvfp4']],
  ])(
    'rejects the fixed Unsloth map for %s before the non-quantizing foreign converter',
    async (modelType, quantArgs) => {
      const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
      vi.spyOn(console, 'log').mockImplementation(() => {});
      const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
        throw new Error(`process.exit(${code})`);
      }) as never);

      await expect(
        runConvert([
          '--input',
          tmp,
          '--output',
          join(tmp, 'out'),
          '--model-type',
          modelType,
          '--quantize',
          ...quantArgs,
        ]),
      ).rejects.toThrow('process.exit(1)');

      const errors = errSpy.mock.calls.map((call) => String(call[0])).join('\n');
      expect(errors).toContain(`--quantize is not supported for foreign model type '${modelType}'`);
      expect(exitSpy).toHaveBeenCalledWith(1);
      expect(warnSpy).not.toHaveBeenCalled();
      expect(convertForeignWeights).not.toHaveBeenCalled();
      expect(convertModel).not.toHaveBeenCalled();
    },
  );
});

describe('mlx convert Unsloth MXFP messaging', () => {
  it('documents the fixed tensor-class map without the stale mechanical-upgrade recipe', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});

    await runConvert(['--help']);

    const help = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(help).toContain('--config-dir <path>');
    expect(help).toContain('Qwen3.5/3.6:');
    expect(help).toContain('early FFNs=mxfp4');
    expect(help).toContain('Gemma-4-26B-A4B MoE:');
    expect(help).toContain('all dense/expert FFNs=mxfp4');
    expect(help).toContain('Muse-Glimmer-30B:');
    expect(help).toContain('final seven attention output projections');
    expect(help).toContain('accepts no NVFP4 mode');
    expect(help).toContain('Use --q-mode nvfp4 for the fixed DGX weight map');
    expect(help).toContain('attention/GDN/head=fp8_e4m3');
    expect(help).toContain('q/k/v/o=fp8_e4m3');
    expect(help).toContain("preserve Unsloth's calibrated W4A4/W8A8 execution");
    expect(help).toContain('calibrated FP8 KV cache');
    expect(help).toContain('Plain affine keeps legacy Dynamic 2.0');
    expect(help).not.toContain('Recommended combo: --q-recipe unsloth --q-bits 4 --q-mxfp');
  });

  it('still rejects legacy affine Unsloth without an imatrix', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);

    await expect(
      runConvert([
        '--input',
        tmp,
        '--output',
        join(tmp, 'out'),
        '--model-type',
        'qwen3_5_moe',
        '--quantize',
        '--q-recipe',
        'unsloth',
      ]),
    ).rejects.toThrow('process.exit(1)');

    const errors = errSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(errors).toContain('legacy affine --q-recipe unsloth requires --imatrix-path');
    expect(errors).toContain('--q-mxfp or --q-mode nvfp4');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertModel).not.toHaveBeenCalled();
  });

  it('allows the requested fixed MXFP map without an imatrix and says the map wants none', async () => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'qwen3_5_moe' }));

    await runConvert([
      '--input',
      tmp,
      '--output',
      join(tmp, 'out'),
      '--model-type',
      'qwen3_5_moe',
      '--quantize',
      '--q-recipe',
      'unsloth',
      '--q-mxfp',
    ]);

    const warnings = warnSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(warnings).toContain(
      'The requested fixed Qwen hybrid, exact SafeTensors Gemma4 MoE, or exact Muse-Glimmer MXFP map',
    );
    expect(warnings).toContain('Muse-Glimmer MXFP map');
    expect(warnings).toContain('rejects one anyway');
    expect(warnings).toContain('need no calibration');
    expect(warnings).toContain('unsupported inputs will be rejected');
    expect(convertModel).toHaveBeenCalledWith(
      expect.objectContaining({
        quantRecipe: 'unsloth',
        quantMxfp: true,
        imatrixPath: undefined,
      }),
    );
  });

  it('allows the requested fixed DGX map without an imatrix and says the map wants none', async () => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));

    await runConvert([
      '--input',
      tmp,
      '--output',
      join(tmp, 'out'),
      '--model-type',
      'qwen3_5',
      '--quantize',
      '--q-mode',
      'nvfp4',
      '--q-recipe',
      'unsloth',
    ]);

    const warnings = warnSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(warnings).toContain('The requested fixed Qwen hybrid or exact SafeTensors Gemma4 MoE');
    expect(warnings).toContain('rejects one anyway');
    expect(warnings).toContain('need no calibration');
    expect(warnings).toContain('unsupported inputs will be rejected');
    expect(convertModel).toHaveBeenCalledWith(
      expect.objectContaining({
        quantRecipe: 'unsloth',
        quantMode: 'nvfp4',
        quantMxfp: false,
        imatrixPath: undefined,
      }),
    );
  });

  it('reports the requested DGX map and forwards it without replacing its NVFP4 FFNs', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const imatrixPath = join(tmp, 'imatrix.gguf_file');
    writeFileSync(imatrixPath, '');
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));

    await runConvert([
      '--input',
      tmp,
      '--output',
      join(tmp, 'out'),
      '--model-type',
      'qwen3_5',
      '--quantize',
      '--q-mode',
      'nvfp4',
      '--q-recipe',
      'unsloth',
      '--imatrix-path',
      imatrixPath,
    ]);

    const logs = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(logs).toContain('requested fixed Unsloth DGX/NVFP4 weight map');
    expect(logs).toContain('backend verifies Qwen hybrid or exact SafeTensors Gemma4 MoE family/shape');
    expect(logs).toContain('early FFN=nvfp4');
    expect(logs).toContain('final 8 FFN + attention/GDN/head=fp8_e4m3');
    expect(logs).toContain('all dense/expert FFN=nvfp4');
    expect(logs).toContain('attention q/k/v/o=fp8_e4m3');
    expect(logs).not.toContain('final 8 FFN + attention/GDN/head=mxfp8');
    expect(logs).not.toContain('early FFN=mxfp4');
    expect(logs).not.toContain('Quantize:   fixed Unsloth DGX/NVFP4 weight map');
    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(
      expect.objectContaining({
        quantBits: 4,
        quantMode: 'nvfp4',
        quantMxfp: false,
        quantRecipe: 'unsloth',
        imatrixPath,
      }),
    );
  });

  it('reports the requested MXFP map and forwards the selector to SafeTensors conversion', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const imatrixPath = join(tmp, 'imatrix.gguf_file');
    writeFileSync(imatrixPath, '');
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'qwen3_5_moe' }));

    await runConvert([
      '--input',
      tmp,
      '--output',
      join(tmp, 'out'),
      '--model-type',
      'qwen3_5_moe',
      '--quantize',
      '--q-recipe',
      'unsloth',
      '--q-mxfp',
      '--imatrix-path',
      imatrixPath,
    ]);

    const logs = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(logs).toContain('requested fixed Unsloth MXFP map');
    expect(logs).toContain(
      'backend verifies Qwen hybrid, exact SafeTensors Gemma4 MoE, or exact Muse-Glimmer family/shape',
    );
    expect(logs).toContain('early FFN=mxfp4');
    expect(logs).toContain('final 8 FFN + attention/GDN/head=mxfp8');
    expect(logs).toContain('all dense/expert FFN=mxfp4');
    expect(logs).toContain('attention q/k/v/o=mxfp8');
    expect(logs).not.toContain('fp8_e4m3');
    expect(logs).not.toContain('unsloth recipe defaults to 3-bit base');
    expect(logs).not.toContain('eligible 8b->mxfp8/4b->mxfp4');
    expect(logs).not.toContain('Quantize:   fixed Unsloth MXFP map');

    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(
      expect.objectContaining({
        quantize: true,
        quantRecipe: 'unsloth',
        quantMxfp: true,
        imatrixPath,
      }),
    );
  });

  it('reports and forwards the exact Muse-Glimmer MXFP-only selector', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const warnSpy = vi.spyOn(console, 'warn').mockImplementation(() => {});
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));

    await runConvert(['--input', tmp, '--output', join(tmp, 'out'), '--quantize', '--q-recipe', 'unsloth', '--q-mxfp']);

    const logs = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    const warnings = warnSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(logs).toContain('Auto-detected model type: muse_glimmer');
    expect(logs).toContain('Muse: text body=mxfp4 except final 7 o_proj');
    expect(logs).toContain(
      'backend verifies Qwen hybrid, exact SafeTensors Gemma4 MoE, or exact Muse-Glimmer family/shape',
    );
    expect(warnings).toContain('exact Muse-Glimmer MXFP map');
    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(
      expect.objectContaining({
        modelType: 'muse_glimmer',
        quantize: true,
        quantRecipe: 'unsloth',
        quantMxfp: true,
        quantMode: undefined,
      }),
    );
  });

  it('rejects Muse-Glimmer NVFP4 before native tensor loading', async () => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));

    await expect(
      runConvert([
        '--input',
        tmp,
        '--output',
        join(tmp, 'out'),
        '--quantize',
        '--q-recipe',
        'unsloth',
        '--q-mode',
        'nvfp4',
      ]),
    ).rejects.toThrow('process.exit(1)');

    expect(errSpy.mock.calls.map((call) => String(call[0])).join('\n')).toContain(
      'Muse-Glimmer fixed Unsloth conversion is MXFP4-only',
    );
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertModel).not.toHaveBeenCalled();
  });

  it('preserves the generic --q-mxfp upgrade messaging for other recipes', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});

    await runConvert([
      '--input',
      join(tmp, 'model'),
      '--output',
      join(tmp, 'out'),
      '--model-type',
      'qwen3_5',
      '--quantize',
      '--q-recipe',
      'qwen3_5',
      '--q-mxfp',
    ]);

    const logs = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(logs).toContain('eligible 8b->mxfp8/4b->mxfp4');
    expect(logs).not.toContain('fixed Unsloth MXFP map');
    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(
      expect.objectContaining({ quantRecipe: 'qwen3_5', quantMxfp: true }),
    );
  });

  it.each([
    ['a non-Qwen config', { input: 'tmp', configModelType: 'lfm2', modelArgs: [] }],
    [
      'a non-Qwen config with a mismatched explicit Qwen override',
      { input: 'tmp', configModelType: 'lfm2', modelArgs: ['--model-type', 'qwen3_5'] },
    ],
    ['an ambiguous input without a detected family', { input: 'missing', configModelType: undefined, modelArgs: [] }],
    [
      'an unverified explicit Qwen override',
      { input: 'missing', configModelType: undefined, modelArgs: ['--model-type', 'qwen3_5'] },
    ],
  ])('does not claim the fixed map was applied for %s', async (_label, scenario) => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const imatrixPath = join(tmp, 'imatrix.gguf');
    writeFileSync(imatrixPath, '');
    if (scenario.configModelType) {
      writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: scenario.configModelType }));
    }

    await runConvert([
      '--input',
      scenario.input === 'tmp' ? tmp : join(tmp, 'model'),
      '--output',
      join(tmp, 'out'),
      ...scenario.modelArgs,
      '--quantize',
      '--q-recipe',
      'unsloth',
      '--q-mxfp',
      '--imatrix-path',
      imatrixPath,
    ]);

    const logs = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(logs).toContain('requested fixed Unsloth MXFP map');
    expect(logs).toContain(
      'backend verifies Qwen hybrid, exact SafeTensors Gemma4 MoE, or exact Muse-Glimmer family/shape',
    );
    expect(logs).not.toContain('Quantize:   fixed Unsloth MXFP map');
  });

  it('marks a GGUF fixed-map selection as requested until the backend verifies its shape', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const imatrixPath = join(tmp, 'imatrix.gguf');
    writeFileSync(imatrixPath, '');

    await runConvert([
      '--input',
      ggufPath,
      '--output',
      join(tmp, 'out'),
      '--quantize',
      '--q-recipe',
      'unsloth',
      '--q-mxfp',
      '--imatrix-path',
      imatrixPath,
    ]);

    const logs = logSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(logs).toContain('requested fixed Unsloth MXFP map');
    expect(logs).toContain(
      'backend verifies Qwen hybrid, exact SafeTensors Gemma4 MoE, or exact Muse-Glimmer family/shape',
    );
    expect(logs).not.toContain('Quantize:   fixed Unsloth MXFP map');
    expect(vi.mocked(convertGgufToSafetensors)).toHaveBeenCalledWith(
      expect.objectContaining({ quantRecipe: 'unsloth', quantMxfp: true, imatrixPath }),
    );
  });
});

describe('mlx convert Fish Audio validation and auto-detection', () => {
  it.each([
    ['fish_qwen3_omni', { model_type: 'fish_qwen3_omni' }],
    ['fish_atd', { model_type: 'fish_atd' }],
    ['fish_atd', { architectures: ['FishAtdForConditionalGeneration'] }],
    ['fish_omni', { model_type: 'fish_omni' }],
    ['fish_omni', { architectures: ['FishOmniModel'] }],
  ])('auto-detects %s from config.json and forwards it to convertModel', async (expectedType, config) => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const inputDir = mkdtempSync(join(tmpdir(), 'mlx-convert-fish-in-'));
    writeFileSync(join(inputDir, 'config.json'), JSON.stringify(config));

    await runConvert(['--input', inputDir, '--output', join(tmp, 'out')]);

    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(expect.objectContaining({ modelType: expectedType }));
    rmSync(inputDir, { recursive: true, force: true });
  });

  it.each([
    ['nvfp4 mode', ['--quantize', '--q-mode', 'nvfp4']],
    ['sym8 mode', ['--quantize', '--q-mode', 'sym8']],
    ['a quant recipe', ['--quantize', '--q-recipe', 'qwen3_5']],
  ])('rejects fish_qwen3_omni quantization with %s upfront', async (_label, quantArgs) => {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'fish_qwen3_omni' }));

    await expect(runConvert(['--input', tmp, '--output', join(tmp, 'out'), ...quantArgs])).rejects.toThrow(
      'process.exit(1)',
    );

    const errors = errSpy.mock.calls.map((call) => String(call[0])).join('\n');
    expect(errors).toContain('Fish S2-Pro packed conversion supports uniform affine, mxfp4, or mxfp8 quantization');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(convertModel).not.toHaveBeenCalled();
  });

  it.each([
    ['affine', ['--quantize', '--q-bits', '4']],
    ['mxfp4', ['--quantize', '--q-mode', 'mxfp4']],
    ['mxfp8', ['--quantize', '--q-mode', 'mxfp8']],
  ])('allows fish_qwen3_omni uniform %s quantization', async (_mode, quantArgs) => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'fish_qwen3_omni' }));

    await runConvert(['--input', tmp, '--output', join(tmp, 'out'), ...quantArgs]);

    expect(vi.mocked(convertModel)).toHaveBeenCalledWith(
      expect.objectContaining({ modelType: 'fish_qwen3_omni', quantize: true }),
    );
  });

  it('allows fish_omni mixed-precision recipes (unsloth --q-mxfp, nvfp4_mxfp8, nvidia)', async () => {
    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    writeFileSync(join(tmp, 'config.json'), JSON.stringify({ model_type: 'fish_omni' }));

    await runConvert([
      '--input',
      tmp,
      '--output',
      join(tmp, 'out-unsloth'),
      '--quantize',
      '--q-recipe',
      'unsloth',
      '--q-mxfp',
    ]);
    await runConvert([
      '--input',
      tmp,
      '--output',
      join(tmp, 'out-nvfp4'),
      '--quantize',
      '--q-mode',
      'nvfp4',
      '--q-recipe',
      'nvfp4_mxfp8',
    ]);
    await runConvert(['--input', tmp, '--output', join(tmp, 'out-nvidia'), '--quantize', '--q-recipe', 'nvidia']);

    expect(vi.mocked(convertModel)).toHaveBeenCalledTimes(3);
    expect(vi.mocked(convertModel)).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({ modelType: 'fish_omni', quantRecipe: 'unsloth', quantMxfp: true }),
    );
    expect(vi.mocked(convertModel)).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({ modelType: 'fish_omni', quantMode: 'nvfp4', quantRecipe: 'nvfp4_mxfp8' }),
    );
    expect(vi.mocked(convertModel)).toHaveBeenNthCalledWith(
      3,
      expect.objectContaining({ modelType: 'fish_omni', quantRecipe: 'nvidia' }),
    );
  });
});
