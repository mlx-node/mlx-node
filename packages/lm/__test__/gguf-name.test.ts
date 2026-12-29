import { describe, expect, it } from 'vite-plus/test';

import {
  ggufProjectorChecksParent,
  ggufSplitPartNames,
  ggufSplitPrefixPartNames,
  isBonsaiPq2GgufName,
  isGgufCompanionName,
  isGgufDraftName,
  isGgufEngramName,
  isGgufProjectorName,
  isQwen35XlGgufName,
  parseGgufFileName,
  pickGgufDraft,
  pickGgufEngramName,
  pickGgufProjector,
} from '../src/gguf-name.js';

describe('parseGgufFileName', () => {
  it('reads a llama.cpp split name, keeping the folder in the stem', () => {
    expect(parseGgufFileName('UD-Q4_K_XL/Flash-UD-Q4_K_XL-00002-of-00004.gguf')).toEqual({
      stem: 'UD-Q4_K_XL/Flash-UD-Q4_K_XL',
      ordinal: 2,
      shards: 4,
    });
  });

  it('accepts any case in the extension and the -of- separator', () => {
    expect(parseGgufFileName('M-00001-OF-00002.GGUF')).toEqual({ stem: 'M', ordinal: 1, shards: 2 });
  });

  it('treats a name without a full split suffix as a single file', () => {
    for (const path of [
      'M-Q4_K_M.gguf',
      'M-0001-of-00002.gguf',
      'M-00001-of-0002.gguf',
      'M-0000a-of-00002.gguf',
      'M00001-of-00002.gguf',
    ]) {
      expect(parseGgufFileName(path)).toEqual({ stem: path.slice(0, -'.gguf'.length), ordinal: 1, shards: 1 });
    }
  });

  it('allows an empty stem, as the native shard resolver does', () => {
    expect(parseGgufFileName('-00001-of-00002.gguf')).toEqual({ stem: '', ordinal: 1, shards: 2 });
  });

  it('rejects non-GGUF paths', () => {
    expect(parseGgufFileName('model.safetensors')).toBeUndefined();
    expect(parseGgufFileName('.gguf')).toBeUndefined();
  });
});

describe('ggufSplitPartNames', () => {
  const set = ['M-00001-of-00003.gguf', 'M-00002-of-00003.gguf', 'M-00003-of-00003.gguf'];

  it('names every part of a complete set in part order, and ignores other files', () => {
    const folder = [...set].reverse().concat(['M-00001-of-00002.gguf', 'mmproj-F16.gguf', 'm-00002-of-00003.txt']);
    expect(ggufSplitPartNames('M-00001-of-00003.gguf', folder)).toEqual(set);
    expect(ggufSplitPartNames('M-00001-of-00002.GGUF', ['M-00001-of-00002.GGUF', 'M-00002-of-00002.Gguf'])).toEqual([
      'M-00001-of-00002.GGUF',
      'M-00002-of-00002.Gguf',
    ]);
  });

  it('names the file alone when it is not a split set', () => {
    expect(ggufSplitPartNames('M-Q4_K_M.gguf', [])).toEqual(['M-Q4_K_M.gguf']);
    expect(ggufSplitPartNames('M-00001-of-00001.gguf', [])).toEqual(['M-00001-of-00001.gguf']);
  });

  it('gives nothing for a set the loader cannot open', () => {
    expect(ggufSplitPartNames('M-00001-of-00003.gguf', ['M-00001-of-00003.gguf'])).toBeUndefined();
    expect(ggufSplitPartNames('M-00001-of-00003.gguf', set.slice(0, 2))).toBeUndefined();
    expect(ggufSplitPartNames('M-00001-of-00003.gguf', [...set, 'M-00002-of-00003.GGUF'])).toBeUndefined();
    expect(ggufSplitPartNames('M-00002-of-00003.gguf', set)).toBeUndefined();
    expect(
      ggufSplitPartNames('M-00001-OF-00002.gguf', ['M-00001-OF-00002.gguf', 'M-00002-OF-00002.gguf']),
    ).toBeUndefined();
    expect(
      ggufSplitPartNames('M-00001-OF-00002.gguf', ['M-00001-OF-00002.gguf', 'M-00002-of-00002.gguf']),
    ).toBeUndefined();
    expect(ggufSplitPartNames('M-00001-of-00002.gguf', ['M-00001-of-00002.gguf', 'm-00002-of-00002.gguf'])).toBe(
      undefined,
    );
    expect(ggufSplitPartNames('M-00001-of-01025.gguf', [])).toBeUndefined();
    expect(ggufSplitPartNames('model.safetensors', [])).toBeUndefined();
  });
});

describe('isGgufCompanionName', () => {
  it('matches a companion word as a whole token, in any case', () => {
    for (const name of [
      'mmproj-F16.gguf',
      'mtp-Q8_0.gguf',
      'Model-IMATRIX.gguf',
      'x.dflash.gguf',
      'dspark-Inkling-2-Mini-Q8_0.gguf',
      'draft_q4.gguf',
      'mtp',
    ]) {
      expect(isGgufCompanionName(name), name).toBe(true);
    }
  });

  it('ignores a companion word inside a longer token', () => {
    for (const name of ['drafty-Q4_K_M.gguf', 'xmtp.gguf', 'MTP/Model-Q4_K_XL.gguf', 'mmprojector.gguf']) {
      expect(isGgufCompanionName(name), name).toBe(false);
    }
  });
});

describe('isQwen35XlGgufName', () => {
  it('admits the Unsloth Dynamic K and IQ targets after a separator, in any case', () => {
    for (const name of [
      'Qwen3.8-27B-UD-Q4_K_XL.gguf',
      'Qwen3.8-27B-UD-Q6_K.gguf',
      'Clairic-UD-Q6_K.gguf',
      'Clairic-Flash-UD-Q6_K.gguf',
      'Q4_K_XL.gguf',
      'm.q12_k_m.GGUF',
      'M_IQ2_XXS.gguf',
      'M-IQ2_XS.gguf',
      'M-IQ4_NL.gguf',
      'M-iq1_s.gguf',
    ]) {
      expect(isQwen35XlGgufName(name), name).toBe(true);
    }
  });

  it('refuses other variants, missing separators, split names, and companions', () => {
    for (const name of [
      'M-Q4_0.gguf',
      'M-Q4_K_S.gguf',
      'M-Q_K_M.gguf',
      'MQ4_K_XL.gguf',
      'M-IQ4_K_M.gguf',
      'M-IQ5_XS.gguf',
      'M-Q4_K_XL-00001-of-00002.gguf',
      'mmproj-Q4_K_XL.gguf',
      'M-Q4_K_XL.safetensors',
    ]) {
      expect(isQwen35XlGgufName(name), name).toBe(false);
    }
  });
});

describe('isBonsaiPq2GgufName', () => {
  it('matches the exact Bonsai file name in any case', () => {
    expect(isBonsaiPq2GgufName('Ternary-Bonsai-2-27B-PQ2_0.gguf')).toBe(true);
    expect(isBonsaiPq2GgufName('ternary-bonsai-2-27b-pq2_0.gguf.part')).toBe(false);
    expect(isBonsaiPq2GgufName('x-ternary-bonsai-2-27b-pq2_0.gguf')).toBe(false);
  });
});

describe('isGgufProjectorName', () => {
  it('matches mmproj-*.gguf and *.mmproj-*.gguf in any case', () => {
    for (const name of [
      'mmproj-BF16.gguf',
      'MMPROJ-F16.GGUF',
      'mmproj-Qwen-Image-2.1-PE-I2I-BF16.gguf',
      'Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf',
      'MODEL.MMPROJ-F16.GGUF',
    ]) {
      expect(isGgufProjectorName(name), name).toBe(true);
    }
  });

  it('rejects non-gguf, empty stem, leading dotfile, and non-projector names', () => {
    for (const name of [
      '.gguf',
      'mmproj.gguf',
      '.mmproj-bf16.gguf',
      'mmproj-BF16.txt',
      'Qwen-Image-2.1-PE-I2I.mmproj-bf16.safetensors',
      'Qwen-Image-2.1-PE-I2I-mmproj-bf16.gguf',
      'Qwen-Image-2.1-PE-I2I-Q8_0.gguf',
    ]) {
      expect(isGgufProjectorName(name), name).toBe(false);
    }
  });
});

describe('pickGgufProjector', () => {
  const pick = (architecture: string, names: readonly string[], weight = 'M-UD-Q4_K_XL.gguf') =>
    pickGgufProjector(architecture, weight, [weight, ...names])?.name;

  it('takes BF16, then F16, then F32 beside a Qwen3.5 weight', () => {
    expect(pick('qwen35', ['mmproj-F32.gguf', 'mmproj-F16.gguf', 'mmproj-BF16.gguf'])).toBe('mmproj-BF16.gguf');
    expect(pick('qwen35', ['mmproj-F32.gguf', 'mmproj-F16.gguf'])).toBe('mmproj-F16.gguf');
    expect(pick('qwen35', ['Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf'])).toBe('Qwen-Image-2.1-PE-I2I.mmproj-bf16.gguf');
  });

  it('takes F32 before F16 beside an Inkling2 weight', () => {
    for (const architecture of ['inkling2', 'inkling2_loop']) {
      expect(pick(architecture, ['mmproj-F16.gguf', 'mmproj-F32.gguf']), architecture).toBe('mmproj-F32.gguf');
    }
  });

  it('takes mmproj-<weight> first beside a Gemma4 weight', () => {
    const weight = 'gemma-4-26B-A4B-it-Q4_0.gguf';
    expect(pick('gemma4', ['mmproj-BF16.gguf', `mmproj-${weight}`], weight)).toBe(`mmproj-${weight}`);
  });

  it('takes no projector that names none of the precisions', () => {
    expect(pickGgufProjector('qwen35', 'M-UD-Q4_K_XL.gguf', ['mmproj-model-Q8_0.gguf'])).toEqual({
      name: undefined,
      tied: [],
    });
  });

  it('takes a lone projector with no precision word beside an Inkling2 weight, and ranks it last', () => {
    expect(pick('inkling2', ['mmproj-model.gguf'])).toBe('mmproj-model.gguf');
    expect(pick('inkling2', ['mmproj-model.gguf', 'mmproj-Q8_0.gguf'])).toBe('mmproj-Q8_0.gguf');
    expect(pickGgufProjector('inkling2', 'M.gguf', ['mmproj-b.gguf', 'mmproj-a.gguf'])).toEqual({
      name: undefined,
      tied: ['mmproj-a.gguf', 'mmproj-b.gguf'],
    });
  });

  it('takes none of two projectors of one precision, and names both', () => {
    expect(
      pickGgufProjector('qwen35', 'M.gguf', ['mmproj-b-BF16.gguf', 'mmproj-a-bf16.gguf', 'mmproj-F16.gguf']),
    ).toEqual({ name: undefined, tied: ['mmproj-a-bf16.gguf', 'mmproj-b-BF16.gguf'] });
  });

  it('takes BF16, then F16, then F32 beside a Qwen3.8-Flash-Next (qwen4exp) weight and fails closed on ties', () => {
    expect(pick('qwen4exp', ['mmproj-F32.gguf', 'mmproj-F16.gguf', 'mmproj-BF16.gguf'])).toBe('mmproj-BF16.gguf');
    expect(pick('qwen4exp', ['mmproj-F32.gguf', 'mmproj-F16.gguf'])).toBe('mmproj-F16.gguf');
    expect(pick('qwen4exp', ['mmproj-F32.gguf'])).toBe('mmproj-F32.gguf');
    expect(pickGgufProjector('qwen4exp', 'M-UD-Q4_K_XL.gguf', ['mmproj-model-Q8_0.gguf'])).toEqual({
      name: undefined,
      tied: [],
    });
    expect(
      pickGgufProjector('qwen4exp', 'M.gguf', ['mmproj-b-BF16.gguf', 'mmproj-a-bf16.gguf', 'mmproj-F16.gguf']),
    ).toEqual({ name: undefined, tied: ['mmproj-a-bf16.gguf', 'mmproj-b-BF16.gguf'] });
  });

  it('takes BF16, then F16, then F32 beside a Hy4-flash (hy_v4_flash) weight and fails closed on ties', () => {
    expect(
      pick(
        'hy_v4_flash',
        ['mmproj-Hy4-flash-f32.gguf', 'mmproj-Hy4-flash-f16.gguf', 'mmproj-Hy4-flash-bf16.gguf'],
        'Hy4-flash-Q4_K_M-00001-of-00002.gguf',
      ),
    ).toBe('mmproj-Hy4-flash-bf16.gguf');
    expect(
      pick(
        'hy_v4_flash',
        ['mmproj-Hy4-flash-f32.gguf', 'mmproj-Hy4-flash-f16.gguf'],
        'Hy4-flash-Q4_K_M-00001-of-00002.gguf',
      ),
    ).toBe('mmproj-Hy4-flash-f16.gguf');
    expect(pick('hy_v4_flash', ['mmproj-Hy4-flash-f32.gguf'], 'Hy4-flash-Q4_K_M-00001-of-00002.gguf')).toBe(
      'mmproj-Hy4-flash-f32.gguf',
    );
    expect(
      pickGgufProjector('hy_v4_flash', 'Hy4-flash-Q4_K_M-00001-of-00002.gguf', ['mmproj-Hy4-flash-q8_0.gguf']),
    ).toEqual({
      name: undefined,
      tied: [],
    });
    expect(
      pickGgufProjector('hy_v4_flash', 'Hy4-flash-Q4_K_M-00001-of-00002.gguf', [
        'mmproj-b-bf16.gguf',
        'mmproj-a-BF16.gguf',
        'mmproj-f16.gguf',
      ]),
    ).toEqual({ name: undefined, tied: ['mmproj-a-BF16.gguf', 'mmproj-b-bf16.gguf'] });
  });

  it('answers nothing for an architecture whose loader takes no projector', () => {
    for (const architecture of ['qwen35moe', 'clef', 'deepseek41', 'muse-glimmer']) {
      expect(pickGgufProjector(architecture, 'M.gguf', ['mmproj-BF16.gguf']), architecture).toBeUndefined();
    }
  });
});

describe('ggufProjectorChecksParent', () => {
  it('is true only for architectures whose loader also scans the parent folder', () => {
    expect(ggufProjectorChecksParent('qwen4exp')).toBe(true);
    expect(ggufProjectorChecksParent('hy_v4_flash')).toBe(true);
    for (const architecture of ['qwen35', 'qwen35moe', 'gemma4', 'inkling2', 'inkling2_loop']) {
      expect(ggufProjectorChecksParent(architecture), architecture).toBe(false);
    }
  });
});

describe('isGgufEngramName', () => {
  it('matches standalone .gguf_file names carrying an engram token in any case', () => {
    for (const name of [
      'Qwen4-35B-A3B-engram-Q8_0.gguf_file',
      'engram-BF16.gguf_file',
      'engram_q5_1.GGUF_FILE',
      'Model.ENGRAM.IQ4_NL.Gguf_File',
      'engram.gguf_file',
    ]) {
      expect(isGgufEngramName(name), name).toBe(true);
    }
  });

  it('rejects non-engram .gguf_file artifacts, regular .gguf files, and partial tokens', () => {
    for (const name of [
      'imatrix_unsloth.gguf_file',
      'README.md',
      'mmproj-BF16.gguf',
      'set_split.py',
      'engram-Q8_0.gguf',
      'myengram-Q8_0.gguf_file',
      'engrams-Q8_0.gguf_file',
      '.gguf_file',
      'engram/model.gguf_file',
    ]) {
      expect(isGgufEngramName(name), name).toBe(false);
    }
  });
});

describe('ggufSplitPrefixPartNames', () => {
  const two = ['M-00001-of-00002.gguf', 'M-00002-of-00002.gguf'];
  const three = ['M-00001-of-00003.gguf', 'M-00002-of-00003.gguf', 'M-00003-of-00003.gguf'];

  it('returns parts 1..N-1 when every prefix part has a unique sibling and part N is absent', () => {
    expect(ggufSplitPrefixPartNames(two[0]!, [two[0]!, 'mmproj-BF16.gguf'])).toEqual([two[0]!]);
    expect(ggufSplitPrefixPartNames(three[0]!, [three[1]!, three[0]!])).toEqual([three[0]!, three[1]!]);
    expect(
      ggufSplitPrefixPartNames('M-00001-of-00003.GGUF', ['M-00001-of-00003.GGUF', 'M-00002-of-00003.Gguf']),
    ).toEqual(['M-00001-of-00003.GGUF', 'M-00002-of-00003.Gguf']);
  });

  it('returns undefined for complete, ambiguous, non-last-missing, single, or malformed sets', () => {
    expect(ggufSplitPrefixPartNames(two[0]!, two)).toBeUndefined();
    expect(ggufSplitPrefixPartNames(two[0]!, [two[0]!, 'M-00002-of-00002.GGUF'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames(two[0]!, [two[0]!, 'M-00001-of-00002.GGUF'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames(two[0]!, [])).toBeUndefined();
    expect(ggufSplitPrefixPartNames(three[0]!, [three[0]!])).toBeUndefined();
    expect(ggufSplitPrefixPartNames(three[0]!, [three[0]!, three[2]!])).toBeUndefined();
    expect(ggufSplitPrefixPartNames(three[0]!, [three[0]!, three[1]!, 'M-00002-of-00003.GGUF'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames(three[0]!, three)).toBeUndefined();
    expect(ggufSplitPrefixPartNames(three[1]!, [three[0]!, three[1]!])).toBeUndefined();
    expect(ggufSplitPrefixPartNames('M-Q4_K_M.gguf', ['M-Q4_K_M.gguf'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames('M-00001-of-00001.gguf', ['M-00001-of-00001.gguf'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames('M-00001-OF-00002.gguf', ['M-00001-OF-00002.gguf'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames('M-00001-of-01025.gguf', ['M-00001-of-01025.gguf'])).toBeUndefined();
    expect(ggufSplitPrefixPartNames('model.safetensors', ['model.safetensors'])).toBeUndefined();
  });
});

describe('pickGgufEngramName', () => {
  it('ranks by precision tier f32 < bf16 < f16 < q8_0/q8 < q5_1 < iq4_nl/iq4 < other and ignores non-engrams', () => {
    const all = [
      'imatrix_unsloth.gguf_file',
      'README.md',
      'Qwen4-35B-A3B-engram-custom.gguf_file',
      'Qwen4-35B-A3B-engram-IQ4_NL.gguf_file',
      'Qwen4-35B-A3B-engram-Q5_1.gguf_file',
      'Qwen4-35B-A3B-engram-Q8_0.gguf_file',
      'Qwen4-35B-A3B-engram-F16.gguf_file',
      'Qwen4-35B-A3B-engram-BF16.gguf_file',
      'Qwen4-35B-A3B-engram-F32.gguf_file',
    ];
    expect(pickGgufEngramName(all)).toBe('Qwen4-35B-A3B-engram-F32.gguf_file');
    expect(pickGgufEngramName(all.slice(0, -1))).toBe('Qwen4-35B-A3B-engram-BF16.gguf_file');
    expect(pickGgufEngramName(all.slice(0, -2))).toBe('Qwen4-35B-A3B-engram-F16.gguf_file');
    expect(pickGgufEngramName(all.slice(0, -3))).toBe('Qwen4-35B-A3B-engram-Q8_0.gguf_file');
    expect(pickGgufEngramName(all.slice(0, -4))).toBe('Qwen4-35B-A3B-engram-Q5_1.gguf_file');
    expect(pickGgufEngramName(all.slice(0, -5))).toBe('Qwen4-35B-A3B-engram-IQ4_NL.gguf_file');
    expect(pickGgufEngramName(all.slice(0, -6))).toBe('Qwen4-35B-A3B-engram-custom.gguf_file');
    expect(pickGgufEngramName(['imatrix_unsloth.gguf_file', 'mmproj-BF16.gguf'])).toBeUndefined();
    expect(pickGgufEngramName([])).toBeUndefined();
  });

  it('does not rank q5_0 or generic q5 ahead of iq4_nl, supports shorthand tokens, and fails closed on same-tier ties', () => {
    expect(pickGgufEngramName(['engram-Q5_0.gguf_file', 'engram-IQ4_NL.gguf_file'])).toBe('engram-IQ4_NL.gguf_file');
    expect(pickGgufEngramName(['engram-q5.gguf_file', 'engram-iq4.gguf_file'])).toBe('engram-iq4.gguf_file');
    expect(pickGgufEngramName(['engram-iq4.gguf_file', 'engram-q5_1.gguf_file', 'engram-q8.gguf_file'])).toBe(
      'engram-q8.gguf_file',
    );
    expect(pickGgufEngramName(['engram-iq4.gguf_file', 'engram-q5_1.gguf_file'])).toBe('engram-q5_1.gguf_file');
    expect(
      pickGgufEngramName(['engram-a-Q8_0.gguf_file', 'engram-b-q8.gguf_file', 'engram-IQ4_NL.gguf_file']),
    ).toBeUndefined();
    expect(pickGgufEngramName(['engram-a-BF16.gguf_file', 'engram-b-bf16.gguf_file'])).toBeUndefined();
    expect(pickGgufEngramName(['engram-a.gguf_file', 'engram-b.gguf_file'])).toBeUndefined();
  });
});

describe('isGgufDraftName', () => {
  it('matches dflash-*.gguf in any case', () => {
    for (const name of [
      'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      'DFLASH-KQUANT.GGUF',
      'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
    ]) {
      expect(isGgufDraftName(name), name).toBe(true);
    }
  });

  it('rejects non-gguf, path-containing, and non-dflash names', () => {
    for (const name of [
      '.gguf',
      'dflash.gguf',
      'dflash-Muse-Glimmer-1.5-30B-NVFP4.safetensors',
      'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
      'mmproj-BF16.gguf',
    ]) {
      expect(isGgufDraftName(name), name).toBe(false);
    }
  });
});

describe('pickGgufDraft', () => {
  const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';

  it('picks Q8_0 on Metal and NVFP4 on CUDA over root Q4_K_M and sibling drafts', () => {
    const repo = [
      weight,
      'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
      'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf',
      'dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf',
    ];
    expect(pickGgufDraft('muse-glimmer', weight, repo, { preferMetal: true })).toEqual({
      name: 'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf',
      tied: [],
    });
    expect(pickGgufDraft('muse-glimmer', weight, repo, { preferMetal: false })).toEqual({
      name: 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      tied: [],
    });
    const isDarwin =
      (globalThis as { readonly process?: { readonly platform?: string } }).process?.platform === 'darwin';
    expect(pickGgufDraft('muse-glimmer', weight, repo)).toEqual({
      name: isDarwin ? 'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf' : 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      tied: [],
    });
  });

  it('ranks q8_0/q8 > bf16 > f16/f32 > nvfp4 > q4_k_m/q4_k/q4_0 > other on Metal', () => {
    const all = [
      'dflash-custom.gguf',
      'dflash-Muse-Q4_K_M.gguf',
      'dflash-Muse-NVFP4.gguf',
      'dflash-Muse-F16.gguf',
      'dflash-Muse-BF16.gguf',
      'dflash-Muse-Q8_0.gguf',
    ];
    expect(pickGgufDraft('muse-glimmer', weight, all, { preferMetal: true })?.name).toBe('dflash-Muse-Q8_0.gguf');
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -1), { preferMetal: true })?.name).toBe(
      'dflash-Muse-BF16.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -2), { preferMetal: true })?.name).toBe(
      'dflash-Muse-F16.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -3), { preferMetal: true })?.name).toBe(
      'dflash-Muse-NVFP4.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -4), { preferMetal: true })?.name).toBe(
      'dflash-Muse-Q4_K_M.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -5), { preferMetal: true })?.name).toBe(
      'dflash-custom.gguf',
    );
  });

  it('ranks nvfp4 > q8_0/q8 > bf16 > f16/f32 > q4_k_m/q4_k/q4_0 > other on CUDA', () => {
    const all = [
      'dflash-custom.gguf',
      'dflash-Muse-Q4_K_M.gguf',
      'dflash-Muse-F16.gguf',
      'dflash-Muse-BF16.gguf',
      'dflash-Muse-Q8_0.gguf',
      'dflash-Muse-NVFP4.gguf',
    ];
    expect(pickGgufDraft('muse-glimmer', weight, all, { preferMetal: false })?.name).toBe('dflash-Muse-NVFP4.gguf');
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -1), { preferMetal: false })?.name).toBe(
      'dflash-Muse-Q8_0.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -2), { preferMetal: false })?.name).toBe(
      'dflash-Muse-BF16.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -3), { preferMetal: false })?.name).toBe(
      'dflash-Muse-F16.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -4), { preferMetal: false })?.name).toBe(
      'dflash-Muse-Q4_K_M.gguf',
    );
    expect(pickGgufDraft('muse-glimmer', weight, all.slice(0, -5), { preferMetal: false })?.name).toBe(
      'dflash-custom.gguf',
    );
  });

  it('prefers exact dflash-<weight> and dflash-kquant.gguf in the weight folder', () => {
    expect(
      pickGgufDraft('muse-glimmer', weight, [
        `dflash-${weight}`,
        'dflash-kquant.gguf',
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ]),
    ).toEqual({ name: `dflash-${weight}`, tied: [] });
    expect(
      pickGgufDraft('muse-glimmer', weight, ['dflash-kquant.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf']),
    ).toEqual({ name: 'dflash-kquant.gguf', tied: [] });
    // dflash-kquant.gguf inside dflash/ does not override precision ranking.
    expect(
      pickGgufDraft('muse-glimmer', weight, [
        'dflash/dflash-kquant.gguf',
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ]),
    ).toEqual({ name: 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', tied: [] });
  });

  it('fails closed on same-tier ties and ignores unrelated subdirectories', () => {
    expect(
      pickGgufDraft('muse-glimmer', weight, [
        'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
        'other/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
        'dflash/nested/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ]),
    ).toEqual({
      name: undefined,
      tied: ['dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
    });
    expect(pickGgufDraft('muse-glimmer', weight, ['dflash-a-Q8_0.gguf', 'dflash-b-q8.gguf'])).toEqual({
      name: undefined,
      tied: ['dflash-a-Q8_0.gguf', 'dflash-b-q8.gguf'],
    });
    expect(pickGgufDraft('muse-glimmer', weight, [weight])).toEqual({ name: undefined, tied: [] });
  });

  it('returns undefined for architectures without native GGUF DFlash pairing', () => {
    for (const architecture of ['qwen35', 'qwen4exp', 'gemma4', 'inkling2', 'hy_v4_flash']) {
      expect(
        pickGgufDraft(architecture, weight, ['dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf']),
        architecture,
      ).toBeUndefined();
    }
  });
});
