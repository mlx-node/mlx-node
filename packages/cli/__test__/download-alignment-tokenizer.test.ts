import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import {
  hasCertifiedLocalAlignmentTokenizer,
  isAlignmentTokenizerPath,
  isDefaultModelDownloadPath,
  isValidAlignmentTokenizerJson,
} from '../src/commands/download-model-helpers.js';

const tempDirs: string[] = [];
function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'cohere-dl-align-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

describe('Cohere-ASR v2 alignment_tokenizer download selection', () => {
  it('selects alignment_tokenizer JSON files by default', () => {
    expect(isAlignmentTokenizerPath('alignment_tokenizer/tokenizer.json')).toBe(true);
    expect(isAlignmentTokenizerPath('alignment_tokenizer/tokenizer_config.json')).toBe(true);
    expect(isDefaultModelDownloadPath('alignment_tokenizer/tokenizer.json', new Set())).toBe(true);
    expect(isDefaultModelDownloadPath('alignment_tokenizer/tokenizer_config.json', new Set())).toBe(true);
  });

  it('rejects nested subdirs and non-JSON files under alignment_tokenizer/', () => {
    expect(isAlignmentTokenizerPath('alignment_tokenizer/nested/tokenizer.json')).toBe(false);
    expect(isAlignmentTokenizerPath('alignment_tokenizer/weights.safetensors')).toBe(false);
    expect(isDefaultModelDownloadPath('alignment_tokenizer/nested/tokenizer.json', new Set())).toBe(false);
    expect(isDefaultModelDownloadPath('tests/audio/sample.wav', new Set())).toBe(false);
  });

  it('rejects truncated or structurally invalid alignment_tokenizer JSON files during short-circuit certification', () => {
    const dir = makeTempDir();
    mkdirSync(join(dir, 'alignment_tokenizer'), { recursive: true });
    writeFileSync(
      join(dir, 'config.json'),
      JSON.stringify({ model_type: 'cohere_asr_v2', alignment_head_config: { vocab_size: 14965 } }),
    );
    const markerFiles = [
      'config.json',
      'alignment_tokenizer/tokenizer.json',
      'alignment_tokenizer/tokenizer_config.json',
    ];

    // Valid files -> certified
    writeFileSync(
      join(dir, 'alignment_tokenizer/tokenizer.json'),
      JSON.stringify({ model: { type: 'BPE', vocab: { '<unk>': 0 }, merges: [] } }),
    );
    writeFileSync(
      join(dir, 'alignment_tokenizer/tokenizer_config.json'),
      JSON.stringify({ tokenizer_class: 'PreTrainedTokenizerFast' }),
    );
    expect(isValidAlignmentTokenizerJson(dir, 'alignment_tokenizer/tokenizer.json')).toBe(true);
    expect(hasCertifiedLocalAlignmentTokenizer(dir, markerFiles)).toBe(true);

    // Truncated (non-empty!) tokenizer.json -> NOT certified (triggers repair)
    writeFileSync(join(dir, 'alignment_tokenizer/tokenizer.json'), '{"model": {"type": "BP');
    expect(isValidAlignmentTokenizerJson(dir, 'alignment_tokenizer/tokenizer.json')).toBe(false);
    expect(hasCertifiedLocalAlignmentTokenizer(dir, markerFiles)).toBe(false);

    // Valid JSON object missing `model` or incomplete `model` (missing vocab/merges) -> NOT certified
    writeFileSync(join(dir, 'alignment_tokenizer/tokenizer.json'), '{}');
    expect(isValidAlignmentTokenizerJson(dir, 'alignment_tokenizer/tokenizer.json')).toBe(false);
    expect(hasCertifiedLocalAlignmentTokenizer(dir, markerFiles)).toBe(false);

    writeFileSync(join(dir, 'alignment_tokenizer/tokenizer.json'), JSON.stringify({ model: {} }));
    expect(isValidAlignmentTokenizerJson(dir, 'alignment_tokenizer/tokenizer.json')).toBe(false);
    expect(hasCertifiedLocalAlignmentTokenizer(dir, markerFiles)).toBe(false);

    writeFileSync(
      join(dir, 'alignment_tokenizer/tokenizer.json'),
      JSON.stringify({ model: { type: 'BPE', vocab: {} } }),
    );
    expect(isValidAlignmentTokenizerJson(dir, 'alignment_tokenizer/tokenizer.json')).toBe(false);
    expect(hasCertifiedLocalAlignmentTokenizer(dir, markerFiles)).toBe(false);

    // Restored tokenizer.json but truncated tokenizer_config.json -> NOT certified
    writeFileSync(
      join(dir, 'alignment_tokenizer/tokenizer.json'),
      JSON.stringify({ model: { type: 'BPE', vocab: { '<unk>': 0 }, merges: [] } }),
    );
    writeFileSync(join(dir, 'alignment_tokenizer/tokenizer_config.json'), '{"broken":');
    expect(hasCertifiedLocalAlignmentTokenizer(dir, markerFiles)).toBe(false);

    // Non-Cohere model -> does not require alignment_tokenizer
    writeFileSync(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen3_asr' }));
    expect(hasCertifiedLocalAlignmentTokenizer(dir, ['config.json'])).toBe(true);
  });
});
