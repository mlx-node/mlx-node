import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { isDefaultModelDownloadPath, isModelAlreadyDownloaded } from '../src/commands/download-model-helpers.js';

const tempDirs: string[] = [];
function makeTempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'fish-dl-helpers-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

describe('Fish Audio download helper selection and completeness', () => {
  it('selects codec.pth and mel_calibration.json at repo root by default', () => {
    expect(isDefaultModelDownloadPath('codec.pth', new Set())).toBe(true);
    expect(isDefaultModelDownloadPath('codec.safetensors', new Set())).toBe(true);
    expect(isDefaultModelDownloadPath('mel_calibration.json', new Set())).toBe(true);
    // Rejects nested .pth and unrelated .pth files
    expect(isDefaultModelDownloadPath('nested/codec.pth', new Set())).toBe(false);
    expect(isDefaultModelDownloadPath('other.pth', new Set())).toBe(false);
  });

  it('requires codec.pth or codec.safetensors for fish_qwen3_omni completeness', () => {
    const dir = makeTempDir();
    writeFileSync(join(dir, 'config.json'), JSON.stringify({ model_type: 'fish_qwen3_omni' }));
    writeFileSync(join(dir, 'model.safetensors'), '');

    expect(isModelAlreadyDownloaded(dir, ['config.json', 'model.safetensors'])).toBe(false);

    writeFileSync(join(dir, 'codec.pth'), '');
    expect(isModelAlreadyDownloaded(dir, ['config.json', 'model.safetensors', 'codec.pth'])).toBe(true);
    expect(isModelAlreadyDownloaded(dir, ['config.json', 'model.safetensors', 'codec.safetensors'])).toBe(true);
  });
});
