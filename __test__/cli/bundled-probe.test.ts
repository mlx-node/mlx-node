import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { compareReleaseTags, findBundledAppBinary } from '@mlx-node/agent/binary';
import { describe, expect, it } from 'vitest';

describe('findBundledAppBinary', () => {
  it('finds Contents/Resources/native/mlx-agent from inside the bundled app', () => {
    const root = mkdtempSync(join(tmpdir(), 'bundled-'));
    try {
      const deep = join(root, 'Contents/Resources/app/node_modules/@mlx-node/cli/dist/commands/agent');
      mkdirSync(deep, { recursive: true });
      const bin = join(root, 'Contents/Resources/native/mlx-agent');
      mkdirSync(join(root, 'Contents/Resources/native'), { recursive: true });
      writeFileSync(bin, 'x');
      expect(findBundledAppBinary(join(deep, 'grok-build.js'))).toBe(bin);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('finds resources/native/mlx-agent from inside an Electron Linux app', () => {
    const root = mkdtempSync(join(tmpdir(), 'bundled-linux-'));
    try {
      const deep = join(root, 'opt/Portato/resources/app/node_modules/@mlx-node/agent/dist');
      mkdirSync(deep, { recursive: true });
      const start = join(deep, 'binary.js');
      expect(findBundledAppBinary(start)).toBeUndefined();
      const bin = join(root, 'opt/Portato/resources/native/mlx-agent');
      mkdirSync(join(root, 'opt/Portato/resources/native'), { recursive: true });
      writeFileSync(bin, 'x');
      expect(findBundledAppBinary(start)).toBe(bin);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('returns undefined outside a bundle', () => {
    expect(findBundledAppBinary('/tmp/somewhere/grok-build.js')).toBeUndefined();
  });
});

describe('compareReleaseTags', () => {
  it('orders semver triplets', () => {
    expect(compareReleaseTags('mlx-agent-v0.1.0', 'mlx-agent-v0.2.0')).toBeLessThan(0);
    expect(compareReleaseTags('mlx-agent-v0.2.0', 'mlx-agent-v0.2.0')).toBe(0);
    expect(compareReleaseTags('mlx-agent-v1.0.0', 'mlx-agent-v0.9.9')).toBeGreaterThan(0);
  });

  it('sorts malformed tags below valid ones', () => {
    expect(compareReleaseTags('garbage', 'mlx-agent-v0.0.1')).toBeLessThan(0);
  });
});
