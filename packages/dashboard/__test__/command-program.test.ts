import { describe, expect, it } from 'vite-plus/test';

import { BRAND_PATHS } from '../ui/src/components/arc-x/brand-mark/brand-paths.js';
import { commandProgram, programBrand } from '../ui/src/lib/command-program.js';

describe('command-program brand resolution', () => {
  it('resolves node and nodejs commands to the nodejs brand across platforms', () => {
    expect(commandProgram('node script.mjs')).toBe('node');
    expect(programBrand('node')).toBe('nodejs');
    expect(programBrand('nodejs')).toBe('nodejs');
    expect(programBrand(commandProgram('node "C:\\Users\\dev\\script.js"')!)).toBe('nodejs');
    expect(programBrand(commandProgram('/usr/local/bin/node -v')!)).toBe('nodejs');
    expect(programBrand(commandProgram('"C:\\Program Files\\nodejs\\node.exe" -v')!)).toBe('nodejs');
    expect(programBrand('NODE.EXE')).toBe('nodejs');
    expect(BRAND_PATHS.nodejs.viewBox).toBe('0 0 24 24');
    expect(BRAND_PATHS.nodejs.fill).toBe('#5FA04E');
    expect(BRAND_PATHS.nodejs.d.length).toBeGreaterThan(0);
  });

  it('strips Windows executable extensions and paths for supported brands', () => {
    expect(programBrand(commandProgram('git.exe status')!)).toBe('git');
    expect(programBrand(commandProgram('"C:\\Program Files\\Git\\bin\\git.exe" status')!)).toBe('git');
    expect(programBrand(commandProgram('npm.cmd test')!)).toBe('npm');
    expect(programBrand(commandProgram('python3.exe -m pytest')!)).toBe('python');
    expect(programBrand('.exe')).toBeNull();
  });
});
