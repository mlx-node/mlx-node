import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

const WORKFLOW = readFileSync(
  join(import.meta.dirname, '..', '..', '..', '.github', 'workflows', 'desktop-release.yml'),
  'utf8',
);

/** The text of one job: from its `  <name>:` line to the next job key at the same indent. */
function jobBlock(name: string): string {
  const lines = WORKFLOW.split('\n');
  const start = lines.indexOf(`  ${name}:`);
  if (start === -1) throw new Error(`no job ${name}`);
  let end = start + 1;
  while (end < lines.length) {
    const line = lines[end]!;
    const isJobKey = line.startsWith('  ') && !line.startsWith('   ') && line.trimEnd().endsWith(':');
    if (isJobKey) break;
    end += 1;
  }
  return lines.slice(start, end).join('\n');
}

/** The `needs:` of a job, as written on one line (`needs: x` or `needs: [x, y]`). */
function needsOf(name: string): string[] {
  const line = jobBlock(name)
    .split('\n')
    .find((entry) => entry.startsWith('    needs:'));
  if (line === undefined) return [];
  const value = line.slice('    needs:'.length).trim();
  const list = value.startsWith('[') && value.endsWith(']') ? value.slice(1, -1) : value;
  return list
    .split(',')
    .map((entry) => entry.trim())
    .filter((entry) => entry !== '');
}

describe('desktop-release.yml', () => {
  it('never turns off the Chromium sandbox', () => {
    expect(WORKFLOW).not.toContain('--no-sandbox');
  });

  it('publishes only after the Linux package is built and passes its install smoke', () => {
    expect(needsOf('publish')).toEqual(['windows', 'macos', 'linux', 'linux-smoke']);
    expect(needsOf('linux-smoke')).toEqual(['linux']);
    expect(jobBlock('publish')).toContain('--linux-deb "$LINUX_DEB" --linux-manifest "$LINUX_MANIFEST"');
  });

  it.each(['linux', 'linux-smoke'])('keeps %s free of the release environment and its secrets', (name) => {
    const block = jobBlock(name);
    expect(needsOf(name)).not.toContain('windows');
    expect(needsOf(name)).not.toContain('macos');
    expect(block).not.toContain('environment:');
    const secrets = block.split('secrets.').slice(1);
    for (const use of secrets) expect(use.startsWith('GITHUB_TOKEN')).toBe(true);
  });
});
