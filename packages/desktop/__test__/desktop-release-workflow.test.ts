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

const GOOGLE_SECRETS = ['PORTATO_GOOGLE_CLIENT_ID', 'PORTATO_GOOGLE_CLIENT_SECRET'] as const;

/** The text of one step of a job: from its `- name: <name>` line to the next step. */
function stepBlock(job: string, name: string): string {
  const lines = job.split('\n');
  const start = lines.indexOf(`      - name: ${name}`);
  if (start === -1) throw new Error(`no step ${name}`);
  let end = start + 1;
  while (end < lines.length && !lines[end]!.startsWith('      - ')) end += 1;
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
    for (const use of secrets) {
      const gmail = GOOGLE_SECRETS.some((secret) => use.startsWith(`${secret} }}`));
      expect(use.startsWith('GITHUB_TOKEN') || (name === 'linux' && gmail)).toBe(true);
    }
  });

  it('hands the Gmail client secrets to the three package steps and to nothing else', () => {
    const steps = [
      ['windows', 'Package the Windows ARM64 app'],
      ['macos', 'Package and sign'],
      ['linux', 'Package Linux ARM64 (.deb)'],
    ] as const;
    for (const [job, step] of steps) {
      const text = stepBlock(jobBlock(job), step);
      for (const name of GOOGLE_SECRETS) expect(text).toContain(`${name}: \${{ secrets.${name} }}`);
    }
    const uses = WORKFLOW.split('\n').filter((line) => GOOGLE_SECRETS.some((name) => line.includes(`secrets.${name}`)));
    expect(uses).toHaveLength(steps.length * GOOGLE_SECRETS.length);
    const ci = readFileSync(join(import.meta.dirname, '..', '..', '..', '.github', 'workflows', 'ci.yml'), 'utf8');
    for (const name of GOOGLE_SECRETS) expect(ci).not.toContain(name);
  });
});
