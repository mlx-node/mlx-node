import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { GENUI_ADDON_FILES } from '../scripts/app-layout.js';
import {
  DEFAULT_MSIX_IDENTITY,
  MICROSOFT_STORE_PACKAGE_FAMILY_NAME,
  MICROSOFT_STORE_PRODUCT_ID,
} from '../scripts/windows-msix.js';
import { WINDOWS_ADDON } from '../scripts/windows-payload.js';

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
const CLOUDFLARE_SECRETS = ['PORTATO_CLOUDFLARE_CLIENT_ID'] as const;
/** The three package steps, the only steps that get the OAuth client values. */
const PACKAGE_STEPS = [
  ['windows', 'Package the Windows ARM64 app'],
  ['macos', 'Package and sign'],
  ['linux', 'Package Linux ARM64 (.deb)'],
] as const;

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

  it('fetches the agent before it packages each platform', () => {
    for (const [job, step] of PACKAGE_STEPS) {
      const block = jobBlock(job);
      expect(stepBlock(block, 'Fetch prebuilt mlx-agent')).toContain(
        'run: yarn oxnode packages/desktop/scripts/fetch-agent.ts',
      );
      expect(block.indexOf('- name: Fetch prebuilt mlx-agent')).toBeLessThan(block.indexOf(`- name: ${step}`));
    }
  });

  it.each(['linux', 'linux-smoke'])('keeps %s free of the release environment and its secrets', (name) => {
    const block = jobBlock(name);
    expect(needsOf(name)).not.toContain('windows');
    expect(needsOf(name)).not.toContain('macos');
    expect(block).not.toContain('environment:');
    const secrets = block.split('secrets.').slice(1);
    for (const use of secrets) {
      const client = [...GOOGLE_SECRETS, ...CLOUDFLARE_SECRETS].some((secret) => use.startsWith(`${secret} }}`));
      expect(use.startsWith('GITHUB_TOKEN') || (name === 'linux' && client)).toBe(true);
    }
  });

  it.each([
    ['Gmail', GOOGLE_SECRETS],
    ['Cloudflare', CLOUDFLARE_SECRETS],
  ] as const)(
    'hands the %s client secrets to the three package steps and to nothing else',
    (_, secrets: readonly string[]) => {
      for (const [job, step] of PACKAGE_STEPS) {
        const text = stepBlock(jobBlock(job), step);
        for (const name of secrets) expect(text).toContain(`${name}: \${{ secrets.${name} }}`);
      }
      const uses = WORKFLOW.split('\n').filter((line) => secrets.some((name) => line.includes(`secrets.${name}`)));
      expect(uses).toHaveLength(PACKAGE_STEPS.length * secrets.length);
      const ci = readFileSync(join(import.meta.dirname, '..', '..', '..', '.github', 'workflows', 'ci.yml'), 'utf8');
      for (const name of secrets) expect(ci).not.toContain(name);
    },
  );

  it('reuses kept signatures before it collects the files to sign, and keeps them only after the check', () => {
    const windows = jobBlock('windows');
    const order = [
      'Check the Windows signing secrets',
      'Reuse signed binaries of an earlier run',
      'Collect the Windows binaries to sign',
      'Sign the Windows binaries (SSL.com eSigner)',
      'Install and verify the signed Windows binaries',
      'Select the signed binaries to keep',
      'Keep the signed binaries for the next release',
      'Package Windows ARM64 (NSIS installer + MSIX)',
    ].map((name) => windows.indexOf(`- name: ${name}\n`));
    expect(order).not.toContain(-1);
    expect(order).toEqual([...order].sort((a, b) => a - b));

    const reuse = stepBlock(windows, 'Reuse signed binaries of an earlier run');
    expect(reuse).toContain('verify /pa /tw /v');
    expect(reuse).toContain("RevocationMode = 'Online'");
    expect(reuse).toContain('packages/desktop/scripts/reuse-signed.ts');
    expect(reuse).not.toContain('secrets.');
  });

  it('never keeps the binaries that every build makes anew', () => {
    const select = stepBlock(jobBlock('windows'), 'Select the signed binaries to keep');
    for (const name of ['Portato.exe', WINDOWS_ADDON, GENUI_ADDON_FILES.win32]) expect(select).toContain(`'${name}'`);
  });

  it('is not triggered by pull requests', () => {
    expect(WORKFLOW).toContain("tags: ['v*']");
    expect(WORKFLOW).toContain('workflow_dispatch:');
    expect(WORKFLOW).not.toMatch(/^\s+pull_request:/m);
  });

  it('publishes the ARM64 MSIX to the Microsoft Store only after a stable GitHub Release', () => {
    const store = jobBlock('ms-store');
    expect(needsOf('ms-store')).toEqual(['windows', 'publish']);
    expect(store).toContain('runs-on: windows-latest');
    expect(store).toContain('environment: desktop-release');
    expect(store).toContain("github.repository == 'mlx-node/mlx-node'");
    expect(store).toContain('github.event.repository.fork == false');
    expect(store).toContain("needs.publish.outputs.published == 'true'");
    expect(store).toContain('inputs.dry_run != true');
    expect(store).toContain("!contains(needs.publish.outputs.version, '-')");
    expect(store).toContain("!contains(needs.publish.outputs.version, '+')");
    expect(store).toContain('mlx-node-desktop-windows-arm64-msix');
    expect(store).toContain('microsoft/microsoft-store-apppublisher@v1.4');
    expect(store).toContain('version: v0.4.5');
    expect(store).toContain(`--appId ${MICROSOFT_STORE_PRODUCT_ID}`);
    expect(store).toContain('--replacePackages');
    expect(store).toContain('--uploadTimeout 600');
    expect(store).toContain(DEFAULT_MSIX_IDENTITY.identityName);
    expect(store).toContain(DEFAULT_MSIX_IDENTITY.publisher);
    expect(store).toContain(MICROSOFT_STORE_PACKAGE_FAMILY_NAME);
    expect(store).toContain('verify-store-msix');
    expect(store).not.toContain('--noCommit');
    expect(jobBlock('windows')).toContain('windows_msix_name: ${{ steps.version.outputs.windows_msix_name }}');
  });

  it('hands Partner Center secrets only to the Microsoft Store submit step', () => {
    const names = [
      'PARTNER_CENTER_TENANT_ID',
      'PARTNER_CENTER_SELLER_ID',
      'PARTNER_CENTER_CLIENT_ID',
      'PARTNER_CENTER_CLIENT_SECRET',
    ] as const;
    const submit = stepBlock(jobBlock('ms-store'), 'Submit the MSIX to Partner Center');
    for (const name of names) {
      expect(submit).toContain(`${name}: \${{ secrets.${name} }}`);
    }
    const uses = WORKFLOW.split('\n').filter((line) => names.some((name) => line.includes(`secrets.${name}`)));
    expect(uses).toHaveLength(names.length);
    for (const job of ['windows', 'macos', 'linux', 'linux-smoke', 'publish', 'winget', 'r2']) {
      expect(jobBlock(job)).not.toContain('PARTNER_CENTER_');
    }
  });

  it('mirrors macOS DMG and Linux .deb installers to R2 only after a stable GitHub Release', () => {
    const r2 = jobBlock('r2');
    expect(needsOf('r2')).toEqual(['macos', 'linux', 'publish']);
    expect(r2).toContain('runs-on: ubuntu-latest');
    expect(r2).toContain('environment: desktop-release');
    expect(r2).not.toMatch(/^\s+concurrency:/m);
    expect(r2).toContain("github.repository == 'mlx-node/mlx-node'");
    expect(r2).toContain('github.event.repository.fork == false');
    expect(r2).toContain("needs.publish.outputs.published == 'true'");
    expect(r2).toContain('inputs.dry_run != true');
    expect(r2).toContain("!contains(needs.publish.outputs.version, '-')");
    expect(r2).toContain("!contains(needs.publish.outputs.version, '+')");

    expect(stepBlock(r2, 'Download the macOS DMG artifact')).toContain('name: mlx-node-desktop-dmg');
    expect(stepBlock(r2, 'Download the Linux ARM64 artifact')).toContain('name: mlx-node-desktop-linux-arm64');

    const verify = stepBlock(r2, 'Verify installer names and digests');
    expect(verify).toContain('Portato-${VERSION}-arm64.dmg');
    expect(verify).toContain('Portato-${VERSION}-linux-arm64.deb');
    expect(verify).toContain('sha256sum');
    expect(verify).toContain('stat -c%s');

    const upload = stepBlock(r2, 'Upload installers and latest pointer to R2');
    expect(upload).toContain('R2_BUCKET: mlx-agent-releases');
    expect(upload).toContain('R2_PREFIX: portato');
    expect(upload).toContain('application/x-apple-diskimage');
    expect(upload).toContain('application/vnd.debian.binary-package');
    expect(upload).toContain('aws s3api head-object');
    expect(upload).toContain('--query ContentLength');
    expect(upload).toContain('aws s3api get-object');
    expect(upload).toContain('aws s3api put-object');
    expect(upload).toContain('--if-match "$EXISTING_ETAG"');
    expect(upload).toContain("--if-none-match '*'");
    expect(upload).toContain('PreconditionFailed');

    const verifySizeCall = upload.indexOf('verify_remote_size "$DEB_KEY" "$DEB_SIZE"');
    const latestUpload = upload.indexOf('aws s3api put-object');
    expect(verifySizeCall).toBeGreaterThan(-1);
    expect(latestUpload).toBeGreaterThan(verifySizeCall);

    for (const forbidden of [
      'win32-arm64',
      '.msix',
      'latest-mac.yml',
      'latest-linux-arm64.yml',
      '.blockmap',
      'darwin-arm64.zip',
      'mlx-node-desktop-windows',
      'mlx-node-desktop-update',
    ]) {
      expect(r2).not.toContain(forbidden);
    }
  });

  it('hands R2 secrets only to the R2 upload step', () => {
    const bindings = [
      ['AWS_ACCESS_KEY_ID', 'R2_ACCESS_KEY_ID'],
      ['AWS_SECRET_ACCESS_KEY', 'R2_SECRET_ACCESS_KEY'],
      ['R2_ENDPOINT', 'R2_ENDPOINT'],
    ] as const;
    const names = bindings.map(([, secret]) => secret);
    const r2 = jobBlock('r2');
    const upload = stepBlock(r2, 'Upload installers and latest pointer to R2');
    for (const [envVar, secret] of bindings) {
      expect(upload).toContain(`${envVar}: \${{ secrets.${secret} }}`);
    }
    const uses = WORKFLOW.split('\n').filter((line) => names.some((name) => line.includes(`secrets.${name}`)));
    expect(uses).toHaveLength(names.length);
    for (const step of [
      'Download the macOS DMG artifact',
      'Download the Linux ARM64 artifact',
      'Verify installer names and digests',
    ]) {
      const block = stepBlock(r2, step);
      for (const name of names) expect(block).not.toContain(name);
    }
    for (const job of ['windows', 'macos', 'linux', 'linux-smoke', 'publish', 'winget', 'ms-store']) {
      const block = jobBlock(job);
      for (const name of names) expect(block).not.toContain(name);
    }
    const ci = readFileSync(join(import.meta.dirname, '..', '..', '..', '.github', 'workflows', 'ci.yml'), 'utf8');
    for (const name of names) expect(ci).not.toContain(name);
  });
});
