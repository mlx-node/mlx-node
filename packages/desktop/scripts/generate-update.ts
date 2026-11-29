/**
 * Create electron-updater metadata from the final artifact.
 *
 *   generate-update.ts --app <app> --zip <zip> [--staging-percentage <0-100>]   macOS: latest-mac.yml + blockmap
 *   generate-update.ts --deb <deb> [--staging-percentage <0-100>]               Linux: latest-linux-arm64.yml
 *
 * The Linux version comes from the `.deb` file name, which `check-release.ts verify-linux` has already tied to the
 * package's control field and the packaged app.
 */
import { execFileSync } from 'node:child_process';
import { appendFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';

import { versionFromLinuxDebPath } from './release-version.js';
import { createLinuxUpdateManifest, createUpdateArtifacts } from './update-artifacts.js';

const USAGE = 'usage: generate-update.ts --app <app> --zip <zip> | --deb <deb> [--staging-percentage <0-100>]';

const { values } = parseArgs({
  options: {
    app: { type: 'string' },
    zip: { type: 'string' },
    deb: { type: 'string' },
    'staging-percentage': { type: 'string', default: '100' },
  },
});
if (values.deb !== undefined) {
  if (values.app !== undefined || values.zip !== undefined) throw new Error(USAGE);
  const version = versionFromLinuxDebPath(values.deb);
  if (version === null) throw new Error(`${values.deb} is not named Portato-<version>-linux-arm64.deb`);
  const { manifestPath } = await createLinuxUpdateManifest({
    debPath: values.deb,
    version,
    stagingPercentage: Number(values['staging-percentage']),
  });
  if (process.env.GITHUB_OUTPUT) appendFileSync(process.env.GITHUB_OUTPUT, `manifest=${manifestPath}\n`);
  console.log(`Created ${manifestPath}`);
  process.exit(0);
}
if (!values.app || !values.zip) {
  throw new Error(USAGE);
}
const readPlist = (key: string): string =>
  execFileSync('plutil', ['-extract', key, 'raw', '-o', '-', join(values.app!, 'Contents', 'Info.plist')], {
    encoding: 'utf-8',
  }).trim();
const result = await createUpdateArtifacts({
  zipPath: values.zip,
  version: readPlist('CFBundleShortVersionString'),
  minimumSystemVersion: readPlist('LSMinimumSystemVersion'),
  stagingPercentage: Number(values['staging-percentage']),
});
if (process.env.GITHUB_OUTPUT) {
  appendFileSync(process.env.GITHUB_OUTPUT, `manifest=${result.manifestPath}\nblockmap=${result.blockmapPath}\n`);
}
console.log(`Created ${result.manifestPath} and ${result.blockmapPath}`);
