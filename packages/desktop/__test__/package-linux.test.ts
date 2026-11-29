import { describe, expect, it } from 'vite-plus/test';

import { parsePackageLinuxArgs } from '../scripts/package-linux.js';
import { PayloadError } from '../scripts/payload.js';
import { ReleaseVersionError } from '../scripts/release-version.js';

describe('parsePackageLinuxArgs', () => {
  it('falls back to the manifest version for a local build', () => {
    expect(parsePackageLinuxArgs([], '0.0.25')).toEqual({
      appVersion: '0.0.25',
      release: false,
      driverLibraryDir: undefined,
    });
  });

  it('parses the release form the workflow passes', () => {
    expect(
      parsePackageLinuxArgs(
        ['--app-version', '0.0.26-rc.1', '--release', '--driver-lib-dir', '/tmp/cuda-driver-stub'],
        '0.0.25',
      ),
    ).toEqual({ appVersion: '0.0.26-rc.1', release: true, driverLibraryDir: '/tmp/cuda-driver-stub' });
    expect(parsePackageLinuxArgs(['--app-version=0.0.26', '--driver-lib-dir=/stub'], '0.0.25')).toEqual({
      appVersion: '0.0.26',
      release: false,
      driverLibraryDir: '/stub',
    });
  });

  it.each([
    [['--app-version'], /--app-version needs a semver value/],
    [['--app-version', '--release'], /--app-version needs a semver value/],
    [['--driver-lib-dir'], /--driver-lib-dir needs a directory/],
    [['--driver-lib-dir='], /--driver-lib-dir needs a directory/],
    [['--sign'], /Unknown argument: --sign/],
  ])('rejects %j', (argv, message) => {
    expect(() => parsePackageLinuxArgs(argv, '0.0.25')).toThrow(PayloadError);
    expect(() => parsePackageLinuxArgs(argv, '0.0.25')).toThrow(message);
  });

  it('rejects a version that is not semver', () => {
    expect(() => parsePackageLinuxArgs(['--app-version', 'v0.0.26'], '0.0.25')).toThrow(ReleaseVersionError);
    expect(() => parsePackageLinuxArgs([], 'nightly')).toThrow(ReleaseVersionError);
  });
});
