import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';

import {
  APP_EXE,
  APP_ID,
  APP_NAME,
  collectInstallManifest,
  escapeNsisString,
  expectedInstallerName,
  NSIS_MANIFEST_FILENAME,
  NSIS_MANIFEST_HEADER,
  NSIS_MIN_WINDOWS_BUILD,
  NSIS_RUN_VALUE_NAME,
  NSIS_UNINSTALL_REG_KEY,
  nsisVersionQuad,
  renderInstallManifestBuffer,
  renderNsisScript,
} from './nsis.mjs';

describe('LegatoWinRelease NSIS helpers', () => {
  it('converts semver strings into 4-part PE version quads', () => {
    assert.equal(nsisVersionQuad('0.1.0'), '0.1.0.0');
    assert.equal(nsisVersionQuad('1.2.3-beta.1'), '1.2.3.0');
    assert.throws(() => nsisVersionQuad('0.1'), /Invalid semver/);
    assert.throws(() => nsisVersionQuad('70000.0.0'), /out of range/);
  });

  it('builds canonical installer filenames for x64 and arm64', () => {
    assert.equal(expectedInstallerName('0.1.0', 'x64'), 'Legato-0.1.0-win-x64-setup.exe');
    assert.equal(expectedInstallerName('0.2.0-rc.1', 'arm64'), 'Legato-0.2.0-rc.1-win-arm64-setup.exe');
    assert.throws(() => expectedInstallerName('0.1.0', 'ia32'), /Invalid Windows architecture/);
  });

  it('escapes NSIS special characters and rejects control chars', () => {
    assert.equal(escapeNsisString('C:\\Path\\$App\\"Name"'), 'C:\\Path\\$$App\\$\\"Name$\\"');
    assert.throws(() => escapeNsisString('bad\nline'), /control character/);
  });

  it('collects and renders UTF-16LE install manifests with deepest-first directories', () => {
    const dir = mkdtempSync(join(tmpdir(), 'legato-manifest-'));
    try {
      mkdirSync(join(dir, 'Assets', 'Fonts'), { recursive: true });
      writeFileSync(join(dir, 'Legato.exe'), 'exe');
      writeFileSync(join(dir, 'Assets', 'AppIcon.ico'), 'ico');
      writeFileSync(join(dir, 'Assets', 'Fonts', 'Inter.ttf'), 'font');

      const entries = collectInstallManifest(dir);
      assert.deepEqual(entries.files, ['Assets\\AppIcon.ico', 'Assets\\Fonts\\Inter.ttf', 'Legato.exe']);
      assert.deepEqual(entries.dirs, ['Assets\\Fonts', 'Assets']);

      const text = renderInstallManifestBuffer(entries).toString('utf16le');
      assert.equal(
        text,
        [
          NSIS_MANIFEST_HEADER,
          'F:Assets\\AppIcon.ico',
          'F:Assets\\Fonts\\Inter.ttf',
          'F:Legato.exe',
          'D:Assets\\Fonts',
          'D:Assets',
          '',
        ].join('\r\n'),
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('renders Pass 1 uninstaller generator script', () => {
    const script = renderNsisScript({
      version: '0.1.0',
      arch: 'x64',
      appPath: 'C:\\stage\\app',
      iconPath: 'C:\\stage\\AppIcon.ico',
      outFile: 'C:\\stage\\make-uninstaller.exe',
      estimatedSizeKiB: 102400,
      mode: { kind: 'build-uninstaller', uninstallerOutFile: 'C:\\stage\\Uninstall.exe' },
    });

    assert.match(script, /WriteUninstaller "C:\\stage\\Uninstall\.exe"/);
    assert.match(script, /Section "Uninstall"/);
    assert.match(script, new RegExp(`DeleteRegValue HKCU "\\$\\{RUN_KEY\\}" "\\$\\{RUN_VALUE_NAME\\}"`));
    assert.match(script, new RegExp(`!define RUN_VALUE_NAME "${NSIS_RUN_VALUE_NAME}"`));
    assert.doesNotMatch(script, /AssertSafeInstallDir/);
  });

  it('renders Pass 2 signed x64 installer script with x64 arch guard and build 22621 check', () => {
    const script = renderNsisScript({
      version: '0.1.0',
      arch: 'x64',
      appPath: 'C:\\stage\\app',
      iconPath: 'C:\\stage\\AppIcon.ico',
      outFile: 'C:\\out\\Legato-0.1.0-win-x64-setup.exe',
      estimatedSizeKiB: 102400,
      mode: {
        kind: 'installer',
        signedUninstallerPath: 'C:\\stage\\Uninstall.exe',
        manifestPath: `C:\\stage\\${NSIS_MANIFEST_FILENAME}`,
      },
    });

    assert.match(script, /\$\{IfNot\} \$\{RunningX64\}/);
    assert.doesNotMatch(script, /\$\{IsNativeARM64\}/);
    assert.match(script, new RegExp(`IntCmp \\$0 ${NSIS_MIN_WINDOWS_BUILD} build_ok build_too_old build_ok`));
    assert.match(script, new RegExp(`!define APP_NAME "${APP_NAME}"`));
    assert.match(script, new RegExp(`!define APP_EXE "${APP_EXE}"`));
    assert.match(script, new RegExp(`!define APP_ID "${APP_ID}"`));
    assert.match(script, /VIAddVersionKey "LegalCopyright" "Copyright \(c\) \$\{APP_PUBLISHER\}"/);
    assert.match(script, new RegExp(`!define UNINSTALL_KEY "${NSIS_UNINSTALL_REG_KEY.replace(/\\/g, '\\\\')}"`));
    assert.match(script, /File "\/oname=\$INSTDIR\\Uninstall\.exe" "C:\\stage\\Uninstall\.exe"/);
    assert.doesNotMatch(script, /Section "Uninstall"/);
    assert.doesNotMatch(script, /Delete "\$INSTDIR\\\$\{MANIFEST_FILE\}"/);
  });

  it('renders Pass 2 arm64 installer script with native ARM64 arch guard', () => {
    const script = renderNsisScript({
      version: '0.1.0',
      arch: 'arm64',
      appPath: 'C:\\stage\\app',
      iconPath: 'C:\\stage\\AppIcon.ico',
      outFile: 'C:\\out\\Legato-0.1.0-win-arm64-setup.exe',
      estimatedSizeKiB: 102400,
      mode: {
        kind: 'installer',
        signedUninstallerPath: null,
        manifestPath: `C:\\stage\\${NSIS_MANIFEST_FILENAME}`,
      },
    });

    assert.match(script, /\$\{IfNot\} \$\{IsNativeARM64\}/);
    assert.match(script, /WriteUninstaller "\$INSTDIR\\Uninstall\.exe"/);
    assert.match(script, /Section "Uninstall"/);
    assert.match(script, /Delete "\$INSTDIR\\\$\{MANIFEST_FILE\}"/);
  });
});
