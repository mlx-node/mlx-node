import { spawnSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { delimiter, dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { PayloadError } from '../scripts/payload.js';
import { ReleaseVersionError } from '../scripts/release-version.js';
import {
  collectInstallManifest,
  computeDirSizeKiB,
  escapeNsisString,
  findMakensis,
  LEGACY_WINDOWS_EXECUTABLE_NAME,
  NSIS_AUMID_REG_KEY,
  NSIS_MANIFEST_FILENAME,
  NSIS_MANIFEST_HEADER,
  NSIS_MAX_INSTALLER_BYTES,
  NSIS_MAX_STRLEN,
  NSIS_MIN_WINDOWS_BUILD,
  NSIS_UNINSTALL_REG_KEY,
  nsisVersionQuad,
  PS_CHECK_OTHER_STANDALONE_SCRIPT,
  PS_CHECK_RUNNING_SCRIPT,
  PS_KILL_RUNNING_SCRIPT,
  renderInstallManifestBuffer,
  renderNsisScript,
  verifyWindowsInstaller,
} from '../scripts/windows-nsis.js';

const NSIS_MAGIC = Buffer.from([
  0xef, 0xbe, 0xad, 0xde, 0x4e, 0x75, 0x6c, 0x6c, 0x73, 0x6f, 0x66, 0x74, 0x49, 0x6e, 0x73, 0x74,
]);

describe('NSIS version quad and string escaping', () => {
  it('maps semver (including prereleases) to 4-part uint16 Windows version quads', () => {
    expect(nsisVersionQuad('0.0.25')).toBe('0.0.25.0');
    expect(nsisVersionQuad('0.0.25-rc.1')).toBe('0.0.25.0');
    expect(nsisVersionQuad('1.2.3+build.9')).toBe('1.2.3.0');
    expect(nsisVersionQuad('65535.65535.65535')).toBe('65535.65535.65535.0');
  });

  it('rejects invalid semver or components over uint16 max', () => {
    expect(() => nsisVersionQuad('nightly')).toThrow(ReleaseVersionError);
    expect(() => nsisVersionQuad('65536.0.0')).toThrow(ReleaseVersionError);
    expect(() => nsisVersionQuad('0.70000.0')).toThrow(ReleaseVersionError);
  });

  it('escapes NSIS $ and quote characters and rejects control chars', () => {
    expect(escapeNsisString('C:\\a\\$dir\\"q"')).toBe('C:\\a\\$$dir\\$\\"q$\\"');
    expect(() => escapeNsisString('line1\nline2')).toThrow(PayloadError);
    expect(() => escapeNsisString('bad\0null')).toThrow(PayloadError);
  });
});

describe('renderNsisScript', () => {
  const base = {
    version: '0.0.25',
    appPath: 'C:\\build\\Portato-win32-arm64',
    iconPath: 'C:\\repo\\packages\\desktop\\build\\icon.ico',
    outFile: 'C:\\build\\Portato-0.0.25-win32-arm64-setup.exe',
    estimatedSizeKiB: 2_500_000,
  };

  function assertNsExecArgsFitNsisStringLimit(script: string): void {
    const matches = [...script.matchAll(/nsExec::Exec\s+'([^']+)'/g)];
    expect(matches.length).toBeGreaterThan(0);
    for (const match of matches) {
      // Simulate expanded runtime length with a generous 64-char $SYSDIR path.
      const expanded = match[1]!.replaceAll('$SYSDIR', 'C:\\Windows\\System32'.padEnd(64, 'x'));
      expect(expanded.length).toBeLessThan(NSIS_MAX_STRLEN - 100);
    }
  }

  it('renders Pass 1 uninstaller generator with validated manifest cleanup, ownership check, and no recursive RMDir', () => {
    const script = renderNsisScript({
      ...base,
      outFile: 'C:\\stage\\uninst-gen.exe',
      mode: { kind: 'build-uninstaller', uninstallerOutFile: 'C:\\out\\.nsis-uninst\\Uninstall.exe' },
    });

    assertNsExecArgsFitNsisStringLimit(script);
    expect(script).toContain('SilentInstall silent');
    expect(script).toContain('WriteUninstaller "C:\\out\\.nsis-uninst\\Uninstall.exe"');
    expect(script).toContain('VIAddVersionKey "OriginalFilename" "Uninstall.exe"');
    expect(script).toContain('!define MUI_ICON "C:\\repo\\packages\\desktop\\build\\icon.ico"');
    expect(script).toContain('!define MUI_UNICON "C:\\repo\\packages\\desktop\\build\\icon.ico"');
    expect(script).toContain('${UnStrStr}');
    expect(script).not.toContain('${StrStr}');
    expect(script).toContain('Section "Uninstall"');
    expect(script).toContain('!insertmacro StopRunningApp uninstall');
    expect(script).not.toContain('StopOtherStandaloneApp');
    expect(script).not.toContain('LEGACY_APP_EXE');
    expect(script).not.toContain(LEGACY_WINDOWS_EXECUTABLE_NAME);
    expect(script).toContain(`$3 != "${NSIS_MANIFEST_HEADER}"`);
    expect(script).toContain('${UnStrStr} $7 $5 ".."');
    expect(script).toContain('${UnStrStr} $7 $5 "*"');
    expect(script).toContain('ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"');
    expect(script).toContain('${If} $0 == "$INSTDIR"');
    expect(script).not.toContain('${If} $0 == ""');
    expect(script).toContain('Delete "$INSTDIR\\Uninstall.exe"');
    expect(script).toContain('RMDir "$INSTDIR"');
    expect(script).not.toContain('RMDir /r');
    expect(script).not.toContain('File /r');

    // Manifest cleanup must run BEFORE deleting shortcuts/ARP/Uninstall.exe so failures remain retryable.
    expect(script.indexOf('manifest_loop_uninstall:')).toBeLessThan(
      script.indexOf('DeleteRegKey HKCU "${UNINSTALL_KEY}"'),
    );
  });

  it('renders Pass 2 signed installer with build 26100 check, safe dir guard, compact path-scoped stop, shortcut AUMID, and manifest validation', () => {
    const script = renderNsisScript({
      ...base,
      mode: {
        kind: 'installer',
        signedUninstallerPath: 'C:\\out\\.nsis-uninst\\Uninstall.exe',
        manifestPath: 'C:\\stage\\.portato-manifest.txt',
      },
    });

    assertNsExecArgsFitNsisStringLimit(script);
    expect(script).toContain('Unicode True');
    expect(script).toContain('RequestExecutionLevel user');
    expect(script).toContain('SetCompressor /FINAL zlib');
    expect(script).toContain('!include "StrFunc.nsh"');
    expect(script).toContain('${StrStr}');
    expect(script).not.toContain('${UnStrStr}');
    expect(script).toContain('!include "Win\\COM.nsh"');
    expect(script).toContain('!include "Win\\Propkey.nsh"');
    expect(script).toContain('InstallDir "$LOCALAPPDATA\\Programs\\${APP_NAME}"');
    expect(script).toContain(`!define UNINSTALL_KEY "${NSIS_UNINSTALL_REG_KEY}"`);
    expect(NSIS_UNINSTALL_REG_KEY).toBe('Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Portato');
    expect(script).toContain(`!define AUMID_KEY "${NSIS_AUMID_REG_KEY}"`);
    expect(script).toContain(`!define MANIFEST_FILE "${NSIS_MANIFEST_FILENAME}"`);
    expect(script).toContain('${IfNot} ${IsNativeARM64}');
    expect(script).toContain(
      'ReadRegStr $0 HKLM "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion" "CurrentBuildNumber"',
    );
    expect(script).toContain(`IntCmp $0 ${NSIS_MIN_WINDOWS_BUILD} build_ok build_too_old build_ok`);
    expect(script).toContain('SetRegView 64');
    expect(script).toContain('VIAddVersionKey "OriginalFilename" "Portato-0.0.25-win32-arm64-setup.exe"');
    expect(script).toContain('!insertmacro AssertSafeInstallDir');
    expect(script).toContain('SetErrorLevel 3');
    expect(script).toContain('!insertmacro StopRunningApp install');
    expect(script).toContain('!define LEGACY_APP_EXE "mlx-node.exe"');
    expect(script).toContain('!macro StopOtherStandaloneApp');
    expect(script).toContain('!insertmacro StopOtherStandaloneApp');
    expect(script.indexOf('!insertmacro AssertSafeInstallDir')).toBeLessThan(
      script.indexOf('!insertmacro StopOtherStandaloneApp'),
    );
    expect(script.indexOf('!insertmacro StopOtherStandaloneApp')).toBeLessThan(
      script.indexOf('!insertmacro StopRunningApp install'),
    );
    expect(script.indexOf('!insertmacro StopRunningApp install')).toBeLessThan(
      script.indexOf('manifest_loop_install:'),
    );
    expect(script).toContain('${If} $0 == 42');
    expect(script).toContain('${ElseIf} $0 != 43');
    expect(script).toContain('GetFileAttributes');
    expect(script).toContain('${StrStr} $7 $5 ".."');
    expect(script).toContain('${StrStr} $7 $5 "*"');
    expect(script).toContain('${StrStr} $7 $5 "?"');
    expect(script).toContain('${StrStr} $7 $5 ":"');
    expect(script).toContain('IDOK stop_ok_${LABEL_TAG}');
    expect(script).toContain('stop_ok_${LABEL_TAG}:');
    expect(script).not.toContain('stop_other_ok');
    expect(script).not.toContain('__LINE__');

    // Verify StopOtherStandaloneApp is skipped completely in silent mode (/S) and
    // asks the user to quit external copies from the system tray and retry (never force-killing)
    // BEFORE StopRunningApp stops the $INSTDIR instance.
    const macroStart = script.indexOf('!macro StopOtherStandaloneApp');
    const macroEnd = script.indexOf('!macroend', macroStart);
    expect(macroStart).toBeGreaterThan(-1);
    expect(macroEnd).toBeGreaterThan(macroStart);
    const stopOtherMacro = script.slice(macroStart, macroEnd + '!macroend'.length);
    const stopOtherLines = stopOtherMacro.split('\r\n');
    expect(stopOtherLines[1]).toBe('  ${IfNot} ${Silent}');
    expect(stopOtherLines[stopOtherLines.length - 2]).toBe('  ${EndIf}');
    let depth = 0;
    for (let i = 1; i < stopOtherLines.length - 1; i++) {
      const trimmed = stopOtherLines[i]!.trim();
      if (trimmed.startsWith('${If}') || trimmed.startsWith('${IfNot}')) depth++;
      else if (trimmed === '${EndIf}') depth--;
      // Outer `${IfNot} ${Silent}` must remain open for the entire macro body.
      if (i < stopOtherLines.length - 2) expect(depth, stopOtherLines[i]).toBeGreaterThanOrEqual(1);
    }
    expect(depth).toBe(0);

    expect(stopOtherMacro).toContain('Kernel32::SetEnvironmentVariable(t "PI", t "$INSTDIR")');
    expect(stopOtherMacro).toContain(
      'Kernel32::SetEnvironmentVariable(t "PF", t "Name=\'${APP_EXE}\' OR Name=\'${LEGACY_APP_EXE}\'")',
    );
    expect(stopOtherMacro).toContain('Kernel32::SetEnvironmentVariable(t "PM", t "\\resources\\app\\package.json")');
    expect(stopOtherMacro).toContain('Another copy of ${APP_NAME} is currently running from a different folder');

    const checkOtherB64 = Buffer.from(PS_CHECK_OTHER_STANDALONE_SCRIPT, 'utf16le').toString('base64');
    const recheckLabel = stopOtherMacro.indexOf('stop_other_recheck:');
    const checkExec = stopOtherMacro.indexOf(checkOtherB64);
    const promptBox = stopOtherMacro.indexOf('MessageBox MB_RETRYCANCEL|MB_ICONEXCLAMATION');
    const promptTarget = stopOtherMacro.indexOf('IDRETRY stop_other_recheck');
    const abortAfterPrompt = stopOtherMacro.indexOf('\r\n      Abort\r\n', promptTarget);
    expect(recheckLabel).toBeGreaterThan(-1);
    expect(checkExec).toBeGreaterThan(recheckLabel);
    expect(promptBox).toBeGreaterThan(checkExec);
    expect(promptTarget).toBeGreaterThan(promptBox);
    expect(abortAfterPrompt).toBeGreaterThan(promptTarget);
    expect(stopOtherMacro).not.toContain('MB_YESNOCANCEL');
    expect(stopOtherMacro).not.toContain('stop_other_force');
    expect(stopOtherMacro.toLowerCase()).not.toContain('taskkill');
    const encodedInStopOther = [...stopOtherMacro.matchAll(/-Enc\s+([A-Za-z0-9+/=]+)/g)];
    expect(encodedInStopOther).toHaveLength(1);
    for (const match of encodedInStopOther) {
      const decoded = Buffer.from(match[1]!, 'base64').toString('utf16le');
      expect(decoded.toLowerCase()).not.toContain('taskkill');
    }
    expect(script).toContain('File /r "C:\\build\\Portato-win32-arm64\\*.*"');
    expect(script).toContain('File "/oname=$INSTDIR\\${MANIFEST_FILE}" "C:\\stage\\.portato-manifest.txt"');
    expect(script).toContain('File "/oname=$INSTDIR\\Uninstall.exe" "C:\\out\\.nsis-uninst\\Uninstall.exe"');
    expect(script).toContain('!insertmacro SetLnkAppUserModelId "$SMPROGRAMS\\${APP_NAME}.lnk"');
    expect(script).toContain('!insertmacro SetLnkAppUserModelId "$DESKTOP\\${APP_NAME}.lnk"');
    expect(script).toContain('${PKEY_AppUserModel_ID}');
    expect(script).toContain('WriteRegDWORD HKCU "${UNINSTALL_KEY}" "EstimatedSize" 2500000');
    expect(script).not.toContain('WriteUninstaller');
    expect(script).not.toContain('Section "Uninstall"');
    expect(script).not.toContain('MUI_UNICON');
    expect(script).not.toContain('RMDir /r');
    expect(script).not.toContain('Delete "$INSTDIR\\*.dll"');
    expect(script).not.toContain('taskkill.exe" /F /IM');

    // Verify embedded PowerShell commands scope termination strictly to $INSTDIR PIDs.
    expect(PS_CHECK_RUNNING_SCRIPT).toContain('$env:PI');
    expect(PS_CHECK_RUNNING_SCRIPT).toContain('StartsWith($d,5)');
    expect(PS_KILL_RUNNING_SCRIPT).toContain('/F /PID $_.ProcessId /T');
    expect(PS_KILL_RUNNING_SCRIPT).not.toContain('/IM');
    // Both scripts take their process names from $env:PF, so StopRunningApp must set it before the first check.
    const stopMacro = script.slice(script.indexOf('!macro StopRunningApp'));
    expect(stopMacro).toContain('t "PF", t "Name=\'${APP_EXE}\' OR Name=\'${AGENT_EXE}\'"');
    expect(stopMacro.indexOf('t "PF"')).toBeLessThan(
      stopMacro.indexOf(Buffer.from(PS_CHECK_RUNNING_SCRIPT, 'utf16le').toString('base64')),
    );
    expect(script).toContain('!define AGENT_EXE "mlx-agent.exe"');
    expect(PS_CHECK_RUNNING_SCRIPT).toContain('-f $env:PF|');
    expect(PS_KILL_RUNNING_SCRIPT).toContain('-f $env:PF|');

    // Verify install-only other-standalone detection scopes to the current Windows session,
    // excludes $INSTDIR and Microsoft Store WindowsApps copies, handles legacy mlx-node.exe +
    // Portato.exe via $env:PF, checks sibling manifest via [IO.File]::Exists (no Test-Path),
    // and never calls taskkill.
    expect(LEGACY_WINDOWS_EXECUTABLE_NAME).toBe('mlx-node.exe');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('(ps -id $PID).SI');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain("[IO.Path]::GetFullPath($env:PI).TrimEnd('\\')+'\\'");
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('SessionId=$s AND ($env:PF)');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('!$p.StartsWith($d,5)');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('-EA Stop');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain("-notlike '*\\WindowsApps\\*'");
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('[IO.File]::Exists((Split-Path $p)+$env:PM)');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).not.toContain('Test-Path');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT.toLowerCase()).not.toContain('taskkill');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('exit 42');
    expect(PS_CHECK_OTHER_STANDALONE_SCRIPT).toContain('exit 43');

    const codeLines = script
      .split(/\r?\n/)
      .filter((line) => !line.trim().startsWith(';'))
      .join('\n');
    expect(codeLines).not.toContain('$APPDATA\\mlx-node');
    expect(codeLines).not.toContain('.mlx-node');
  });

  it('renders single-pass unsigned installer with both StrStr and UnStrStr declarations', () => {
    const script = renderNsisScript({
      ...base,
      mode: {
        kind: 'installer',
        signedUninstallerPath: null,
        manifestPath: 'C:\\stage\\.portato-manifest.txt',
      },
    });

    assertNsExecArgsFitNsisStringLimit(script);
    expect(script).toContain('${StrStr}');
    expect(script).toContain('${UnStrStr}');
    expect(script).toContain('!define MUI_UNICON "C:\\repo\\packages\\desktop\\build\\icon.ico"');
    expect(script).toContain('WriteUninstaller "$INSTDIR\\Uninstall.exe"');
    expect(script).toContain('Section "Uninstall"');
    expect(script).toContain('manifest_loop_uninstall:');
    const uninstallSection = script.slice(script.indexOf('Section "Uninstall"'));
    const installSection = script.slice(script.indexOf('Section "Install"'), script.indexOf('Section "Uninstall"'));
    expect(installSection).toContain('!insertmacro StopOtherStandaloneApp');
    expect(uninstallSection).toContain('!insertmacro StopRunningApp uninstall');
    expect(uninstallSection).not.toContain('StopOtherStandaloneApp');
    expect(script).toContain('Delete "$SMPROGRAMS\\${APP_NAME}.lnk"');
    expect(script).toContain('Delete "$DESKTOP\\${APP_NAME}.lnk"');
    expect(script).toContain('DeleteRegKey HKCU "${AUMID_KEY}"');
    expect(script).toContain('DeleteRegKey HKCU "${UNINSTALL_KEY}"');
    expect(script).toContain('RMDir "$INSTDIR"');
    expect(script).not.toContain('RMDir /r');
  });

  const uninstallerModes = [
    { kind: 'build-uninstaller', uninstallerOutFile: 'C:\\out\\.nsis-uninst\\Uninstall.exe' },
    { kind: 'installer', signedUninstallerPath: null, manifestPath: 'C:\\stage\\.portato-manifest.txt' },
  ] as const;

  it('makes the uninstaller copy exit 1 when Uninstall.exe survives, because the /S launcher always exits 0', () => {
    for (const mode of uninstallerModes) {
      const lines = renderNsisScript({ ...base, mode }).split('\r\n');
      const del = lines.indexOf('  Delete "$INSTDIR\\Uninstall.exe"');
      expect(del).toBeGreaterThan(lines.indexOf('Section "Uninstall"'));
      expect(lines.slice(del, del + 5)).toEqual([
        '  Delete "$INSTDIR\\Uninstall.exe"',
        '  ${If} ${FileExists} "$INSTDIR\\Uninstall.exe"',
        '    SetErrorLevel 1',
        '  ${EndIf}',
        '  RMDir "$INSTDIR"',
      ]);
    }
  });

  it('never shows a MessageBox in silent mode unless it has an /SD default', () => {
    for (const mode of [
      ...uninstallerModes,
      { kind: 'installer', signedUninstallerPath: 'C:\\u\\Uninstall.exe', manifestPath: 'C:\\m.txt' },
    ] as const) {
      const lines = renderNsisScript({ ...base, mode }).split('\r\n');
      const boxes = lines.flatMap((line, i) => (line.trimStart().startsWith('MessageBox ') ? [i] : []));
      expect(boxes.length).toBeGreaterThan(0);
      for (const i of boxes) {
        expect({ line: lines[i], guard: lines[i - 1]!.trim() }).toEqual({
          line: lines[i],
          guard: '${IfNot} ${Silent}',
        });
      }
    }
  });

  it.skipIf(process.platform !== 'win32')(
    'executes the embedded StopOtherStandaloneApp PowerShell 5.1 command and verifies $INSTDIR exclusion (43) vs external match (42)',
    () => {
      const script = renderNsisScript({
        ...base,
        mode: {
          kind: 'installer',
          signedUninstallerPath: 'C:\\out\\.nsis-uninst\\Uninstall.exe',
          manifestPath: 'C:\\stage\\.portato-manifest.txt',
        },
      });
      const macroStart = script.indexOf('!macro StopOtherStandaloneApp');
      const macroEnd = script.indexOf('!macroend', macroStart);
      const stopOtherMacro = script.slice(macroStart, macroEnd);
      const encodedMatch = /-Enc\s+([A-Za-z0-9+/=]+)/.exec(stopOtherMacro);
      expect(encodedMatch).not.toBeNull();
      const b64 = encodedMatch![1]!;

      const systemRoot = process.env.SystemRoot ?? 'C:\\Windows';
      const psDir = join(systemRoot, 'System32', 'WindowsPowerShell', 'v1.0');
      const psExe = join(psDir, 'powershell.exe');
      const runCheck = (envOverrides: Record<string, string>): number | null => {
        const res = spawnSync(psExe, ['-NoP', '-NonI', '-EP', 'Bypass', '-Enc', b64], {
          env: { ...process.env, ...envOverrides },
          stdio: 'pipe',
          timeout: 15_000,
        });
        expect(res.error).toBeUndefined();
        return res.status;
      };

      // Running powershell.exe outside PI with an existing sibling file matches -> 42.
      expect(
        runCheck({
          PI: 'C:\\NonExistentPortatoInstDir',
          PF: "Name='powershell.exe' OR Name='mlx-node-nonexistent-test.exe'",
          PM: '\\powershell.exe',
        }),
      ).toBe(42);

      // Running powershell.exe inside PI (with or without trailing backslash) is excluded -> 43.
      expect(
        runCheck({
          PI: psDir,
          PF: "Name='powershell.exe' OR Name='mlx-node-nonexistent-test.exe'",
          PM: '\\powershell.exe',
        }),
      ).toBe(43);
      expect(
        runCheck({
          PI: `${psDir}\\`,
          PF: "Name='powershell.exe' OR Name='mlx-node-nonexistent-test.exe'",
          PM: '\\powershell.exe',
        }),
      ).toBe(43);

      // External process without the expected sibling manifest does not match -> 43.
      expect(
        runCheck({
          PI: 'C:\\NonExistentPortatoInstDir',
          PF: "Name='powershell.exe'",
          PM: '\\definitely-missing-package.json',
        }),
      ).toBe(43);
    },
  );
});

describe('desktop-release.yml Windows NSIS smoke test', () => {
  const workflow = readFileSync(
    fileURLToPath(new URL('../../../.github/workflows/desktop-release.yml', import.meta.url)),
    'utf8',
  ).split('\n');

  /** The trimmed lines of the step that holds the first line equal to `text`. */
  function stepLines(text: string): string[] {
    const hit = workflow.findIndex((line) => line.trim() === text);
    expect(hit, text).toBeGreaterThan(-1);
    let start = hit;
    while (!workflow[start]!.trimStart().startsWith('- ')) start--;
    const indent = workflow[start]!.indexOf('-');
    const end = workflow.findIndex(
      (line, i) => i > start && line.trim() !== '' && line.length - line.trimStart().length <= indent,
    );
    return workflow.slice(start, end === -1 ? undefined : end).map((line) => line.trim());
  }

  it('waits for the " _?=" uninstaller copy and checks its exit code instead of a fixed 60 s poll', () => {
    const step = stepLines('- name: Smoke-test silent NSIS install and uninstall');
    const at = (text: string): number => {
      const i = step.findIndex((line) => line.includes(text));
      expect(i, text).toBeGreaterThan(-1);
      return i;
    };
    const launcherExit = at('$uninstLauncher.WaitForExit(60000)');
    const childLookup = at('ParentProcessId=$($uninstLauncher.Id)');
    expect(at(".Contains(' _?=')")).toBe(childLookup + 1);
    const childExit = at('$uninstChild.WaitForExit(600000)');
    const childCode = at('if ($uninstChild.ExitCode -ne 0) {');
    const selfRemoved = at("throw 'Uninstall.exe was not self-removed after silent uninstall'");
    expect([
      launcherExit < childLookup,
      childLookup < childExit,
      childExit < childCode,
      childCode < selfRemoved,
    ]).toEqual([true, true, true, true]);
    expect(step.some((line) => line.includes('$uninstLauncher.HasExited -and'))).toBe(false);
  });
});

describe('collectInstallManifest, findMakensis, computeDirSizeKiB, and verifyWindowsInstaller', () => {
  let root: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-windows-nsis-'));
  });

  afterEach(() => {
    rmSync(root, { recursive: true, force: true });
  });

  function write(rel: string, contents: string | Buffer): string {
    const full = join(root, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, contents);
    return full;
  }

  it('collects files lexicographically and subdirectories deepest-first as UTF-16LE without BOM', () => {
    write('app/Portato.exe', 'exe');
    write('app/resources/app/package.json', '{}');
    write('app/resources/native/openblas.dll', 'dll');
    write('app/locales/en-US.pak', 'pak');

    const entries = collectInstallManifest(join(root, 'app'));
    expect(entries.files).toEqual([
      'locales\\en-US.pak',
      'Portato.exe',
      'resources\\app\\package.json',
      'resources\\native\\openblas.dll',
    ]);
    expect(entries.dirs).toEqual(['resources\\native', 'resources\\app', 'resources', 'locales']);

    const buf = renderInstallManifestBuffer(entries);
    expect(buf[0]).not.toBe(0xff);
    const decoded = buf.toString('utf16le');
    expect(decoded.split('\r\n')).toEqual([
      NSIS_MANIFEST_HEADER,
      'F:locales\\en-US.pak',
      'F:Portato.exe',
      'F:resources\\app\\package.json',
      'F:resources\\native\\openblas.dll',
      'D:resources\\native',
      'D:resources\\app',
      'D:resources',
      'D:locales',
      '',
    ]);
  });

  it('rejects symbolic links when building an install manifest', () => {
    const target = write('outside.txt', 'data');
    mkdirSync(join(root, 'app'), { recursive: true });
    try {
      symlinkSync(target, join(root, 'app', 'link.txt'));
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'EPERM') return;
      throw error;
    }
    expect(() => collectInstallManifest(join(root, 'app'))).toThrow(PayloadError);
  });

  it('resolves makensis from MAKENSIS, default candidates, or PATH, and fails closed when missing', () => {
    const custom = write('custom/makensis.exe', 'stub');
    expect(findMakensis({ MAKENSIS: custom }, { defaultCandidates: [] })).toBe(custom);
    expect(() => findMakensis({ MAKENSIS: join(root, 'missing.exe') }, { defaultCandidates: [] })).toThrow(
      PayloadError,
    );

    const candidate = write('nsis/makensis.exe', 'stub');
    expect(findMakensis({}, { defaultCandidates: [candidate] })).toBe(candidate);

    const pathBin = write('bin/makensis.exe', 'stub');
    expect(
      findMakensis({ PATH: `${join(root, 'empty')}${delimiter}${join(root, 'bin')}` }, { defaultCandidates: [] }),
    ).toBe(pathBin);

    expect(() => findMakensis({ PATH: '' }, { defaultCandidates: [] })).toThrow(PayloadError);
  });

  it('computes recursive directory size in KiB', () => {
    write('app/a.bin', Buffer.alloc(1500, 1));
    write('app/sub/b.bin', Buffer.alloc(2048, 2));
    expect(computeDirSizeKiB(join(root, 'app'))).toBe(4);
  });

  it('accepts a valid MZ + NullsoftInst installer matching the expected version and rejects corrupt/mismatched ones', () => {
    const valid = write(
      'out/Portato-0.0.25-win32-arm64-setup.exe',
      Buffer.concat([Buffer.from([0x4d, 0x5a]), Buffer.alloc(1022, 0), NSIS_MAGIC, Buffer.alloc(64, 0)]),
    );
    expect(verifyWindowsInstaller({ installerPath: valid, expectedVersion: '0.0.25' }).sizeBytes).toBe(1024 + 16 + 64);
    expect(NSIS_MAX_INSTALLER_BYTES).toBe(2 * 1024 * 1024 * 1024 - 1);

    expect(() => verifyWindowsInstaller({ installerPath: valid, expectedVersion: '0.0.26' })).toThrow(
      ReleaseVersionError,
    );

    const badMz = write('bad-mz/Portato-0.0.25-win32-arm64-setup.exe', Buffer.concat([Buffer.from('PK'), NSIS_MAGIC]));
    expect(() => verifyWindowsInstaller({ installerPath: badMz, expectedVersion: '0.0.25' })).toThrow(/MZ header/);

    const badMagic = write('bad-magic/Portato-0.0.25-win32-arm64-setup.exe', Buffer.from([0x4d, 0x5a, 0x90, 0x00]));
    expect(() => verifyWindowsInstaller({ installerPath: badMagic, expectedVersion: '0.0.25' })).toThrow(
      /NullsoftInst/,
    );

    const empty = write('empty/Portato-0.0.25-win32-arm64-setup.exe', Buffer.alloc(0));
    expect(() => verifyWindowsInstaller({ installerPath: empty, expectedVersion: '0.0.25' })).toThrow(/empty/i);
  });
});
