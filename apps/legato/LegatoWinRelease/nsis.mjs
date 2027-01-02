/**
 * Build and verify Legato for Windows NSIS setup installers
 * (`Legato-<version>-win-<arch>-setup.exe` for x64 and arm64).
 *
 * Mirrors the hardened two-pass Authenticode signing flow of
 * `packages/desktop/scripts/windows-nsis.ts` using zero external npm
 * dependencies so Windows CI jobs can run directly on `node`.
 */

import { execFileSync } from 'node:child_process';
import {
  closeSync,
  existsSync,
  lstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { basename, delimiter, dirname, join, resolve } from 'node:path';

export const APP_NAME = 'Legato';
export const APP_EXE = 'Legato.exe';
export const APP_ID = 'ai.mlxnode.legato.win';
export const APP_PUBLISHER = 'mlx-node';
export const APP_URL = 'https://github.com/mlx-node/mlx-node';

/** Hard 32-bit signed offset ceiling of NSIS 3.x installers (2 GiB - 1 byte). */
export const NSIS_MAX_INSTALLER_BYTES = 2 * 1024 * 1024 * 1024 - 1;
export const NSIS_WARN_BYTES = Math.floor(1.75 * 1024 * 1024 * 1024);

/** Minimum supported Windows 11 OS build (22H2, matching LegatoWin.csproj TargetPlatformMinVersion 10.0.22621.0). */
export const NSIS_MIN_WINDOWS_BUILD = 22621;

export const NSIS_MANIFEST_FILENAME = '.legato-manifest.txt';
export const NSIS_MANIFEST_HEADER = '# legato-manifest-v1';

export const NSIS_UNINSTALL_REG_KEY = `Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\${APP_NAME}`;
export const NSIS_AUMID_REG_KEY = `Software\\Classes\\AppUserModelId\\${APP_ID}`;
export const NSIS_RUN_REG_KEY = 'Software\\Microsoft\\Windows\\CurrentVersion\\Run';
/** Matches `StartupService.cs` ValueName = "Legato". */
export const NSIS_RUN_VALUE_NAME = APP_NAME;

export const VALID_ARCHES = ['x64', 'arm64'];

const SEMVER_RE = /^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$/;
const NSIS_MAX_UINT16 = 65535;
const NSIS_MAX_DWORD_SIGNED = 0x7fffffff;
const NSIS_HEADER_SIGNATURE = Buffer.from([
  0xef, 0xbe, 0xad, 0xde, 0x4e, 0x75, 0x6c, 0x6c, 0x73, 0x6f, 0x66, 0x74, 0x49, 0x6e, 0x73, 0x74,
]);
const NSIS_HEADER_SCAN_BYTES = 512 * 1024;

const STAGE_DIR_REMOVE = { recursive: true, force: true, maxRetries: 10, retryDelay: 250 };

const DEFAULT_MAKENSIS_CANDIDATES = [
  'C:\\Program Files (x86)\\NSIS\\makensis.exe',
  'C:\\Program Files\\NSIS\\makensis.exe',
];

/**
 * Compact PowerShell script (passed via `-EncodedCommand` with `$env:PI` = `$INSTDIR`
 * and `$env:PF` = `Name='Legato.exe'`) that exits 42 iff at least one running instance
 * resides inside `$INSTDIR`, or 43 when none do.
 */
export const PS_CHECK_RUNNING_SCRIPT =
  "if(!$env:PI){exit 43};$d=[IO.Path]::GetFullPath($env:PI).TrimEnd('\\')+'\\';if(@(gcim Win32_Process -EA Stop -f $env:PF|?{$_.ExecutablePath -and [IO.Path]::GetFullPath($_.ExecutablePath).StartsWith($d,5)})){exit 42};exit 43";

export const PS_KILL_RUNNING_SCRIPT =
  "if(!$env:PI){exit 0};$d=[IO.Path]::GetFullPath($env:PI).TrimEnd('\\')+'\\';gcim Win32_Process -f $env:PF|?{$_.ExecutablePath -and [IO.Path]::GetFullPath($_.ExecutablePath).StartsWith($d,5)}|%{taskkill /F /PID $_.ProcessId /T}";

const PS_CHECK_RUNNING_B64 = Buffer.from(PS_CHECK_RUNNING_SCRIPT, 'utf16le').toString('base64');
const PS_KILL_RUNNING_B64 = Buffer.from(PS_KILL_RUNNING_SCRIPT, 'utf16le').toString('base64');

function isExistingFile(filePath) {
  try {
    return statSync(filePath).isFile();
  } catch {
    return false;
  }
}

function removeStageDirBestEffort(stageDir) {
  try {
    rmSync(stageDir, STAGE_DIR_REMOVE);
  } catch (error) {
    console.warn(`WARNING: could not remove NSIS stage dir ${stageDir}: ${error.message}`);
  }
}

export function assertArch(arch) {
  if (!VALID_ARCHES.includes(arch)) {
    throw new Error(`Invalid Windows architecture ${JSON.stringify(arch)}; expected one of ${VALID_ARCHES.join(', ')}`);
  }
  return arch;
}

export function assertSemver(version) {
  if (typeof version !== 'string' || !SEMVER_RE.test(version)) {
    throw new Error(`Invalid semver version: ${JSON.stringify(version)}`);
  }
  return version;
}

export function expectedInstallerName(version, arch) {
  assertSemver(version);
  assertArch(arch);
  return `${APP_NAME}-${version}-win-${arch}-setup.exe`;
}

/** Convert semver `MAJOR.MINOR.PATCH[-pre][+build]` to 4-part `MAJOR.MINOR.PATCH.0` for Windows PE version info. */
export function nsisVersionQuad(version) {
  assertSemver(version);
  const match = SEMVER_RE.exec(version);
  const major = Number(match[1]);
  const minor = Number(match[2]);
  const patch = Number(match[3]);
  if (
    !Number.isInteger(major) ||
    !Number.isInteger(minor) ||
    !Number.isInteger(patch) ||
    major < 0 ||
    minor < 0 ||
    patch < 0 ||
    major > NSIS_MAX_UINT16 ||
    minor > NSIS_MAX_UINT16 ||
    patch > NSIS_MAX_UINT16
  ) {
    throw new Error(`NSIS version component out of range (0..${NSIS_MAX_UINT16}): ${JSON.stringify(version)}`);
  }
  return `${major}.${minor}.${patch}.0`;
}

/** Locate `makensis.exe` from `MAKENSIS`, standard NSIS install directories, or `PATH`. */
export function findMakensis(env = process.env, options = {}) {
  const explicit = env.MAKENSIS?.trim();
  if (explicit) {
    if (isExistingFile(explicit)) return explicit;
    throw new Error(`MAKENSIS points to a missing file: ${explicit}`);
  }

  for (const candidate of options.defaultCandidates ?? DEFAULT_MAKENSIS_CANDIDATES) {
    if (isExistingFile(candidate)) return candidate;
  }

  const pathVar = env.PATH ?? env.Path ?? '';
  for (const dir of pathVar.split(delimiter).filter(Boolean)) {
    const candidate = join(dir, 'makensis.exe');
    if (isExistingFile(candidate)) return candidate;
  }

  throw new Error('NSIS compiler makensis.exe was not found. Install NSIS 3.x or set MAKENSIS.');
}

/** Sum regular file sizes under `dir` and return the value in KiB (clamped to `[1, 0x7fffffff]`). */
export function computeDirSizeKiB(dir) {
  let totalBytes = 0;
  const stack = [dir];
  for (let current = stack.pop(); current !== undefined; current = stack.pop()) {
    for (const entry of readdirSync(current, { withFileTypes: true })) {
      const fullPath = join(current, entry.name);
      if (entry.isDirectory()) {
        stack.push(fullPath);
      } else if (entry.isFile()) {
        totalBytes += statSync(fullPath).size;
      }
    }
  }
  const kib = Math.max(1, Math.ceil(totalBytes / 1024));
  return Math.min(kib, NSIS_MAX_DWORD_SIGNED);
}

/**
 * Walk `appPath` and collect every packaged file and subdirectory so upgrade and
 * uninstall remove ONLY files installed by Legato (never unrelated files).
 */
export function collectInstallManifest(appPath) {
  const files = [];
  const dirs = [];

  function walk(absDir, relPrefix) {
    const entries = readdirSync(absDir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const entry of entries) {
      if (entry.name === '.' || entry.name === '..' || entry.name.includes('..') || /[\r\n\0*?:\\/]/.test(entry.name)) {
        throw new Error(`Unsafe filename in Windows app payload: ${JSON.stringify(entry.name)}`);
      }
      const fullPath = join(absDir, entry.name);
      const stat = lstatSync(fullPath);
      if (stat.isSymbolicLink()) {
        throw new Error(`Unexpected symbolic link in Windows app payload: ${fullPath}`);
      }
      const relPath = relPrefix ? `${relPrefix}\\${entry.name}` : entry.name;
      if (stat.isDirectory()) {
        dirs.push(relPath);
        walk(fullPath, relPath);
      } else if (stat.isFile()) {
        files.push(relPath);
      }
    }
  }

  walk(appPath, '');
  files.sort((a, b) => a.localeCompare(b));
  dirs.sort((a, b) => {
    const depthDiff = b.split('\\').length - a.split('\\').length;
    return depthDiff !== 0 ? depthDiff : b.localeCompare(a);
  });
  return { files, dirs };
}

/** Serialize manifest entries to UTF-16LE (no BOM) for NSIS `FileReadUTF16LE`. */
export function renderInstallManifestBuffer(entries) {
  const lines = [NSIS_MANIFEST_HEADER, ...entries.files.map((f) => `F:${f}`), ...entries.dirs.map((d) => `D:${d}`), ''];
  return Buffer.from(lines.join('\r\n'), 'utf16le');
}

/** Escape a string for safe interpolation inside NSIS double-quoted literals. */
export function escapeNsisString(value) {
  if (/[\r\n\0]/.test(value)) {
    throw new Error(`Invalid control character in NSIS string: ${JSON.stringify(value)}`);
  }
  return value.replace(/[$"]/g, (ch) => (ch === '$' ? '$$' : '$\\"'));
}

function fileNameOnly(filePath) {
  return filePath.split(/[\\/]/).pop() ?? filePath;
}

function emitCleanManifestedFiles(phase) {
  const strStr = phase === 'install' ? 'StrStr' : 'UnStrStr';
  const tag = phase;
  return [
    `  ; Validate header and every entry in $INSTDIR\\\${MANIFEST_FILE} before deleting.`,
    '  ${If} ${FileExists} "$INSTDIR\\${MANIFEST_FILE}"',
    '    ClearErrors',
    '    FileOpen $2 "$INSTDIR\\${MANIFEST_FILE}" r',
    '    ${If} ${Errors}',
    '      ${IfNot} ${Silent}',
    '        MessageBox MB_ICONSTOP "Could not read ${APP_NAME} installation manifest. Please check folder permissions and try again."',
    '      ${EndIf}',
    '      SetErrorLevel 1',
    '      Abort',
    '    ${EndIf}',
    '    ClearErrors',
    '    FileReadUTF16LE $2 $3',
    '    ${If} ${Errors}',
    '      FileClose $2',
    '      ${IfNot} ${Silent}',
    '        MessageBox MB_ICONSTOP "The ${APP_NAME} installation manifest is empty or unreadable. Aborting to protect files in $INSTDIR."',
    '      ${EndIf}',
    '      SetErrorLevel 1',
    '      Abort',
    '    ${EndIf}',
    `    manifest_hdr_trim_${tag}:`,
    '      StrCpy $4 $3 1 -1',
    '      ${If} $4 == "$\\r"',
    '      ${OrIf} $4 == "$\\n"',
    '        StrCpy $3 $3 -1',
    `        Goto manifest_hdr_trim_${tag}`,
    '      ${EndIf}',
    `    \${If} $3 != "${NSIS_MANIFEST_HEADER}"`,
    '      FileClose $2',
    '      ${IfNot} ${Silent}',
    '        MessageBox MB_ICONSTOP "Unrecognized ${APP_NAME} installation manifest. Aborting to protect files in $INSTDIR."',
    '      ${EndIf}',
    '      SetErrorLevel 1',
    '      Abort',
    '    ${EndIf}',
    '    StrCpy $6 0',
    `    manifest_loop_${tag}:`,
    '      ClearErrors',
    '      FileReadUTF16LE $2 $3',
    '      ${If} ${Errors}',
    `        Goto manifest_done_${tag}`,
    '      ${EndIf}',
    `      manifest_trim_${tag}:`,
    '        StrCpy $4 $3 1 -1',
    '        ${If} $4 == "$\\r"',
    '        ${OrIf} $4 == "$\\n"',
    '          StrCpy $3 $3 -1',
    `          Goto manifest_trim_${tag}`,
    '        ${EndIf}',
    '      ${If} $3 == ""',
    `        Goto manifest_loop_${tag}`,
    '      ${EndIf}',
    '      StrCpy $4 $3 2',
    '      StrCpy $5 $3 "" 2',
    '      ${If} $5 == ""',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    '      StrCpy $7 $5 1',
    '      ${If} $7 == "\\"',
    '      ${OrIf} $7 == "/"',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    `      \${${strStr}} $7 $5 ".."`,
    '      ${If} $7 != ""',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    `      \${${strStr}} $7 $5 "*"`,
    '      ${If} $7 != ""',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    `      \${${strStr}} $7 $5 "?"`,
    '      ${If} $7 != ""',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    `      \${${strStr}} $7 $5 ":"`,
    '      ${If} $7 != ""',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    '      ${If} $4 == "F:"',
    '        ClearErrors',
    '        Delete "$INSTDIR\\$5"',
    '        ${If} ${FileExists} "$INSTDIR\\$5"',
    '          StrCpy $6 1',
    '        ${EndIf}',
    '      ${ElseIf} $4 == "D:"',
    '        RMDir "$INSTDIR\\$5"',
    '      ${Else}',
    '        FileClose $2',
    '        SetErrorLevel 1',
    '        Abort',
    '      ${EndIf}',
    `      Goto manifest_loop_${tag}`,
    `    manifest_done_${tag}:`,
    '    FileClose $2',
    '    ${If} $6 != 0',
    '      ${IfNot} ${Silent}',
    '        MessageBox MB_ICONSTOP "Some ${APP_NAME} files could not be removed because they are still in use. Please close ${APP_NAME} and try again."',
    '      ${EndIf}',
    '      SetErrorLevel 1',
    '      Abort',
    '    ${EndIf}',
    ...(phase === 'uninstall' ? ['    Delete "$INSTDIR\\${MANIFEST_FILE}"'] : []),
    '  ${EndIf}',
  ];
}

/**
 * Pure `.nsi` script renderer so every NSIS invariant is unit-testable on all OSes.
 */
export function renderNsisScript(options) {
  const version = assertSemver(options.version);
  const arch = assertArch(options.arch);
  const versionQuad = nsisVersionQuad(version);
  const publisher = options.publisher ?? APP_PUBLISHER;
  const estimatedSizeKiB = Math.max(1, Math.min(Math.trunc(options.estimatedSizeKiB), NSIS_MAX_DWORD_SIGNED));

  const isBuildUninstaller = options.mode.kind === 'build-uninstaller';
  const signedUninstallerPath = options.mode.kind === 'installer' ? options.mode.signedUninstallerPath : null;
  const hasInstallSection = !isBuildUninstaller;
  const hasUninstallSection = signedUninstallerPath === null;
  const originalFilename = isBuildUninstaller ? 'Uninstall.exe' : fileNameOnly(options.outFile);

  const lines = [
    'Unicode True',
    'ManifestDPIAware true',
    'ManifestSupportedOS all',
    'RequestExecutionLevel user',
    '',
    '!include "MUI2.nsh"',
    '!include "LogicLib.nsh"',
    '!include "x64.nsh"',
    '!include "StrFunc.nsh"',
  ];

  if (hasInstallSection) {
    lines.push('!include "Win\\COM.nsh"', '!include "Win\\Propkey.nsh"');
    lines.push('${StrStr}');
  }
  if (hasUninstallSection) {
    lines.push('${UnStrStr}');
  }

  lines.push(
    '',
    `!define APP_NAME "${escapeNsisString(APP_NAME)}"`,
    `!define APP_EXE "${escapeNsisString(APP_EXE)}"`,
    `!define APP_ID "${escapeNsisString(APP_ID)}"`,
    `!define APP_PUBLISHER "${escapeNsisString(publisher)}"`,
    `!define APP_URL "${escapeNsisString(APP_URL)}"`,
    `!define APP_VERSION "${escapeNsisString(version)}"`,
    `!define APP_VERSION_QUAD "${escapeNsisString(versionQuad)}"`,
    `!define UNINSTALL_KEY "${escapeNsisString(NSIS_UNINSTALL_REG_KEY)}"`,
    `!define AUMID_KEY "${escapeNsisString(NSIS_AUMID_REG_KEY)}"`,
    `!define RUN_KEY "${escapeNsisString(NSIS_RUN_REG_KEY)}"`,
    `!define RUN_VALUE_NAME "${escapeNsisString(NSIS_RUN_VALUE_NAME)}"`,
    `!define MANIFEST_FILE "${escapeNsisString(NSIS_MANIFEST_FILENAME)}"`,
    '',
    'Name "${APP_NAME}"',
    'InstallDir "$LOCALAPPDATA\\Programs\\${APP_NAME}"',
    'InstallDirRegKey HKCU "${UNINSTALL_KEY}" "InstallLocation"',
    '',
    'SetCompressor /FINAL zlib',
    '',
    `!define MUI_ICON "${escapeNsisString(options.iconPath)}"`,
  );

  if (hasUninstallSection) {
    lines.push(`!define MUI_UNICON "${escapeNsisString(options.iconPath)}"`);
  }

  lines.push(
    '',
    'VIProductVersion "${APP_VERSION_QUAD}"',
    'VIFileVersion "${APP_VERSION_QUAD}"',
    'VIAddVersionKey "ProductName" "${APP_NAME}"',
    'VIAddVersionKey "CompanyName" "${APP_PUBLISHER}"',
    'VIAddVersionKey "LegalCopyright" "Copyright (c) ${APP_PUBLISHER}"',
    `VIAddVersionKey "FileDescription" "${escapeNsisString(isBuildUninstaller ? `${APP_NAME} Uninstaller` : `${APP_NAME} Setup (${arch})`)}"`,
    'VIAddVersionKey "FileVersion" "${APP_VERSION}"',
    'VIAddVersionKey "ProductVersion" "${APP_VERSION}"',
    `VIAddVersionKey "OriginalFilename" "${escapeNsisString(originalFilename)}"`,
    '',
  );

  if (isBuildUninstaller) {
    lines.push(
      'SilentInstall silent',
      `OutFile "${escapeNsisString(options.outFile)}"`,
      '!insertmacro MUI_PAGE_INSTFILES',
      '!insertmacro MUI_UNPAGE_CONFIRM',
      '!insertmacro MUI_UNPAGE_INSTFILES',
      '!insertmacro MUI_LANGUAGE "English"',
    );
  } else {
    lines.push(
      `OutFile "${escapeNsisString(options.outFile)}"`,
      '!define MUI_ABORTWARNING',
      '!define MUI_FINISHPAGE_RUN "$INSTDIR\\${APP_EXE}"',
      '!define MUI_FINISHPAGE_RUN_TEXT "Launch ${APP_NAME}"',
      '!insertmacro MUI_PAGE_WELCOME',
      '!insertmacro MUI_PAGE_DIRECTORY',
      '!insertmacro MUI_PAGE_INSTFILES',
      '!insertmacro MUI_PAGE_FINISH',
    );
    if (hasUninstallSection) {
      lines.push('!insertmacro MUI_UNPAGE_CONFIRM', '!insertmacro MUI_UNPAGE_INSTFILES');
    }
    lines.push('!insertmacro MUI_LANGUAGE "English"');
  }

  lines.push(
    '',
    '; Stop only Legato.exe processes whose ExecutablePath resides inside $INSTDIR.',
    '!macro StopRunningApp LABEL_TAG',
    '  System::Call \'Kernel32::SetEnvironmentVariable(t "PI", t "$INSTDIR")\'',
    '  System::Call `Kernel32::SetEnvironmentVariable(t "PF", t "Name=\'${APP_EXE}\'")`',
    `  nsExec::Exec '"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoP -NonI -EP Bypass -Enc ${PS_CHECK_RUNNING_B64}'`,
    '  Pop $0',
    '  ${If} $0 == 42',
    '    ${IfNot} ${Silent}',
    '      MessageBox MB_OKCANCEL|MB_ICONEXCLAMATION "${APP_NAME} is currently running from this folder and must be closed before continuing.$\\r$\\n$\\r$\\nClick OK to close ${APP_NAME} and continue, or Cancel to abort." /SD IDOK IDOK stop_ok_${LABEL_TAG}',
    '      Abort',
    '      stop_ok_${LABEL_TAG}:',
    '    ${EndIf}',
    `    nsExec::Exec '"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoP -NonI -EP Bypass -Enc ${PS_KILL_RUNNING_B64}'`,
    '    Pop $0',
    '    StrCpy $1 0',
    '    ${DoWhile} $1 < 10',
    '      Sleep 500',
    `      nsExec::Exec '"$SYSDIR\\WindowsPowerShell\\v1.0\\powershell.exe" -NoP -NonI -EP Bypass -Enc ${PS_CHECK_RUNNING_B64}'`,
    '      Pop $0',
    '      ${If} $0 == 43',
    '        ${ExitDo}',
    '      ${EndIf}',
    '      IntOp $1 $1 + 1',
    '    ${Loop}',
    '    ${If} $0 != 43',
    '      ${IfNot} ${Silent}',
    '        MessageBox MB_ICONSTOP "Could not close ${APP_NAME}. Please exit ${APP_NAME} manually and try again."',
    '      ${EndIf}',
    '      SetErrorLevel 1',
    '      Abort',
    '    ${EndIf}',
    '  ${ElseIf} $0 != 43',
    '    ${IfNot} ${Silent}',
    '      MessageBox MB_ICONSTOP "Could not verify whether ${APP_NAME} is running. Please close ${APP_NAME} manually and try again."',
    '    ${EndIf}',
    '    SetErrorLevel 1',
    '    Abort',
    '  ${EndIf}',
    '!macroend',
    '',
  );

  if (hasInstallSection) {
    lines.push(
      '; Refuse to overwrite an existing non-empty or unreadable folder that lacks our manifest.',
      '!macro AssertSafeInstallDir',
      '  ${IfNot} ${FileExists} "$INSTDIR\\${MANIFEST_FILE}"',
      '    System::Call \'Kernel32::GetFileAttributes(t "$INSTDIR") i.r0\'',
      '    ${If} $0 != -1',
      '      ClearErrors',
      '      FindFirst $0 $1 "$INSTDIR\\*.*"',
      '      ${If} ${Errors}',
      '        ${IfNot} ${Silent}',
      '          MessageBox MB_ICONSTOP "Could not inspect the selected folder. Please choose an empty folder or a new subfolder."',
      '        ${EndIf}',
      '        SetErrorLevel 3',
      '        Abort',
      '      ${EndIf}',
      '      safe_dir_scan:',
      '        ${If} $1 != ""',
      '        ${AndIf} $1 != "."',
      '        ${AndIf} $1 != ".."',
      '          FindClose $0',
      '          ${IfNot} ${Silent}',
      '            MessageBox MB_ICONSTOP "The selected folder is not empty and does not contain an existing ${APP_NAME} installation.$\\r$\\n$\\r$\\nPlease choose an empty folder or a new subfolder."',
      '          ${EndIf}',
      '          SetErrorLevel 3',
      '          Abort',
      '        ${EndIf}',
      '        ClearErrors',
      '        FindNext $0 $1',
      '        ${IfNot} ${Errors}',
      '          Goto safe_dir_scan',
      '        ${EndIf}',
      '      FindClose $0',
      '    ${EndIf}',
      '  ${EndIf}',
      '!macroend',
      '',
      '; Set System.AppUserModel.ID on .lnk shortcuts so pinned icons group with Legato.exe.',
      '!macro SetLnkAppUserModelId shortcut',
      '  !insertmacro ComHlpr_CreateInProcInstance ${CLSID_ShellLink} ${IID_IShellLink} r0 ""',
      '  ${If} $0 P<> 0',
      '    ${IUnknown::QueryInterface} $0 \'("${IID_IPersistFile}",.r1)\'',
      '    ${If} $1 P<> 0',
      '      ${IPersistFile::Load} $1 \'("${shortcut}", ${STGM_READWRITE})\'',
      '      ${IUnknown::QueryInterface} $0 \'("${IID_IPropertyStore}",.r2)\'',
      '      ${If} $2 P<> 0',
      '        System::Call \'Oleaut32::SysAllocString(w "${APP_ID}") p.r3\'',
      "        System::Call '*${SYSSTRUCT_PROPERTYKEY}(${PKEY_AppUserModel_ID})p.r4'",
      "        System::Call '*${SYSSTRUCT_PROPVARIANT}(${VT_BSTR},,&i${NSIS_PTR_SIZE} $3)p.r5'",
      "        ${IPropertyStore::SetValue} $2 '($4,$5)'",
      "        System::Call 'Oleaut32::SysFreeString(p r3)'",
      '        System::Free $4',
      '        System::Free $5',
      '        ${IPropertyStore::Commit} $2 ""',
      '        ${IUnknown::Release} $2 ""',
      '        ${IPersistFile::Save} $1 \'("${shortcut}",1)\'',
      '      ${EndIf}',
      '      ${IUnknown::Release} $1 ""',
      '    ${EndIf}',
      '    ${IUnknown::Release} $0 ""',
      '  ${EndIf}',
      '!macroend',
      '',
    );
  }

  if (isBuildUninstaller) {
    lines.push(
      'Function .onInit',
      `  WriteUninstaller "${escapeNsisString(options.mode.uninstallerOutFile)}"`,
      '  SetErrorLevel 0',
      '  Quit',
      'FunctionEnd',
      '',
      'Section "Install"',
      'SectionEnd',
    );
  } else {
    const archCheck = arch === 'arm64' ? '${IsNativeARM64}' : '${RunningX64}';
    const archMsg =
      arch === 'arm64'
        ? `\${APP_NAME} (ARM64) requires Windows 11 (OS build ${NSIS_MIN_WINDOWS_BUILD} or newer) on ARM64.`
        : `\${APP_NAME} requires 64-bit Windows 11 (OS build ${NSIS_MIN_WINDOWS_BUILD} or newer).`;

    lines.push(
      'Function .onInit',
      '  SetRegView 64',
      `  \${IfNot} ${archCheck}`,
      '    ${IfNot} ${Silent}',
      `      MessageBox MB_ICONSTOP "${archMsg}"`,
      '    ${EndIf}',
      '    SetErrorLevel 2',
      '    Abort',
      '  ${EndIf}',
      '  ReadRegStr $0 HKLM "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion" "CurrentBuildNumber"',
      '  ${If} $0 == ""',
      '    StrCpy $0 0',
      '  ${EndIf}',
      `  IntCmp $0 ${NSIS_MIN_WINDOWS_BUILD} build_ok build_too_old build_ok`,
      '  build_too_old:',
      '    ${IfNot} ${Silent}',
      `      MessageBox MB_ICONSTOP "\${APP_NAME} requires Windows 11 22H2 (OS build ${NSIS_MIN_WINDOWS_BUILD}) or newer."`,
      '    ${EndIf}',
      '    SetErrorLevel 2',
      '    Abort',
      '  build_ok:',
      'FunctionEnd',
      '',
      'Section "Install"',
      '  SetRegView 64',
      '  !insertmacro AssertSafeInstallDir',
      '  !insertmacro StopRunningApp install',
      ...emitCleanManifestedFiles('install'),
      '',
      '  SetOutPath "$INSTDIR"',
      `  File /r "${escapeNsisString(options.appPath)}\\*.*"`,
      `  File "/oname=$INSTDIR\\\${MANIFEST_FILE}" "${escapeNsisString(options.mode.manifestPath)}"`,
      '',
    );

    if (signedUninstallerPath !== null) {
      lines.push(`  File "/oname=$INSTDIR\\Uninstall.exe" "${escapeNsisString(signedUninstallerPath)}"`);
    } else {
      lines.push('  WriteUninstaller "$INSTDIR\\Uninstall.exe"');
    }

    lines.push(
      '',
      '  CreateShortcut "$SMPROGRAMS\\${APP_NAME}.lnk" "$INSTDIR\\${APP_EXE}" "" "$INSTDIR\\${APP_EXE}" 0',
      '  !insertmacro SetLnkAppUserModelId "$SMPROGRAMS\\${APP_NAME}.lnk"',
      '  CreateShortcut "$DESKTOP\\${APP_NAME}.lnk" "$INSTDIR\\${APP_EXE}" "" "$INSTDIR\\${APP_EXE}" 0',
      '  !insertmacro SetLnkAppUserModelId "$DESKTOP\\${APP_NAME}.lnk"',
      '',
      '  WriteRegStr HKCU "${AUMID_KEY}" "DisplayName" "${APP_NAME}"',
      '  WriteRegStr HKCU "${AUMID_KEY}" "IconUri" "$INSTDIR\\${APP_EXE}"',
      '',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayName" "${APP_NAME}"',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayVersion" "${APP_VERSION}"',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "Publisher" "${APP_PUBLISHER}"',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "DisplayIcon" "$INSTDIR\\${APP_EXE},0"',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "InstallLocation" "$INSTDIR"',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "UninstallString" \'"$INSTDIR\\Uninstall.exe"\'',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "QuietUninstallString" \'"$INSTDIR\\Uninstall.exe" /S\'',
      '  WriteRegStr HKCU "${UNINSTALL_KEY}" "URLInfoAbout" "${APP_URL}"',
      '  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoModify" 1',
      '  WriteRegDWORD HKCU "${UNINSTALL_KEY}" "NoRepair" 1',
      `  WriteRegDWORD HKCU "\${UNINSTALL_KEY}" "EstimatedSize" ${estimatedSizeKiB}`,
      '',
      "  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'",
      'SectionEnd',
    );
  }

  if (hasUninstallSection) {
    lines.push(
      '',
      'Function un.onInit',
      '  SetRegView 64',
      'FunctionEnd',
      '',
      'Section "Uninstall"',
      '  SetRegView 64',
      '  !insertmacro StopRunningApp uninstall',
      ...emitCleanManifestedFiles('uninstall'),
      '',
      '  ; Only remove shared shortcuts and registry entries if they point to this installation.',
      '  ReadRegStr $0 HKCU "${UNINSTALL_KEY}" "InstallLocation"',
      '  ${If} $0 == "$INSTDIR"',
      '    Delete "$SMPROGRAMS\\${APP_NAME}.lnk"',
      '    Delete "$DESKTOP\\${APP_NAME}.lnk"',
      '    DeleteRegKey HKCU "${AUMID_KEY}"',
      '    DeleteRegKey HKCU "${UNINSTALL_KEY}"',
      '    ; Start at login (StartupService.cs writes HKCU\\...\\Run\\Legato).',
      '    DeleteRegValue HKCU "${RUN_KEY}" "${RUN_VALUE_NAME}"',
      '  ${EndIf}',
      '',
      '  Delete "$INSTDIR\\Uninstall.exe"',
      '  ${If} ${FileExists} "$INSTDIR\\Uninstall.exe"',
      '    SetErrorLevel 1',
      '  ${EndIf}',
      '  RMDir "$INSTDIR"',
      '',
      "  System::Call 'shell32::SHChangeNotify(i 0x08000000, i 0, p 0, p 0)'",
      'SectionEnd',
    );
  }

  return `${lines.join('\r\n')}\r\n`;
}

/**
 * Pass 1 of two-pass NSIS signing: generate `Uninstall.exe` outside `appPath`
 * so it can be Authenticode-signed alongside the app binaries before Pass 2.
 */
export function buildWindowsUninstaller({
  appPath,
  iconPath,
  uninstallerPath,
  version,
  arch,
  publisher,
  env = process.env,
}) {
  const absApp = resolve(appPath);
  const absIcon = resolve(iconPath);
  const absOut = resolve(uninstallerPath);
  assertSemver(version);
  assertArch(arch);

  if (!existsSync(absApp) || !statSync(absApp).isDirectory()) {
    throw new Error(`Windows app directory not found: ${absApp}`);
  }
  if (!isExistingFile(absIcon)) {
    throw new Error(`Windows icon file not found: ${absIcon}`);
  }
  if (absOut.toLowerCase().startsWith(`${absApp.toLowerCase()}\\`)) {
    throw new Error(`Uninstall.exe (${absOut}) must be written outside appPath (${absApp})`);
  }

  const makensis = findMakensis(env);
  const outDir = dirname(absOut);
  mkdirSync(outDir, { recursive: true });
  const stageDir = join(outDir, `.nsis-uninst-stage-${arch}-${process.pid}`);
  mkdirSync(stageDir, { recursive: true });

  try {
    const generatorExe = join(stageDir, 'make-uninstaller.exe');
    const nsiPath = join(stageDir, 'build-uninstaller.nsi');
    const script = renderNsisScript({
      version,
      arch,
      appPath: absApp,
      iconPath: absIcon,
      outFile: generatorExe,
      estimatedSizeKiB: computeDirSizeKiB(absApp),
      publisher,
      mode: { kind: 'build-uninstaller', uninstallerOutFile: absOut },
    });
    writeFileSync(nsiPath, script, 'utf8');

    execFileSync(makensis, ['/V2', '/WX', nsiPath], { stdio: 'inherit' });
    rmSync(absOut, { force: true });
    execFileSync(generatorExe, [], { stdio: 'inherit' });

    if (!isExistingFile(absOut) || statSync(absOut).size === 0) {
      throw new Error(`NSIS Pass 1 did not emit ${absOut}`);
    }
    return absOut;
  } finally {
    removeStageDirBestEffort(stageDir);
  }
}

/**
 * Pass 2: compile `Legato-<version>-win-<arch>-setup.exe`, embedding the
 * signed `Uninstall.exe` (or compiling single-pass when `signedUninstallerPath` is null).
 */
export function buildWindowsInstaller({
  appPath,
  iconPath,
  outFile,
  version,
  arch,
  signedUninstallerPath = null,
  publisher,
  env = process.env,
}) {
  const absApp = resolve(appPath);
  const absIcon = resolve(iconPath);
  const absOut = resolve(outFile);
  const absSignedUninst = signedUninstallerPath ? resolve(signedUninstallerPath) : null;
  assertSemver(version);
  assertArch(arch);

  if (!existsSync(absApp) || !statSync(absApp).isDirectory()) {
    throw new Error(`Windows app directory not found: ${absApp}`);
  }
  if (!isExistingFile(join(absApp, APP_EXE))) {
    throw new Error(`Missing ${APP_EXE} in staged Windows app directory: ${absApp}`);
  }
  if (!isExistingFile(absIcon)) {
    throw new Error(`Windows icon file not found: ${absIcon}`);
  }
  if (absSignedUninst !== null && !isExistingFile(absSignedUninst)) {
    throw new Error(`Signed Uninstall.exe not found: ${absSignedUninst}`);
  }

  const makensis = findMakensis(env);
  const outDir = dirname(absOut);
  mkdirSync(outDir, { recursive: true });
  const stageDir = join(outDir, `.nsis-stage-${arch}-${process.pid}`);
  mkdirSync(stageDir, { recursive: true });

  try {
    const entries = collectInstallManifest(absApp);
    if (entries.files.length === 0) {
      throw new Error(`Windows app payload has no files: ${absApp}`);
    }
    const manifestPath = join(stageDir, NSIS_MANIFEST_FILENAME);
    writeFileSync(manifestPath, renderInstallManifestBuffer(entries));

    const nsiPath = join(stageDir, `legato-${arch}.nsi`);
    const script = renderNsisScript({
      version,
      arch,
      appPath: absApp,
      iconPath: absIcon,
      outFile: absOut,
      estimatedSizeKiB: computeDirSizeKiB(absApp),
      publisher,
      mode: { kind: 'installer', signedUninstallerPath: absSignedUninst, manifestPath },
    });
    writeFileSync(nsiPath, script, 'utf8');

    rmSync(absOut, { force: true });
    execFileSync(makensis, ['/V2', '/WX', nsiPath], { stdio: 'inherit' });
    verifyWindowsInstaller(absOut, version, arch);
    return absOut;
  } finally {
    removeStageDirBestEffort(stageDir);
  }
}

/** Verify the built installer is a valid NSIS PE executable with the expected filename and size bounds. */
export function verifyWindowsInstaller(installerPath, version, arch) {
  const absPath = resolve(installerPath);
  const expectedName = expectedInstallerName(version, arch);
  const actualName = basename(absPath);
  if (actualName !== expectedName) {
    throw new Error(`Installer filename mismatch: expected ${expectedName}, got ${actualName}`);
  }
  if (!isExistingFile(absPath)) {
    throw new Error(`Windows installer not found: ${absPath}`);
  }
  const size = statSync(absPath).size;
  if (size <= 0) {
    throw new Error(`Windows installer is empty: ${absPath}`);
  }
  if (size > NSIS_MAX_INSTALLER_BYTES) {
    throw new Error(`Windows installer exceeds NSIS 2 GiB ceiling (${size} bytes): ${absPath}`);
  }
  if (size > NSIS_WARN_BYTES) {
    console.warn(`WARNING: Windows installer (${(size / (1024 * 1024)).toFixed(1)} MiB) is nearing NSIS 2 GiB ceiling`);
  }

  const scanLen = Math.min(size, NSIS_HEADER_SCAN_BYTES);
  const buf = Buffer.alloc(scanLen);
  const fd = openSync(absPath, 'r');
  try {
    const read = readSync(fd, buf, 0, scanLen, 0);
    if (read < 2 || buf[0] !== 0x4d || buf[1] !== 0x5a) {
      throw new Error(`Windows installer is not a valid PE executable (missing MZ header): ${absPath}`);
    }
    if (buf.subarray(0, read).indexOf(NSIS_HEADER_SIGNATURE) < 0) {
      throw new Error(`Windows installer is missing NSIS NullsoftInst header signature: ${absPath}`);
    }
  } finally {
    closeSync(fd);
  }
  return { path: absPath, size };
}
