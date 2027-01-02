<#
.SYNOPSIS
  Exercises the real silent NSIS install + uninstall lifecycle for Legato for Windows.
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [string] $Installer,

  [Parameter(Mandatory = $true)]
  [string] $Version,

  [switch] $ExpectSigned,
  [string] $SignTool = ''
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

if (-not (Test-Path -LiteralPath $Installer -PathType Leaf)) {
  throw "Installer not found: $Installer"
}
if ($ExpectSigned -and ([string]::IsNullOrWhiteSpace($SignTool) -or -not (Test-Path -LiteralPath $SignTool -PathType Leaf))) {
  throw "ExpectSigned requires a valid -SignTool path (got: '$SignTool')"
}

$root = Join-Path ([IO.Path]::GetTempPath()) ("legato-smoke-" + [Guid]::NewGuid().ToString('N'))
$nonEmptyDir = Join-Path $root 'non-empty'
$installDir = Join-Path $root 'install'
New-Item -ItemType Directory -Path $nonEmptyDir -Force | Out-Null
$sentinel = Join-Path $nonEmptyDir 'keep-me.txt'
Set-Content -LiteralPath $sentinel -Value 'do-not-delete' -Encoding utf8

$smLink = Join-Path ([Environment]::GetFolderPath('Programs')) 'Legato.lnk'
$deskLink = Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) 'Legato.lnk'
$arpKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Legato'
$aumidKey = 'HKCU:\Software\Classes\AppUserModelId\ai.mlxnode.legato.win'

try {
  # 1. Refuse to overwrite an unrelated non-empty directory (exit code 3).
  $p1 = Start-Process -FilePath $Installer -ArgumentList @('/S', "/D=$nonEmptyDir") -Wait -PassThru
  if ($p1.ExitCode -ne 3) {
    throw "Expected exit code 3 when installing into non-empty folder, got $($p1.ExitCode)"
  }
  if (-not (Test-Path -LiteralPath $sentinel -PathType Leaf)) {
    throw 'Installer removed sentinel file in rejected non-empty folder'
  }
  Write-Host 'Verified non-empty directory guard (exit 3).'

  # 2. Silent install into clean folder.
  $p2 = Start-Process -FilePath $Installer -ArgumentList @('/S', "/D=$installDir") -Wait -PassThru
  if ($p2.ExitCode -ne 0) {
    throw "Silent install failed with exit code $($p2.ExitCode)"
  }

  $exe = Join-Path $installDir 'Legato.exe'
  $manifest = Join-Path $installDir '.legato-manifest.txt'
  $uninstaller = Join-Path $installDir 'Uninstall.exe'
  foreach ($f in @($exe, $manifest, $uninstaller, $smLink, $deskLink)) {
    if (-not (Test-Path -LiteralPath $f -PathType Leaf)) {
      throw "Missing expected file after install: $f"
    }
  }

  $arp = Get-ItemProperty -LiteralPath $arpKey
  if ($arp.DisplayName -ne 'Legato') { throw "Unexpected DisplayName: $($arp.DisplayName)" }
  if ($arp.DisplayVersion -ne $Version) { throw "Unexpected DisplayVersion: $($arp.DisplayVersion) (expected $Version)" }
  if ($arp.InstallLocation -ne $installDir) { throw "Unexpected InstallLocation: $($arp.InstallLocation)" }

  if (-not (Test-Path -LiteralPath $aumidKey)) {
    throw "Missing AUMID registry key: $aumidKey"
  }

  if ($ExpectSigned) {
    foreach ($bin in @($exe, $uninstaller)) {
      $verifyOut = (@(& $SignTool verify /pa /tw /v $bin 2>&1 | ForEach-Object { $_.ToString() })) -join "`n"
      if ($LASTEXITCODE -ne 0 -or $verifyOut -notmatch 'The signature is timestamped:') {
        Write-Host $verifyOut
        throw "Installed binary failed signtool verification: $bin"
      }
    }
    Write-Host 'Verified Authenticode signatures on installed Legato.exe and Uninstall.exe.'
  }

  # 3. Silent uninstall must remove Legato files & registry entries while preserving unrelated files.
  $userNote = Join-Path $installDir 'unrelated-user-file.txt'
  Set-Content -LiteralPath $userNote -Value 'preserve-me' -Encoding utf8

  # Copy Uninstall.exe outside $installDir before passing _?=$installDir, because _?=
  # disables NSIS's built-in temp copy and otherwise locks $installDir\Uninstall.exe.
  $tempUninstaller = Join-Path $root 'Uninstall-copy.exe'
  Copy-Item -LiteralPath $uninstaller -Destination $tempUninstaller -Force
  $p3 = Start-Process -FilePath $tempUninstaller -ArgumentList @('/S', "_?=$installDir") -Wait -PassThru
  if ($p3.ExitCode -ne 0) {
    throw "Silent uninstall failed with exit code $($p3.ExitCode)"
  }

  if (Test-Path -LiteralPath $exe) { throw "Legato.exe remained after uninstall: $exe" }
  if (Test-Path -LiteralPath $uninstaller) { throw "Uninstall.exe remained after uninstall: $uninstaller" }
  if (Test-Path -LiteralPath $manifest) { throw ".legato-manifest.txt remained after uninstall" }
  if (Test-Path -LiteralPath $smLink) { throw "Start Menu shortcut remained after uninstall: $smLink" }
  if (Test-Path -LiteralPath $deskLink) { throw "Desktop shortcut remained after uninstall: $deskLink" }
  if (Test-Path -LiteralPath $arpKey) { throw "ARP registry key remained after uninstall: $arpKey" }
  if (Test-Path -LiteralPath $aumidKey) { throw "AUMID registry key remained after uninstall: $aumidKey" }
  if (-not (Test-Path -LiteralPath $userNote -PathType Leaf)) {
    throw "Uninstall deleted unrelated file: $userNote"
  }
  Write-Host 'Silent install + uninstall smoke test passed.'
} finally {
  Remove-Item -LiteralPath $root -Recurse -Force -ErrorAction SilentlyContinue
}
