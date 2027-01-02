<#
.SYNOPSIS
  SSL.com eSigner Authenticode signing helper for Legato for Windows.
  Supports Pass 1 (`batch-sign` across one or more app payloads + Uninstall.exe files)
  and Pass 2 (`sign-installers` sequentially across final NSIS setup `.exe` files).

  Only unsigned PE files (failing `signtool verify /pa /tw /v`) are submitted to
  eSigner, so already-signed Microsoft .NET / Windows App SDK binaries are skipped.
#>
[CmdletBinding()]
param(
  [Parameter(Mandatory = $true)]
  [ValidateSet('batch-sign', 'sign-installers')]
  [string] $Action,

  [string[]] $AppDirs = @(),
  [string[]] $Uninstallers = @(),
  [string[]] $Installers = @(),

  [Parameter(Mandatory = $true)]
  [string] $SignTool,

  [Parameter(Mandatory = $true)]
  [string] $StateFile,

  [Parameter(Mandatory = $true)]
  [string] $WorkDir
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandArgumentPassing = 'Standard'
$PSNativeCommandUseErrorActionPreference = $false

$CodeSignToolVersion = '1.3.2'
$CodeSignToolUrl = "https://github.com/SSLcom/CodeSignTool/releases/download/v${CodeSignToolVersion}/CodeSignTool-v${CodeSignToolVersion}.zip"
$CodeSignToolSha256 = 'F14B1E1EF14BFA1FD00279C363AAB0DEBBF5DCFBA0E4BCDCE5D22BB771DE0E3A'

if (-not (Test-Path -LiteralPath $SignTool -PathType Leaf)) {
  throw "signtool.exe not found: $SignTool"
}
if ([string]::IsNullOrWhiteSpace($env:JAVA_HOME)) {
  throw 'JAVA_HOME is not set'
}
$JavaExe = Join-Path $env:JAVA_HOME 'bin\java.exe'
if (-not (Test-Path -LiteralPath $JavaExe -PathType Leaf)) {
  throw "Java executable not found: $JavaExe"
}

foreach ($name in @('ES_USERNAME', 'ES_PASSWORD', 'CREDENTIAL_ID', 'ES_TOTP_SECRET')) {
  if ([string]::IsNullOrWhiteSpace([Environment]::GetEnvironmentVariable($name))) {
    throw "Missing required eSigner environment variable: $name"
  }
}

$AuthArgs = @(
  "-username=$env:ES_USERNAME",
  "-password=$env:ES_PASSWORD",
  "-credential_id=$env:CREDENTIAL_ID"
)

function Ensure-CodeSignTool([string] $RootDir) {
  $dir = Join-Path $RootDir 'codesigntool'
  $jar = Join-Path $dir "jar\code_sign_tool-${CodeSignToolVersion}.jar"
  $conf = Join-Path $dir 'conf\code_sign_tool.properties'
  if ((Test-Path -LiteralPath $jar -PathType Leaf) -and (Test-Path -LiteralPath $conf -PathType Leaf)) {
    return [pscustomobject]@{ Dir = $dir; Jar = $jar }
  }
  New-Item -ItemType Directory -Path $RootDir -Force | Out-Null
  $archive = Join-Path $RootDir "CodeSignTool-v${CodeSignToolVersion}.zip"
  Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
  Invoke-WebRequest -Uri $CodeSignToolUrl -OutFile $archive
  $actualSha256 = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToUpperInvariant()
  if ($actualSha256 -ne $CodeSignToolSha256) {
    Remove-Item -LiteralPath $archive -Force -ErrorAction SilentlyContinue
    throw "CodeSignTool archive SHA-256 mismatch: expected $CodeSignToolSha256, got $actualSha256"
  }
  Expand-Archive -LiteralPath $archive -DestinationPath $dir -Force
  Remove-Item -LiteralPath $archive -Force
  Remove-Item -LiteralPath (Join-Path $dir '__MACOSX') -Recurse -Force -ErrorAction SilentlyContinue
  if (-not (Test-Path -LiteralPath $jar -PathType Leaf)) { throw "CodeSignTool JAR not found: $jar" }
  if (-not (Test-Path -LiteralPath $conf -PathType Leaf)) { throw "CodeSignTool config not found: $conf" }
  return [pscustomobject]@{ Dir = $dir; Jar = $jar }
}

function Invoke-CodeSignTool([string] $ToolDir, [string] $JarPath, [string] $Heap, [string[]] $CommandArgs) {
  $prevPath = $env:CODE_SIGN_TOOL_PATH
  $env:CODE_SIGN_TOOL_PATH = $ToolDir
  try {
    $lines = @(& $JavaExe "-Xmx$Heap" '-jar' $JarPath @CommandArgs 2>&1 | ForEach-Object { $_.ToString() })
    $exitCode = $LASTEXITCODE
    $output = $lines -join "`n"
    if ($output.Length -gt 0) { Write-Host $output }
    return [pscustomobject]@{ ExitCode = $exitCode; Output = $output }
  } finally {
    $env:CODE_SIGN_TOOL_PATH = $prevPath
  }
}

function Wait-NextTotpSlice([long] $LastSlice) {
  $now = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
  $curSlice = [math]::Floor($now / 30)
  if ($curSlice -le $LastSlice) {
    $waitSec = (($LastSlice + 1) * 30) - $now + 2
    if ($waitSec -gt 0) {
      Write-Host "Waiting ${waitSec}s for next 30s eSigner TOTP slice..."
      Start-Sleep -Seconds $waitSec
    }
  }
}

function Test-ValidTimestampedSignature([string] $FilePath) {
  $out = (@(& $SignTool verify /pa /tw /v $FilePath 2>&1 | ForEach-Object { $_.ToString() })) -join "`n"
  return ($LASTEXITCODE -eq 0 -and $out -match 'The signature is timestamped:')
}

function Invoke-ScanCode([string] $ToolDir, [string] $JarPath, [string] $Heap, [string] $FilePath) {
  $leaf = Split-Path -Leaf $FilePath
  for ($attempt = 1; $attempt -le 3; $attempt += 1) {
    Write-Host "Malware scan ($attempt/3): $leaf"
    $res = Invoke-CodeSignTool $ToolDir $JarPath $Heap (@('scan_code') + $AuthArgs + @("-input_file_path=$FilePath"))
    if ($res.Output -match 'code object is a malware') {
      throw "eSigner malware scanner rejected $leaf"
    }
    if ($res.ExitCode -eq 0 -and $res.Output -match 'code object is not a malware\. You can proceed signing this code object') {
      return
    }
    if ($attempt -lt 3) {
      Write-Warning "CodeSignTool scan_code for $leaf did not confirm clean (attempt $attempt/3); retrying in 10s..."
      Start-Sleep -Seconds 10
    }
  }
  throw "CodeSignTool scan_code failed for $leaf after 3 attempts"
}

$cst = Ensure-CodeSignTool $WorkDir

try {
  if ($Action -eq 'batch-sign') {
    $allPe = New-Object System.Collections.Generic.List[string]
    foreach ($dir in $AppDirs) {
      if (-not (Test-Path -LiteralPath $dir -PathType Container)) { throw "App directory not found: $dir" }
      $found = @(Get-ChildItem -LiteralPath $dir -Recurse -File | Where-Object { $_.Extension -in '.exe', '.dll' } | Sort-Object FullName)
      if ($found.Count -eq 0) { throw "Found no PE files under $dir" }
      foreach ($f in $found) { $allPe.Add($f.FullName) }
    }
    foreach ($uninst in $Uninstallers) {
      if (-not (Test-Path -LiteralPath $uninst -PathType Leaf)) { throw "Uninstaller not found: $uninst" }
      $allPe.Add((Resolve-Path -LiteralPath $uninst).Path)
    }

    $inDir = Join-Path $WorkDir 'batch-in'
    $outDir = Join-Path $WorkDir 'batch-out'
    Remove-Item -LiteralPath $inDir -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $outDir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Path $inDir -Force | Out-Null
    New-Item -ItemType Directory -Path $outDir -Force | Out-Null

    $map = New-Object System.Collections.Generic.List[object]
    $skipped = 0
    $idx = 0
    foreach ($filePath in $allPe) {
      if (Test-ValidTimestampedSignature $filePath) {
        $skipped += 1
        continue
      }
      $idx += 1
      $ext = [IO.Path]::GetExtension($filePath).ToLowerInvariant()
      $flatName = ('{0:D4}{1}' -f $idx, $ext)
      Copy-Item -LiteralPath $filePath -Destination (Join-Path $inDir $flatName) -Force
      $map.Add([pscustomobject]@{ name = $flatName; path = $filePath })
    }

    Write-Host "Pass 1 PE scan: $($allPe.Count) total, $skipped already validly signed (skipped), $($map.Count) to sign."
    if ($map.Count -eq 0) {
      throw 'Expected at least Legato.exe and Uninstall.exe to require signing, but found 0 unsigned PE files'
    }
    if ($map.Count -gt 100) {
      throw "Found $($map.Count) unsigned PE files (>100 batch_sign limit). Check that Microsoft runtime DLLs carry valid signatures."
    }

    $scanRequired = $null
    for ($attempt = 1; $attempt -le 3; $attempt += 1) {
      $scanSettings = Invoke-CodeSignTool $cst.Dir $cst.Jar '4G' (@('get_scan_settings') + $AuthArgs)
      if ($scanSettings.ExitCode -eq 0 -and $scanSettings.Output -match 'malware scan settings enabled:\s*(true|false)') {
        $scanRequired = $Matches[1].ToLowerInvariant() -eq 'true'
        break
      }
      if ($attempt -lt 3) {
        Write-Warning "CodeSignTool get_scan_settings failed (attempt $attempt/3); retrying in 10s..."
        Start-Sleep -Seconds 10
      }
    }
    if ($null -eq $scanRequired) {
      throw 'CodeSignTool get_scan_settings failed after 3 attempts'
    }

    if ($scanRequired) {
      foreach ($entry in $map) {
        Invoke-ScanCode $cst.Dir $cst.Jar '4G' (Join-Path $inDir $entry.name)
      }
    }

    $batchOk = $false
    $totpSlice = 0L
    for ($attempt = 1; $attempt -le 2; $attempt += 1) {
      Get-ChildItem -LiteralPath $outDir -Force -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
      $batch = Invoke-CodeSignTool $cst.Dir $cst.Jar '4G' (@('batch_sign') + $AuthArgs + @(
        "-totp_secret=$env:ES_TOTP_SECRET",
        "-input_dir_path=$inDir",
        "-output_dir_path=$outDir"
      ))
      $totpSlice = [math]::Floor([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() / 30)
      $missing = @()
      if ($batch.ExitCode -eq 0 -and $batch.Output -notmatch '(?m)^\s*(Error|Exception)\b') {
        foreach ($entry in $map) {
          $signedCopy = Join-Path $outDir $entry.name
          if (-not (Test-Path -LiteralPath $signedCopy -PathType Leaf) -or (Get-Item -LiteralPath $signedCopy).Length -eq 0) {
            $missing += "$($entry.name) ($($entry.path))"
          }
        }
        if ($missing.Count -eq 0) {
          $batchOk = $true
          break
        }
      }
      if ($attempt -lt 2 -and ($batch.Output -match 'OTP|totp|expired|already used' -or $missing.Count -gt 0)) {
        Write-Warning "CodeSignTool batch_sign did not complete cleanly (attempt $attempt/2); waiting for next 30s slice..."
        Wait-NextTotpSlice $totpSlice
        continue
      }
      if ($missing.Count -gt 0) {
        throw "CodeSignTool left missing or empty signed outputs:`n$($missing -join "`n")"
      }
      throw "CodeSignTool batch_sign failed (exit $($batch.ExitCode))"
    }
    if (-not $batchOk) { throw 'CodeSignTool batch_sign did not complete' }

    foreach ($entry in $map) {
      Copy-Item -LiteralPath (Join-Path $outDir $entry.name) -Destination $entry.path -Force
    }

    $bad = @()
    foreach ($filePath in $allPe) {
      if (-not (Test-ValidTimestampedSignature $filePath)) {
        $bad += $filePath
      }
    }
    if ($bad.Count -gt 0) {
      throw "PE files without a valid, embedded, timestamped signature:`n$($bad -join "`n")"
    }

    foreach ($dir in $AppDirs) {
      $exePath = Join-Path $dir 'Legato.exe'
      $sig = Get-AuthenticodeSignature -LiteralPath $exePath
      if ($null -eq $sig.SignerCertificate -or [string]::IsNullOrWhiteSpace($sig.SignerCertificate.Subject)) {
        throw "Legato.exe is missing a signer certificate subject: $exePath"
      }
      Write-Host "Verified $exePath signed by: $($sig.SignerCertificate.Subject)"
    }

    $stateDir = Split-Path -Parent $StateFile
    if ($stateDir) { New-Item -ItemType Directory -Path $stateDir -Force | Out-Null }
    @{
      scan_required = $scanRequired
      totp_slice = $totpSlice
    } | ConvertTo-Json | Set-Content -LiteralPath $StateFile -Encoding utf8
  } elseif ($Action -eq 'sign-installers') {
    if ($Installers.Count -eq 0) { throw 'No installers supplied to sign-installers' }
    $scanRequired = $false
    $lastSlice = 0L
    if (Test-Path -LiteralPath $StateFile -PathType Leaf) {
      $state = Get-Content -LiteralPath $StateFile -Raw | ConvertFrom-Json
      $scanRequired = [bool]$state.scan_required
      $lastSlice = [long]$state.totp_slice
    }

    $instOutDir = Join-Path $WorkDir 'installer-out'
    Remove-Item -LiteralPath $instOutDir -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Path $instOutDir -Force | Out-Null

    foreach ($installer in $Installers) {
      if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
        throw "Windows installer not found: $installer"
      }
      if ($scanRequired) {
        Invoke-ScanCode $cst.Dir $cst.Jar '6G' $installer
      }
      Wait-NextTotpSlice $lastSlice
      $leaf = Split-Path -Leaf $installer
      $signedInstaller = Join-Path $instOutDir $leaf
      $signedOk = $false
      for ($attempt = 1; $attempt -le 2; $attempt += 1) {
        Remove-Item -LiteralPath $signedInstaller -Force -ErrorAction SilentlyContinue
        $signRes = Invoke-CodeSignTool $cst.Dir $cst.Jar '6G' (@('sign') + $AuthArgs + @(
          "-totp_secret=$env:ES_TOTP_SECRET",
          "-input_file_path=$installer",
          "-output_dir_path=$instOutDir"
        ))
        $lastSlice = [math]::Floor([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() / 30)
        $hasOutput = (Test-Path -LiteralPath $signedInstaller -PathType Leaf) -and ((Get-Item -LiteralPath $signedInstaller).Length -gt 0)
        if ($signRes.ExitCode -eq 0 -and $signRes.Output -notmatch '(?m)^\s*(Error|Exception)\b' -and $hasOutput) {
          $signedOk = $true
          break
        }
        if ($attempt -lt 2 -and ($signRes.Output -match 'OTP|totp|expired|already used' -or -not $hasOutput)) {
          Write-Warning "CodeSignTool sign for $leaf did not complete cleanly (attempt $attempt/2); waiting for next 30s slice..."
          Wait-NextTotpSlice $lastSlice
          continue
        }
        if (-not $hasOutput) {
          throw "CodeSignTool produced no signed installer at $signedInstaller"
        }
        throw "CodeSignTool sign failed for $leaf (exit $($signRes.ExitCode))"
      }
      if (-not $signedOk) { throw "CodeSignTool sign did not complete for $leaf" }

      Move-Item -LiteralPath $signedInstaller -Destination $installer -Force
      if (-not (Test-ValidTimestampedSignature $installer)) {
        throw "Signed Windows installer failed signtool verification: $installer"
      }
      $sig = Get-AuthenticodeSignature -LiteralPath $installer
      if ($null -eq $sig.SignerCertificate -or [string]::IsNullOrWhiteSpace($sig.SignerCertificate.Subject)) {
        throw "Windows installer is missing a signer certificate subject: $installer"
      }
      Write-Host "Installer $leaf signed by: $($sig.SignerCertificate.Subject)"
    }
  }
} finally {
  if ($cst -and $cst.Dir) {
    Remove-Item -LiteralPath (Join-Path $cst.Dir 'logs') -Recurse -Force -ErrorAction SilentlyContinue
  }
}
