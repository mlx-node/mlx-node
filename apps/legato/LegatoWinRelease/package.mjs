#!/usr/bin/env node
/**
 * CLI wrapper for building and verifying Legato for Windows NSIS installers.
 *
 * Usage:
 *   node package.mjs uninstaller --app <dir> --out <Uninstall.exe> --version <ver> --arch <x64|arm64> --icon <ico>
 *   node package.mjs installer   --app <dir> --out <setup.exe>     --version <ver> --arch <x64|arm64> --icon <ico> [--signed-uninstaller <Uninstall.exe>]
 *   node package.mjs verify      --installer <setup.exe>           --version <ver> --arch <x64|arm64>
 */

import { buildWindowsInstaller, buildWindowsUninstaller, verifyWindowsInstaller } from './nsis.mjs';

function parseFlags(argv) {
  const flags = {};
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (!arg.startsWith('--')) {
      throw new Error(`Unexpected positional argument: ${arg}`);
    }
    const key = arg.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) {
      throw new Error(`Missing value for --${key}`);
    }
    flags[key] = next;
    i += 1;
  }
  return flags;
}

function required(flags, key) {
  const val = flags[key];
  if (!val) throw new Error(`Missing required flag --${key}`);
  return val;
}

const [cmd, ...rest] = process.argv.slice(2);
const flags = parseFlags(rest);

switch (cmd) {
  case 'uninstaller': {
    const out = buildWindowsUninstaller({
      appPath: required(flags, 'app'),
      uninstallerPath: required(flags, 'out'),
      version: required(flags, 'version'),
      arch: required(flags, 'arch'),
      iconPath: required(flags, 'icon'),
    });
    console.log(`Built uninstaller: ${out}`);
    break;
  }
  case 'installer': {
    const out = buildWindowsInstaller({
      appPath: required(flags, 'app'),
      outFile: required(flags, 'out'),
      version: required(flags, 'version'),
      arch: required(flags, 'arch'),
      iconPath: required(flags, 'icon'),
      signedUninstallerPath: flags['signed-uninstaller'] ?? null,
    });
    console.log(`Built installer: ${out}`);
    break;
  }
  case 'verify': {
    const info = verifyWindowsInstaller(
      required(flags, 'installer'),
      required(flags, 'version'),
      required(flags, 'arch'),
    );
    console.log(`Verified installer: ${info.path} (${(info.size / (1024 * 1024)).toFixed(2)} MiB)`);
    break;
  }
  default:
    console.error('Usage: node package.mjs <uninstaller|installer|verify> [flags]');
    process.exit(1);
}
