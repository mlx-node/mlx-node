/**
 * What this device is, as Remote names it: a Mac, an RTX Spark, a DGX Spark, or a plain device. Read in-process,
 * never by running a program, so it costs well under a millisecond at launch.
 */

import { readdirSync, readFileSync } from 'node:fs';
import { cpus } from 'node:os';

import type { DeviceKind } from '@mlx-node/dashboard';

const NVIDIA_GPUS_DIR = '/proc/driver/nvidia/gpus';
const MODEL_PREFIX = 'Model:';

const LABELS: Readonly<Record<DeviceKind, string>> = {
  mac: 'Mac',
  'rtx-spark': 'RTX Spark',
  'dgx-spark': 'DGX Spark',
  device: 'Device',
};

export interface DeviceKindSources {
  platform: NodeJS.Platform;
  /** `os.cpus()`: on Windows its model is the registry's ProcessorNameString. */
  cpus: () => ReadonlyArray<{ model: string }>;
  readDir: (path: string) => readonly string[];
  readText: (path: string) => string;
}

const SYSTEM_SOURCES: DeviceKindSources = {
  platform: process.platform,
  cpus,
  readDir: (path) => readdirSync(path),
  readText: (path) => readFileSync(path, 'utf8'),
};

/** The value of the `Model:` line of a `/proc/driver/nvidia/gpus/<bus>/information` file, or null. */
function nvidiaGpuModel(information: string): string | null {
  for (const line of information.split('\n')) {
    const trimmed = line.trim();
    if (trimmed.startsWith(MODEL_PREFIX)) return trimmed.slice(MODEL_PREFIX.length).trim();
  }
  return null;
}

/**
 * A Mac on macOS; an RTX Spark when Windows names the CPU `NVIDIA RTX Spark …`; a DGX Spark when the NVIDIA driver on
 * Linux lists a GB10. Anything else, or any read that fails, is a plain device.
 */
export function detectDeviceKind(sources: Partial<DeviceKindSources> = {}): DeviceKind {
  const { platform, cpus: readCpus, readDir, readText } = { ...SYSTEM_SOURCES, ...sources };
  if (platform === 'darwin') return 'mac';
  try {
    if (platform === 'win32') {
      return (readCpus()[0]?.model ?? '').includes('RTX Spark') ? 'rtx-spark' : 'device';
    }
    if (platform === 'linux') {
      for (const gpu of readDir(NVIDIA_GPUS_DIR)) {
        const model = nvidiaGpuModel(readText(`${NVIDIA_GPUS_DIR}/${gpu}/information`));
        if (model !== null && model.includes('GB10')) return 'dgx-spark';
      }
    }
  } catch {
    // No NVIDIA driver, or the files moved: a plain device.
  }
  return 'device';
}

/** `Mac`, `RTX Spark`, `DGX Spark` or `Device`: the mDNS `hw` label, and the label at the start of a sentence. */
export function deviceKindLabel(kind: DeviceKind): string {
  return LABELS[kind];
}

/** The label mid-sentence: `this ${deviceKindNoun(kind)}`. */
export function deviceKindNoun(kind: DeviceKind): string {
  return kind === 'device' ? 'device' : LABELS[kind];
}

function isDeviceKind(value: string): value is DeviceKind {
  return value === 'mac' || value === 'rtx-spark' || value === 'dgx-spark' || value === 'device';
}

/** A peer's mDNS `hw` label. Portato 0.0.31 sends `Mac` or its platform name (`win32`), which reads as a device. */
export function deviceKindFromLabel(label: string | undefined): DeviceKind {
  if (label === LABELS.mac) return 'mac';
  if (label === LABELS['rtx-spark']) return 'rtx-spark';
  if (label === LABELS['dgx-spark']) return 'dgx-spark';
  return 'device';
}

/** A `deviceKind` reply field: null when the host sent none, `device` for a kind this build does not know. */
export function parseDeviceKindField(value: unknown): DeviceKind | null {
  if (typeof value !== 'string') return null;
  return isDeviceKind(value) ? value : 'device';
}
