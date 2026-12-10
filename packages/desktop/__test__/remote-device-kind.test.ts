import { describe, expect, it } from 'vite-plus/test';

import {
  detectDeviceKind,
  deviceKindFromLabel,
  deviceKindLabel,
  deviceKindNoun,
  parseDeviceKindField,
  type DeviceKindSources,
} from '../src/remote/device-kind.js';

const GPUS = '/proc/driver/nvidia/gpus';

const failing = (): never => {
  throw new Error('must not be read');
};

function linux(files: Record<string, string> | null): Partial<DeviceKindSources> {
  return {
    platform: 'linux',
    cpus: failing,
    readDir: (path) => {
      if (files === null || path !== GPUS) throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
      return Object.keys(files);
    },
    readText: (path) => {
      for (const [bus, text] of Object.entries(files ?? {})) {
        if (path === `${GPUS}/${bus}/information`) return text;
      }
      throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
    },
  };
}

function windows(models: string[]): Partial<DeviceKindSources> {
  return {
    platform: 'win32',
    cpus: () => models.map((model) => ({ model })),
    readDir: failing,
    readText: failing,
  };
}

describe('detectDeviceKind', () => {
  it('is a Mac on macOS without reading anything', () => {
    expect(detectDeviceKind({ platform: 'darwin', cpus: failing, readDir: failing, readText: failing })).toBe('mac');
  });

  it("reads Windows' CPU name: an RTX Spark, else a device", () => {
    expect(detectDeviceKind(windows(['NVIDIA RTX Spark N1X (6144-core GPU, 20-core CPU)']))).toBe('rtx-spark');
    expect(detectDeviceKind(windows(['Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) CPU']))).toBe('device');
    expect(detectDeviceKind(windows([]))).toBe('device');
  });

  it("reads the NVIDIA driver's GPU model on Linux: a GB10 is a DGX Spark, else a device", () => {
    const information = (model: string): string =>
      `Model: \t\t ${model}\nIRQ:             0\nGPU UUID:        GPU-1234\nBus Location:    0000:01:00.0\n`;
    expect(detectDeviceKind(linux({ '000f:01:00.0': information('NVIDIA GB10') }))).toBe('dgx-spark');
    expect(detectDeviceKind(linux({ '0000:01:00.0': 'Model: NVIDIA GeForce RTX 4090\n' }))).toBe('device');
    expect(
      detectDeviceKind(
        linux({ '0000:01:00.0': information('NVIDIA GeForce RTX 4090'), '000f:01:00.0': information('NVIDIA GB10') }),
      ),
    ).toBe('dgx-spark');
    expect(detectDeviceKind(linux({ '0000:01:00.0': 'IRQ: 0\n' }))).toBe('device');
    expect(detectDeviceKind(linux({}))).toBe('device');
    expect(detectDeviceKind(linux(null))).toBe('device');
  });

  it('is a device on any other platform', () => {
    expect(detectDeviceKind({ platform: 'freebsd', cpus: failing, readDir: failing, readText: failing })).toBe(
      'device',
    );
  });
});

describe('device kind on the wire', () => {
  it('sends a label in mDNS `hw` and reads only exact labels back; 0.0.31 sends its platform name', () => {
    expect(deviceKindLabel('mac')).toBe('Mac');
    expect(deviceKindLabel('rtx-spark')).toBe('RTX Spark');
    expect(deviceKindLabel('dgx-spark')).toBe('DGX Spark');
    expect(deviceKindLabel('device')).toBe('Device');
    for (const kind of ['mac', 'rtx-spark', 'dgx-spark', 'device'] as const) {
      expect(deviceKindFromLabel(deviceKindLabel(kind))).toBe(kind);
    }
    expect(deviceKindFromLabel('win32')).toBe('device');
    expect(deviceKindFromLabel('linux')).toBe('device');
    expect(deviceKindFromLabel('mac')).toBe('device');
    expect(deviceKindFromLabel(undefined)).toBe('device');
  });

  it('names this device mid-sentence', () => {
    expect([deviceKindNoun('mac'), deviceKindNoun('rtx-spark'), deviceKindNoun('device')]).toEqual([
      'Mac',
      'RTX Spark',
      'device',
    ]);
  });

  it('reads a reply field: none when absent, a device for a kind this build does not know', () => {
    expect(parseDeviceKindField(undefined)).toBeNull();
    expect(parseDeviceKindField(7)).toBeNull();
    expect(parseDeviceKindField('dgx-spark')).toBe('dgx-spark');
    expect(parseDeviceKindField('jetson')).toBe('device');
  });
});
