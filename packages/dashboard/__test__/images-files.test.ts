/**
 * @vitest-environment happy-dom
 */

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { decodeBase64Blob } from '../ui/src/lib/images/files.js';

const originalFromBase64 = (Uint8Array as Uint8ArrayConstructor & { fromBase64?: unknown }).fromBase64;

afterEach(() => {
  Object.defineProperty(Uint8Array, 'fromBase64', {
    value: originalFromBase64,
    configurable: true,
    writable: true,
  });
});

describe('decodeBase64Blob', () => {
  const sample = Uint8Array.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0xff, 0x7f, 0x80]);
  const sampleBase64 = Buffer.from(sample).toString('base64');

  it('decodes base64 to a Blob with the exact bytes and mime type using Uint8Array.fromBase64', async () => {
    const blob = decodeBase64Blob(sampleBase64, 'image/png');
    expect(blob.type).toBe('image/png');
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(sample);
  });

  it('falls back cleanly to atob when Uint8Array.fromBase64 is unavailable', async () => {
    Object.defineProperty(Uint8Array, 'fromBase64', {
      value: undefined,
      configurable: true,
      writable: true,
    });
    const blob = decodeBase64Blob(sampleBase64, 'image/jpeg');
    expect(blob.type).toBe('image/jpeg');
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(sample);
  });
});
