/**
 * @vitest-environment happy-dom
 */

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { FILE_PATH_FOUND_MESSAGE, FILE_PATH_MESSAGE, findFile } from '../ui/src/lib/attach-file.js';
import { type StubbedApi, stubApi } from './render.js';

const CLIP = new File([new Uint8Array([0, 1])], 'clip.mp4', { type: 'video/mp4' });
let api: StubbedApi | undefined;
let off: (() => void) | undefined;

/** Plays the preload: answers each request with `path`, after an answer to some other request. */
function desktop(path: string | null): unknown[] {
  const files: unknown[] = [];
  const onMessage = (event: MessageEvent): void => {
    const data = event.data as { type?: unknown; requestId?: unknown; file?: unknown };
    if (data?.type !== FILE_PATH_MESSAGE) return;
    files.push(data.file);
    for (const reply of [
      { requestId: 'someone-else', path: '/wrong' },
      { requestId: data.requestId, path },
    ]) {
      window.dispatchEvent(
        new MessageEvent('message', { data: { type: FILE_PATH_FOUND_MESSAGE, ...reply }, source: window }),
      );
    }
  };
  window.addEventListener('message', onMessage);
  off = () => window.removeEventListener('message', onMessage);
  return files;
}

afterEach(() => {
  off?.();
  api?.();
  off = undefined;
  api = undefined;
  vi.useRealTimers();
});

describe('findFile', () => {
  it('asks the preload for the path of that file, then the host about the path', async () => {
    const paths: string[] = [];
    const reply = { ok: true, path: '/real/clip.mp4', name: 'clip.mp4', bytes: 2 };
    api = stubApi({ '/chat/work/attach-file': reply }, { onCall: (call) => paths.push(call.path) });
    const files = desktop('/m/my clip.mp4');
    expect(await findFile(CLIP)).toEqual(reply);
    expect(files).toEqual([CLIP]);
    expect(paths).toEqual(['/api/chat/work/attach-file?path=%2Fm%2Fmy%20clip.mp4']);
  });

  it('a file with no path, or no desktop app to ask, is `none`', async () => {
    desktop(null);
    expect(await findFile(CLIP)).toBe('none');
    off?.();
    vi.useFakeTimers();
    const asked = findFile(CLIP);
    await vi.runAllTimersAsync();
    expect(await asked).toBe('none');
  });
});
