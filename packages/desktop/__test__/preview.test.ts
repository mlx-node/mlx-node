import { describe, expect, it } from 'vite-plus/test';

import {
  createPreviewStore,
  decidePreview,
  isPreviewId,
  PREVIEW_CSP,
  PREVIEW_KEEP,
  PREVIEW_MAX_BYTES,
  PREVIEW_PARTITION,
  previewFileName,
  previewIdIn,
  previewIdOf,
  previewUrl,
} from '../src/main/preview.js';

const ID = '0f8fad5b-d9cb-469f-a165-70867728950e';

function counter(): () => string {
  let n = 0;
  return () => {
    n += 1;
    return `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`;
  };
}

describe('preview store', () => {
  it('keeps html and svg, each under a fresh id', () => {
    const store = createPreviewStore(counter());
    const page = store.put('html', '<p>hi</p>');
    const drawing = store.put('svg', '<svg/>');
    expect(page).not.toBeNull();
    expect(drawing).not.toBe(page);
    expect(store.get(page!)).toEqual({ kind: 'html', code: '<p>hi</p>' });
    expect(store.get(drawing!)).toEqual({ kind: 'svg', code: '<svg/>' });
  });

  it('mints a random UUID by default', () => {
    const id = createPreviewStore().put('html', 'x');
    expect(isPreviewId(id)).toBe(true);
  });

  it('keeps the last 16 and evicts the oldest', () => {
    const store = createPreviewStore(counter());
    const ids = Array.from({ length: PREVIEW_KEEP + 2 }, (_, n) => store.put('html', String(n))!);
    expect(PREVIEW_KEEP).toBe(16);
    expect(store.get(ids[0]!)).toBeNull();
    expect(store.get(ids[1]!)).toBeNull();
    expect(store.get(ids[2]!)).toEqual({ kind: 'html', code: '2' });
    expect(store.get(ids.at(-1)!)).toEqual({ kind: 'html', code: String(PREVIEW_KEEP + 1) });
  });

  it('refuses code over 4 MiB of UTF-8, an unknown kind, and a non-string', () => {
    const store = createPreviewStore(counter());
    expect(PREVIEW_MAX_BYTES).toBe(4 * 1024 * 1024);
    expect(store.put('html', 'a'.repeat(PREVIEW_MAX_BYTES))).not.toBeNull();
    expect(store.put('html', 'a'.repeat(PREVIEW_MAX_BYTES + 1))).toBeNull();
    // Two UTF-8 bytes per character: under the limit in characters, over it in bytes.
    expect(store.put('html', 'é'.repeat(PREVIEW_MAX_BYTES / 2 + 1))).toBeNull();
    for (const kind of ['xml', 'HTML', '', null, 1]) expect(store.put(kind, '<svg/>'), String(kind)).toBeNull();
    for (const code of [null, undefined, 42, ['<p>']]) expect(store.put('html', code), String(code)).toBeNull();
  });

  it('lives in memory', () => {
    expect(PREVIEW_PARTITION).toBe('preview');
    expect(PREVIEW_PARTITION.startsWith('persist:')).toBe(false);
  });
});

describe('preview addresses', () => {
  it('reads a lower-case UUID only', () => {
    expect(isPreviewId(ID)).toBe(true);
    for (const id of [ID.toUpperCase(), ID.slice(1), `${ID}0`, ID.split('-').join('x'), '', 42, null, '../etc']) {
      expect(isPreviewId(id), String(id)).toBe(false);
    }
  });

  it('builds and reads exactly preview://<id>/', () => {
    expect(previewUrl(ID)).toBe(`preview://${ID}/`);
    expect(previewIdOf(previewUrl(ID))).toBe(ID);
    for (const url of [
      `preview://${ID}`,
      `preview://${ID}/x`,
      `preview://${ID}/#a`,
      `preview://${ID}/?a`,
      `preview://nope/`,
      `https://${ID}/`,
      '',
    ]) {
      expect(previewIdOf(url), url).toBeNull();
    }
  });

  it('reads the id of the page address with a query or a hash, not another path', () => {
    expect(previewIdIn(`preview://${ID}/`)).toBe(ID);
    expect(previewIdIn(`preview://${ID}/#level-2`)).toBe(ID);
    expect(previewIdIn(`preview://${ID}/?seed=1`)).toBe(ID);
    for (const url of [`preview://${ID}/game.js`, `preview://${ID}`, `app://mlx/`, `https://${ID}/`, 'x']) {
      expect(previewIdIn(url), url).toBeNull();
    }
  });

  it('names the temp file by the id and the kind alone', () => {
    expect(previewFileName(ID, 'html')).toBe(`${ID}.html`);
    expect(previewFileName(ID, 'svg')).toBe(`${ID}.svg`);
  });
});

describe('preview responses', () => {
  const store = createPreviewStore(() => ID);
  store.put('html', '<title>Game</title>');

  it('serves the stored code with its type', () => {
    expect(decidePreview(store, `preview://${ID}/`)).toEqual({
      status: 200,
      contentType: 'text/html; charset=utf-8',
      body: '<title>Game</title>',
    });
    const drawing = createPreviewStore(() => ID);
    drawing.put('svg', '<svg/>');
    expect(decidePreview(drawing, `preview://${ID}/`)).toEqual({
      status: 200,
      contentType: 'image/svg+xml',
      body: '<svg/>',
    });
  });

  it('answers 404 for an unknown id or any other path', () => {
    for (const url of [
      'preview://00000000-0000-4000-8000-000000000000/',
      `preview://${ID}/index.html`,
      `preview://${ID}//`,
      'preview://x/',
      `app://mlx/`,
      'nonsense',
    ]) {
      expect(decidePreview(store, url), url).toEqual({ status: 404 });
    }
  });

  it('lets a page run its own script and load from an https CDN, and nothing else', () => {
    const rules = new Map(
      PREVIEW_CSP.split('; ').map((rule) => {
        const space = rule.indexOf(' ');
        return [rule.slice(0, space), rule.slice(space + 1)] as const;
      }),
    );
    expect(rules.get('default-src')).toBe("'none'");
    expect(rules.get('script-src')).toBe("'unsafe-inline' 'unsafe-eval' https: blob: data:");
    expect(rules.get('connect-src')).toBe('https: data: blob:');
    expect(rules.get('frame-src')).toBe("'none'");
    expect(rules.get('form-action')).toBe("'none'");
    expect(rules.get('base-uri')).toBe("'none'");
    for (const sources of rules.values()) {
      expect(sources).not.toContain('app:');
      expect(sources).not.toContain('file:');
      expect(sources).not.toContain("'self'");
      expect(sources).not.toContain('*');
    }
  });
});
