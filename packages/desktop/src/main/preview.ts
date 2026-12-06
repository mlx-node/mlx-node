/**
 * The code-block preview: the page hands MAIN an `html` or `svg` block, MAIN keeps it in memory and serves it at
 * `preview://<id>/` on the preview session only. Electron-free so every rule is testable; `window.ts` and
 * `protocol.ts` do the I/O.
 */

/** The scheme the preview session serves. Registered as privileged with `app` in `protocol.ts`. */
export const PREVIEW_SCHEME = 'preview';

/** No `persist:`: the session lives in memory, so a preview keeps no cookies or storage past quit. */
export const PREVIEW_PARTITION = 'preview';

/** Code over this many UTF-8 bytes is refused. */
export const PREVIEW_MAX_BYTES = 4 * 1024 * 1024;

/** The store keeps this many previews; a new one evicts the oldest that no open page shows. */
export const PREVIEW_KEEP = 16;

export type PreviewKind = 'html' | 'svg';

export interface Preview {
  kind: PreviewKind;
  code: string;
}

export function isPreviewKind(value: unknown): value is PreviewKind {
  return value === 'html' || value === 'svg';
}

function isHexCode(code: number): boolean {
  return (code >= 0x30 && code <= 0x39) || (code >= 0x61 && code <= 0x66);
}

/** A lower-case `crypto.randomUUID()`: 36 characters, dashes at 8, 13, 18 and 23, hex elsewhere. */
export function isPreviewId(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== 36) return false;
  for (let at = 0; at < 36; at += 1) {
    const dash = at === 8 || at === 13 || at === 18 || at === 23;
    const code = value.charCodeAt(at);
    if (dash ? code !== 0x2d : !isHexCode(code)) return false;
  }
  return true;
}

export function previewUrl(id: string): string {
  return `${PREVIEW_SCHEME}://${id}/`;
}

/** The id of exactly `preview://<id>/`, or null. */
export function previewIdOf(url: string): string | null {
  const prefix = `${PREVIEW_SCHEME}://`;
  if (!url.startsWith(prefix) || !url.endsWith('/')) return null;
  const id = url.slice(prefix.length, url.length - 1);
  return isPreviewId(id) ? id : null;
}

/** The id of a `preview://<id>/` address that may carry a query or a hash, or null for any other address or path. */
export function previewIdIn(address: string): string | null {
  let url: URL;
  try {
    url = new URL(address);
  } catch {
    return null;
  }
  return url.protocol === `${PREVIEW_SCHEME}:` && url.pathname === '/' && isPreviewId(url.host) ? url.host : null;
}

export interface PreviewStore {
  /** Keeps the code and returns its id, or null when the kind is unknown or the code is not a string or too large. */
  put(kind: unknown, code: unknown): string | null;
  get(id: string): Preview | null;
}

/**
 * `shown` names the previews an open page shows now. Those are never evicted: a tab reloads and opens in the browser
 * by its id for as long as it is open, however many previews came after it.
 */
export function createPreviewStore(
  randomId: () => string = () => crypto.randomUUID(),
  shown: () => ReadonlySet<string> = () => new Set(),
): PreviewStore {
  const previews = new Map<string, Preview>();
  return {
    put(kind, code) {
      if (!isPreviewKind(kind) || typeof code !== 'string') return null;
      if (Buffer.byteLength(code, 'utf8') > PREVIEW_MAX_BYTES) return null;
      const id = randomId();
      previews.set(id, { kind, code });
      if (previews.size <= PREVIEW_KEEP) return id;
      const open = shown();
      for (const old of previews.keys()) {
        if (previews.size <= PREVIEW_KEEP) break;
        if (old !== id && !open.has(old)) previews.delete(old);
      }
      return id;
    },
    get(id) {
      return previews.get(id) ?? null;
    },
  };
}

/**
 * The policy of every preview response. A preview may run its own inline script and load a library or a font from
 * an `https:` CDN; it cannot reach `app://`, a local file, a frame, or post a form.
 */
export const PREVIEW_CSP = [
  "default-src 'none'",
  "script-src 'unsafe-inline' 'unsafe-eval' https: blob: data:",
  "style-src 'unsafe-inline' https: data:",
  'img-src https: data: blob:',
  'font-src https: data:',
  'media-src https: data: blob:',
  'connect-src https: data: blob:',
  'worker-src blob:',
  "frame-src 'none'",
  "form-action 'none'",
  "base-uri 'none'",
].join('; ');

const CONTENT_TYPE: Record<PreviewKind, string> = {
  html: 'text/html; charset=utf-8',
  svg: 'image/svg+xml',
};

export type PreviewResponse = { status: 200; contentType: string; body: string } | { status: 404 };

/** What `preview://` answers for a request URL: the stored code at `preview://<known id>/`, else 404. */
export function decidePreview(store: PreviewStore, requestUrl: string): PreviewResponse {
  const id = previewIdIn(requestUrl);
  const preview = id === null ? null : store.get(id);
  if (preview === null) return { status: 404 };
  return { status: 200, contentType: CONTENT_TYPE[preview.kind], body: preview.code };
}

/** The temp file "Open in browser" writes: `<id>.html` or `<id>.svg`, nothing from the page but the checked id. */
export function previewFileName(id: string, kind: PreviewKind): string {
  return `${id}.${kind}`;
}

/** The folder under the OS temp folder that holds those files. */
export const PREVIEW_TEMP_FOLDER = 'portato-preview';
