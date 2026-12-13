import { useEffect, useState } from 'react';

import { browserPdfCodec } from '../../lib/pdf-pages';

/** Pages drawn for the Source pane; the rest of a longer PDF is counted, not drawn. */
export const PDF_PREVIEW_PAGES = 6;
const PAGE_PX = 1100;
const KEEP = 8;

export interface PdfPreviewPage {
  url: string;
  width: number;
  height: number;
}

export interface PdfPreview {
  status: 'loading' | 'ready' | 'failed';
  /** Page count, 0 until the file is open. */
  total: number;
  pages: readonly PdfPreviewPage[];
}

const LOADING: PdfPreview = { status: 'loading', total: 0, pages: [] };

/** Finished previews by the file's base64. The oldest is dropped past {@link KEEP} and its page URLs revoked. */
const done = new Map<string, PdfPreview>();

function remember(key: string, preview: PdfPreview): void {
  done.delete(key);
  done.set(key, preview);
  while (done.size > KEEP) {
    const oldest = done.keys().next().value;
    if (oldest === undefined) break;
    for (const page of done.get(oldest)?.pages ?? []) URL.revokeObjectURL(page.url);
    done.delete(oldest);
  }
}

function decodeBase64(base64: string): ArrayBuffer {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes.buffer;
}

/** The first pages of a PDF drawn on white, page by page as each is ready. */
export function usePdfPages(base64: string): PdfPreview {
  const [preview, setPreview] = useState<PdfPreview>(() => done.get(base64) ?? LOADING);

  useEffect(() => {
    const cached = done.get(base64);
    if (cached !== undefined) {
      setPreview(cached);
      return;
    }
    setPreview(LOADING);
    let stopped = false;
    const made: string[] = [];
    void (async () => {
      let doc: Awaited<ReturnType<typeof browserPdfCodec.open>> | null = null;
      try {
        doc = await browserPdfCodec.open(decodeBase64(base64));
        const total = doc.pages;
        const pages: PdfPreviewPage[] = [];
        if (!stopped) setPreview({ status: 'loading', total, pages: [] });
        for (let n = 1; n <= Math.min(total, PDF_PREVIEW_PAGES) && !stopped; n += 1) {
          const page = await doc.page(n);
          try {
            const width = PAGE_PX;
            const height = Math.max(1, Math.round((page.height / page.width) * PAGE_PX));
            const drawn = await page.draw(width, height);
            try {
              const url = URL.createObjectURL(await drawn.encode(0.86));
              if (stopped) {
                URL.revokeObjectURL(url);
                break;
              }
              made.push(url);
              pages.push({ url, width, height });
            } finally {
              drawn.close();
            }
          } finally {
            page.close();
          }
          if (!stopped) setPreview({ status: 'loading', total, pages: [...pages] });
        }
        if (stopped) return;
        const ready: PdfPreview = { status: 'ready', total, pages };
        remember(base64, ready);
        made.length = 0;
        setPreview(ready);
      } catch {
        if (!stopped) setPreview({ status: 'failed', total: 0, pages: [] });
      } finally {
        await doc?.close().catch(() => undefined);
      }
    })();
    return () => {
      stopped = true;
      // Pages of a draw that did not finish belong to no cache entry.
      for (const url of made) URL.revokeObjectURL(url);
    };
  }, [base64]);

  return preview;
}
