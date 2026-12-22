import { useLayoutEffect, useState, type RefObject } from 'react';

export interface TextSize {
  width: number;
  height: number;
}

export interface TextSizes {
  /** The texts these sizes are of. */
  signature: string;
  byKey: ReadonlyMap<string, TextSize>;
}

/**
 * The sizes of the texts a plot must make room for, by their `data-size` key, read from hidden copies inside `ref`. They
 * are read after the texts changed and before the page paints: until then `signature` is the one before, or null.
 */
export function useTextSizes(ref: RefObject<HTMLElement | null>, signature: string): TextSizes | null {
  const [sizes, setSizes] = useState<TextSizes | null>(null);
  useLayoutEffect(() => {
    const read = (): void => {
      const next = new Map<string, TextSize>();
      for (const copy of ref.current?.querySelectorAll<HTMLElement>('[data-size]') ?? []) {
        next.set(copy.dataset.size ?? '', { width: copy.offsetWidth, height: copy.offsetHeight });
      }
      setSizes((now) => {
        const same =
          now !== null &&
          now.signature === signature &&
          Array.from(next).every(([key, size]) => {
            const old = now.byKey.get(key);
            return old !== undefined && old.width === size.width && old.height === size.height;
          });
        return same ? now : { signature, byKey: next };
      });
    };
    read();
    // The widths change once when the web font arrives.
    document.fonts?.addEventListener('loadingdone', read);
    return () => document.fonts?.removeEventListener('loadingdone', read);
  }, [ref, signature]);
  return sizes;
}
