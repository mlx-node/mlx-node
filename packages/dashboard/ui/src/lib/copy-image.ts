/** A copy started by the key within this many ms makes a `copy` event that follows it the same press. */
const KEY_COPY_WINDOW_MS = 300;

let keyCopyAt = -Infinity;

/** macOS copies with ⌘C; every other platform with Ctrl+C. */
export function isMac(): boolean {
  return typeof navigator !== 'undefined' && navigator.userAgent.includes('Mac');
}

/** `aria-keyshortcuts` of the copy key. */
export function copyKeyShortcut(): string {
  return isMac() ? 'Meta+C' : 'Control+C';
}

/** ⌘C on macOS, Ctrl+C elsewhere, with no Shift or Alt. */
export function isCopyKey(event: {
  key: string;
  metaKey: boolean;
  ctrlKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}): boolean {
  const mac = isMac();
  return (mac ? event.metaKey : event.ctrlKey) && !event.shiftKey && !event.altKey && event.key.toLowerCase() === 'c';
}

/** Marks a copy the key started, so the Edit menu's `copy` event for the same press copies nothing twice. */
export function noteKeyCopy(): void {
  keyCopyAt = performance.now();
}

/**
 * Whether a `copy` event should copy the picture: no key copy just started it, and no text is selected. The listener
 * never calls `preventDefault`, so a failed write leaves the clipboard as it was.
 */
export function menuCopyWanted(): boolean {
  if (performance.now() - keyCopyAt < KEY_COPY_WINDOW_MS) return false;
  return document.getSelection()?.isCollapsed ?? true;
}

/** Whether text is selected inside `node`: the copy key then copies that text, never the picture. */
export function selectionInside(node: Node): boolean {
  const selection = document.getSelection();
  return (
    selection !== null && !selection.isCollapsed && selection.anchorNode !== null && node.contains(selection.anchorNode)
  );
}

/** Whether this window can put a picture on the clipboard. */
export function canCopyImages(): boolean {
  return (
    typeof ClipboardItem !== 'undefined' &&
    typeof navigator !== 'undefined' &&
    typeof navigator.clipboard?.write === 'function'
  );
}

/** The picture as PNG, the one image type the clipboard takes: a PNG as it is, anything else drawn once. */
export async function pngOf(blob: Blob): Promise<Blob> {
  if (blob.type === 'image/png') return blob;
  const bitmap = await createImageBitmap(blob);
  try {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d');
    if (ctx === null) throw new Error('No 2D canvas');
    ctx.drawImage(bitmap, 0, 0);
    return await canvas.convertToBlob({ type: 'image/png' });
  } finally {
    bitmap.close();
  }
}

/**
 * Puts the picture on the clipboard as PNG. Call it in the click or key handler before any `await`: the write must
 * start inside the user gesture, so the PNG goes into the `ClipboardItem` as a Promise.
 */
export function copyImage(blob: Blob): Promise<void> {
  if (!canCopyImages()) return Promise.reject(new Error('This window cannot put pictures on the clipboard'));
  return navigator.clipboard.write([new ClipboardItem({ 'image/png': pngOf(blob) })]);
}
