import type { ImageRecord } from '../../lib/images/types';

const MAX_NAME = 48;

function isNameChar(ch: string): boolean {
  return ch.toLowerCase() !== ch.toUpperCase() || (ch >= '0' && ch <= '9');
}

/** `a-lighthouse-on-a-black-cliff.png`: the first words of the prompt. */
export function pictureFileName(record: ImageRecord): string {
  let name = '';
  for (const ch of record.prompt) {
    if (name.length >= MAX_NAME) break;
    if (isNameChar(ch)) name += ch.toLowerCase();
    else if (name !== '' && !name.endsWith('-')) name += '-';
  }
  if (name.endsWith('-')) name = name.slice(0, -1);
  const type = record.mimeType.slice('image/'.length);
  return `${name === '' ? 'picture' : name}.${type === 'jpeg' ? 'jpg' : type}`;
}

/** Hands the picture to the window's download, which asks where to put it. */
export function savePicture(record: ImageRecord, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = pictureFileName(record);
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
