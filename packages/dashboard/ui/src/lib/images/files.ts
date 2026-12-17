/** The bytes of saved pictures, read once and shown as `blob:` URLs. Unused ones stay for a while, newest first. */

import { useEffect, useState } from 'react';

import { getJson } from '../api';

export type ImageVariant = 'full' | 'thumb';

interface FileAnswer {
  mimeType: string;
  dataBase64: string;
}

interface Entry {
  url: string | null;
  bytes: number;
  users: number;
  blob: Promise<Blob>;
}

/** Bytes kept with no reader. A full picture is about 1.5 MB, a thumb about 60 KB; a given picture is its own thumb. */
const KEEP_BYTES: Record<ImageVariant, number> = { full: 32 * 1024 * 1024, thumb: 48 * 1024 * 1024 };

const cache: Record<ImageVariant, Map<string, Entry>> = { full: new Map(), thumb: new Map() };

interface Uint8ArrayWithFromBase64 {
  fromBase64?: (base64: string) => Uint8Array<ArrayBuffer>;
}

/** Decodes a base64 image payload into a Blob, preferring native `Uint8Array.fromBase64` when available. */
export function decodeBase64Blob(dataBase64: string, mimeType: string): Blob {
  const fromBase64 = (Uint8Array as Uint8ArrayConstructor & Uint8ArrayWithFromBase64).fromBase64;
  if (typeof fromBase64 === 'function') {
    return new Blob([fromBase64.call(Uint8Array, dataBase64)], { type: mimeType });
  }
  const binary = atob(dataBase64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return new Blob([bytes], { type: mimeType });
}

function decode(answer: FileAnswer): Blob {
  return decodeBase64Blob(answer.dataBase64, answer.mimeType);
}

function entryOf(id: string, variant: ImageVariant): Entry {
  const entries = cache[variant];
  const known = entries.get(id);
  if (known !== undefined) {
    entries.delete(id);
    entries.set(id, known);
    return known;
  }
  const entry: Entry = {
    url: null,
    bytes: 0,
    users: 0,
    blob: getJson<FileAnswer>(`/images/${encodeURIComponent(id)}/file?variant=${variant}`).then(decode),
  };
  entry.blob.then(
    (blob) => {
      // Dropped while it was read: no one would free the URL.
      if (entries.get(id) !== entry) return;
      entry.bytes = blob.size;
      entry.url = URL.createObjectURL(blob);
      if (entry.users === 0) trim(variant);
    },
    () => {
      if (entries.get(id) === entry) entries.delete(id);
    },
  );
  entries.set(id, entry);
  return entry;
}

function trim(variant: ImageVariant): void {
  const entries = cache[variant];
  let idle = 0;
  for (const entry of entries.values()) if (entry.users === 0) idle += entry.bytes;
  for (const [id, entry] of entries) {
    if (idle <= KEEP_BYTES[variant]) return;
    if (entry.users > 0) continue;
    if (entry.url !== null) URL.revokeObjectURL(entry.url);
    entries.delete(id);
    idle -= entry.bytes;
  }
}

/** The picture's bytes. Rejects when the file is gone. */
export function loadImageBlob(id: string, variant: ImageVariant): Promise<Blob> {
  return entryOf(id, variant).blob;
}

/** The URL of a picture already read, without a request. */
export function readyImageUrl(id: string, variant: ImageVariant): string | null {
  return cache[variant].get(id)?.url ?? null;
}

export interface ImageFile {
  url: string | null;
  failed: boolean;
}

const NONE: ImageFile = { url: null, failed: false };

/** The URL of a saved picture, null while it is read; `id` null reads nothing. */
export function useImageFile(id: string | null, variant: ImageVariant): ImageFile {
  const [shown, setShown] = useState<{ id: string; file: ImageFile } | null>(null);
  useEffect(() => {
    if (id === null) return;
    const entry = entryOf(id, variant);
    entry.users += 1;
    let live = true;
    entry.blob.then(
      () => {
        if (live) setShown({ id, file: { url: entry.url, failed: false } });
      },
      () => {
        if (live) setShown({ id, file: { url: null, failed: true } });
      },
    );
    return () => {
      live = false;
      entry.users -= 1;
      trim(variant);
    };
  }, [id, variant]);
  if (id === null) return NONE;
  if (shown !== null && shown.id === id) return shown.file;
  const ready = readyImageUrl(id, variant);
  return ready === null ? NONE : { url: ready, failed: false };
}
