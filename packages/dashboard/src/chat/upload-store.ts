/**
 * Files a paired phone sends for a Work message. The bytes come in chunks into a half file in the app's data
 * (`upload-stage/<upload>`). With the last chunk the file goes, under its own name, to a folder of the person's
 * (`~/Portato/Uploads`): the agent reads it there by its path, and nothing but a removed chip deletes it.
 */

import { constants } from 'node:fs';
import {
  appendFile,
  chmod,
  copyFile,
  lstat,
  mkdir,
  readdir,
  realpath,
  rm,
  statfs,
  truncate,
  writeFile,
} from 'node:fs/promises';
import { extname, join } from 'node:path';

import { folderName, safeName } from './attachment-rule.js';

/** The largest file. */
export const UPLOAD_MAX_BYTES = 4 * 1024 * 1024 * 1024;
/** Bytes of one chunk at most. */
export const UPLOAD_CHUNK_MAX_BYTES = 1024 * 1024;
/** A half file that got no byte for this long goes, at host start and when an upload starts. */
export const UPLOAD_MAX_AGE_MS = 24 * 60 * 60 * 1000;
/** Free space an upload leaves on the disk. */
export const UPLOAD_ROOM_BYTES = 1024 * 1024 * 1024;
/** UTF-8 bytes of a file name at most, so that a number still fits under the 255 of a file system. */
const NAME_BYTES = 200;
/** Files of one name in the uploads folder at most. */
const SAME_NAME_MAX = 1_000;

export interface UploadChunk {
  name: string;
  /** The size of the whole file. */
  bytes: number;
  /** Where `data` starts in the file. */
  offset: number;
  data: Buffer;
}

export interface UploadedFile {
  path: string;
  name: string;
  bytes: number;
}

/** The bytes the host has, and the file once it has them all. The phone goes on from `received`, whatever it sent. */
export interface UploadReply {
  received: number;
  file: UploadedFile | null;
}

interface Upload {
  name: string;
  bytes: number;
  received: number;
  isOpen: boolean;
  file: UploadedFile | null;
  /** The finished file's identity: a file the person changed or put in its place is not the app's. */
  identity: string;
  chain: Promise<unknown>;
}

function errorCode(error: unknown): string | undefined {
  return (error as NodeJS.ErrnoException | null)?.code;
}

async function freeBytes(folder: string): Promise<number> {
  const disk = await statfs(folder);
  return disk.bavail * disk.bsize;
}

/** The inode alone is not enough: Linux gives the one of a deleted file to the next new file. */
async function identityOf(path: string): Promise<string | null> {
  try {
    const info = await lstat(path, { bigint: true });
    return `${info.dev}:${info.ino}:${info.size}:${info.mtimeNs}`;
  } catch {
    return null;
  }
}

/** Characters that {@link safeName} keeps and Windows refuses in a file name: `* : ? |`. */
function isRefusedByWindows(code: number): boolean {
  return code === 0x2a || code === 0x3a || code === 0x3f || code === 0x7c;
}

/** The stem and the extension of the file `name` on disk, {@link NAME_BYTES} together at most. */
export function diskName(name: string): { stem: string; extension: string } {
  let clean = '';
  for (const char of safeName(name)) clean += isRefusedByWindows(char.charCodeAt(0)) ? '_' : char;
  let end = clean.length;
  while (end > 0 && (clean[end - 1] === '.' || clean[end - 1] === ' ')) end -= 1;
  clean = clean.slice(0, end);
  const found = extname(clean);
  const extension = found.length <= 20 ? found : '';
  const room = NAME_BYTES - Buffer.byteLength(extension);
  let stem = '';
  let used = 0;
  for (const char of clean.slice(0, clean.length - extension.length)) {
    used += Buffer.byteLength(char);
    if (used > room) break;
    stem += char;
  }
  return { stem: stem === '' ? 'file' : stem, extension };
}

/** The uploads this host run holds. */
export class UploadStore {
  private readonly stage: string;
  private readonly folder: string;
  private readonly now: () => number;
  private readonly free: (folder: string) => Promise<number>;
  private readonly uploads = new Map<string, Upload>();

  /** `stage`: the half files. `folder`: the finished ones. */
  constructor(stage: string, folder: string, now: () => number = Date.now, free = freeBytes) {
    this.stage = stage;
    this.folder = folder;
    this.now = now;
    this.free = free;
  }

  /**
   * Takes the chunk when it starts where the file ends now, and answers what the host has either way. An upload it does
   * not hold starts with the first chunk. `refused`: the name or the size changed. `full`: the disk has no room, and
   * the half file is gone, so that another upload can use its space.
   */
  async take(id: string, chunk: UploadChunk): Promise<UploadReply | 'refused' | 'full'> {
    let upload = this.uploads.get(id);
    if (upload === undefined) {
      if (chunk.offset !== 0) return { received: 0, file: null };
      const { name, bytes } = chunk;
      upload = { name, bytes, received: 0, isOpen: false, file: null, identity: '', chain: Promise.resolve() };
      this.uploads.set(id, upload);
    }
    if (upload.name !== chunk.name || upload.bytes !== chunk.bytes) return 'refused';
    const held = upload;
    return this.serial(held, async () => {
      if (this.uploads.get(id) !== held) return { received: 0, file: null };
      try {
        const reply = await this.write(id, held, chunk).catch((error: unknown) => {
          if (errorCode(error) === 'ENOSPC') return 'full' as const;
          throw error;
        });
        if (reply === 'full') {
          held.isOpen = false;
          await rm(this.half(id), { force: true });
        }
        return reply;
      } finally {
        if (!held.isOpen) this.uploads.delete(id);
      }
    });
  }

  private serial<T>(upload: Upload, run: () => Promise<T>): Promise<T> {
    const next = upload.chain.then(run, run);
    upload.chain = next.catch(() => {});
    return next;
  }

  private half(id: string): string {
    return join(this.stage, id);
  }

  private async write(id: string, upload: Upload, chunk: UploadChunk): Promise<UploadReply | 'full'> {
    if (!upload.isOpen) {
      await mkdir(this.stage, { recursive: true, mode: 0o700 });
      await chmod(this.stage, 0o700);
      await this.sweep().catch(() => {});
      if (!(await this.hasRoom(upload.bytes))) return 'full';
      await writeFile(this.half(id), '', { mode: 0o600 });
      upload.isOpen = true;
    }
    if (upload.file === null && chunk.offset === upload.received) {
      // Other uploads and other apps use the disk too, so the check at the start is not enough.
      if (!(await this.hasRoom(chunk.data.length))) return 'full';
      // A write that failed can have left a part of its bytes.
      await truncate(this.half(id), upload.received);
      await appendFile(this.half(id), chunk.data);
      upload.received += chunk.data.length;
    }
    if (upload.file === null && upload.received === upload.bytes) await this.finish(id, upload);
    return { received: upload.received, file: upload.file };
  }

  private async hasRoom(bytes: number): Promise<boolean> {
    return (await this.free(this.stage)) >= bytes + UPLOAD_ROOM_BYTES;
  }

  private async finish(id: string, upload: Upload): Promise<void> {
    await mkdir(this.folder, { recursive: true, mode: 0o700 });
    const path = await this.copy(this.half(id), await realpath(this.folder), upload.name);
    upload.identity = (await identityOf(path)) ?? '';
    upload.file = { path, name: folderName(path), bytes: upload.bytes };
    await rm(this.half(id), { force: true });
  }

  /** Copies without a write over another file: `clip.mp4`, then `clip-2.mp4`. On APFS the copy is a clone. */
  private async copy(from: string, folder: string, name: string): Promise<string> {
    const { stem, extension } = diskName(name);
    for (let n = 1; n <= SAME_NAME_MAX; n += 1) {
      const path = join(folder, n === 1 ? stem + extension : `${stem}-${n}${extension}`);
      try {
        await copyFile(from, path, constants.COPYFILE_EXCL | constants.COPYFILE_FICLONE);
        return path;
      } catch (error) {
        if (errorCode(error) !== 'EEXIST') throw error;
      }
    }
    throw new Error('too many files of this name');
  }

  /** The chip was removed before Send: the half file goes, or the finished one that no message named. */
  async drop(id: string): Promise<void> {
    const upload = this.uploads.get(id);
    if (upload === undefined) return;
    await this.serial(upload, async () => {
      if (this.uploads.get(id) !== upload) return;
      this.uploads.delete(id);
      await rm(this.half(id), { force: true });
      const path = upload.file?.path;
      if (path !== undefined && (await identityOf(path)) === upload.identity) await rm(path, { force: true });
    });
  }

  /** A message names these files: from now on only the person deletes them. */
  keep(paths: readonly string[]): void {
    for (const [id, { file }] of this.uploads) if (file !== null && paths.includes(file.path)) this.uploads.delete(id);
  }

  /** Removes every half file that got no byte for {@link UPLOAD_MAX_AGE_MS}; its phone then starts again. */
  async sweep(): Promise<void> {
    const names = await readdir(this.stage).catch((error: unknown) => {
      if (errorCode(error) === 'ENOENT') return [];
      throw error;
    });
    const before = this.now() - UPLOAD_MAX_AGE_MS;
    for (const name of names) {
      const path = this.half(name);
      const info = await lstat(path).catch(() => null);
      if (info === null || info.mtimeMs >= before) continue;
      if (this.uploads.has(name)) await this.drop(name);
      else await rm(path, { recursive: true, force: true });
    }
  }
}
