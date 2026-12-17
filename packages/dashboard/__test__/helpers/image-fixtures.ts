/** Picture files with a true header and no picture: the host reads nothing after it. */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

export function png(width: number, height: number, tail = ''): Buffer {
  const head = Buffer.alloc(33);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(head, 0);
  head.writeUInt32BE(13, 8);
  head.write('IHDR', 12, 'latin1');
  head.writeUInt32BE(width, 16);
  head.writeUInt32BE(height, 20);
  return Buffer.concat([head, Buffer.from(tail)]);
}

/** With an EXIF-like segment before the frame header, as a camera writes it. */
export function jpeg(width: number, height: number): Buffer {
  const segment = Buffer.from([0xff, 0xe1, 0x00, 0x06, 1, 2, 3, 4]);
  const frame = Buffer.from([0xff, 0xc0, 0x00, 0x11, 8, 0, 0, 0, 0, 3]);
  frame.writeUInt16BE(height, 5);
  frame.writeUInt16BE(width, 7);
  return Buffer.concat([Buffer.from([0xff, 0xd8]), segment, frame, Buffer.from([0xff, 0xd9])]);
}

/** Every file of both picture models, in the folders the downloader uses. */
export const PART_FILES = [
  'qwen-image-2512-gguf/qwen-image-2512-Q6_K.gguf',
  'qwen-image-2512-lightning/Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors',
  'qwen-image-edit-2511-gguf/qwen-image-edit-2511-Q6_K.gguf',
  'qwen-image-edit-2511-lightning/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors',
  'qwen2.5-vl-7b-instruct-gguf/Qwen2.5-VL-7B-Instruct-Q6_K.gguf',
  'qwen2.5-vl-7b-instruct-gguf/mmproj-BF16.gguf',
  'qwen-image-2512/vae/config.json',
  'qwen-image-2512/vae/diffusion_pytorch_model.safetensors',
  'qwen-image-2512/tokenizer/vocab.json',
  'qwen-image-2512/tokenizer/merges.txt',
] as const;

export function writeFiles(root: string, paths: readonly string[]): void {
  for (const path of paths) {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    writeFileSync(join(root, path), 'x');
  }
}
