/** Picture files with a true header and no picture: the host reads nothing after it. */

import { mkdirSync, writeFileSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';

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

/** Minimal Qwen-Image-2.1 VAE config recognized by `findImageFiles`. */
export const QWEN_IMAGE_21_VAE_CONFIG = JSON.stringify({
  _class_name: 'AutoencoderKLQwenImage21',
  z_dim: 64,
  out_channels: 4,
});

function ggufString(text: string): Buffer {
  const bytes = Buffer.from(text, 'utf8');
  const len = Buffer.alloc(8);
  len.writeBigUInt64LE(BigInt(bytes.length), 0);
  return Buffer.concat([len, bytes]);
}

function ggufKvString(key: string, value: string): Buffer {
  const type = Buffer.alloc(4);
  type.writeUInt32LE(8, 0);
  return Buffer.concat([ggufString(key), type, ggufString(value)]);
}

function ggufKvBool(key: string, value: boolean): Buffer {
  const type = Buffer.alloc(4);
  type.writeUInt32LE(7, 0);
  return Buffer.concat([ggufString(key), type, Buffer.from([value ? 1 : 0])]);
}

/** Minimal valid Qwen3-VL vision projector GGUF header recognized by `findImageFiles`. */
export const VALID_MMPROJ_GGUF: Buffer = (() => {
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 'latin1');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(1n, 8);
  header.writeBigUInt64LE(3n, 16);
  return Buffer.concat([
    header,
    ggufKvString('general.architecture', 'clip'),
    ggufKvBool('clip.has_vision_encoder', true),
    ggufKvString('clip.projector_type', 'qwen3vl_merger'),
  ]);
})();

/** Every file of the Qwen-Image-2.1 picture model, in the folders the downloader uses. */
export const PART_FILES = [
  'qwen-image-2.1-gguf/qwen-image-2.1-Q8_0.gguf',
  'qwen3-vl-8b-instruct-gguf/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf',
  'qwen3-vl-8b-instruct-gguf/mmproj-BF16.gguf',
  'qwen-image-2.1/vae/config.json',
  'qwen-image-2.1/vae/diffusion_pytorch_model.safetensors',
  'qwen-image-2.1/transformer/config.json',
  'qwen-image-2.1/scheduler/scheduler_config.json',
  'qwen-image-2.1/processor/vocab.json',
  'qwen-image-2.1/processor/merges.txt',
  'qwen-image-2.1/processor/tokenizer.json',
  'qwen-image-2.1/processor/tokenizer_config.json',
  'qwen-image-2.1/processor/special_tokens_map.json',
  'qwen-image-2.1/processor/added_tokens.json',
] as const;

export function writeFiles(root: string, paths: readonly string[]): void {
  for (const path of paths) {
    mkdirSync(dirname(join(root, path)), { recursive: true });
    const name = basename(path).toLowerCase();
    const content: string | Buffer = path.endsWith('vae/config.json')
      ? QWEN_IMAGE_21_VAE_CONFIG
      : name.startsWith('mmproj') && name.endsWith('.gguf')
        ? VALID_MMPROJ_GGUF
        : 'x';
    writeFileSync(join(root, path), content);
  }
}
