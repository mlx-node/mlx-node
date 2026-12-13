import { mkdtemp, writeFile, rm, mkdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, expect, it } from 'vite-plus/test';

import { detectModelType } from '../../packages/lm/src/model-detection.js';
import { discoverLocalChatModels } from '../../packages/lm/src/model-discovery.js';
const dirs: string[] = [];
afterEach(async () => {
  await Promise.all(dirs.splice(0).map((d) => rm(d, { recursive: true, force: true })));
});
it('recognizes CLEF assets, fails closed on an incomplete head, and separates chat discovery', async () => {
  const root = await mkdtemp(join(tmpdir(), 'clef-detection-'));
  dirs.push(root);
  const dir = join(root, 'flash');
  await mkdir(dir);
  await writeFile(
    join(dir, 'config.json'),
    JSON.stringify({ model_type: 'qwen3_5', text_config: { hidden_size: 4096, max_position_embeddings: 262144 } }),
  );
  await writeFile(join(dir, 'model.safetensors'), 'fixture');
  expect(await detectModelType(dir)).toBe('qwen3_5');
  await mkdir(join(dir, 'joint_head_config.json'));
  await expect(detectModelType(dir)).rejects.toThrow('must be a regular file');
  await rm(join(dir, 'joint_head_config.json'), { recursive: true });
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await expect(detectModelType(dir)).rejects.toThrow('Incomplete CLEF');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  expect(await detectModelType(dir)).toBe('clef');
  expect(await discoverLocalChatModels(root)).toEqual([]);
  expect(await discoverLocalChatModels(root, { includeDecisions: true })).toMatchObject([
    { name: 'flash', modelType: 'clef', supportsImages: false, contextWindow: 16384 },
  ]);
});

it.each(['BF16', 'UD-Q4_K_XL', 'UD-Q6_K'])('routes Clef-2 %s exclusively to System One decisions', async (recipe) => {
  const root = await mkdtemp(join(tmpdir(), 'clef-2-'));
  dirs.push(root);
  const dir = join(root, 'clef-2');
  await mkdir(dir);
  const config = {
    model_type: 'qwen4_moe',
    text_config: { hidden_size: 2048, max_position_embeddings: 262144 },
    vision_config: { hidden_size: 1152 },
  };
  await writeFile(join(dir, 'config.json'), JSON.stringify(config));
  await writeFile(join(dir, 'joint_head_config.json'), '{}');
  await expect(detectModelType(dir)).rejects.toThrow('Incomplete CLEF');
  await writeFile(join(dir, 'joint_head.safetensors'), 'fixture');
  await writeFile(join(dir, 'tokenizer_config.json'), '{}');
  await writeFile(join(dir, 'tiktoken.model'), 'fixture');
  let path = dir;
  if (recipe === 'BF16') {
    const header = Buffer.from(
      JSON.stringify({
        'model.language_model.embed_tokens.weight': { dtype: 'BF16', shape: [1], data_offsets: [0, 2] },
      }),
    );
    const n = Buffer.alloc(8);
    n.writeBigUInt64LE(BigInt(header.length));
    await writeFile(join(dir, 'model.safetensors'), Buffer.concat([n, header, Buffer.alloc(2)]));
  } else {
    path = join(dir, `Clef-2-${recipe}.gguf`);
    const header = Buffer.alloc(24);
    header.write('GGUF');
    header.writeUInt32LE(3, 4);
    header.writeBigUInt64LE(1n, 16);
    const str = (text: string) => {
      const n = Buffer.alloc(8);
      n.writeBigUInt64LE(BigInt(text.length));
      return Buffer.concat([n, Buffer.from(text)]);
    };
    await writeFile(
      path,
      Buffer.concat([header, str('general.architecture'), Buffer.from([8, 0, 0, 0]), str('qwen4exp')]),
    );
  }
  expect(await detectModelType(path)).toBe('clef');
  expect(await discoverLocalChatModels(root)).toEqual([]);
  const decisions = await discoverLocalChatModels(root, { includeDecisions: true });
  expect(decisions).toMatchObject([{ modelType: 'clef', supportsImages: true, contextWindow: 16384 }]);
  if (recipe !== 'BF16') {
    expect(decisions[0].variant).toBe(recipe);
    await rm(join(dir, 'config.json'));
    await expect(detectModelType(path)).rejects.toThrow('requires a sibling config.json');
  }
});

it('accepts only bounded embedded images on decision requests', async () => {
  const { validateClefRequest } = await import('../../packages/lm/src/clef-types.js');
  const body = { state: '', questions: { visible: { type: 'noul' } } };
  const image = { content_type: 'image/png', base64: 'aGVsbG8=', rotation: 90 };
  expect(() => validateClefRequest({ ...body, images: [image, 'data:image/jpeg;base64,aGVsbG8='] })).not.toThrow();
  for (const images of [
    [],
    [image, image, image, image, image],
    ['https://example.com/image.png'],
    [{ ...image, rotation: 60 }],
    [{ ...image, content_type: 'application/pdf' }],
  ]) {
    expect(() => validateClefRequest({ ...body, images })).toThrow();
  }
  expect(() => validateClefRequest({ ...body, videos: [] })).toThrow();
});
