/** The Images page's routes, owned by the transport (main) thread. */

import { NO_REVEAL } from '../../export/types.js';
import type { ImagesService } from '../../images/service.js';
import type { ImageRunInput, ImageSourceInput } from '../../images/types.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

type ImagesContext = Pick<MainApiContext, 'images' | 'revealControl'>;

function service(ctx: ImagesContext): ImagesService {
  if (ctx.images === undefined) throw ApiError.unavailable('The Images page is not available.');
  return ctx.images;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value);

function idParam(req: ApiRequest): string {
  const id = req.params.id ?? '';
  if (id === '') throw ApiError.badRequest('An id is required.');
  return id;
}

function readSource(value: unknown): ImageSourceInput {
  if (isRecord(value)) {
    if (typeof value.imageId === 'string' && value.imageId !== '') return { imageId: value.imageId };
    const { dataBase64, mimeType, name } = value;
    if (typeof dataBase64 === 'string' && typeof mimeType === 'string') {
      return { dataBase64, mimeType, ...(typeof name === 'string' ? { name } : {}) };
    }
  }
  throw ApiError.badRequest('Each source is {"imageId"} or {"dataBase64", "mimeType"}.');
}

function readRunInput(body: unknown): ImageRunInput {
  if (!isRecord(body)) throw ApiError.badRequest('Request body must be a JSON object');
  const { prompt, sources, size, autoSize, speed, seed, leaveOut, rewritePrompt, targetResolution, variationOf } = body;
  if (variationOf !== undefined) {
    if (typeof variationOf !== 'string' || variationOf === '')
      throw ApiError.badRequest('variationOf is a picture id.');
    return { prompt: '', sources: [], speed: 'fine', variationOf };
  }
  if (typeof prompt !== 'string') throw ApiError.badRequest('prompt is required');
  if (!Array.isArray(sources)) throw ApiError.badRequest('sources is a list');
  if (speed !== 'fast' && speed !== 'fine') throw ApiError.badRequest('speed is "fast" or "fine"');
  if (seed !== undefined && typeof seed !== 'number') throw ApiError.badRequest('seed is a number');
  if (leaveOut !== undefined && typeof leaveOut !== 'string') throw ApiError.badRequest('leaveOut is a text');
  if (autoSize !== undefined && typeof autoSize !== 'boolean') {
    throw ApiError.badRequest('autoSize is true or false');
  }
  if (rewritePrompt !== undefined && typeof rewritePrompt !== 'boolean') {
    throw ApiError.badRequest('rewritePrompt is true or false');
  }
  if (targetResolution !== undefined && targetResolution !== 1024 && targetResolution !== 2048) {
    throw ApiError.badRequest('targetResolution is 1024 or 2048');
  }
  if (size !== undefined && !(isRecord(size) && typeof size.width === 'number' && typeof size.height === 'number')) {
    throw ApiError.badRequest('size is {"width", "height"}');
  }
  return {
    prompt,
    sources: sources.map(readSource),
    speed,
    ...(size === undefined ? {} : { size: { width: size.width as number, height: size.height as number } }),
    ...(autoSize === undefined ? {} : { autoSize }),
    ...(seed === undefined ? {} : { seed }),
    ...(leaveOut === undefined ? {} : { leaveOut }),
    ...(rewritePrompt === undefined ? {} : { rewritePrompt }),
    ...(targetResolution === undefined ? {} : { targetResolution }),
  };
}

export function handleImagesState(ctx: ImagesContext): Promise<unknown> {
  return service(ctx).state();
}

export function handleImagesRun(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).run(readRunInput(requireBody(req)), req.peer === true);
}

export function handleImagesJobCancel(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).cancel(idParam(req));
}

export function handleImagesFailureRetry(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).retry(idParam(req), req.peer === true);
}

export function handleImagesFailureDelete(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).dismiss(idParam(req));
}

export function handleImageFile(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  const variant = req.query.get('variant') ?? 'full';
  if (variant !== 'full' && variant !== 'thumb') throw ApiError.badRequest('variant is "full" or "thumb"');
  return service(ctx).file(idParam(req), variant);
}

export function handleImageDelete(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).deleteImage(idParam(req));
}

export function handleImageFamilyDelete(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).deleteFamily(idParam(req));
}

function reveal(ctx: ImagesContext, path: string): { ok: true } {
  if (ctx.revealControl === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'Only the Portato app can show files in Finder.', NO_REVEAL);
  }
  ctx.revealControl(path);
  return { ok: true };
}

export async function handleImageReveal(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return reveal(ctx, await service(ctx).pathOf(idParam(req)));
}

export async function handleImagesFolderReveal(ctx: ImagesContext): Promise<unknown> {
  return reveal(ctx, await service(ctx).folder());
}

function readDeleteFoldersInput(body: unknown): string[] {
  if (!isRecord(body) || !Array.isArray(body.folders) || body.folders.length === 0) {
    throw ApiError.badRequest('folders must be a non-empty list of folder names.');
  }
  const folders: string[] = [];
  for (const item of body.folders) {
    if (
      typeof item !== 'string' ||
      item === '' ||
      item === '.' ||
      item.includes('/') ||
      item.includes('\\') ||
      item.includes('..') ||
      item.includes('\0')
    ) {
      throw ApiError.badRequest('Each folder must be a single folder name.');
    }
    folders.push(item);
  }
  return folders;
}

export function handleImagesUnload(ctx: ImagesContext): Promise<unknown> {
  return service(ctx).unload();
}

export function handleImagesDeleteFolders(ctx: ImagesContext, req: ApiRequest): Promise<unknown> {
  return service(ctx).deleteFolders(readDeleteFoldersInput(requireBody(req)));
}
