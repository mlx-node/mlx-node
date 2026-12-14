/**
 * Transport-independent main-thread route handlers for user & project skills and plugin marketplaces.
 *
 * Zero regular expressions; strict request/query validation; passes `req.signal` through to cancel
 * `git` / `mlx-agent` subprocesses when an RPC call aborts or times out; never leaks raw stderr or paths.
 */

import { isAbsolute } from 'node:path';

import { noBody } from '../../chat/route-input.js';
import { isInstallableSkillName, isSafeFolderName, MAX_SKILLS_PER_PLAN } from '../../chat/user-skills/scanner.js';
import type { UserSkillsService } from '../../chat/user-skills/service.js';
import {
  SKILL_REFUSAL_REASONS,
  type PlanSkillRequest,
  type PlanSource,
  type PlanTarget,
  type RemoveSkillRequest,
  type SkillInstallRequest,
  type SkillScope,
  type UpdateSkillRequest,
} from '../../chat/user-skills/types.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

const MAX_PATH_CHARS = 4_096;
const MAX_SOURCE_CHARS = 2_048;
const MAX_NAME_CHARS = 256;
const MAX_PLAN_ID_CHARS = 128;
const MAX_SELECTED_SKILLS = 100;

function service(ctx: MainApiContext): UserSkillsService {
  if (ctx.userSkills === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'Skills management is not available.');
  }
  return ctx.userSkills;
}

/** Error hygiene barrier: `ApiError` passes through; unexpected errors become a fixed internal error. */
async function guardSkills<T>(run: () => T | Promise<T>): Promise<T> {
  try {
    return await run();
  } catch (error) {
    if (error instanceof ApiError) throw error;
    throw ApiError.internal('Skills operation failed.');
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function fieldName(key: string): string {
  let out = '';
  for (const ch of key.slice(0, 40)) {
    const code = ch.charCodeAt(0);
    out += code >= 0x20 && code < 0x7f && ch !== '"' ? ch : '?';
  }
  return out;
}

function hasControlOrNull(text: string): boolean {
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

function assertAllowedKeys(record: Record<string, unknown>, allowed: readonly string[]): void {
  for (const key of Object.keys(record)) {
    if (!allowed.includes(key)) {
      throw ApiError.badRequest(`Unknown field "${fieldName(key)}".`);
    }
  }
}

function assertAllowedQueryKeys(query: URLSearchParams, allowed: readonly string[]): void {
  const seen = new Set<string>();
  for (const key of query.keys()) {
    if (!allowed.includes(key)) {
      throw ApiError.badRequest(`Unknown query "${fieldName(key)}".`);
    }
    if (seen.has(key)) {
      throw ApiError.badRequest(`Query "${fieldName(key)}" must not be repeated.`);
    }
    seen.add(key);
  }
}

function requireObject(body: unknown, label = 'The body'): Record<string, unknown> {
  if (!isPlainObject(body)) {
    throw ApiError.badRequest(`${label} must be an object.`);
  }
  return body;
}

function parseScope(value: unknown, required: boolean, sourceLabel: 'Field' | 'Query'): SkillScope {
  if (!required && (value === undefined || value === null || value === '')) {
    return 'user';
  }
  if (value === 'user' || value === 'project') {
    return value;
  }
  throw ApiError.badRequest(`${sourceLabel} "scope" must be "user" or "project".`);
}

function parseOptionalProject(value: unknown, sourceLabel: 'Field' | 'Query'): string | undefined {
  if (value === undefined || (sourceLabel === 'Query' && value === null)) return undefined;
  if (typeof value !== 'string') {
    throw ApiError.badRequest(`${sourceLabel} "project" must be a string.`);
  }
  if (value.length > MAX_PATH_CHARS || value.includes('\0')) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid project folder path.', SKILL_REFUSAL_REASONS.cwdInvalid);
  }
  const trimmed = value.trim();
  return trimmed === '' ? undefined : value;
}

function parseSkillName(value: unknown, sourceLabel: 'Field' | 'Query'): string {
  if (typeof value !== 'string') {
    throw ApiError.badRequest(`${sourceLabel} "name" is required.`);
  }
  const trimmed = value.trim();
  if (
    trimmed === '' ||
    trimmed.length > MAX_NAME_CHARS ||
    hasControlOrNull(trimmed) ||
    trimmed.includes('/') ||
    trimmed.includes('\\') ||
    trimmed === '.' ||
    trimmed === '..'
  ) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid skill name.', SKILL_REFUSAL_REASONS.invalidSkill);
  }
  return trimmed;
}

function parseOptionalDirName(value: unknown, sourceLabel: 'Field' | 'Query'): string | undefined {
  if (value === undefined || (sourceLabel === 'Query' && value === null)) return undefined;
  if (typeof value !== 'string') {
    throw ApiError.badRequest(`${sourceLabel} "dirName" must be a string.`);
  }
  if (!isSafeFolderName(value)) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid skill folder name.', SKILL_REFUSAL_REASONS.invalidSkill);
  }
  return value;
}

function parseOptionalSkillPath(value: unknown, sourceLabel: 'Field' | 'Query'): string | undefined {
  if (value === undefined || (sourceLabel === 'Query' && value === null)) return undefined;
  if (typeof value !== 'string') {
    throw ApiError.badRequest(`${sourceLabel} "path" must be a string.`);
  }
  if (value.trim() === '' || value.length > MAX_PATH_CHARS || value.includes('\0') || !isAbsolute(value)) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid skill path.', SKILL_REFUSAL_REASONS.invalidSkill);
  }
  return value;
}

function isSafePlanId(value: string): boolean {
  if (value.length === 0 || value.length > MAX_PLAN_ID_CHARS) return false;
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    const ok =
      (code >= 0x30 && code <= 0x39) ||
      (code >= 0x41 && code <= 0x5a) ||
      (code >= 0x61 && code <= 0x7a) ||
      code === 0x2d ||
      code === 0x5f;
    if (!ok) return false;
  }
  return true;
}

function parsePlanId(value: unknown): string {
  if (typeof value !== 'string' || !isSafePlanId(value)) {
    throw ApiError.badRequest('Invalid plan id.');
  }
  return value;
}

function parseMarketplaceName(value: unknown): string {
  if (typeof value !== 'string') {
    throw new ApiError('E_BAD_REQUEST', 'Invalid marketplace name.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  const trimmed = value.trim();
  if (
    trimmed === '' ||
    trimmed.length > MAX_NAME_CHARS ||
    hasControlOrNull(trimmed) ||
    trimmed.startsWith('-') ||
    trimmed.includes('/') ||
    trimmed.includes('\\') ||
    trimmed === '.' ||
    trimmed === '..'
  ) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid marketplace name.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  return trimmed;
}

function parsePlanSource(raw: unknown): PlanSource {
  const obj = requireObject(raw, 'Field "source"');
  const kind = obj.kind;
  if (kind === 'git') {
    assertAllowedKeys(obj, ['kind', 'input']);
    if (typeof obj.input !== 'string') {
      throw ApiError.badRequest('Field "source.input" must be a string.');
    }
    const trimmed = obj.input.trim();
    if (trimmed === '' || obj.input.length > MAX_SOURCE_CHARS || hasControlOrNull(trimmed)) {
      throw new ApiError(
        'E_BAD_REQUEST',
        'Enter a valid repository name or git URL.',
        SKILL_REFUSAL_REASONS.invalidSource,
      );
    }
    return { kind: 'git', input: obj.input };
  }
  if (kind === 'local') {
    assertAllowedKeys(obj, ['kind', 'path']);
    if (typeof obj.path !== 'string') {
      throw ApiError.badRequest('Field "source.path" must be a string.');
    }
    if (obj.path.trim() === '' || obj.path.length > MAX_PATH_CHARS || obj.path.includes('\0')) {
      throw new ApiError('E_BAD_REQUEST', 'Choose a valid local folder.', SKILL_REFUSAL_REASONS.invalidSource);
    }
    return { kind: 'local', path: obj.path };
  }
  if (kind === 'marketplace') {
    assertAllowedKeys(obj, ['kind', 'marketplace', 'plugin']);
    if (typeof obj.marketplace !== 'string' || typeof obj.plugin !== 'string') {
      throw ApiError.badRequest('Fields "source.marketplace" and "source.plugin" must be strings.');
    }
    const marketplace = parseMarketplaceName(obj.marketplace);
    const plugin = obj.plugin.trim();
    if (
      plugin === '' ||
      plugin.length > MAX_NAME_CHARS ||
      hasControlOrNull(plugin) ||
      plugin.includes('/') ||
      plugin.includes('\\') ||
      plugin === '.' ||
      plugin === '..'
    ) {
      throw new ApiError('E_BAD_REQUEST', 'Invalid marketplace plugin name.', SKILL_REFUSAL_REASONS.invalidSource);
    }
    return { kind: 'marketplace', marketplace, plugin };
  }
  throw ApiError.badRequest('Field "source.kind" must be "git", "local", or "marketplace".');
}

function parsePlanTarget(raw: unknown): PlanTarget {
  const obj = requireObject(raw, 'Field "target"');
  assertAllowedKeys(obj, ['scope', 'project']);
  const scope = parseScope(obj.scope, true, 'Field');
  const project = parseOptionalProject(obj.project, 'Field');
  return project === undefined ? { scope } : { scope, project };
}

function parsePlanRequest(body: unknown): PlanSkillRequest {
  const obj = requireObject(body);
  assertAllowedKeys(obj, ['source', 'target']);
  if (!Object.hasOwn(obj, 'source')) throw ApiError.badRequest('Field "source" is required.');
  if (!Object.hasOwn(obj, 'target')) throw ApiError.badRequest('Field "target" is required.');
  return {
    source: parsePlanSource(obj.source),
    target: parsePlanTarget(obj.target),
  };
}

function parseInstallRequest(body: unknown): SkillInstallRequest {
  const obj = requireObject(body);
  assertAllowedKeys(obj, ['planId', 'selectedNames', 'overwrite', 'overwriteNames']);
  if (!Object.hasOwn(obj, 'planId')) throw ApiError.badRequest('Field "planId" is required.');
  if (!Object.hasOwn(obj, 'selectedNames')) throw ApiError.badRequest('Field "selectedNames" is required.');
  const planId = parsePlanId(obj.planId);
  if (!Array.isArray(obj.selectedNames)) {
    throw ApiError.badRequest('Field "selectedNames" must be an array of skill names.');
  }
  if (obj.selectedNames.length === 0) {
    throw new ApiError('E_BAD_REQUEST', 'Select at least one skill to install.', SKILL_REFUSAL_REASONS.invalidSkill);
  }
  if (obj.selectedNames.length > MAX_SELECTED_SKILLS) {
    throw ApiError.badRequest(`At most ${String(MAX_SELECTED_SKILLS)} skills may be installed at once.`);
  }
  const selectedNames: string[] = [];
  for (const item of obj.selectedNames as unknown[]) {
    if (typeof item !== 'string') {
      throw ApiError.badRequest('Field "selectedNames" must contain only strings.');
    }
    selectedNames.push(parseSkillName(item, 'Field'));
  }
  let overwrite: boolean | undefined;
  if (Object.hasOwn(obj, 'overwrite') && obj.overwrite !== undefined) {
    if (typeof obj.overwrite !== 'boolean') {
      throw ApiError.badRequest('Field "overwrite" must be a boolean.');
    }
    overwrite = obj.overwrite;
  }
  let overwriteNames: string[] | undefined;
  if (Object.hasOwn(obj, 'overwriteNames') && obj.overwriteNames !== undefined) {
    if (!Array.isArray(obj.overwriteNames)) {
      throw ApiError.badRequest('Field "overwriteNames" must be an array of skill names.');
    }
    if (obj.overwriteNames.length > MAX_SKILLS_PER_PLAN) {
      throw ApiError.badRequest(`At most ${String(MAX_SKILLS_PER_PLAN)} skills may be overwritten at once.`);
    }
    const seen = new Set<string>();
    const parsed: string[] = [];
    for (const item of obj.overwriteNames as unknown[]) {
      if (typeof item !== 'string') {
        throw ApiError.badRequest('Field "overwriteNames" must contain only strings.');
      }
      const name = parseSkillName(item, 'Field');
      if (!isInstallableSkillName(name)) {
        throw new ApiError('E_BAD_REQUEST', 'Invalid skill name.', SKILL_REFUSAL_REASONS.invalidSkill);
      }
      if (seen.has(name)) {
        throw ApiError.badRequest('Field "overwriteNames" must not contain duplicate skill names.');
      }
      seen.add(name);
      parsed.push(name);
    }
    overwriteNames = parsed;
  }
  return {
    planId,
    selectedNames,
    ...(overwrite === undefined ? {} : { overwrite }),
    ...(overwriteNames === undefined ? {} : { overwriteNames }),
  };
}

function parseScopeBody(body: unknown): { scope: SkillScope; project?: string } {
  const obj = requireObject(body);
  assertAllowedKeys(obj, ['scope', 'project']);
  const scope = parseScope(obj.scope, true, 'Field');
  const project = parseOptionalProject(obj.project, 'Field');
  return project === undefined ? { scope } : { scope, project };
}

function parseUpdateRequest(body: unknown): UpdateSkillRequest {
  const obj = requireObject(body);
  assertAllowedKeys(obj, ['scope', 'project', 'name', 'dirName', 'force']);
  const scope = parseScope(obj.scope, true, 'Field');
  const project = parseOptionalProject(obj.project, 'Field');
  const name = parseSkillName(obj.name, 'Field');
  const dirName = parseOptionalDirName(obj.dirName, 'Field');
  let force: boolean | undefined;
  if (Object.hasOwn(obj, 'force') && obj.force !== undefined) {
    if (typeof obj.force !== 'boolean') {
      throw ApiError.badRequest('Field "force" must be a boolean.');
    }
    force = obj.force;
  }
  return {
    scope,
    ...(project === undefined ? {} : { project }),
    name,
    ...(dirName === undefined ? {} : { dirName }),
    ...(force === undefined ? {} : { force }),
  };
}

function parseRemoveRequest(body: unknown): RemoveSkillRequest {
  const obj = requireObject(body);
  assertAllowedKeys(obj, ['scope', 'project', 'name', 'dirName']);
  const scope = parseScope(obj.scope, true, 'Field');
  const project = parseOptionalProject(obj.project, 'Field');
  const name = parseSkillName(obj.name, 'Field');
  const dirName = parseOptionalDirName(obj.dirName, 'Field');
  return {
    scope,
    ...(project === undefined ? {} : { project }),
    name,
    ...(dirName === undefined ? {} : { dirName }),
  };
}

function parseMarketplaceAddSource(body: unknown): string {
  const obj = requireObject(body);
  assertAllowedKeys(obj, ['source']);
  if (typeof obj.source !== 'string') {
    throw ApiError.badRequest('Field "source" must be a string.');
  }
  const trimmed = obj.source.trim();
  if (trimmed === '' || trimmed.length > MAX_SOURCE_CHARS || hasControlOrNull(trimmed) || trimmed.startsWith('-')) {
    throw new ApiError('E_BAD_REQUEST', 'Invalid marketplace source.', SKILL_REFUSAL_REASONS.invalidSource);
  }
  return trimmed;
}

/** `GET /api/skills?scope=user|project&project=<path>` */
export function handleSkillsList(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    noBody(requireBody(req));
    assertAllowedQueryKeys(req.query, ['scope', 'project']);
    const scope = parseScope(req.query.get('scope'), false, 'Query');
    const project = parseOptionalProject(req.query.get('project'), 'Query');
    return svc.list(scope, project, req.signal);
  });
}

/** `GET /api/skills/detail?scope=user|project&project=<path>&name=<name>[&dirName=<folder>][&path=<skillPath>]` */
export function handleSkillDetail(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    noBody(requireBody(req));
    assertAllowedQueryKeys(req.query, ['scope', 'project', 'name', 'dirName', 'path']);
    const scope = parseScope(req.query.get('scope'), false, 'Query');
    const project = parseOptionalProject(req.query.get('project'), 'Query');
    const name = parseSkillName(req.query.get('name'), 'Query');
    const dirName = parseOptionalDirName(req.query.get('dirName'), 'Query');
    const skillPath = parseOptionalSkillPath(req.query.get('path'), 'Query');
    return svc.detail(scope, project, name, dirName, req.signal, skillPath);
  });
}

/** `POST /api/skills/plan` */
export function handleSkillsPlan(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    const input = parsePlanRequest(requireBody(req));
    return svc.plan(input, req.signal);
  });
}

/** `POST /api/skills/install` */
export function handleSkillsInstall(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    const input = parseInstallRequest(requireBody(req));
    return svc.install(input, req.signal);
  });
}

/** `DELETE /api/skills/plan/:id` */
export function handleSkillsCancelPlan(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(async () => {
    const svc = service(ctx);
    noBody(requireBody(req));
    const id = parsePlanId(req.params.id);
    const cancelled = await svc.cancelPlan(id);
    return { cancelled };
  });
}

/** `POST /api/skills/check-updates` */
export function handleSkillsCheckUpdates(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    const { scope, project } = parseScopeBody(requireBody(req));
    return svc.checkUpdates(scope, project, req.signal);
  });
}

/** `POST /api/skills/update` */
export function handleSkillsUpdate(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    const input = parseUpdateRequest(requireBody(req));
    return svc.update(input, req.signal);
  });
}

/** `DELETE /api/skills` */
export function handleSkillsRemove(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    const input = parseRemoveRequest(requireBody(req));
    return svc.remove(input, req.signal);
  });
}

/** `GET /api/skills/marketplaces` */
export function handleSkillsMarketplacesList(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    noBody(requireBody(req));
    return svc.listMarketplaces(req.signal);
  });
}

/** `POST /api/skills/marketplaces` */
export function handleSkillsMarketplaceAdd(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    const source = parseMarketplaceAddSource(requireBody(req));
    return svc.addMarketplace(source, req.signal);
  });
}

/** `POST /api/skills/marketplaces/:name/refresh` */
export function handleSkillsMarketplaceRefresh(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    noBody(requireBody(req));
    const name = parseMarketplaceName(req.params.name);
    return svc.refreshMarketplace(name, req.signal);
  });
}

/** `DELETE /api/skills/marketplaces/:name` */
export function handleSkillsMarketplaceRemove(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guardSkills(() => {
    const svc = service(ctx);
    noBody(requireBody(req));
    const name = parseMarketplaceName(req.params.name);
    return svc.removeMarketplace(name, req.signal);
  });
}
