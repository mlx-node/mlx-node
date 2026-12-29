/** The GitHub CLI routes: the sign-in state, Recheck, the switch for Personal, and the link lookups. */

import type { GithubAccountService } from '../../chat/github-account/service.js';
import { noBody } from '../../chat/route-input.js';
import type { GithubService } from '../../github/service.js';
import { GH_REFS_MAX, GH_REFS_PARAM } from '../../github/types.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

function service(ctx: MainApiContext): GithubService {
  if (ctx.github === undefined) throw new ApiError('E_UNAVAILABLE', 'The GitHub CLI check is not available.');
  return ctx.github;
}

function account(ctx: MainApiContext): GithubAccountService {
  if (ctx.githubAccount === undefined) throw new ApiError('E_UNAVAILABLE', 'The GitHub CLI check is not available.');
  return ctx.githubAccount;
}

export function handleGithubAuth(ctx: MainApiContext, req: ApiRequest): unknown {
  const github = account(ctx);
  noBody(req.body);
  return github.auth();
}

export function handleGithubAuthRecheck(ctx: MainApiContext, req: ApiRequest): unknown {
  const github = account(ctx);
  noBody(requireBody(req));
  return github.recheck();
}

/** `PUT /api/github/switches`: exactly `{ "useInPersonal": boolean }`. */
export function handleGithubSwitches(ctx: MainApiContext, req: ApiRequest): unknown {
  const github = account(ctx);
  const body = requireBody(req);
  if (typeof body !== 'object' || body === null || Array.isArray(body)) {
    throw ApiError.badRequest('The body must be an object.');
  }
  const { useInPersonal, ...others } = body as Record<string, unknown>;
  if (Object.keys(others).length > 0) throw ApiError.badRequest('Only "useInPersonal" can be set.');
  if (typeof useInPersonal !== 'boolean') throw ApiError.badRequest('Field "useInPersonal" must be true or false.');
  return github.setSwitches({ useInPersonal });
}

export function handleGithubRefs(ctx: MainApiContext, req: ApiRequest): unknown {
  const github = service(ctx);
  noBody(req.body);
  const keys = req.query.getAll(GH_REFS_PARAM);
  if (keys.length === 0 || keys.length > GH_REFS_MAX) {
    throw ApiError.badRequest(`Ask for 1 to ${String(GH_REFS_MAX)} refs.`);
  }
  return github.refs(keys);
}
