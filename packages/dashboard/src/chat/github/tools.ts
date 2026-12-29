/**
 * The tools of the `mlx_github` server. This process holds nothing of the user: it reads the arguments, answers a call
 * that does not fit with how it should look, and asks the Portato host for the rest over its local socket with the
 * session's key. Every result is plain text; nothing is rethrown and nothing reaches stderr.
 */

import { GITHUB_TOOL_NAMES, isGithubTool, readArgs, toolDefinitions } from './args.js';
import { askGithub } from './broker-client.js';
import { isKeyText, type GithubAsk } from './broker-wire.js';
import { errorText, refusalText } from './result-text.js';

/** Calls asked of the host at once; one more answers `busy`. */
export const MAX_CALLS_IN_FLIGHT = 4;

export interface GithubServerConfig {
  /** The host's socket path or named pipe; '' when the env names none. */
  endpoint: string;
  /** The session's key; '' when the env holds none that reads as one. */
  key: string;
}

export function readGithubConfig(env: NodeJS.ProcessEnv): GithubServerConfig {
  const key = env.MLX_GITHUB_KEY ?? '';
  return { endpoint: env.MLX_GITHUB_ENDPOINT ?? '', key: isKeyText(key) ? key : '' };
}

/** Deletes the `MLX_GITHUB_*` variables and every name that ends in `_TOKEN`, `_SECRET` or `_API_KEY`. */
export function scrubEnv(env: NodeJS.ProcessEnv): void {
  for (const name of Object.keys(env)) {
    if (
      name.startsWith('MLX_GITHUB_') ||
      name.endsWith('_TOKEN') ||
      name.endsWith('_SECRET') ||
      name.endsWith('_API_KEY')
    ) {
      delete env[name];
    }
  }
}

export interface GithubServerDeps {
  /** Asks the host for one call, which `signal` ends; tests pass a fake. */
  ask(endpoint: string, ask: GithubAsk, signal?: AbortSignal): Promise<string>;
}

export const PRODUCTION_DEPS: GithubServerDeps = {
  ask: (endpoint, ask, signal) => askGithub(endpoint, ask, signal),
};

export class GithubServerTools {
  private inFlight = 0;
  private readonly config: GithubServerConfig;
  private readonly deps: GithubServerDeps;

  constructor(config: GithubServerConfig, deps: GithubServerDeps = PRODUCTION_DEPS) {
    this.config = config;
    this.deps = deps;
  }

  definitions(): readonly unknown[] {
    return toolDefinitions();
  }

  async call(name: string, raw: unknown, signal?: AbortSignal): Promise<string> {
    if (!isGithubTool(name)) {
      return refusalText(
        'bad-request',
        `There is no tool with that name. Use one of: ${GITHUB_TOOL_NAMES.join(', ')}.`,
      );
    }
    const read = readArgs(name, raw);
    if (!read.ok) return refusalText('bad-request', read.sentence);
    if (this.config.endpoint === '' || this.config.key === '') return errorText('off');
    if (this.inFlight >= MAX_CALLS_IN_FLIGHT) return errorText('busy');
    this.inFlight += 1;
    try {
      return await this.deps.ask(this.config.endpoint, { key: this.config.key, tool: name, args: read.args }, signal);
    } catch {
      return errorText('failed');
    } finally {
      this.inFlight -= 1;
    }
  }
}
