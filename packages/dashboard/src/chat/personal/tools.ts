/**
 * The tools of the `mlx_personal` server. This process holds nothing of the user: it reads the arguments, answers a call
 * that does not fit with how it should look, and asks the Portato host for the rest over its local socket with the
 * session's key. Every result is plain text; nothing is rethrown and nothing reaches stderr.
 */

import {
  isPersonalTool,
  readArgs,
  RUN_TOOL_NAMES,
  THREAD_TOOL_NAMES,
  toolDefinitions,
  type PersonalToolName,
} from './args.js';
import { askPersonal } from './broker-client.js';
import { isKeyText, type PersonalAsk } from './broker-wire.js';
import { errorText, refusalText } from './result-text.js';

/** Calls asked of the host at once; one more answers `busy`. */
export const MAX_CALLS_IN_FLIGHT = 4;

export interface PersonalServerConfig {
  /** The host's socket path or named pipe; '' when the env names none. */
  endpoint: string;
  /** The session's key; '' when the env holds none that reads as one. */
  key: string;
  /** The tools this session is told about; the host decides by the key what a call may do. */
  tools: readonly PersonalToolName[];
}

/** `MLX_PERSONAL_ENDPOINT`, `MLX_PERSONAL_KEY` and `MLX_PERSONAL_KIND` (`thread` or `run`). */
export function readPersonalConfig(env: NodeJS.ProcessEnv): PersonalServerConfig {
  const key = env.MLX_PERSONAL_KEY ?? '';
  return {
    endpoint: env.MLX_PERSONAL_ENDPOINT ?? '',
    key: isKeyText(key) ? key : '',
    tools: env.MLX_PERSONAL_KIND === 'run' ? RUN_TOOL_NAMES : THREAD_TOOL_NAMES,
  };
}

/** Deletes the `MLX_PERSONAL_*` variables and every name that ends in `_TOKEN`, `_SECRET` or `_API_KEY`. */
export function scrubEnv(env: NodeJS.ProcessEnv): void {
  for (const name of Object.keys(env)) {
    if (
      name.startsWith('MLX_PERSONAL_') ||
      name.endsWith('_TOKEN') ||
      name.endsWith('_SECRET') ||
      name.endsWith('_API_KEY')
    ) {
      delete env[name];
    }
  }
}

export interface PersonalServerDeps {
  /** Asks the host for one call, which `signal` ends; tests pass a fake. */
  ask(endpoint: string, ask: PersonalAsk, signal?: AbortSignal): Promise<string>;
}

export const PRODUCTION_DEPS: PersonalServerDeps = {
  ask: (endpoint, ask, signal) => askPersonal(endpoint, ask, signal),
};

export class PersonalServerTools {
  private inFlight = 0;
  private readonly config: PersonalServerConfig;
  private readonly deps: PersonalServerDeps;

  constructor(config: PersonalServerConfig, deps: PersonalServerDeps = PRODUCTION_DEPS) {
    this.config = config;
    this.deps = deps;
  }

  definitions(): readonly unknown[] {
    return toolDefinitions(this.config.tools);
  }

  async call(name: string, raw: unknown, signal?: AbortSignal): Promise<string> {
    if (!isPersonalTool(name)) {
      return refusalText(
        'bad-request',
        `There is no tool with that name. Use one of: ${this.config.tools.join(', ')}.`,
      );
    }
    const read = readArgs(name, raw);
    if (!read.ok) return refusalText(read.code, read.sentence);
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
