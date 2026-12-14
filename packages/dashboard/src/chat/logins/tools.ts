/**
 * The two tools of the `mlx_logins` server. Their arguments are a site, a Password book id and the model's reason for
 * the card: never a password, a code or a 1Password reference. This process holds no secret and reaches no
 * 1Password: each call is asked of the Portato host over its local socket with the session's key
 * (`broker-client.ts`), and the host decides, at each call, what the session may see and fill. Every result is one
 * JSON line from `result-text.ts`; nothing is rethrown and nothing reaches stderr.
 */

import { askLogins, type BrokerTarget } from './broker-client.js';
import {
  isKeyText,
  isLoginId,
  REASON_MAX_CHARS,
  SITE_MAX_CHARS,
  type LoginsAnswer,
  type LoginsRequest,
} from './broker-wire.js';
import { formatFailureText, formatFillText, formatListText } from './result-text.js';

/** Calls asked of the host at once; one more answers `busy`. A fill may wait minutes for the user. */
export const MAX_CALLS_IN_FLIGHT = 4;

export const TOOL_DEFINITIONS = [
  {
    name: 'list_logins',
    description:
      "Find the user's Password book logins for a website. Give the host of the sign-in page (console.example.com) or its origin (https://console.example.com). Returns the id, title and username of each login, never a password. Only https pages, or a server on this computer, can be signed in to.",
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['site'],
      properties: {
        site: {
          type: 'string',
          minLength: 1,
          maxLength: SITE_MAX_CHARS,
          description: 'The host or origin of the sign-in page',
        },
      },
    },
  },
  {
    name: 'fill_login',
    description:
      'Fill one login from list_logins into a sign-in form the user opened in their own Peek tab — never an mlx_browser agent tab. The user is asked first and reads your reason. Returns the parts filled, or ok false with a reason. You never see the password or the one-time code. When the page then asks for a one-time code, call it again with the same id.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['id'],
      properties: {
        id: { type: 'string', maxLength: 64, description: 'A login id from list_logins' },
        reason: {
          type: 'string',
          maxLength: REASON_MAX_CHARS,
          description: 'Why you sign in, in one short sentence the user reads',
        },
      },
    },
  },
] as const;

export interface LoginsConfig {
  /** The host's socket path or named pipe; '' when the env names none. */
  endpoint: string;
  /** The session's key; '' when the env holds none that reads as one. */
  key: string;
}

/** `MLX_LOGINS_ENDPOINT` and `MLX_LOGINS_KEY`. */
export function readLoginsConfig(env: NodeJS.ProcessEnv): LoginsConfig {
  const key = env.MLX_LOGINS_KEY ?? '';
  return { endpoint: env.MLX_LOGINS_ENDPOINT ?? '', key: isKeyText(key) ? key : '' };
}

function endsWith(value: string, suffix: string): boolean {
  return value.length >= suffix.length && value.slice(value.length - suffix.length) === suffix;
}

/** Deletes the `MLX_LOGINS_*` and `OP_*` variables and every name that ends in `_TOKEN`, `_SECRET` or `_API_KEY`. */
export function scrubEnv(env: NodeJS.ProcessEnv): void {
  for (const name of Object.keys(env)) {
    if (
      name.startsWith('MLX_LOGINS_') ||
      name.startsWith('OP_') ||
      endsWith(name, '_TOKEN') ||
      endsWith(name, '_SECRET') ||
      endsWith(name, '_API_KEY')
    ) {
      delete env[name];
    }
  }
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function isControl(code: number): boolean {
  return code < 0x20 || code === 0x7f || code === 0x85 || code === 0x2028 || code === 0x2029;
}

/** The site, trimmed; null for none, an empty one, one too long, or one with a control character. */
export function listArgs(args: unknown): { site: string } | null {
  const r = record(args);
  if (r === null || typeof r.site !== 'string') return null;
  const site = r.site.trim();
  if (site === '' || site.length > SITE_MAX_CHARS) return null;
  for (let i = 0; i < site.length; i++) if (isControl(site.charCodeAt(i))) return null;
  return { site };
}

/**
 * The book id (trimmed, lower case) and the reason: line breaks and other control characters become spaces, and a
 * reason longer than {@link REASON_MAX_CHARS} is cut without splitting a character. Null when the id is not a book id.
 */
export function fillArgs(args: unknown): { id: string; reason: string | null } | null {
  const r = record(args);
  if (r === null || typeof r.id !== 'string') return null;
  const id = r.id.trim().toLowerCase();
  if (!isLoginId(id)) return null;
  if (typeof r.reason !== 'string') return { id, reason: null };
  let flat = '';
  for (const ch of r.reason) flat += isControl(ch.codePointAt(0) ?? 0) ? ' ' : ch;
  let reason = '';
  for (const ch of flat.trim()) {
    if (reason.length + ch.length > REASON_MAX_CHARS) break;
    reason += ch;
  }
  reason = reason.trim();
  return { id, reason: reason === '' ? null : reason };
}

/** The text of an answer for the tool asked; an answer of the other tool's shape is `unavailable`. */
function answerText(tool: LoginsRequest['tool'], answer: LoginsAnswer): string {
  if (Array.isArray(answer)) return tool === 'list_logins' ? formatListText(answer) : formatFailureText('unavailable');
  if (!answer.ok) return formatFailureText(answer.reason);
  return tool === 'fill_login' ? formatFillText(answer) : formatFailureText('unavailable');
}

export interface LoginsDeps {
  /** Asks the host for one call, which `signal` ends; tests pass a fake. */
  ask: (target: BrokerTarget, request: LoginsRequest, signal?: AbortSignal) => Promise<LoginsAnswer>;
}

export const PRODUCTION_DEPS: LoginsDeps = {
  ask: (target, request, signal) => askLogins(target, request, undefined, signal),
};

export class LoginsTools {
  private inFlight = 0;
  private readonly config: LoginsConfig;
  private readonly deps: LoginsDeps;

  constructor(config: LoginsConfig, deps: LoginsDeps = PRODUCTION_DEPS) {
    this.config = config;
    this.deps = deps;
  }

  definitions(): readonly unknown[] {
    return TOOL_DEFINITIONS;
  }

  /**
   * A list with no readable site is empty; a fill with no book id is `not_in_book`; neither asks the host. `signal`
   * aborting (the agent cancelled the call) ends the host's call.
   */
  async call(name: string, args: unknown, signal?: AbortSignal): Promise<string> {
    if (name === 'list_logins') {
      const parsed = listArgs(args);
      if (parsed === null) return formatListText([]);
      return this.run({ tool: 'list_logins', site: parsed.site }, signal);
    }
    if (name === 'fill_login') {
      const parsed = fillArgs(args);
      if (parsed === null) return formatFailureText('not_in_book');
      return this.run({ tool: 'fill_login', id: parsed.id, reason: parsed.reason }, signal);
    }
    return formatFailureText('unavailable');
  }

  /** One call asked of the host, at most {@link MAX_CALLS_IN_FLIGHT} at a time; no key or endpoint is `unavailable`. */
  private async run(request: LoginsRequest, signal: AbortSignal | undefined): Promise<string> {
    if (this.config.endpoint === '' || this.config.key === '') return formatFailureText('unavailable');
    if (this.inFlight >= MAX_CALLS_IN_FLIGHT) return formatFailureText('busy');
    this.inFlight += 1;
    try {
      const answer = await this.deps.ask({ endpoint: this.config.endpoint, key: this.config.key }, request, signal);
      return answerText(request.tool, answer);
    } catch {
      return formatFailureText('unavailable');
    } finally {
      this.inFlight -= 1;
    }
  }
}
