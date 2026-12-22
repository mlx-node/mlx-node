/**
 * What the agent host needs to give a session `mlx_personal`: the server entry, the tool names for the permission step
 * and the limit on one call. A session gets its own key, which decides on the host what its calls may do.
 */

import { RUN_TOOL_NAMES, THREAD_TOOL_NAMES, TOOL_SPECS, type PersonalToolName } from './args.js';

export const PERSONAL_SERVER_NAME = 'mlx_personal';
/** The agent's limit on one call: past the server's own wait, so the server always answers first. */
export const PERSONAL_TOOL_TIMEOUT_MS = 30_000;

const PREFIX = `${PERSONAL_SERVER_NAME}__`;

function keyed(names: readonly PersonalToolName[]): string[] {
  return names.map((name) => `${PREFIX}${name}`);
}

/** The names a call of a session may have, by its kind of key: `mlx_personal__memory_search`, … */
export const PERSONAL_TOOL_KEYS: Readonly<Record<'thread' | 'run', readonly string[]>> = {
  thread: keyed(THREAD_TOOL_NAMES),
  run: keyed(RUN_TOOL_NAMES),
};

/** The argument names of each tool, by its whole name: what a call that came as text may hold. */
export const PERSONAL_INPUT_KEYS: Readonly<Record<string, readonly string[]>> = Object.fromEntries(
  Object.entries(TOOL_SPECS).map(([name, spec]) => [`${PREFIX}${name}`, Object.keys(spec.args)]),
);

export interface PersonalServerInput {
  kind: 'thread' | 'run';
  /** How the agent starts the server: a Node program and the absolute path of the script. */
  command: string;
  script: string;
  /** The host's local socket path or named pipe. */
  endpoint: string;
  /** This session's key, revoked when the session ends. */
  key: string;
}

/** The `mlx_personal` entry of `mcpServers`. */
export function personalMcpServer(input: PersonalServerInput): Record<string, unknown> {
  const env = [
    { name: 'MLX_PERSONAL_ENDPOINT', value: input.endpoint },
    { name: 'MLX_PERSONAL_KEY', value: input.key },
    { name: 'MLX_PERSONAL_KIND', value: input.kind },
    { name: 'NODE_NO_WARNINGS', value: '1' },
    { name: 'ELECTRON_RUN_AS_NODE', value: '1' },
  ];
  return { name: PERSONAL_SERVER_NAME, command: input.command, args: [input.script], env };
}

/** The session's `_meta.mcpConfig` with the limit on one call. */
export function personalMcpConfig(): Record<string, unknown> {
  return { [PERSONAL_SERVER_NAME]: { toolTimeoutMs: PERSONAL_TOOL_TIMEOUT_MS } };
}
