/**
 * What the agent host needs to give a session `mlx_github`: the server entry, the tool names for the permission step
 * and the limit on one call.
 */

import { GITHUB_TOOL_NAMES, TOOL_SPECS } from './args.js';

export const GITHUB_SERVER_NAME = 'mlx_github';
/** The agent's limit on one call: past the server's own wait, so the server always answers first. */
export const GITHUB_TOOL_TIMEOUT_MS = 45_000;

const PREFIX = `${GITHUB_SERVER_NAME}__`;

/** The names a call of a session may have: `mlx_github__github_inbox`, … All of them only read. */
export const GITHUB_TOOL_KEYS: readonly string[] = GITHUB_TOOL_NAMES.map((name) => `${PREFIX}${name}`);

/** The argument names of each tool, by its whole name: what a call that came as text may hold. */
export const GITHUB_INPUT_KEYS: Readonly<Record<string, readonly string[]>> = Object.fromEntries(
  Object.entries(TOOL_SPECS).map(([name, spec]) => [`${PREFIX}${name}`, Object.keys(spec.args)]),
);

export interface GithubServerInput {
  /** How the agent starts the server: a Node program and the absolute path of the script. */
  command: string;
  script: string;
  /** The host's local socket path or named pipe. */
  endpoint: string;
  /** This session's key, revoked when the session ends. */
  key: string;
}

/** The `mlx_github` entry of `mcpServers`. */
export function githubMcpServer(input: GithubServerInput): Record<string, unknown> {
  const env = [
    { name: 'MLX_GITHUB_ENDPOINT', value: input.endpoint },
    { name: 'MLX_GITHUB_KEY', value: input.key },
    { name: 'NODE_NO_WARNINGS', value: '1' },
    { name: 'ELECTRON_RUN_AS_NODE', value: '1' },
  ];
  return { name: GITHUB_SERVER_NAME, command: input.command, args: [input.script], env };
}

/** The session's `_meta.mcpConfig` with the limit on one call. */
export function githubMcpConfig(): Record<string, unknown> {
  return { [GITHUB_SERVER_NAME]: { toolTimeoutMs: GITHUB_TOOL_TIMEOUT_MS } };
}
