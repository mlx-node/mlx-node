/**
 * Portato's public Cloudflare OAuth client in a packaged app. The three packagers (`scripts/package.ts`,
 * `package-windows.ts`, `package-linux.ts`) write `cloudflare-oauth.json` into the app's resources folder
 * (`process.resourcesPath`) from `PORTATO_CLOUDFLARE_CLIENT_ID` of the build (a release build has it, a local or PR
 * build usually not). The client has no secret. No value: Cloudflare setup uses an account API token in this build.
 */

import { rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const CLOUDFLARE_CLIENT_FILE = 'cloudflare-oauth.json';
export const CLOUDFLARE_CLIENT_ID_ENV = 'PORTATO_CLOUDFLARE_CLIENT_ID';

function plain(value: unknown): string | null {
  if (typeof value !== 'string') return null;
  const v = value.trim();
  if (v === '' || v.length > 512) return null;
  for (let i = 0; i < v.length; i++) {
    const c = v.charCodeAt(i);
    if (c <= 0x20 || c >= 0x7f) return null;
  }
  return v;
}

/** The client id of an environment, or null unless it holds a value without spaces. */
export function cloudflareClientFromEnv(env: NodeJS.ProcessEnv): string | null {
  return plain(env[CLOUDFLARE_CLIENT_ID_ENV]);
}

/** The bundled file's text, or null when it is not exactly `{clientId}` with a plain value. */
export function parseCloudflareClientFile(text: string): string | null {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  if (Object.keys(r).length !== 1) return null;
  return plain(r.clientId);
}

export function cloudflareClientFileText(clientId: string): string {
  return `${JSON.stringify({ clientId })}\n`;
}

/**
 * The packagers' one step: `cloudflare-oauth.json` in `resourcesDir` from the build's env, or no such file (an old one
 * is removed). Returns whether the client was bundled.
 */
export function bundleCloudflareClient(resourcesDir: string, env: NodeJS.ProcessEnv): boolean {
  const clientId = cloudflareClientFromEnv(env);
  const file = join(resourcesDir, CLOUDFLARE_CLIENT_FILE);
  rmSync(file, { force: true });
  if (clientId === null) return false;
  writeFileSync(file, cloudflareClientFileText(clientId), { mode: 0o644 });
  return true;
}

/** The packagers' log line. */
export function bundledCloudflareClientLine(bundled: boolean): string {
  return `Cloudflare client: ${bundled ? 'bundled' : 'not set (Cloudflare setup uses an API token in this build)'}`;
}
