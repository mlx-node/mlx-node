/**
 * The Google client of Gmail in a packaged app. The three packagers (`scripts/package.ts`, `package-windows.ts`,
 * `package-linux.ts`) write `google-oauth.json` into the app's resources folder (`process.resourcesPath`) from
 * `PORTATO_GOOGLE_CLIENT_ID` and `PORTATO_GOOGLE_CLIENT_SECRET` of the build (a release build has them, a local or
 * PR build usually not), and MAIN hands the two values to the Control Panel as the same variables. In dev the
 * variables of the shell reach the panel as they are. No value: Gmail reads as unavailable in this build.
 */

import { rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

export const GOOGLE_CLIENT_FILE = 'google-oauth.json';
export const GOOGLE_CLIENT_ID_ENV = 'PORTATO_GOOGLE_CLIENT_ID';
export const GOOGLE_CLIENT_SECRET_ENV = 'PORTATO_GOOGLE_CLIENT_SECRET';

export interface GoogleClientValues {
  clientId: string;
  clientSecret: string;
}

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

/** The two values of an environment, or null unless both hold a value without spaces. */
export function googleClientFromEnv(env: NodeJS.ProcessEnv): GoogleClientValues | null {
  const clientId = plain(env[GOOGLE_CLIENT_ID_ENV]);
  const clientSecret = plain(env[GOOGLE_CLIENT_SECRET_ENV]);
  return clientId === null || clientSecret === null ? null : { clientId, clientSecret };
}

/** The bundled file's text, or null when it is not exactly `{clientId, clientSecret}` with two plain values. */
export function parseGoogleClientFile(text: string): GoogleClientValues | null {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return null;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return null;
  const r = raw as Record<string, unknown>;
  if (Object.keys(r).length !== 2) return null;
  const clientId = plain(r.clientId);
  const clientSecret = plain(r.clientSecret);
  return clientId === null || clientSecret === null ? null : { clientId, clientSecret };
}

export function googleClientFileText(values: GoogleClientValues): string {
  return `${JSON.stringify({ clientId: values.clientId, clientSecret: values.clientSecret })}\n`;
}

/** The Control Panel's two variables for these values. */
export function googleClientEnv(values: GoogleClientValues): Record<string, string> {
  return { [GOOGLE_CLIENT_ID_ENV]: values.clientId, [GOOGLE_CLIENT_SECRET_ENV]: values.clientSecret };
}

/**
 * The packagers' one step: `google-oauth.json` in `resourcesDir` from the build's env, or no such file (an old one is
 * removed). Returns whether the client was bundled. The values are never printed.
 */
export function bundleGoogleClient(resourcesDir: string, env: NodeJS.ProcessEnv): boolean {
  const values = googleClientFromEnv(env);
  const file = join(resourcesDir, GOOGLE_CLIENT_FILE);
  rmSync(file, { force: true });
  if (values === null) return false;
  writeFileSync(file, googleClientFileText(values), { mode: 0o644 });
  return true;
}

/** The packagers' log line. */
export function bundledGoogleClientLine(bundled: boolean): string {
  return `Gmail client: ${bundled ? 'bundled' : 'not set (Gmail unavailable in this build)'}`;
}
