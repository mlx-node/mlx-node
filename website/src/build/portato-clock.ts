// Vite plugin: the app modules listed in `files` read "now" from the frozen clock of the Control Panel pictures
// (src/portato/cp/clock.ts). It adds one import line that shadows `Date` in each; nothing else in them changes.
// The client build fails when a listed module was not transformed, so a moved file cannot show the real date.
import type { Plugin } from 'vite-plus';

export interface PortatoClockOptions {
  root: string;
  /** Paths under `root`. */
  files: readonly string[];
  /** The module that exports `FrozenDate`. */
  clock: string;
}

export function portatoClock(options: PortatoClockOptions): Plugin {
  const files = new Set(options.files.map((path) => `${options.root}/${path}`));
  const seen = new Set<string>();
  return {
    name: 'portato-clock',
    enforce: 'pre',
    transform(code, id) {
      const at = id.indexOf('?');
      const file = at === -1 ? id : id.slice(0, at);
      if (!files.has(file)) return undefined;
      if (this.environment.name === 'client') seen.add(file);
      return { code: `import { FrozenDate as Date } from ${JSON.stringify(options.clock)};\n${code}`, map: null };
    },
    buildEnd(error) {
      if (error !== undefined || this.environment.name !== 'client' || this.environment.mode !== 'build') return;
      const missing = [...files].filter((file) => !seen.has(file));
      if (missing.length > 0) throw new Error(`portato-clock: never transformed:\n  ${missing.join('\n  ')}`);
    },
  };
}
