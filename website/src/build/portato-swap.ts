// Vite plugin: the Portato mocks import the app's real components, and some app modules are swapped for site files
// (vite.config.ts says why for each). `swaps` maps a path under `root` to the file served in its place; a swap file
// may import the module it stands in for (the swap is skipped for that importer, and only for it). `packages` does
// the same for a bare package name.
// `forbid` lists modules no mock may reach: the build stops and prints the import chain, so a mock never pulls the
// whole app (364 files) by accident.
import { existsSync } from 'node:fs';
import { dirname, resolve as resolvePath } from 'node:path';

import type { Plugin } from 'vite-plus';

const EXTENSIONS = ['', '.ts', '.tsx', '/index.ts', '/index.tsx'];

export interface PortatoSwapOptions {
  /** The app's UI source folder. */
  root: string;
  /** Path under `root` -> absolute path of the file served in its place. */
  swaps: Record<string, string>;
  /** Paths under `root` no import may reach. */
  forbid: readonly string[];
  /** Bare package name -> absolute path of the file served in its place. */
  packages?: Record<string, string>;
}

function withoutQuery(id: string): string {
  const at = id.indexOf('?');
  return at === -1 ? id : id.slice(0, at);
}

export function portatoSwap(options: PortatoSwapOptions): Plugin {
  const swaps = new Map<string, string>();
  for (const [path, target] of Object.entries(options.swaps)) swaps.set(`${options.root}/${path}`, target);
  const forbidden = new Set(options.forbid.map((path) => `${options.root}/${path}`));
  const packages = new Map(Object.entries(options.packages ?? {}));
  /** The first importer seen for each file: the chain printed when a forbidden module is reached. */
  const parents = new Map<string, string>();

  function chain(file: string): string {
    const out = [file];
    let at = parents.get(file);
    while (at !== undefined && !out.includes(at) && out.length < 40) {
      out.push(at);
      at = parents.get(at);
    }
    return out.toReversed().join('\n  -> ');
  }

  return {
    name: 'portato-swap',
    enforce: 'pre',
    resolveId(source, importer) {
      if (importer === undefined) return undefined;
      const from = withoutQuery(importer);
      const bare = withoutQuery(source);
      const packageSwap = packages.get(bare);
      if (packageSwap !== undefined) return from === packageSwap ? undefined : packageSwap;
      if (!(bare.startsWith('.') || bare.startsWith('/'))) return undefined;
      const base = bare.startsWith('/') ? bare : resolvePath(dirname(from), bare);
      for (const ext of EXTENSIONS) {
        const candidate = base + ext;
        const target = swaps.get(candidate);
        if (target !== undefined) {
          if (from === target) return undefined;
          if (!parents.has(target)) parents.set(target, from);
          return target;
        }
        if (forbidden.has(candidate)) {
          if (!parents.has(candidate)) parents.set(candidate, from);
          throw new Error(`portato-swap: a mock reached a forbidden app module:\n  ${chain(candidate)}`);
        }
        if (ext !== '' && existsSync(candidate)) {
          if (!parents.has(candidate)) parents.set(candidate, from);
          break;
        }
      }
      return undefined;
    },
  };
}
