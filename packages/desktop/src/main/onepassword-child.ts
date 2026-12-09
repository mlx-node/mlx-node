/**
 * `OnePasswordHostDeps.spawn` over Electron: fork the 1Password helper. Plumbing only; the rules are in
 * `onepassword-host.ts`, which a plain Node test can reach.
 *
 * `allowLoadingUnsignedLibraries` makes Electron run it from `Portato Helper (Plugin).app`, the one helper bundle
 * signed with `disable-library-validation` (`scripts/package.ts`), so the SDK can load the 1Password app's own
 * library. Every other child stays in the plain helper, with library validation on.
 */

import { utilityProcess } from 'electron';

import { helperForkOptions, type OnePasswordHelperChild, type OnePasswordHostDeps } from './onepassword-host.js';

export interface OnePasswordChildOptions {
  /** Absolute path to `dist/onepassword/index.js`. */
  entry: string;
  /** The helper's complete environment (`onePasswordHelperEnv`). */
  env: Readonly<Record<string, string>>;
  /** One fixed line; never the helper's own output. */
  onLog(line: string): void;
}

export function electronOnePasswordSpawn(options: OnePasswordChildOptions): OnePasswordHostDeps['spawn'] {
  return (events): OnePasswordHelperChild => {
    const child = utilityProcess.fork(options.entry, [], helperForkOptions(options.env));
    child.on('exit', (code: number) => {
      events.onExit(code);
    });
    child.on('message', (message: unknown) => {
      events.onMessage(message);
    });
    child.on('error', () => {
      options.onLog('fatal error');
    });
    return {
      postMessage(message: unknown): void {
        child.postMessage(message);
      },
      kill(): void {
        child.kill();
      },
    };
  };
}
