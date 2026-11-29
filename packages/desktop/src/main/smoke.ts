/**
 * `MLX_DESKTOP_SMOKE=1`: the release workflow's install-and-launch check. The app starts as usual with its real
 * sandbox, makes no update checks, and quits normally once the Control Panel window has its MessagePort, which is
 * the line the workflow waits for.
 */

export const SMOKE_BROKERED_LINE = '[mlx] smoke: control panel brokered';

export function isSmokeRun(env: NodeJS.ProcessEnv = process.env): boolean {
  return env.MLX_DESKTOP_SMOKE === '1';
}

/** Watch broker events; on the first `brokered`, print the marker line and quit. */
export function createSmokeObserver(options: {
  log(line: string): void;
  quit(): void;
}): (event: { type: string }) => void {
  let done = false;
  return (event) => {
    if (done || event.type !== 'brokered') return;
    done = true;
    options.log(SMOKE_BROKERED_LINE);
    options.quit();
  };
}
