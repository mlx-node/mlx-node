/** Minimal subset of `Navigator` needed for host platform detection. */
export interface PlatformNavigator {
  readonly userAgent?: string;
  readonly platform?: string;
  readonly userAgentData?: { readonly platform?: string } | undefined;
}

function defaultNavigator(): PlatformNavigator | undefined {
  return typeof navigator !== 'undefined' ? (navigator as PlatformNavigator) : undefined;
}

/**
 * True when running on macOS.
 *
 * Checks User-Agent Client Hints first, then `navigator.platform`, then `navigator.userAgent`.
 * Deliberately does not match `'Darwin'` so HappyDOM (`X11; Darwin arm64` on macOS runners)
 * stays deterministic across CI hosts.
 */
export function isMacPlatform(nav: PlatformNavigator | undefined = defaultNavigator()): boolean {
  const hint = nav?.userAgentData?.platform;
  if (typeof hint === 'string' && hint.length > 0) {
    return hint.toLowerCase() === 'macos';
  }
  const platform = nav?.platform;
  if (typeof platform === 'string' && platform.length > 0) {
    return platform.toLowerCase().includes('mac');
  }
  const ua = nav?.userAgent ?? '';
  return ua.includes('Macintosh') || ua.includes('Mac OS');
}

/**
 * True when the window uses macOS `hiddenInset` traffic lights (mirroring
 * `packages/desktop/src/main/window-policy.ts`'s `windowChromeOptions()`).
 * Windows and Linux keep native window frames and controls.
 */
export function hasInsetTrafficLights(nav?: PlatformNavigator): boolean {
  return isMacPlatform(nav);
}

export type HostOs = 'mac' | 'windows' | 'linux';

/** The host OS, by the same signals as {@link isMacPlatform}; anything not macOS or Windows reads as Linux. */
export function hostOs(nav: PlatformNavigator | undefined = defaultNavigator()): HostOs {
  if (isMacPlatform(nav)) return 'mac';
  const hint = nav?.userAgentData?.platform;
  if (typeof hint === 'string' && hint.length > 0) return hint.toLowerCase() === 'windows' ? 'windows' : 'linux';
  const platform = nav?.platform;
  if (typeof platform === 'string' && platform.length > 0) {
    return platform.toLowerCase().startsWith('win') ? 'windows' : 'linux';
  }
  return (nav?.userAgent ?? '').includes('Windows') ? 'windows' : 'linux';
}
