/**
 * Whether this computer is on the internet. A look that failed asks this, so a week without a network pauses no
 * monitor, and a site that is gone does. Only the name of a site made for examples is looked up; nothing is sent to it.
 */

import { lookup } from 'node:dns/promises';
import { networkInterfaces } from 'node:os';

import { publicAddress } from '../../chat/web/direct-transport.js';

const PROBE_NAME = 'example.com';
const PROBE_MS = 4_000;
/** Many looks fail together when the network goes away. */
const REMEMBER_MS = 30_000;

export type NameLookup = (name: string) => Promise<{ address: string }>;

export function networkProbe(
  options: { lookup?: NameLookup; hasInterface?: () => boolean } = {},
): () => Promise<boolean> {
  const find = options.lookup ?? ((name) => lookup(name));
  const hasInterface = options.hasInterface ?? hasNetworkInterface;
  let last: { at: number; online: Promise<boolean> } | null = null;
  return () => {
    if (!hasInterface()) return Promise.resolve(false);
    const at = performance.now();
    if (last === null || at - last.at > REMEMBER_MS) last = { at, online: resolves(find) };
    return last.online;
  };
}

/** What a proxy program such as Clash gives for every name: the internet is behind it. */
const isProxied = (address: string): boolean => address.startsWith('198.18.') || address.startsWith('198.19.');

/** The sign-in page of a hotel answers every name with an address of its own network: that is no internet yet. */
async function resolves(find: NameLookup): Promise<boolean> {
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<boolean>((resolve) => {
    timer = setTimeout(() => resolve(false), PROBE_MS);
  });
  try {
    const found = find(PROBE_NAME).then(({ address }) => publicAddress(address) || isProxied(address));
    return await Promise.race([found, late]);
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

function hasNetworkInterface(): boolean {
  try {
    return Object.values(networkInterfaces()).some((addresses) =>
      addresses?.some((entry) => !entry.internal && !isLinkLocal(entry.address)),
    );
  } catch {
    return true;
  }
}

function isLinkLocal(address: string): boolean {
  return address.startsWith('169.254.') || address.toLowerCase().startsWith('fe80:');
}
