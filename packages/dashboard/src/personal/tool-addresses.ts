/**
 * Which web addresses of a tool call are known here: typed by the user, listed by a search or linked on a page the
 * agent read. Only such an address may be opened by a run or watched, so words of a page cannot send a run somewhere.
 */

import { AddressLedger, scanAddresses, scanBareHosts } from '../chat/agent/address-ledger.js';
import { normalizeAddress } from '../chat/web/ledger-file.js';

interface Known {
  addresses: ReadonlySet<string>;
  /** What the user typed, without scheme and `www.`: `shop.example/5090`. */
  typed: ReadonlySet<string>;
}

export function knownAddresses(input: { typed: readonly string[]; addresses: readonly string[] }): Known {
  // The same reading as for `web_fetch`: a comma of Chinese text ends an address too.
  const ledger = new AddressLedger();
  for (const text of input.typed) ledger.addUserText(text);
  for (const address of input.addresses) ledger.addPageUrl(address);
  const addresses = new Set(ledger.members());
  const typed = new Set<string>();
  for (const text of input.typed) {
    for (const word of [...text.split(/\s+/), ...scanBareHosts(text)]) {
      const loose = looseForm(word.replace(/^[([{<"'`]+|[.,;:!?)\]}>"'`]+$/g, ''));
      if (loose !== null) typed.add(loose);
    }
  }
  return { addresses, typed };
}

function looseForm(address: string): string | null {
  const normal = normalizeAddress(/^https?:\/\//i.test(address) ? address : `https://${address}`);
  return normal === null ? null : normal.replace(/^https?:\/\/(?:www\.)?/, '');
}

/** The user may have typed the site without `https://` or `www.`. */
export function isKnownAddress(known: Known, address: string): boolean {
  const normal = normalizeAddress(address);
  if (normal === null) return false;
  const loose = looseForm(address);
  return known.addresses.has(normal) || (loose !== null && known.typed.has(loose));
}

export interface TextAddresses {
  /** The known addresses of the text, for the run's `web_fetch`. */
  open: string[];
  /** It also has an address that is not known here. */
  hasOther: boolean;
  /** The text without the known addresses. */
  rest: string;
}

export function addressesOf(text: string, known: Known): TextAddresses {
  const open = new Set<string>();
  let hasOther = false;
  const rest = text.split(/(\s+)/).filter((word) => {
    // One address in a text comes in several forms, with and without the mark after it.
    const forms = scanAddresses(word);
    if (forms.length === 0) return true;
    const fits = forms.filter((form) => isKnownAddress(known, form));
    for (const form of fits) open.add(normalizeAddress(form)!);
    if (fits.length === 0) hasOther = true;
    return fits.length === 0;
  });
  return { open: [...open], hasOther, rest: rest.join('') };
}
