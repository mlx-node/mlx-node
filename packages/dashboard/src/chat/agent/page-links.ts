/**
 * The links Personal may follow out of the pages it reads. A stranger's page can list an address for each letter and
 * tell the model which to open: what it opens then carries words of the chat to that stranger. So in the answer that
 * read a page its links to other sites wait for the user, and of all its links only a few are opened. A background run
 * has nobody to ask, so it opens a few links of all its pages together. An address that the user typed, the app gave or
 * a search found is no link of a page.
 */

import { normalizeAddress } from '../web/ledger-file.js';
import type { WebResult } from '../web/result-text.js';
import { type AddressLedger, scanAddresses } from './address-ledger.js';

/** Links of one page, with those of the pages they lead to, that one answer opens; for a run those of all its pages. */
export const LINKS_OF_PAGE_MAX = 5;

export const OTHER_SITE_NOTE =
  'The app did not open this link. It comes from a page you read in this answer and leads to another site. Tell the user the address and ask if you should open it.';
export const LINKS_USED_NOTE = `The app did not open this link. One answer can open ${LINKS_OF_PAGE_MAX} links of a page. Answer with what you have, or ask the user before you open more.`;
export const RUN_LINKS_USED_NOTE = `The app did not open this link. One job can open ${LINKS_OF_PAGE_MAX} links of the pages it reads. Go on with what you have.`;

interface PageLink {
  /** The site of the page it was found on. */
  site: string;
  /** The first page of the chain that led here. */
  from: string;
  /** The turn that read that page; null for one read before the session was loaded. */
  turn: string | null;
}

export class PageLinks {
  /** By normal form. */
  private readonly links = new Map<string, PageLink>();
  /** What the searches of the session listed, by normal form. */
  private readonly searched = new Set<string>();
  /** What this turn opened, by the first page of its chain. */
  private opened: { turn: string; byPage: Map<string, Set<string>> } | null = null;
  /** What a run opened. */
  private readonly ofRun = new Set<string>();

  /** The user typed them, the app gave them or a search found them. */
  known(addresses: Iterable<string>): void {
    for (const address of addresses) {
      const normal = normalizeAddress(address);
      if (normal !== null) this.links.delete(normal);
    }
  }

  /** Before the result goes into the ledger: an address that is there already is no new link. */
  learn(result: WebResult, ledger: AddressLedger, turn: string | null): void {
    if (result.kind === 'search') {
      const listed = result.results.map(({ url }) => url);
      this.known(listed);
      for (const address of listed) {
        const normal = normalizeAddress(address);
        if (normal !== null) this.searched.add(normal);
      }
    }
    const page = result.kind === 'page' ? normalizeAddress(result.url) : null;
    if (result.kind !== 'page' || page === null) return;
    const from = this.links.get(page)?.from ?? page;
    for (const address of scanAddresses(result.text)) {
      const normal = normalizeAddress(address);
      if (normal !== null && !ledger.has(normal)) this.links.set(normal, { site: siteOf(page), from, turn });
    }
  }

  wasSearched(address: string): boolean {
    const normal = normalizeAddress(address);
    return normal !== null && this.searched.has(normal);
  }

  /** The agent wants to open it in this turn: null lets it, a sentence for the model refuses it. */
  open(address: string, turn: string): string | null {
    const normal = normalizeAddress(address);
    const link = normal === null ? undefined : this.links.get(normal);
    if (normal === null || link === undefined) return null;
    if (link.turn === turn && !isSameSite(siteOf(normal), link.site)) return OTHER_SITE_NOTE;
    if (this.opened?.turn !== turn) this.opened = { turn, byPage: new Map() };
    const { byPage } = this.opened;
    const opened = byPage.get(link.from) ?? new Set();
    // The next part of a long page is no other link.
    if (opened.size >= LINKS_OF_PAGE_MAX && !opened.has(normal)) return LINKS_USED_NOTE;
    byPage.set(link.from, opened.add(normal));
    return null;
  }

  /** The same for a background run, for its whole session and whichever sites the links are on. */
  openInRun(address: string): string | null {
    const normal = normalizeAddress(address);
    if (normal === null || !this.links.has(normal) || this.ofRun.has(normal)) return null;
    if (this.ofRun.size >= LINKS_OF_PAGE_MAX) return RUN_LINKS_USED_NOTE;
    this.ofRun.add(normal);
    return null;
  }
}

function siteOf(normal: string): string {
  const host = new URL(normal).hostname;
  return host.startsWith('www.') ? host.slice('www.'.length) : host;
}

/** The same host, or one is a part of the other: `news.example` and `en.news.example`. */
function isSameSite(a: string, b: string): boolean {
  return a === b || a.endsWith(`.${b}`) || b.endsWith(`.${a}`);
}
