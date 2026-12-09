/**
 * MAIN's agent tab messages to Peek in the dashboard's live document. Peek subscribes in a React effect after the
 * page loads, so a message sent before that, or to a document a reload is replacing, is lost; a lost `open` leaves its
 * call waiting for an attach that never comes. An `open` therefore waits until Peek of the live document says it
 * listens. Each document's preload names it with a new token, so a late word from the document before never counts.
 * An open the document took no ticket of before a reload replaced it goes again to the next document that listens; one
 * it took a ticket of and never bound goes again with a fresh ticket, which `gone` asks the tab manager for.
 * Electron-free: the window code feeds it the dashboard's navigation events and the preload's two messages.
 */

import type { AgentTabMessage } from './tabs.js';

export interface PeekLink {
  send(message: AgentTabMessage): void;
  /** The preload of a new dashboard document started: `load` is its token. */
  loaded(load: string): void;
  /** Peek of the document `load` listens. */
  ready(load: string): void;
  /** The dashboard's main frame started a navigation to a new document. */
  leaving(): void;
  /** That navigation committed: the document before is gone. */
  committed(): void;
  /** The dashboard stopped loading: a navigation that did not commit left the document as it was. */
  stopped(): void;
  /** A new window: nothing of the one before listens. */
  reset(): void;
  /** The window is destroyed, its documents named or not: no open of it goes on; the one waiting for a guest ends. */
  closed(): void;
  /** The token of the live document, which a `<webview>` asking to attach now belongs to; null between two. */
  live(): string | null;
}

type OpenMessage = Extract<AgentTabMessage, { type: 'open' }>;

/**
 * `unclaimed(ticket)`: the ticket's open still waits for a `<webview>` to ask to attach with it. `gone(load)`: the
 * document of that token is gone, and so is any `<webview>` it made. `windowGone()`: the window is destroyed.
 */
export function createPeekLink(
  post: (message: AgentTabMessage) => void,
  unclaimed: (ticket: string) => boolean,
  gone: (load: string) => void,
  windowGone: () => void,
): PeekLink {
  /** The token of the live document; null from a commit until the new document's preload names itself. */
  let live: string | null = null;
  /** Peek of the live document listens. */
  let ready = false;
  /** A navigation started that has neither committed nor ended, and the document that was live then. */
  let leaving: { from: string | null } | null = null;
  let waiting: OpenMessage[] = [];
  /** Opens posted to the live document, until its `<webview>` takes their ticket. */
  let posted: OpenMessage[] = [];

  function postOpen(message: OpenMessage): void {
    posted = posted.filter((open) => unclaimed(open.ticket));
    posted.push(message);
    post(message);
  }

  function flush(): void {
    if (!ready || leaving !== null) return;
    const opens = waiting.filter((open) => unclaimed(open.ticket));
    waiting = [];
    for (const message of opens) postOpen(message);
  }

  return {
    send(message) {
      if (message.type === 'open') {
        if (!ready || leaving !== null) waiting.push(message);
        else postOpen(message);
        return;
      }
      // An open that gave up before it went, or before a reload, is never sent again: its ticket is dead.
      if (message.type === 'close') {
        waiting = waiting.filter((open) => open.ticket !== message.ticket);
        posted = posted.filter((open) => open.ticket !== message.ticket);
      }
      post(message);
    },
    loaded(load) {
      // The opens the document before took no ticket of go to this one once it listens.
      waiting = [...posted, ...waiting];
      posted = [];
      const was = live;
      live = load;
      ready = false;
      leaving = null;
      if (was !== null && was !== load) gone(was);
    },
    ready(load) {
      if (load !== live) return;
      ready = true;
      flush();
    },
    leaving() {
      leaving = { from: live };
    },
    committed() {
      // The new document's preload may already have named itself; only the document from before is gone.
      const was = live;
      const replaced = leaving !== null && leaving.from === live;
      if (replaced) {
        live = null;
        ready = false;
      }
      leaving = null;
      if (replaced && was !== null) gone(was);
      flush();
    },
    stopped() {
      if (leaving === null) return;
      leaving = null;
      flush();
    },
    reset() {
      const was = live;
      live = null;
      ready = false;
      leaving = null;
      if (was !== null) gone(was);
    },
    closed() {
      live = null;
      ready = false;
      leaving = null;
      waiting = [];
      posted = [];
      windowGone();
    },
    live: () => live,
  };
}
