/**
 * MAIN's agent tab messages to Peek in the dashboard's live document. Peek subscribes in a React effect after the
 * page loads, so a message sent before that, or to a document a reload is replacing, is lost; a lost `open` leaves its
 * call waiting for an attach that never comes. An `open` therefore waits until Peek of the live document says it
 * listens. Each document's preload names it with a new token, so a late word from the document before never counts.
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
}

type OpenMessage = Extract<AgentTabMessage, { type: 'open' }>;

export function createPeekLink(post: (message: AgentTabMessage) => void): PeekLink {
  /** The token of the live document; null from a commit until the new document's preload names itself. */
  let live: string | null = null;
  /** Peek of the live document listens. */
  let ready = false;
  /** A navigation started that has neither committed nor ended, and the document that was live then. */
  let leaving: { from: string | null } | null = null;
  let waiting: OpenMessage[] = [];

  function flush(): void {
    if (!ready || leaving !== null) return;
    const opens = waiting;
    waiting = [];
    for (const message of opens) post(message);
  }

  return {
    send(message) {
      if (message.type === 'open' && (!ready || leaving !== null)) {
        waiting.push(message);
        return;
      }
      // An open that gave up before it went is never sent: its ticket is dead.
      if (message.type === 'close') waiting = waiting.filter((open) => open.ticket !== message.ticket);
      post(message);
    },
    loaded(load) {
      live = load;
      ready = false;
      leaving = null;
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
      if (leaving !== null && leaving.from === live) {
        live = null;
        ready = false;
      }
      leaving = null;
      flush();
    },
    stopped() {
      if (leaving === null) return;
      leaving = null;
      flush();
    },
    reset() {
      live = null;
      ready = false;
      leaving = null;
    },
  };
}
