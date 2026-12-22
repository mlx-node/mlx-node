import { createContext, type ReactNode } from 'react';

import type { UiFenceRef } from '../../../lib/ui-store';
import type { UiChoices } from '../gen-ui/scope';

/** What a view hands to its page. The page reads the tree itself, because the view in the chat can go away. */
export interface UiPageRequest {
  ref: UiFenceRef;
  choices: UiChoices;
  /** The view was on the page while its answer streamed. */
  watched: boolean;
  source: string;
  markdown: (text: string) => ReactNode;
}

export interface UiPages {
  /** The view whose page is open. */
  open: UiPageRequest | null;
  /** `opener` gets the focus back. */
  show: (request: UiPageRequest, opener: HTMLElement) => void;
}

/** Null where no page can open. */
export const UiPagesContext = createContext<UiPages | null>(null);

export function isSameView(a: UiFenceRef, b: UiFenceRef): boolean {
  return a.entry === b.entry && a.ordinal === b.ordinal && a.key === b.key;
}
