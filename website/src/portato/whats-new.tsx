import type { FeatureTourStep } from '@dashboard/components/arc-x/feature-tour/feature-tour';
import type { ChangelogHighlight } from '@dashboard/lib/changelog';
import { fill } from '@dashboard/lib/chat-strings';
import { WHATS_NEW } from '@dashboard/lib/whats-new-strings';
import { demoFor as appDemoFor, posterFor as appPosterFor } from '@dashboard/shell/whats-new-demos';
import type { ReactNode } from 'react';

import { PAST_DEMO_KEYS, type PastDemoKey } from '../data/changelog-history';
import { SITE_CHANGELOG, type SiteDemoKey } from './changelog';
import { pastDemoFor, pastPosterFor } from './past-demos';

/** The What's new highlights of the `#more` section of /, in this order. */
export const MORE_DEMOS: readonly SiteDemoKey[] = [
  'agent-browser',
  'onepassword-fill',
  'peek-links',
  'peek-dev-server',
  'code-preview',
  'web-search-duckduckgo',
  'gmail-route',
];

export const DOTS_LABEL = WHATS_NEW.dotsLabel;

export function dotLabel(index: number, count: number, title: string): string {
  return fill(WHATS_NEW.dotLabel, { n: index + 1, count, title });
}

/** The site's words for a demo that no changelog highlight carries. */
const SITE_HIGHLIGHTS: Partial<Record<SiteDemoKey, ChangelogHighlight<SiteDemoKey>>> = {
  'peek-dev-server': {
    title: 'Your dev server, live in Peek',
    text: 'When the agent starts a dev server, click its localhost chip to open the page beside the chat. Ask for a change and watch the page update.',
    demo: 'peek-dev-server',
  },
  'code-preview': {
    title: 'Preview HTML from a code block',
    text: 'Finished HTML and SVG code blocks get a Preview button. The page runs in its own sandbox, with no access to the app or your sign-ins.',
    demo: 'code-preview',
  },
};

/** The highlight that carries `key`'s demo, released or not, else the site's own words for it. */
export function highlightOf(key: SiteDemoKey): ChangelogHighlight<SiteDemoKey> {
  for (const entry of SITE_CHANGELOG) {
    for (const highlight of entry.highlights) if (highlight.demo === key) return highlight;
  }
  const own = SITE_HIGHLIGHTS[key];
  if (own !== undefined) return own;
  throw new Error(`portato: no changelog highlight has the ${key} demo`);
}

const PAST_DEMOS: ReadonlySet<SiteDemoKey> = new Set(PAST_DEMO_KEYS);

function isPastDemo(key: SiteDemoKey): key is PastDemoKey {
  return PAST_DEMOS.has(key);
}

/** A demo the site keeps (past-demos.tsx), else one of the app's newest highlights. */
export function demoFor(key: SiteDemoKey): ReactNode | ((time: number) => ReactNode) {
  return isPastDemo(key) ? pastDemoFor(key) : appDemoFor(key);
}

export function posterFor(key: SiteDemoKey): number | undefined {
  return isPastDemo(key) ? pastPosterFor(key) : appPosterFor(key);
}

/** A demo's frame at `time`: the still node of a demo without motion, else the demo drawn at that time. */
export function demoFrame(key: SiteDemoKey, time: number): ReactNode {
  const demo = demoFor(key);
  return typeof demo === 'function' ? demo(time) : demo;
}

/** The demo's poster frame, as the app shows it under reduced motion (60 % of the loop when it names none). */
export function posterTime(key: SiteDemoKey): number {
  return posterFor(key) ?? 6400 * 0.6;
}

/**
 * The tour's steps, built as the app's What's new window builds them. No step names a version: the site speaks for
 * the latest Portato. `live`: each demo plays. `first`: each demo is a fixed frame at its start (the server's HTML,
 * before the island runs).
 */
export function tourSteps(keys: readonly SiteDemoKey[], frame: 'live' | 'first'): FeatureTourStep[] {
  return keys.map((key) => {
    const highlight = highlightOf(key);
    return {
      id: key,
      title: highlight.title,
      description: highlight.text,
      demo: frame === 'live' ? demoFor(key) : demoFrame(key, 0),
      posterTime: posterFor(key),
    };
  });
}
