import type { FeatureTourStep } from '@dashboard/components/arc-x/feature-tour/feature-tour';
import { CHANGELOG, type ChangelogHighlight, type DemoKey } from '@dashboard/lib/changelog';
import { fill } from '@dashboard/lib/chat-strings';
import { WHATS_NEW } from '@dashboard/lib/whats-new-strings';
import { demoFor, posterFor } from '@dashboard/shell/whats-new-demos';
import type { ReactNode } from 'react';

/** The What's new highlights of the `#more` section of /, in this order. */
export const MORE_DEMOS: readonly DemoKey[] = [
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

/** The highlight that carries `key`'s demo, released or not. */
export function highlightOf(key: DemoKey): ChangelogHighlight {
  for (const entry of CHANGELOG) {
    for (const highlight of entry.highlights) if (highlight.demo === key) return highlight;
  }
  throw new Error(`portato: no changelog highlight has the ${key} demo`);
}

/** A demo's frame at `time`: the still node of a demo without motion, else the demo drawn at that time. */
export function demoFrame(key: DemoKey, time: number): ReactNode {
  const demo = demoFor(key);
  return typeof demo === 'function' ? demo(time) : demo;
}

/** The demo's poster frame, as the app shows it under reduced motion (60 % of the loop when it names none). */
export function posterTime(key: DemoKey): number {
  return posterFor(key) ?? 6400 * 0.6;
}

/**
 * The tour's steps, built as the app's What's new window builds them. No step names a version: the site speaks for
 * the latest Portato. `live`: each demo plays. `first`: each demo is a fixed frame at its start (the server's HTML,
 * before the island runs). `poster`: each demo is its poster frame (the tour paused).
 */
export function tourSteps(keys: readonly DemoKey[], frame: 'live' | 'first' | 'poster'): FeatureTourStep[] {
  return keys.map((key) => {
    const highlight = highlightOf(key);
    return {
      id: key,
      title: highlight.title,
      description: highlight.text,
      demo: frame === 'live' ? demoFor(key) : demoFrame(key, frame === 'first' ? 0 : posterTime(key)),
      posterTime: posterFor(key),
    };
  });
}
