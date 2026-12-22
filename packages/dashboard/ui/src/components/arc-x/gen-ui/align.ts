/** Which code block of an answer draws which fence of the generated UI (docs/intelligent-ui.md 10.2). */

import { fenceWord } from '../../../lib/code-lang';
import type { UiFenceState } from '../../../lib/ui-store';

/** The fence word of a view: `ui` is drawn from the answer, `ui-request` by the UI pass. */
function kindOf(language: unknown): 'inline' | 'pass' | undefined {
  const word = fenceWord(language);
  return word === 'ui' ? 'inline' : word === 'ui-request' ? 'pass' : undefined;
}

function matches(fence: UiFenceState, kind: 'inline' | 'pass', code: string): boolean {
  if (fence.meta.kind !== kind) return false;
  const head = code.slice(0, 32);
  return head.startsWith(fence.meta.head) || fence.meta.head.startsWith(head);
}

/**
 * Root code blocks of `ui` and `ui-request` to fences, by the block's index among the root nodes. Fences go in text
 * order; a fence no block matches is skipped. A block no fence matches stays code and takes none: only an opener at
 * column 0 makes a fence (docs/intelligent-ui.md 4.1), and markstream keeps one indented 1-3 spaces at the root. The
 * nodes do not say where an opener starts, so such a block with the head of a later fence takes that fence.
 */
export function alignFences(
  nodes: readonly { type: string; language?: unknown; code?: unknown }[],
  fences: readonly UiFenceState[],
): ReadonlyMap<number, UiFenceState> {
  const map = new Map<number, UiFenceState>();
  if (fences.length === 0) return map;
  let next = 0;
  for (let at = 0; at < nodes.length && next < fences.length; at += 1) {
    const node = nodes[at]!;
    if (node.type !== 'code_block') continue;
    const kind = kindOf(node.language);
    if (kind === undefined) continue;
    const code = typeof node.code === 'string' ? node.code : '';
    let found = next;
    while (found < fences.length && !matches(fences[found]!, kind, code)) found += 1;
    if (found === fences.length) continue;
    map.set(at, fences[found]!);
    next = found + 1;
  }
  return map;
}

/** The root index of a node key `<prefix>-<n>`; a nested node's key has more parts and gives none. */
export function rootIndex(key: unknown, prefix: string): number | undefined {
  if (typeof key !== 'string' || key.length <= prefix.length + 1 || !key.startsWith(prefix)) return undefined;
  if (key.charCodeAt(prefix.length) !== 0x2d) return undefined;
  let n = 0;
  for (let at = prefix.length + 1; at < key.length; at += 1) {
    const code = key.charCodeAt(at);
    if (code < 0x30 || code > 0x39) return undefined;
    n = n * 10 + (code - 0x30);
  }
  return n;
}
