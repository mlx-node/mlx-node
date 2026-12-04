/** How a found value shows in the review list: never whole. Read by the host and by the page. */

import type { FindingKind } from './detect.js';

export function maskValue(kind: FindingKind, value: string): string {
  if (kind === 'secret') return '••••••••';
  if (value.length <= 4) return '••••';
  const dots = '•'.repeat(Math.min(value.length - 4, 10));
  return `${value.slice(0, 2)}${dots}${value.slice(-2)}`;
}
