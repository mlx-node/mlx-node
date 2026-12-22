import { CHAT, fill } from '../../../lib/chat-strings';

const { ways } = CHAT.genui;

/** How somebody gets to a place, as the engine sends it. */
export type Way = keyof typeof ways;

export function isWay(value: unknown): value is Way {
  return typeof value === 'string' && Object.hasOwn(ways, value);
}

/** "By cable car", "On foot". */
export function byWay(way: Way): string {
  return way === 'walk' ? CHAT.genui.onFoot : fill(CHAT.genui.byWay, { way: ways[way] });
}
