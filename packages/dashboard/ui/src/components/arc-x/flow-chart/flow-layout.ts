/** The layout of a flow. The phone runs the same steps (`UiFlowLayout.swift`), so both draw one picture. */

export interface FlowNode {
  name: string;
  /** The longest way from a name with nothing before it. */
  column: number;
}

export interface FlowLink {
  /** Indexes into the nodes. */
  from: number;
  to: number;
  value: number;
}

export const BAR = 10;
/** From a bar to its label. */
export const LABEL_GAP = 7;
/** Free ribbon after the widest label of a column. */
const FREE = 16;
/** The free px of a slot: around its bar, and between two labels. */
const BAR_ROOM = 10;
const SLOT_GAP = 4;
const LEAST_HEIGHT = 220;
const THINNEST_BAR = 2;
const THINNEST_RIBBON = 1;
/** More names than this in one column put every label on one line. */
const TWO_LINE_NAMES = 8;
const ROUNDS = 30;
const PASSES = 6;

/** The value of each name: the larger of what comes in and what goes out. */
export function nodeValues(count: number, links: readonly FlowLink[]): number[] {
  const into = Array.from({ length: count }, () => 0);
  const out = Array.from({ length: count }, () => 0);
  for (const link of links) {
    out[link.from] += link.value;
    into[link.to] += link.value;
  }
  return into.map((value, i) => Math.max(value, out[i]));
}

/** The indexes of the names of each column, in the order of the nodes. */
export function columnsOf(nodes: readonly FlowNode[]): number[][] {
  const columns: number[][] = [];
  nodes.forEach((node, i) => {
    while (columns.length <= node.column) columns.push([]);
    columns[node.column].push(i);
  });
  return columns;
}

/** True when a column has so many names that each label takes one line. */
export function isDense(nodes: readonly FlowNode[]): boolean {
  return columnsOf(nodes).some((column) => column.length > TWO_LINE_NAMES);
}

/** The height of the plot. The labels alone decide it, so no value ever moves it. */
export function flowHeight(nodes: readonly FlowNode[], labelHeights: readonly number[]): number {
  const most = Math.max(
    0,
    ...columnsOf(nodes).map((column) => column.reduce((sum, i) => sum + labelHeights[i] + SLOT_GAP, 0)),
  );
  return Math.max(LEAST_HEIGHT, Math.ceil(most * 1.25));
}

/** The start of each column's bars, and the width of the plot: `width`, or more when the columns need it. */
export function flowColumns(
  nodes: readonly FlowNode[],
  labelWidths: readonly number[],
  width: number,
): { x: number[]; width: number } {
  const wide = columnsOf(nodes).map(
    (column) => BAR + LABEL_GAP + Math.max(0, ...column.map((i) => Math.ceil(labelWidths[i]))),
  );
  const gaps = wide.length - 1;
  const need = wide.reduce((sum, one) => sum + one, 0) + FREE * gaps;
  const plot = Math.max(width, need);
  const free = gaps > 0 ? FREE + (plot - need) / gaps : 0;
  const x: number[] = [];
  let at = 0;
  for (const one of wide) {
    x.push(at);
    at += one + free;
  }
  return { x, width: plot };
}

export interface FlowSlot {
  top: number;
  height: number;
}

/**
 * The slot of each name and the scale (px for 1 of the value). A slot holds the bar and the label; slots of a column
 * touch, and the gap is inside them. The scale is the largest one with which every column fits `height`.
 */
export function flowSlots(
  nodes: readonly FlowNode[],
  links: readonly FlowLink[],
  labelHeights: readonly number[],
  height: number,
): { scale: number; slots: FlowSlot[] } {
  const values = nodeValues(nodes.length, links);
  const columns = columnsOf(nodes);
  const slotOf = (i: number, scale: number): number =>
    Math.max(values[i] * scale + BAR_ROOM, labelHeights[i]) + SLOT_GAP;
  const sumOf = (column: readonly number[], scale: number): number =>
    column.reduce((sum, i) => sum + slotOf(i, scale), 0);
  const most = Math.max(0, ...columns.map((column) => column.reduce((sum, i) => sum + values[i], 0)));
  let scale = 0;
  let over = most > 0 ? height / most : 0;
  for (let round = 0; round < ROUNDS; round += 1) {
    const middle = (scale + over) / 2;
    if (columns.every((column) => sumOf(column, middle) <= height)) scale = middle;
    else over = middle;
  }

  const slots: FlowSlot[] = nodes.map((_, i) => ({ top: 0, height: slotOf(i, scale) }));
  for (const column of columns) {
    let at = (height - sumOf(column, scale)) / 2;
    for (const i of column) {
      slots[i].top = at;
      at += slots[i].height;
    }
  }

  const middleOf = (i: number): number => slots[i].top + slots[i].height / 2;
  const pushApart = (column: readonly number[]): void => {
    let free = 0;
    for (const i of column) {
      slots[i].top = Math.max(slots[i].top, free);
      free = slots[i].top + slots[i].height;
    }
    let bottom = height;
    for (let at = column.length - 1; at >= 0; at -= 1) {
      const slot = slots[column[at]];
      slot.top = Math.min(slot.top, bottom - slot.height);
      bottom = slot.top;
    }
  };
  const pull = (column: readonly number[], forward: boolean, strength: number): void => {
    for (const i of column) {
      let weight = 0;
      let sum = 0;
      for (const link of links) {
        if ((forward ? link.to : link.from) !== i) continue;
        weight += link.value;
        sum += middleOf(forward ? link.from : link.to) * link.value;
      }
      if (weight > 0) slots[i].top += (sum / weight - middleOf(i)) * strength;
    }
    pushApart(column);
  };
  let strength = 0.9;
  for (let pass = 0; pass < PASSES; pass += 1) {
    for (let at = 1; at < columns.length; at += 1) pull(columns[at], true, strength);
    for (let at = columns.length - 2; at >= 0; at -= 1) pull(columns[at], false, strength);
    strength *= 0.7;
  }
  return { scale, slots };
}

export interface FlowBar {
  top: number;
  height: number;
}

export interface FlowRibbon {
  /** Its top at the bar it leaves and at the bar it comes to. */
  from: number;
  to: number;
  height: number;
}

/** The bars in the middle of their slots, and the ribbons on them in the order of the names at their other end. */
export function flowMarks(
  links: readonly FlowLink[],
  slots: readonly FlowSlot[],
  scale: number,
  values: readonly number[],
): { bars: FlowBar[]; ribbons: FlowRibbon[] } {
  const middle = slots.map((slot) => slot.top + slot.height / 2);
  const bars = values.map((value, i) => {
    const height = Math.max(THINNEST_BAR, value * scale);
    return { top: middle[i] - height / 2, height };
  });
  const ribbons: FlowRibbon[] = links.map((link) => ({
    from: 0,
    to: 0,
    height: Math.max(THINNEST_RIBBON, link.value * scale),
  }));
  const place = (end: 'from' | 'to', other: 'from' | 'to'): void => {
    // Written out to the last tie, because a sort of the phone does not have to keep the order of equal items.
    const order = links.map((_, i) => i).sort((a, b) => middle[links[a][other]] - middle[links[b][other]] || a - b);
    const used = values.map((value, i) => middle[i] - (value * scale) / 2);
    for (const i of order) {
      const at = links[i][end];
      const drawn = links[i].value * scale;
      ribbons[i][end] = used[at] + drawn / 2 - ribbons[i].height / 2;
      used[at] += drawn;
    }
  };
  place('from', 'to');
  place('to', 'from');
  return { bars, ribbons };
}

/** A ribbon between two bars: two curves with their handles in the middle. */
export function ribbonPath(x0: number, x1: number, from: number, to: number, height: number): string {
  const n = (value: number): string => String(Math.round(value * 100) / 100);
  const middle = n((x0 + x1) / 2);
  return (
    `M${n(x0)} ${n(from)}C${middle} ${n(from)} ${middle} ${n(to)} ${n(x1)} ${n(to)}` +
    `L${n(x1)} ${n(to + height)}C${middle} ${n(to + height)} ${middle} ${n(from + height)} ${n(x0)} ${n(from + height)}Z`
  );
}

export type FlowPick = { kind: 'node' | 'link'; index: number };

/**
 * How much of each link and each name goes through the picked mark, 0 to 1: every name mixes what comes into it. Before
 * the mark it is the part that goes on to it, after the mark the part that came through it.
 */
export function traceFlow(
  nodes: readonly FlowNode[],
  links: readonly FlowLink[],
  pick: FlowPick | null,
): { links: number[]; nodes: number[] } {
  const values = nodeValues(nodes.length, links);
  const lit = { links: links.map(() => 0), nodes: nodes.map(() => 0) };
  if (pick === null) return lit;
  const total = (end: 'from' | 'to', i: number): number =>
    links.reduce((sum, link) => sum + (link[end] === i ? link.value : 0), 0);
  const order = columnsOf(nodes).flat();
  const light = (i: number, value: number): void => {
    lit.nodes[i] = Math.max(lit.nodes[i], values[i] > 0 ? Math.min(1, value / values[i]) : 0);
  };
  const seed = pick.kind === 'link' ? pick.index : -1;
  const down = nodes.map(() => 0);
  const up = nodes.map(() => 0);
  if (seed >= 0) {
    lit.links[seed] = 1;
    light(links[seed].from, links[seed].value);
    light(links[seed].to, links[seed].value);
  } else {
    down[pick.index] = 1;
    up[pick.index] = 1;
    lit.nodes[pick.index] = 1;
  }
  const walk = (i: number, share: number[], end: 'from' | 'to', other: 'from' | 'to'): void => {
    if (pick.kind === 'node' && i === pick.index) return;
    let sum = 0;
    links.forEach((link, at) => {
      if (link[end] !== i) return;
      const part = at === seed ? 1 : share[link[other]];
      if (part === 0) return;
      lit.links[at] = Math.max(lit.links[at], part);
      sum += link.value * part;
    });
    if (sum === 0) return;
    share[i] = Math.min(1, sum / (total('to', i) || total('from', i)));
    light(i, sum);
  };
  for (const i of order) walk(i, down, 'to', 'from');
  for (let at = order.length - 1; at >= 0; at -= 1) walk(order[at], up, 'from', 'to');
  return lit;
}
