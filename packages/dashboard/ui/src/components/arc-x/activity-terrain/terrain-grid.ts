/** `row` 0..rows-1 (top to bottom), `col` 0..cols-1 (left to right). Index = row * cols + col. */
export interface TerrainCell {
  row: number;
  col: number;
}

/** value: has a number, 0 included. empty: in range, not measured. off: not drawn, not reachable. */
export type TerrainKind = 'value' | 'empty' | 'off';

export interface TerrainLayer {
  /** A new key starts the ripple. */
  key: string;
  /** Bar height, 0..1, linear. Read for `value` cells only. */
  height: readonly number[];
  /** Position on the color ramp, 0..1. 0 is the zero color. */
  tint: readonly number[];
  /** What one highlight covers: a cell, or the whole column. */
  unit: 'cell' | 'column';
}

export interface TerrainTick {
  col: number;
  text: string;
  short: string;
}

export function indexOf(cell: TerrainCell, cols: number): number {
  return cell.row * cols + cell.col;
}

export function cellOf(index: number, cols: number): TerrainCell {
  return { row: Math.floor(index / cols), col: index % cols };
}

export function sameCell(a: TerrainCell | null, b: TerrainCell | null): boolean {
  return a !== null && b !== null && a.row === b.row && a.col === b.col;
}
