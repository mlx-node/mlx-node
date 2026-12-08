/** The mlx-node wordmark, traced from images/logo.png (spec E4). Units are the PNG's pixels, origin at (98, 404). */
export const WORDMARK = {
  width: 828,
  height: 226,
  m: '1,1 54,1 125,124 196,1 249,1 249,215 194,215 194,99 139,193 109,193 55,99 55,215 1,215',
  l: '288,1 347,1 347,166 448,166 448,215 288,215',
  x: '460,1 527,1 568.5,63 611,1 677,1 606,107 682,215 612,215 567,149 524,215 455,215 531,107',
  hex: '763.5,77.5 827,114.5 827,188 763.5,225 700,188 700,114.5',
  hexFill: '#639860',
} as const;

/** The X gradient: the only gradient on the site. Horizontal, in the wordmark's units. */
export const X_GRADIENT = {
  x1: 455,
  x2: 682,
  stops: [
    [0, '#bdbdbb'],
    [0.3, '#bdbdbb'],
    [0.62, '#c3967f'],
    [1, '#c9714a'],
  ],
} as const;
