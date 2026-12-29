/**
 * Value bins behind the percentiles and histograms.
 *
 * The bounds of a metric are fixed: steps of 1 % plus its {@link HISTOGRAM_EDGES}, so every bin lies inside one
 * histogram bar and histograms stay exact. A bin keeps the count and the sum of its values and stands for their mean, so
 * a nearest-rank percentile is within 1 % of the exact one, and exact when its bin holds one value.
 */

export interface Quantiles {
  n: number;
  p05: number | null;
  p50: number | null;
  p95: number | null;
}

export interface Histogram {
  /** Samples counted. */
  n: number;
  /** One count per bin; `counts.length === edges.length`. */
  counts: number[];
}

export type DistributionMetric =
  | 'ttftMs'
  | 'decodeTps'
  | 'prefillTps'
  | 'totalMs'
  | 'ctxFillPct'
  | 'promptTokens'
  | 'outputTokens';

/** Fixed bin lower bounds: two models and two ranges stay comparable bin for bin. */
export const HISTOGRAM_EDGES: Record<DistributionMetric, number[]> = {
  ttftMs: [0, 100, 200, 350, 500, 750, 1000, 1500, 2000, 3000, 5000, 8000, 12000, 20000, 30000, 60000],
  decodeTps: [0, 5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 300],
  prefillTps: [0, 100, 200, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000],
  totalMs: [0, 500, 1000, 2000, 3000, 5000, 8000, 12000, 20000, 30000, 60000, 120000, 300000],
  ctxFillPct: [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
  promptTokens: [0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072],
  outputTokens: [0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
};

/** Every metric with bins. Decode speed is held apart for turns with and without MTP; read both for all turns. */
export const BIN_METRICS = [
  'ttftMs',
  'setupMs',
  'decodeTpsMtp',
  'decodeTpsPlain',
  'prefillTps',
  'totalMs',
  'queueMs',
  'ctxFillPct',
  'promptTokens',
  'outputTokens',
] as const;
export type BinMetric = (typeof BIN_METRICS)[number];
export const DECODE_TPS_BINS: readonly BinMetric[] = ['decodeTpsMtp', 'decodeTpsPlain'];

const STEP = 1.01;
const FIRST_STEP = 1e-4;
const LAST_STEP = 1e10;

function histogramEdgesOf(metric: BinMetric): readonly number[] {
  switch (metric) {
    case 'decodeTpsMtp':
    case 'decodeTpsPlain':
      return HISTOGRAM_EDGES.decodeTps;
    case 'setupMs':
    case 'queueMs':
      return [];
    default:
      return HISTOGRAM_EDGES[metric];
  }
}

/** Ascending lower bounds: below 0, exactly 0, under the first step, then the steps. */
function boundsOf(metric: BinMetric): Float64Array {
  const bounds = new Set<number>([-Infinity, 0, Number.MIN_VALUE, ...histogramEdgesOf(metric)]);
  for (let edge = FIRST_STEP; edge < LAST_STEP; edge *= STEP) bounds.add(edge);
  return Float64Array.from(bounds).sort();
}

/** The bounds of each metric. A changed bound moves values to other bins, so it is part of the totals' version. */
export const BIN_BOUNDS: readonly Float64Array[] = BIN_METRICS.map(boundsOf);

/** Index of a metric's first bin in one numbering over all metrics; the last item is the number of bins. */
const OFFSETS: readonly number[] = BIN_BOUNDS.reduce<number[]>(
  (offsets, bounds) => [...offsets, offsets[offsets.length - 1] + bounds.length],
  [0],
);
const BIN_COUNT = OFFSETS[OFFSETS.length - 1];

/** Index of the last bound at or below `value`; `bounds` is ascending and starts at or below it. */
function lastAtOrBelow(bounds: ArrayLike<number>, value: number): number {
  let lo = 0;
  let hi = bounds.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (bounds[mid] <= value) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

/**
 * A bin on disk: the index step, then twice the count, plus 1 when the sum is a float64; a whole sum is a varint like
 * the two before it.
 */
const ENTRY_MAX_BYTES = 3 + 8 + 8;
const encodeBuffer = new Uint8Array(BIN_COUNT * ENTRY_MAX_BYTES);
const encodeView = new DataView(encodeBuffer.buffer);

function putVarint(at: number, value: number): number {
  while (value >= 128) {
    encodeBuffer[at++] = (value % 128) | 128;
    value = Math.floor(value / 128);
  }
  encodeBuffer[at++] = value;
  return at;
}

/** One dense set of bins over all metrics. It is large: fill one, read it, clear it. */
export class Bins {
  private readonly counts = new Float64Array(BIN_COUNT);
  private readonly sums = new Float64Array(BIN_COUNT);
  /** First and last used bin per metric. */
  private readonly low = new Int32Array(BIN_METRICS.length).fill(BIN_COUNT);
  private readonly high = new Int32Array(BIN_METRICS.length).fill(-1);

  private put(metric: number, index: number, count: number, sum: number): void {
    this.counts[index] += count;
    this.sums[index] += sum;
    if (index < this.low[metric]) this.low[metric] = index;
    if (index > this.high[metric]) this.high[metric] = index;
  }

  add(index: number, value: number): void {
    this.put(lastAtOrBelow(OFFSETS, index), index, 1, value);
  }

  /** Adds bins that {@link encode} wrote. */
  load(bytes: Uint8Array): void {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let metric = 0;
    let index = 0;
    let at = 0;
    const varint = (): number => {
      let byte = bytes[at++];
      if (byte < 128) return byte;
      let value = byte - 128;
      let scale = 128;
      do {
        byte = bytes[at++];
        value += (byte & 127) * scale;
        scale *= 128;
      } while (byte >= 128);
      return value;
    };
    while (at < bytes.length) {
      index += varint();
      while (index >= OFFSETS[metric + 1]) metric += 1;
      const tag = varint();
      if (tag % 2 === 0) this.put(metric, index, tag / 2, varint());
      else {
        this.put(metric, index, (tag - 1) / 2, view.getFloat64(at, true));
        at += 8;
      }
    }
  }

  merge(other: Bins): void {
    for (let metric = 0; metric < BIN_METRICS.length; metric++) {
      for (let index = other.low[metric]; index <= other.high[metric]; index++) {
        if (other.counts[index] > 0) this.put(metric, index, other.counts[index], other.sums[index]);
      }
    }
  }

  encode(): Uint8Array {
    let at = 0;
    let previous = 0;
    for (let metric = 0; metric < BIN_METRICS.length; metric++) {
      for (let index = this.low[metric]; index <= this.high[metric]; index++) {
        if (this.counts[index] === 0) continue;
        const sum = this.sums[index];
        const whole = sum >= 0 && Number.isSafeInteger(sum);
        at = putVarint(at, index - previous);
        at = putVarint(at, this.counts[index] * 2 + (whole ? 0 : 1));
        if (whole) at = putVarint(at, sum);
        else {
          encodeView.setFloat64(at, sum, true);
          at += 8;
        }
        previous = index;
      }
    }
    return encodeBuffer.slice(0, at);
  }

  clear(): void {
    for (let metric = 0; metric < BIN_METRICS.length; metric++) {
      if (this.high[metric] < 0) continue;
      this.counts.fill(0, this.low[metric], this.high[metric] + 1);
      this.sums.fill(0, this.low[metric], this.high[metric] + 1);
      this.low[metric] = BIN_COUNT;
      this.high[metric] = -1;
    }
  }

  isEmpty(): boolean {
    return this.high.every((index) => index < 0);
  }

  /** Values of `metrics` together (one metric, or both decode speeds). */
  private countOf(metrics: readonly number[]): number {
    let n = 0;
    for (const metric of metrics)
      for (let index = this.low[metric]; index <= this.high[metric]; index++) n += this.counts[index];
    return n;
  }

  /** Nearest rank, `ceil(n * p / 100)`; null when there are no values. Metrics read together share their bounds. */
  quantiles(...names: readonly BinMetric[]): Quantiles {
    const metrics = names.map((name) => BIN_METRICS.indexOf(name));
    const n = this.countOf(metrics);
    if (n === 0) return { n: 0, p05: null, p50: null, p95: null };
    const found: number[] = [];
    let bin = Math.min(...metrics.map((metric) => this.low[metric] - OFFSETS[metric]));
    let seen = 0;
    for (const p of [5, 50, 95]) {
      const rank = Math.max(1, Math.ceil((n * p) / 100));
      for (;;) {
        let count = 0;
        let sum = 0;
        for (const metric of metrics) {
          count += this.counts[OFFSETS[metric] + bin];
          sum += this.sums[OFFSETS[metric] + bin];
        }
        if (seen + count >= rank) {
          found.push(sum / count);
          break;
        }
        seen += count;
        bin += 1;
      }
    }
    return { n, p05: found[0], p50: found[1], p95: found[2] };
  }

  /** Counts per bar of {@link HISTOGRAM_EDGES}; the last bar is open-ended and a value below the first edge is in bar 0. */
  histogram(name: DistributionMetric): Histogram {
    const edges = HISTOGRAM_EDGES[name];
    const counts = edges.map(() => 0);
    let n = 0;
    for (const metricName of name === 'decodeTps' ? DECODE_TPS_BINS : [name as BinMetric]) {
      const metric = BIN_METRICS.indexOf(metricName);
      for (let index = this.low[metric]; index <= this.high[metric]; index++) {
        const count = this.counts[index];
        if (count === 0) continue;
        counts[lastAtOrBelow(edges, BIN_BOUNDS[metric][index - OFFSETS[metric]])] += count;
        n += count;
      }
    }
    return { n, counts };
  }
}

/** Waiting values are put in bins at this many, so a long scan holds no more. */
const LOG_MAX = 1 << 16;
const compactor = new Bins();

/** Values and stored bins of one group, not added up yet: cheap to hold for many groups. */
export class BinLog {
  private readonly indexes: number[] = [];
  private readonly values: number[] = [];
  private readonly stored: Uint8Array[] = [];

  add(metric: number, value: number): void {
    if (!Number.isFinite(value)) return;
    this.indexes.push(OFFSETS[metric] + lastAtOrBelow(BIN_BOUNDS[metric], value));
    this.values.push(value);
    if (this.values.length >= LOG_MAX) this.encode();
  }

  addStored(bytes: Uint8Array): void {
    if (bytes.length > 0) this.stored.push(bytes);
  }

  addLog(other: BinLog): void {
    this.addStored(other.encode());
  }

  addTo(bins: Bins): void {
    for (const bytes of this.stored) bins.load(bytes);
    for (let i = 0; i < this.values.length; i++) bins.add(this.indexes[i], this.values[i]);
  }

  /** All of it as one stored value. */
  encode(): Uint8Array {
    if (this.values.length > 0 || this.stored.length > 1) {
      this.addTo(compactor);
      this.stored.length = 0;
      this.stored.push(compactor.encode());
      compactor.clear();
      this.indexes.length = 0;
      this.values.length = 0;
    }
    return this.stored[0] ?? new Uint8Array(0);
  }
}
