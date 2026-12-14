/**
 * Bounded, TTL-scoped per-session registry toggling opt-in native performance
 * profiling (`ChatConfig.perfMetrics = true`) and rich per-turn trace fields.
 *
 * Driven by `POST /v1/debug/perf-metrics` (e.g. `/perf-metrics on|off` in the
 * agent CLI) and consulted by {@link ./turn-trace.ts} at turn dispatch.
 */

import { clientSessionId } from './metrics-trace.js';

/** Default maximum number of active session entries retained in memory. */
export const PERF_METRICS_MAX_ENTRIES = 512;
/** Default entry lifetime (24 hours). */
export const PERF_METRICS_TTL_MS = 24 * 60 * 60 * 1000;
/** Maximum session IDs accepted in a single HTTP toggle request. */
export const PERF_METRICS_MAX_SESSION_IDS = 128;
/** Maximum JSON body size accepted by `POST /v1/debug/perf-metrics` (64 KiB). */
export const PERF_METRICS_MAX_BODY_BYTES = 64 * 1024;

export interface PerfMetricsRegistryOptions {
  maxEntries?: number;
  ttlMs?: number;
  now?: () => number;
}

export interface PerfMetricsSetResult {
  enabled: boolean;
  count: number;
  accepted: string[];
}

export class PerfMetricsRegistry {
  private readonly maxEntries: number;
  private readonly ttlMs: number;
  private readonly now: () => number;
  /** Validated sessionId -> expiry timestamp (epoch ms). Insertion order tracks recency for eviction. */
  private readonly entries = new Map<string, number>();

  constructor(opts?: PerfMetricsRegistryOptions) {
    const maxEntries = opts?.maxEntries ?? PERF_METRICS_MAX_ENTRIES;
    const ttlMs = opts?.ttlMs ?? PERF_METRICS_TTL_MS;
    this.maxEntries = Number.isInteger(maxEntries) && maxEntries > 0 ? maxEntries : PERF_METRICS_MAX_ENTRIES;
    this.ttlMs = Number.isFinite(ttlMs) && ttlMs > 0 ? ttlMs : PERF_METRICS_TTL_MS;
    this.now = opts?.now ?? Date.now;
  }

  private pruneExpired(now: number): void {
    for (const [id, expiresAt] of this.entries) {
      if (expiresAt <= now) this.entries.delete(id);
    }
  }

  /**
   * Enable or disable per-turn perf metrics for the valid session IDs in `sessionIds`.
   * Invalid IDs (failing {@link clientSessionId}) are ignored and excluded from `accepted`.
   */
  setEnabled(sessionIds: ReadonlyArray<string>, enabled: boolean): PerfMetricsSetResult {
    const now = this.now();
    this.pruneExpired(now);

    const accepted: string[] = [];
    const seen = new Set<string>();
    for (const raw of sessionIds) {
      const id = clientSessionId(raw);
      if (id === undefined || seen.has(id)) continue;
      seen.add(id);
      accepted.push(id);
    }

    if (enabled) {
      const expiresAt = now + this.ttlMs;
      for (const id of accepted) {
        // Refresh insertion order so recently toggled sessions are evicted last.
        this.entries.delete(id);
        this.entries.set(id, expiresAt);
      }
      while (this.entries.size > this.maxEntries) {
        const oldest = this.entries.keys().next().value;
        if (oldest === undefined) break;
        this.entries.delete(oldest);
      }
    } else {
      for (const id of accepted) {
        this.entries.delete(id);
      }
    }

    return { enabled, count: accepted.length, accepted };
  }

  /** True when `sessionId` is valid, registered, and not yet expired. */
  isEnabled(sessionId: string | undefined): boolean {
    const id = clientSessionId(sessionId);
    if (id === undefined) return false;
    const expiresAt = this.entries.get(id);
    if (expiresAt === undefined) return false;
    if (expiresAt <= this.now()) {
      this.entries.delete(id);
      return false;
    }
    return true;
  }

  /** Number of currently active (non-expired) session IDs. */
  activeCount(): number {
    this.pruneExpired(this.now());
    return this.entries.size;
  }

  /** Snapshot of all currently active (non-expired) session IDs. */
  list(): string[] {
    this.pruneExpired(this.now());
    return [...this.entries.keys()];
  }

  /** Remove every entry. */
  clear(): void {
    this.entries.clear();
  }
}
