import { type CSSProperties, type ReactElement, useMemo } from 'react';

import { cn } from '../../../lib/cn';
import type { ClairicSpan } from '../../../lib/system-one';
import styles from './span-highlighter.module.css';

export interface HighlightSpanEntry {
  field: string;
  color: string;
  confidence?: number;
  spans: readonly ClairicSpan[];
}

export interface SpanHighlighterProps {
  text: string;
  entries: readonly HighlightSpanEntry[];
  /** The field whose spans take the stronger tint and underline; null for none. */
  activeField: string | null;
  /** The pointer entered a span (its field) or left every span (null). */
  onHoverField?: (field: string | null) => void;
  /** A press on a span. */
  onSelectField?: (field: string) => void;
  className?: string;
}

interface TextSegment {
  key: string;
  text: string;
  hits: HighlightSpanEntry[];
  start: number;
  end: number;
}

/**
 * Code-point safe segmentation of `text` over potentially overlapping `[start, end)` spans.
 * Uses `Array.from(text)` so multi-byte characters / emoji never shift Clairic's character offsets.
 */
function buildSegments(text: string, entries: readonly HighlightSpanEntry[]): TextSegment[] {
  const chars = Array.from(text);
  const len = chars.length;
  if (len === 0) return [];

  const cuts = new Set<number>([0, len]);
  const normalized: Array<{ entry: HighlightSpanEntry; start: number; end: number }> = [];

  for (const entry of entries) {
    for (const [rawStart, rawEnd] of entry.spans) {
      const start = Math.max(0, Math.min(len, rawStart));
      const end = Math.max(start, Math.min(len, rawEnd));
      if (end <= start) continue;
      cuts.add(start);
      cuts.add(end);
      normalized.push({ entry, start, end });
    }
  }

  const sorted = [...cuts].sort((a, b) => a - b);
  const segments: TextSegment[] = [];

  for (let i = 0; i < sorted.length - 1; i += 1) {
    const start = sorted[i]!;
    const end = sorted[i + 1]!;
    if (end <= start) continue;
    const hits: HighlightSpanEntry[] = [];
    for (const span of normalized) {
      if (span.start <= start && span.end >= end) {
        if (!hits.some((h) => h.field === span.entry.field)) {
          hits.push(span.entry);
        }
      }
    }
    segments.push({
      key: `${String(start)}-${String(end)}`,
      text: chars.slice(start, end).join(''),
      hits,
      start,
      end,
    });
  }

  return segments;
}

/**
 * The request text as read-only evidence: each cited span rests at a faint tint of its field's color and flashes once
 * when it mounts. The mark where a field's first span starts lists it in `data-link-to` (space separated) for `SourceLink`.
 */
export function SpanHighlighter({
  text,
  entries,
  activeField,
  onHoverField,
  onSelectField,
  className,
}: SpanHighlighterProps): ReactElement {
  const withSpans = useMemo(() => entries.filter((e) => e.spans.length > 0), [entries]);
  const segments = useMemo(() => buildSegments(text, withSpans), [text, withSpans]);
  /** Segment key -> the fields whose first span starts there, space separated. */
  const firstOf = useMemo(() => {
    const seen = new Set<string>();
    const out = new Map<string, string>();
    for (const seg of segments) {
      const fresh = seg.hits.filter((hit) => !seen.has(hit.field)).map((hit) => hit.field);
      if (fresh.length === 0) continue;
      for (const field of fresh) seen.add(field);
      out.set(seg.key, fresh.join(' '));
    }
    return out;
  }, [segments]);

  return (
    <div className={cn(styles.root, className)}>
      {withSpans.length === 0 ? (
        <p className={styles.note}>
          <strong>No answer has a highlight.</strong> The model marks a value only when it finds the value at one place
          in the text.
        </p>
      ) : null}
      <pre className={styles.sheet} aria-label="Source text with highlighted spans">
        {segments.map((seg) => {
          if (seg.hits.length === 0) return <span key={seg.key}>{seg.text}</span>;
          const activeHit = activeField !== null ? seg.hits.find((h) => h.field === activeField) : undefined;
          const primary = activeHit ?? seg.hits[0]!;
          return (
            <mark
              key={seg.key}
              className={styles.mark}
              style={{ '--c': primary.color } as CSSProperties}
              data-active={activeHit !== undefined ? '' : undefined}
              data-link-to={firstOf.get(seg.key)}
              onPointerEnter={onHoverField === undefined ? undefined : () => onHoverField(primary.field)}
              onPointerLeave={onHoverField === undefined ? undefined : () => onHoverField(null)}
              onClick={onSelectField === undefined ? undefined : () => onSelectField(primary.field)}
            >
              {seg.text}
            </mark>
          );
        })}
      </pre>
    </div>
  );
}
