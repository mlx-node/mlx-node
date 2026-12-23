/** The closing tags of a ChatML call. The native chat finalizer may drop a run of them that no call owns. */
export const TOOL_CALL_CLOSERS = ['</parameter>', '</function>', '</tool_call>'] as const;

/**
 * Buffers streaming text to detect and suppress model structural tags. Text
 * that cannot be part of a tag is released immediately; once a full
 * structural tag is seen, everything after it is suppressed until the stream
 * ends.
 *
 * LFM2's `<|tool_call_start|>` suppresses like every other tag, NOT only
 * until its `<|tool_call_end|>`: post-call prose, the echoed call body, and
 * later sentinel blocks are all held back, because the final parse decides
 * whether the call block was valid.
 *
 * A closing tag of a ChatML call does not suppress: it can stand in ordinary
 * text, and only what follows tells. The run (closing tags with whitespace
 * between them) is held. Other text after it releases it verbatim. A
 * structural tag after it, or the end of the stream, leaves it to the final
 * text: the native chat finalizer drops some of these runs, and other
 * families keep them all.
 *
 * What was released is therefore always a verbatim prefix of the raw model
 * output, and the terminal recovery (`finalText` minus the longest
 * suffix/prefix overlap) lands the right remainder: cleaned text on success,
 * the verbatim raw block on failure, the run when the final text kept it.
 * Releasing post-call prose, or text after a dropped run, would break that:
 * the recovery would then send the whole answer again.
 */
export class ToolCallTagBuffer {
  // Every tag starts with its only `<`: the scan looks for tags nowhere else.
  private static readonly TAGS = [
    '<tool_call>',
    '<|tool_call>',
    '<tool_call|>',
    '<|tool_response>',
    '<tool_response|>',
    '<|tool>',
    '<tool|>',
    '<|channel>',
    '<channel|>',
    '<|turn>',
    '<turn|>',
    '<|tool_call_start|>',
    '<｜DSML｜ calls>',
    // Hy4: no suffix, it differs per vocabulary (GGUF `:6124c78e`, HF `:opensource`).
    '<tool_calls:',
  ] as const;
  private static readonly HELD = [...ToolCallTagBuffer.TAGS, ...TOOL_CALL_CLOSERS] as const;

  /** Closing tags and the whitespace after them, held until something else follows. */
  private heldRun = '';
  /** The start of a tag at the end of the text so far. */
  private partialTag = '';
  /** Permanent suppression: a structural tag was seen. */
  private _terminalSuppressed = false;

  get suppressed(): boolean {
    return this._terminalSuppressed;
  }

  /**
   * Feed text in. Returns `safeText` (emit as delta), `tagFound` (a full
   * structural tag was just seen), and `cleanPrefix` (text before the tag, and
   * before the run of closing tags in front of it, when `tagFound` — may
   * contain whitespace; use `.trim()` only for emptiness checks, never for
   * emission).
   */
  push(text: string): { safeText: string; tagFound: boolean; cleanPrefix: string } {
    if (this._terminalSuppressed) {
      return { safeText: '', tagFound: false, cleanPrefix: '' };
    }
    const input = this.partialTag + text;
    this.partialTag = '';
    let released = '';
    let at = 0;
    while (at < input.length) {
      if (this.heldRun !== '') {
        const spaces = at;
        while (at < input.length && input[at]!.trim() === '') at++;
        this.heldRun += input.slice(spaces, at);
        if (at === input.length) break;
      }
      const start = at;
      if (input[at] === '<') {
        if (ToolCallTagBuffer.TAGS.some((tag) => input.startsWith(tag, at))) {
          this._terminalSuppressed = true;
          this.heldRun = '';
          return { safeText: '', tagFound: true, cleanPrefix: released };
        }
        const closer = TOOL_CALL_CLOSERS.find((tag) => input.startsWith(tag, at));
        if (closer !== undefined) {
          this.heldRun += closer;
          at += closer.length;
          continue;
        }
        const rest = input.slice(at);
        if (ToolCallTagBuffer.HELD.some((tag) => tag.startsWith(rest))) {
          this.partialTag = rest;
          break;
        }
        at++;
      }
      const next = input.indexOf('<', at);
      at = next < 0 ? input.length : next;
      released += this.heldRun + input.slice(start, at);
      this.heldRun = '';
    }
    return { safeText: released, tagFound: false, cleanPrefix: '' };
  }

  /**
   * Release a held partial tag where text ends: at stream end, or where
   * reasoning starts. A held run of closing tags stays held, with the partial
   * tag after it: the final text decides, or the text that follows the
   * reasoning.
   */
  flush(): string {
    if (this.heldRun !== '') return '';
    const out = this.partialTag;
    this.partialTag = '';
    return out;
  }
}

/**
 * Find the largest k such that `streamed.endsWith(final.slice(0, k))`.
 *
 * Returns 0 when there is no overlap (caller emits `final` whole).
 * Returns `final.length` when `final` is fully contained as a suffix of
 * `streamed` (caller emits nothing).
 *
 * Used by the terminal tool-call recovery branches: once the tag buffer
 * has suppressed, the streamed text is a verbatim prefix of the raw model
 * output, so `final.slice(overlap)` is exactly the part of the finalized
 * `finalText` that never reached the wire — cleaned post-call text on
 * success, the verbatim raw block when the call was rejected.
 */
export function longestSuffixPrefixOverlap(streamed: string, final: string): number {
  const max = Math.min(streamed.length, final.length);
  for (let k = max; k > 0; k--) {
    if (streamed.endsWith(final.slice(0, k))) return k;
  }
  return 0;
}
