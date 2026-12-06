/**
 * ChatMarkdown's parser. For every text it returns the nodes a new markstream parser gives for that text, without
 * parsing the settled part of a streaming answer again.
 *
 * A text is cut at the start of a line L when nothing before L can change: L is complete, more than whitespace follows
 * L's line, and, as markdown-it's block tokens say, L
 *
 * - starts a top-level block other than a list or a thematic break, after a blank line;
 * - starts an item, not the first, of a top-level list;
 * - starts a child block (not a list or a thematic break, not the first) of a top-level blockquote, after a `>` line
 *   with nothing else; or
 * - is a line of a top-level fence (not a `diff` one).
 *
 * Then the nodes of the text are the nodes before L (kept from the frame that set the cut) followed by the nodes of
 * the text from L, parsed on its own (after the fence's opening line for a cut in a fence); a list, blockquote or fence
 * cut inside is joined back into one node (`joinOpen`). That holds only when markstream treats the text from L the
 * same alone as after the part before it, so L must also pass `cutStart`, and every line scanner markstream runs over
 * the whole text before parsing (stream-markdown-parser 1.2.32 `dist/index.js`) must be in its start state at L (for
 * a line of a fence: in the state the fence's opening line alone leaves it in):
 *
 * - `isInsideOpenMarkdownFenceBeforeOffset` (17462), used by the dangling-tag strip (23073): `FenceScan`.
 * - `scanExplicitBracketMathLine` (17775), used by the open `$$` / `\[` strip (17753): `FenceScan` with math.
 * - `createLatexSplitMathScanner` (17869), used to rejoin `\n`-split LaTeX commands (23838): `LatexScan`.
 *
 * Their helpers are copied below (17288-17410). The dangling-tag strip can also start at a `<` before L, so the cut
 * waits until that `<` can no longer start it (`tagStripSettled`). Other whole-text rules have a guard: a text with
 * NUL or a `\r` outside a CRLF, or whose first non-space character is `<` (a standalone HTML document, 16733), is
 * parsed whole; so is a text whose last line may open a `:::` admonition (`admonitionTail`). Reference and footnote
 * definitions, math, containers and raw HTML are off in `chatMarkdownIt`, so no later line changes how an earlier
 * block parses. A finished text is parsed whole.
 */

import {
  getMarkdown,
  parseMarkdownToStructure,
  type BlockquoteNode,
  type CodeBlockNode,
  type ListNode,
  type MarkdownIt,
  type ParsedNode,
  type ParseOptions,
} from 'stream-markdown-parser';

import { chatCiteMarkdownIt, chatMarkdownIt } from './markstream-config';

type BlockToken = Parameters<MarkdownIt['block']['parse']>[3][number];

interface Indent {
  index: number;
  column: number;
}

function indentOf(line: string): Indent {
  let index = 0;
  let column = 0;
  while (index < line.length) {
    const ch = line[index];
    if (ch === ' ') column += 1;
    else if (ch === '\t') column += 4 - (column % 4);
    else break;
    index += 1;
  }
  return { index, column };
}

function shallowIndent(line: string): Indent | null {
  const indent = indentOf(line);
  return indent.column > 3 ? null : indent;
}

function isDigit(ch: string | undefined): boolean {
  return ch !== undefined && ch >= '0' && ch <= '9';
}

function isLetter(ch: string | undefined): boolean {
  return ch !== undefined && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'));
}

interface Fence {
  char: string;
  length: number;
  rest: string;
}

function fenceAt(line: string): Fence | null {
  const indent = shallowIndent(line);
  if (indent === null) return null;
  const char = line[indent.index];
  if (char !== '`' && char !== '~') return null;
  let end = indent.index;
  while (end < line.length && line[end] === char) end += 1;
  const length = end - indent.index;
  if (length < 3) return null;
  const rest = line.slice(end);
  if (char === '`' && rest.includes('`')) return null;
  return { char, length, rest };
}

interface ListPrefix {
  content: string;
  contentIndent: number;
}

/** A `-`, `+`, `*`, `1.` or `1)` marker (up to nine digits) after at most three columns, then a space or tab. */
function listPrefix(line: string): ListPrefix | null {
  const indent = shallowIndent(line);
  if (indent === null) return null;
  let index = indent.index;
  const first = line[index];
  if (first === '-' || first === '+' || first === '*') index += 1;
  else {
    let digits = 0;
    while (digits < 10 && isDigit(line[index + digits])) digits += 1;
    if (digits === 0 || digits > 9) return null;
    const delimiter = line[index + digits];
    if (delimiter !== '.' && delimiter !== ')') return null;
    index += digits + 1;
  }
  if (line[index] !== ' ' && line[index] !== '\t') return null;
  let column = indent.column + (index - indent.index);
  while (index < line.length && (line[index] === ' ' || line[index] === '\t')) {
    column = line[index] === ' ' ? column + 1 : column + 4 - (column % 4);
    index += 1;
  }
  return { content: line.slice(index), contentIndent: column };
}

/** The line after its `>` markers, or null when it has none. */
function unquote(line: string): string | null {
  let rest = line;
  let saw = false;
  for (;;) {
    const indent = shallowIndent(rest);
    if (indent === null || rest[indent.index] !== '>') return saw ? rest : null;
    saw = true;
    let index = indent.index + 1;
    if (rest[index] === ' ' || rest[index] === '\t') index += 1;
    rest = rest.slice(index);
  }
}

interface FenceLine extends Fence {
  inQuote: boolean;
  inList: boolean;
  listIndent: number;
}

function fenceLine(line: string): FenceLine | null {
  const direct = fenceAt(line);
  if (direct !== null) return { ...direct, inQuote: false, inList: false, listIndent: 0 };
  const quoted = unquote(line);
  const inQuote = quoted === null ? null : fenceAt(quoted);
  if (inQuote !== null) return { ...inQuote, inQuote: true, inList: false, listIndent: 0 };
  const listed = listPrefix(line);
  const inList = listed === null ? null : fenceAt(listed.content);
  return inList === null || listed === null
    ? null
    : { ...inList, inQuote: false, inList: true, listIndent: listed.contentIndent };
}

function escapedAt(line: string, index: number): boolean {
  let backslashes = 0;
  for (let cursor = index - 1; cursor >= 0 && line[cursor] === '\\'; cursor -= 1) backslashes += 1;
  return backslashes % 2 === 1;
}

function runOf(line: string, index: number, ch: string): number {
  let end = index;
  while (end < line.length && line[end] === ch) end += 1;
  return end - index;
}

function codeSpanClose(line: string, start: number, length: number): number {
  let index = start;
  while (index < line.length) {
    const next = line.indexOf('`', index);
    if (next === -1) return -1;
    const run = runOf(line, next, '`');
    if (run === length) return next;
    index = next + run;
  }
  return -1;
}

/** The list-aware fence scanner; with `math`, also open `\[` and `$$` outside fences. */
class FenceScan {
  inFence = false;
  inMath = false;
  inDollarMath = false;
  private char = '';
  private length = 0;
  private inQuote = false;
  private inList = false;
  private listIndent = 0;
  private listContentIndent: number | null = null;

  constructor(private readonly math: boolean) {}

  get idle(): boolean {
    return !this.inFence && !this.inMath && !this.inDollarMath;
  }

  get state(): string {
    return `${this.inFence} ${this.inMath} ${this.inDollarMath} ${this.char}${this.length} ${this.inQuote} ${this.inList} ${this.listIndent} ${this.listContentIndent}`;
  }

  line(line: string): void {
    const indent = indentOf(line);
    const listed = listPrefix(line);
    const filled = line.trim() !== '';
    if (this.inFence && this.inQuote && filled && unquote(line) === null) this.closeFence();
    if (this.inFence && this.inList && filled && indent.column < this.listIndent && listed === null) this.closeFence();
    if (listed !== null) this.listContentIndent = listed.contentIndent;
    else if (filled && this.listContentIndent !== null && indent.column < this.listContentIndent && !this.inFence)
      this.listContentIndent = null;
    if (this.math && (this.inMath || this.inDollarMath)) {
      this.scanMath(line);
      return;
    }
    const fence = fenceLine(line);
    if (fence === null) {
      if (this.math && !this.inFence) this.scanMath(line);
      return;
    }
    if (this.inFence) {
      if (fence.char === this.char && fence.length >= this.length && fence.rest.trim() === '') this.closeFence();
      return;
    }
    this.inFence = true;
    this.char = fence.char;
    this.length = fence.length;
    this.inQuote = fence.inQuote;
    this.inList =
      fence.inList || (this.listContentIndent !== null && !fence.inQuote && indent.column >= this.listContentIndent);
    this.listIndent = fence.listIndent !== 0 ? fence.listIndent : (this.listContentIndent ?? 0);
  }

  private closeFence(): void {
    this.inFence = false;
    this.char = '';
    this.length = 0;
    this.inQuote = false;
    this.inList = false;
    this.listIndent = 0;
  }

  private scanMath(line: string): void {
    let index = 0;
    while (index < line.length) {
      if (this.inMath || this.inDollarMath) {
        const close = this.inMath ? '\\]' : '$$';
        if (line.startsWith(close, index) && !escapedAt(line, index)) {
          this.inMath = false;
          this.inDollarMath = false;
          index += 2;
        } else index += 1;
        continue;
      }
      if (line[index] === '`' && !escapedAt(line, index)) {
        const run = runOf(line, index, '`');
        const close = codeSpanClose(line, index + run, run);
        if (close === -1) return;
        index = close + run;
        continue;
      }
      if (line.startsWith('\\[', index) && !escapedAt(line, index)) {
        this.inMath = true;
        index += 2;
        continue;
      }
      if (line.startsWith('$$', index) && !escapedAt(line, index)) {
        this.inDollarMath = true;
        index += 2;
        continue;
      }
      index += 1;
    }
  }
}

/** The scanner that decides whether a line break before `nabla`, `neq`, `not` or `nexists` sits inside math. */
class LatexScan {
  private inFence = false;
  private char = '';
  private length = 0;
  private inDollarBlock = false;
  private inBracketMath = false;
  private singleDollarOpen = false;

  get idle(): boolean {
    return !this.inFence && !this.inDollarBlock && !this.inBracketMath;
  }

  get state(): string {
    return `${this.inFence} ${this.char}${this.length} ${this.inDollarBlock} ${this.inBracketMath} ${this.singleDollarOpen}`;
  }

  /** Whether the end of the last line counts as math (checked before the line break). */
  get inMath(): boolean {
    return this.inDollarBlock || this.inBracketMath || this.singleDollarOpen;
  }

  line(line: string): void {
    const fence = fenceLine(line);
    if (fence !== null) {
      if (!this.inFence) {
        this.inFence = true;
        this.char = fence.char;
        this.length = fence.length;
      } else if (fence.char === this.char && fence.length >= this.length && fence.rest.trim() === '') {
        this.inFence = false;
        this.char = '';
        this.length = 0;
      }
      return;
    }
    if (this.inFence) return;
    let index = 0;
    while (index < line.length) {
      if (this.inDollarBlock || this.inBracketMath) {
        const close = this.inDollarBlock ? '$$' : '\\]';
        if (line.startsWith(close, index) && !escapedAt(line, index)) {
          this.inDollarBlock = false;
          this.inBracketMath = false;
          index += 2;
        } else index += 1;
        continue;
      }
      const ch = line[index];
      if (ch === '`') {
        const run = runOf(line, index, '`');
        const close = codeSpanClose(line, index + run, run);
        if (close === -1) return;
        index = close + run;
        continue;
      }
      if (ch === '\\') {
        if (line[index + 1] === '[' && !escapedAt(line, index)) this.inBracketMath = true;
        index += 2;
        continue;
      }
      if (ch === '$') {
        if (line[index + 1] === '$' && !escapedAt(line, index)) {
          this.inDollarBlock = true;
          this.singleDollarOpen = false;
          index += 2;
          continue;
        }
        if (this.singleDollarOpen) this.singleDollarOpen = false;
        else {
          const after = line[index + 1];
          if (after === undefined || (after !== ' ' && after !== '\t' && !isDigit(after))) this.singleDollarOpen = true;
        }
        index += 1;
        continue;
      }
      index += 1;
    }
  }

  lineBreak(): void {
    this.singleDollarOpen = false;
  }
}

/** The LaTeX rejoin matches a line break, not after `\`, before one of these. */
const LATEX_WORDS = ['abla', 'eq', 'ot', 'exists'] as const;

function latexWord(line: string): string | undefined {
  return LATEX_WORDS.find((word) => line.startsWith(word));
}

function firstFilled(text: string): string | undefined {
  for (const ch of text) if (ch.trim() !== '') return ch;
  return undefined;
}

function blankLine(line: string): boolean {
  for (let index = 0; index < line.length; index += 1) if (line[index] !== ' ' && line[index] !== '\t') return false;
  return true;
}

/** The line from `start` to `end` (a `\n` or the end of the text), without the `\r` of a CRLF. */
function lineAt(text: string, start: number, end: number): string {
  return text.slice(start, end > start && text[end - 1] === '\r' ? end - 1 : end);
}

/**
 * Whether the text from L, parsed on its own, sees the same streaming fix-ups at its end as the whole text: L starts
 * with a character JavaScript's `trim` keeps (`recoverStreamingTail` (23798) trims, then looks back over spaces from a
 * marker to the line start), not `<` (the standalone HTML document test, 16733), and is not a lone `[` or `(` (the
 * same fix-up walks back over a run of those lines).
 */
function cutStart(line: string): boolean {
  const first = line[0];
  if (first === undefined || first.trim() === '' || first === '<') return false;
  return line !== '[' && line !== '(';
}

/**
 * Whether a line L of a fence may start the text after a cut. That text starts with the fence's opening line, so of
 * `cutStart`'s rules only the lone `[` / `(` one still applies; L needs a character `trim` keeps.
 */
function fenceCutStart(line: string): boolean {
  return line.trim() !== '' && line !== '[' && line !== '(';
}

/** A fence opened at column 0-3 outside any list or quote. */
interface OpenFence {
  /** Line number of its opening line. */
  line: number;
  /** Its opening line and a `\n`. */
  opener: string;
  /** The scanners' state after its opening line alone. */
  state: string;
}

interface Candidate {
  /** Offset of L. */
  at: number;
  /** Line number of L. */
  line: number;
  /** Offset of the `\n` that ends L. */
  end: number;
  /** The line before L is blank. */
  afterBlank: boolean;
  /** The line before L is `>` markers and whitespace. */
  afterQuoteBlank: boolean;
  /** The fence L is a line of, when the scanners are in the state its opening line alone leaves them in. */
  fence: OpenFence | null;
}

/** The whole-text scanners, one complete line at a time, and the lines where all of them are at rest. */
class LineScan {
  /** Offset of the first line not scanned yet. */
  at = 0;
  lines = 0;
  candidates: Candidate[] = [];
  /** A LaTeX rejoin happened, or the scanner would see a line differently: no cut after this. */
  frozen = false;
  private prevBlank = false;
  private prevQuoteBlank = false;
  private latexMathAtLineEnd = false;
  private fence: OpenFence | null = null;
  private readonly fences = new FenceScan(false);
  private readonly math = new FenceScan(true);
  private readonly latex = new LatexScan();

  private get state(): string {
    return `${this.fences.state}|${this.math.state}|${this.latex.state}`;
  }

  advance(text: string): void {
    for (;;) {
      const end = text.indexOf('\n', this.at);
      if (end === -1) return;
      this.line(text, this.at, end, lineAt(text, this.at, end));
      this.at = end + 1;
      this.lines += 1;
    }
  }

  private line(text: string, at: number, end: number, line: string): void {
    // The rejoin matches `[^\\]\r?\n` + word; after a CRLF the `\r` itself is the character before.
    const word = at >= 2 && text[at - 2] !== '\\' ? latexWord(line) : undefined;
    if (word !== undefined && (this.latexMathAtLineEnd || fenceLine(line.slice(word.length)) !== null))
      this.frozen = true;
    if (!this.frozen && at > 0) {
      const after = { afterBlank: this.prevBlank, afterQuoteBlank: this.prevQuoteBlank };
      if (
        cutStart(line) &&
        (this.prevBlank || this.prevQuoteBlank || listPrefix(line) !== null) &&
        !this.fences.inFence &&
        this.math.idle &&
        this.latex.idle
      )
        this.candidates.push({ at, line: this.lines, end, ...after, fence: null });
      // From such a cut the opening line's last character stands before L's line break, so L must not start a
      // word the LaTeX rejoin reads.
      else if (
        this.fence !== null &&
        fenceCutStart(line) &&
        latexWord(line) === undefined &&
        this.state === this.fence.state
      )
        this.candidates.push({ at, line: this.lines, end, ...after, fence: this.fence });
    }
    const opens = !this.fences.inFence;
    this.fences.line(line);
    this.math.line(line);
    this.latex.line(line);
    this.latexMathAtLineEnd = this.latex.inMath;
    this.latex.lineBreak();
    this.prevBlank = blankLine(line);
    const quoted = unquote(line);
    this.prevQuoteBlank = quoted !== null && blankLine(quoted);
    if (!this.fences.inFence) this.fence = null;
    else if (opens) this.fence = fenceAt(line) === null ? null : openFence(line, this.lines);
  }
}

/** The fence `line` opens, with the state the scanners have after that line alone. */
function openFence(line: string, number: number): OpenFence {
  const fences = new FenceScan(false);
  const math = new FenceScan(true);
  const latex = new LatexScan();
  fences.line(line);
  math.line(line);
  latex.line(line);
  latex.lineBreak();
  return { line: number, opener: `${line}\n`, state: `${fences.state}|${math.state}|${latex.state}` };
}

function fenceOpenAt(lead: string, text: string, from: number, offset: number): boolean {
  const scan = new FenceScan(false);
  if (lead !== '') scan.line(lead.slice(0, -1));
  let index = from;
  while (index < offset) {
    const newline = text.indexOf('\n', index);
    const end = newline === -1 || newline >= offset ? offset : newline;
    scan.line(lineAt(text, index, end));
    if (end === offset) break;
    index = newline + 1;
  }
  return scan.inFence;
}

function tagSpace(ch: string | undefined): boolean {
  return ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r';
}

function tagNameChar(ch: string): boolean {
  return isLetter(ch) || isDigit(ch) || ch === ':' || ch === '-';
}

function tagAttrChar(ch: string): boolean {
  return isLetter(ch) || isDigit(ch) || ch === '_' || ch === '.' || ch === ':' || ch === '-';
}

/**
 * Whether `stripDanglingHtmlLikeTail`'s tag test on `tail` already says no, whatever text follows. Its answers at
 * the end of `tail` are open.
 */
function notTagPrefix(tail: string): boolean {
  if (tail.includes('>')) return true;
  const end = tail.length;
  let i = 1;
  if (i < end && tagSpace(tail[i])) return true;
  if (tail.startsWith('<!') || tail.startsWith('<?')) return true;
  if (tail[i] === '/') {
    i += 1;
    if (i < end && tagSpace(tail[i])) return true;
  }
  if (i >= end) return false;
  if (tail[i] !== '!' && !isLetter(tail[i])) return true;
  i += 1;
  while (i < end && tagNameChar(tail[i]!)) i += 1;
  while (i < end) {
    while (i < end && tagSpace(tail[i])) i += 1;
    if (i >= end) return false;
    if (tail[i] === '/') {
      i += 1;
      while (i < end && tagSpace(tail[i])) i += 1;
      return i < end;
    }
    if (!tagAttrChar(tail[i]!)) return true;
    i += 1;
    while (i < end && tagAttrChar(tail[i]!)) i += 1;
    while (i < end && tagSpace(tail[i])) i += 1;
    if (i < end && tail[i] === '=') {
      i += 1;
      while (i < end && tagSpace(tail[i])) i += 1;
      if (i >= end) return false;
      const quote = tail[i];
      if (quote === '"' || quote === "'") {
        i += 1;
        while (i < end && tail[i] !== quote) i += 1;
        if (i >= end) return false;
        i += 1;
      } else {
        while (i < end) {
          const ch = tail[i];
          if (tagSpace(ch) || ch === '<' || ch === '>' || ch === '"' || ch === "'" || ch === '`') break;
          i += 1;
        }
        if (i >= end) return false;
      }
    }
  }
  return false;
}

/** Whether the dangling-tag strip can never start at the `<` at `lt`, whatever text follows `end`. */
function tagStripSettled(lead: string, text: string, from: number, lt: number, end: number): boolean {
  if (lt > 0) {
    const prev = text[lt - 1];
    if (!tagSpace(prev) && !((prev === 'n' || prev === 'r') && text[lt - 2] === '\\')) return true;
  }
  return notTagPrefix(text.slice(lt, end)) || fenceOpenAt(lead, text, from, lt);
}

/** A line `recoverStreamingTail` (23798) can drop from the end of a text: list, quote and link markers only. */
function markerLine(line: string): boolean {
  for (const ch of line) if (ch.trim() !== '' && !isDigit(ch) && !'-*+>[().'.includes(ch)) return false;
  return true;
}

/**
 * Whether the text's last line, once `recoverStreamingTail` dropped what it drops and the LaTeX rejoin (23838) joined
 * a line to the one above, may open a `:::` admonition, which markstream drops while it streams unless a fence or an
 * HTML block opened anywhere above is still open (17682).
 */
function admonitionTail(text: string): boolean {
  let end = text.length;
  while (end > 0) {
    const start = text.lastIndexOf('\n', end - 1) + 1;
    const line = text.slice(start, end);
    if (line.trimStart().startsWith(':::')) return true;
    if (!markerLine(line) && latexWord(line) === undefined) return false;
    end = start - 1;
  }
  return false;
}

function plainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const proto: unknown = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/** Deep equality of parsed nodes (plain data); anything else counts as different. */
export function sameNode(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    for (let index = 0; index < a.length; index += 1) if (!sameNode(a[index], b[index])) return false;
    return true;
  }
  if (!plainObject(a) || !plainObject(b)) return false;
  // A node's `raw` holds its source: checked first, it ends most compares of two different nodes early.
  if (a.type !== b.type || a.raw !== b.raw) return false;
  const keys = Object.keys(a);
  if (keys.length !== Object.keys(b).length) return false;
  for (const key of keys) if (!Object.hasOwn(b, key) || !sameNode(a[key], b[key])) return false;
  return true;
}

/** markstream-react NodeRenderer keeps the node it drew at an index when these fields match. */
export function rendererKeeps(a: ParsedNode, b: ParsedNode): boolean {
  const x = a as ParsedNode & { autoClosed?: unknown; diff?: unknown };
  const y = b as ParsedNode & { autoClosed?: unknown; diff?: unknown };
  return (
    x.type === y.type &&
    x.raw === y.raw &&
    x.loading === y.loading &&
    x.autoClosed === y.autoClosed &&
    x.sourceMap?.startLine === y.sourceMap?.startLine &&
    x.sourceMap?.endLine === y.sourceMap?.endLine &&
    ((x.type !== 'code_block' && y.type !== 'code_block') || x.diff === y.diff)
  );
}

/** Whether `a` from index `i` on equals `b` from index `j` on. */
function sameFrom(a: readonly unknown[], i: number, b: readonly unknown[], j: number): boolean {
  if (a.length - i !== b.length - j) return false;
  for (let k = 0; i + k < a.length; k += 1) if (!sameNode(a[i + k], b[j + k])) return false;
  return true;
}

function isList(node: ParsedNode | undefined): node is ListNode {
  return node !== undefined && node.type === 'list';
}

/**
 * The block the cut sits inside: a top-level list or blockquote cut at one of its items or children, or a top-level
 * fence cut at one of its lines. The text from the cut is parsed after `lead` (the fence's opening line), and the
 * block's first node is joined with what came before the cut.
 */
type Open =
  | {
      kind: 'list' | 'quote';
      /** The block's node as parsed when the cut moved inside it. */
      node: ListNode | BlockquoteNode;
      /** Its items or children before the cut. */
      parts: ParsedNode[];
    }
  | {
      kind: 'fence';
      /** Line number of the fence's opening line. */
      line: number;
      /** The fence's code before the cut. */
      code: string;
    };

function isCode(node: ParsedNode | undefined): node is CodeBlockNode {
  return node !== undefined && node.type === 'code_block' && node.diff !== true && node.raw === node.code;
}

function isQuote(node: ParsedNode | undefined): node is BlockquoteNode {
  return node !== undefined && node.type === 'blockquote';
}

/** A list's items or a blockquote's children. */
function partsOf(node: ListNode | BlockquoteNode): ParsedNode[] {
  return node.type === 'list' ? node.items : node.children;
}

/**
 * The node of the whole block: `parseList` (21563) and `parseBlockquote` (21802) join their parts' `raw` with `\n`;
 * `parseFenceToken` (19146) gives a fence's lines as both `code` and `raw`.
 */
function joinOpen(open: Open, rest: ParsedNode | undefined): ParsedNode | null {
  if (open.kind === 'fence')
    return isCode(rest) ? { ...rest, code: open.code + rest.code, raw: open.code + rest.raw } : null;
  // From the joined parts: a tail block with no parts adds no line.
  if (open.node.type === 'list' && isList(rest)) {
    const items = [...open.node.items.slice(0, open.parts.length), ...rest.items];
    return { ...open.node, items, raw: items.map((item) => item.raw).join('\n') };
  }
  if (open.node.type === 'blockquote' && isQuote(rest)) {
    const children = [...open.parts, ...rest.children];
    return { ...open.node, children, raw: children.map((child) => child.raw).join('\n') };
  }
  return null;
}

function rendererOptions(): ParseOptions {
  return { postTransformNodes: (nodes) => nodes };
}

/**
 * NodeRenderer's `parseOptions` for each node list it is handed (it never parses when it is given nodes). At each
 * index NodeRenderer draws the node it kept there while `rendererKeeps` holds, and drops every kept node when
 * `postTransformNodes` changes. It updates what it keeps while it renders, so a render React then drops counts too:
 * `optionsFor` remembers every node handed at each index since the last commit and returns new options when a node
 * differs from one of them while `rendererKeeps` holds. Both methods are safe to call again or for a dropped render.
 */
export class RendererKeep {
  private options = rendererOptions();
  private handed: ParsedNode[][] = [];

  /** Call while rendering, for the nodes handed to NodeRenderer. */
  optionsFor(nodes: readonly ParsedNode[]): ParseOptions {
    if (nodes.some((node, index) => this.stale(index, node))) {
      this.options = rendererOptions();
      this.handed = [];
    }
    for (const [index, node] of nodes.entries()) {
      const seen = (this.handed[index] ??= []);
      if (!seen.some((old) => old === node || rendererKeeps(old, node))) seen.push(node);
    }
    return this.options;
  }

  /** Call after `nodes` were committed with `options`: what NodeRenderer keeps now equals `nodes`. */
  committed(nodes: readonly ParsedNode[], options: ParseOptions): void {
    if (options === this.options) this.handed = nodes.map((node) => [node]);
  }

  private stale(index: number, node: ParsedNode): boolean {
    const seen = this.handed[index];
    return seen !== undefined && seen.some((old) => old !== node && rendererKeeps(old, node) && !sameNode(old, node));
  }
}

/**
 * For a text, the nodes a new markstream parser gives for it (`parseMarkdownToStructure` with `final`). Its state only
 * speeds up the next text, so calling it again, or for a text that is never shown, changes no result.
 */
export class ChatMarkdownParser {
  private readonly md: MarkdownIt;
  private text = '';
  private final = false;
  private nodes: ParsedNode[] = [];
  private cut = 0;
  private cutLine = 0;
  private prefix: readonly ParsedNode[] = [];
  private open: Open | null = null;
  /** What the text from the cut is parsed after: the opening line of the fence the cut sits in, or nothing. */
  private lead = '';
  private scan = new LineScan();
  /** Offset up to which the text has no NUL and no `\r` outside a CRLF. */
  private clean = 0;
  private leadKnown = false;
  private unsafe = false;
  private tried = 0;
  /** Offset of the text's last `<`, or -1. */
  private lastLt = -1;

  constructor(cites: boolean, id: string) {
    const md = getMarkdown(id);
    this.md = cites ? chatCiteMarkdownIt(md) : chatMarkdownIt(md);
  }

  parse(text: string, final: boolean): ParsedNode[] {
    if (text === this.text && final === this.final) return this.nodes;
    // A slice compare runs as one memory compare; `startsWith` walks the characters.
    if (final || this.final || text.slice(0, this.text.length) !== this.text) this.reset();
    for (let at = text.indexOf('<', this.text.length); at !== -1; at = text.indexOf('<', at + 1)) this.lastLt = at;
    this.text = text;
    this.final = final;
    if (final) {
      this.nodes = this.reuse(this.fresh(text, true));
      return this.nodes;
    }
    const { nodes, settled } = this.stream(text);
    this.nodes = this.reuse(nodes);
    if (settled !== null) this.prefix = this.nodes.slice(0, settled);
    return this.nodes;
  }

  /** The nodes of `text` from a parser in its start state (new options drop markstream's caches). */
  private fresh(text: string, final: boolean): ParsedNode[] {
    return parseMarkdownToStructure(text, this.md, { final, postTransformNodes: (nodes) => nodes });
  }

  /** The previous object for each node equal to the previous one at its index. */
  private reuse(nodes: ParsedNode[]): ParsedNode[] {
    const before = this.nodes;
    for (let index = 0; index < nodes.length; index += 1) {
      const old = before[index];
      if (old !== undefined && old !== nodes[index] && sameNode(old, nodes[index])) nodes[index] = old;
    }
    return nodes;
  }

  private reset(): void {
    this.text = '';
    this.dropCut();
    this.clean = 0;
    this.leadKnown = false;
    this.unsafe = false;
    this.lastLt = -1;
  }

  /** Forgets the cut: the next streamed text is parsed whole and scanned from its start. */
  private dropCut(): void {
    this.cut = 0;
    this.cutLine = 0;
    this.prefix = [];
    this.open = null;
    this.lead = '';
    this.scan = new LineScan();
    this.tried = 0;
  }

  private checkSafe(text: string): void {
    if (text.indexOf('\0', this.clean) !== -1) {
      this.unsafe = true;
      return;
    }
    // markdown-it reads a lone `\r` as a line break; the line scanners do not.
    for (let at = text.indexOf('\r', this.clean); at !== -1; at = text.indexOf('\r', at + 1))
      if (at + 1 < text.length && text[at + 1] !== '\n') {
        this.unsafe = true;
        return;
      }
    this.clean = text.endsWith('\r') ? text.length - 1 : text.length;
    if (!this.leadKnown) {
      const first = firstFilled(text);
      this.leadKnown = first !== undefined;
      if (first === '<') this.unsafe = true;
    }
  }

  /** The nodes of a streamed text, and how many of them sit before the cut (null: the cut's nodes stay as they are). */
  private stream(text: string): { nodes: ParsedNode[]; settled: number | null } {
    if (!this.unsafe) this.checkSafe(text);
    if (this.unsafe || admonitionTail(text)) return { nodes: this.fresh(text, false), settled: null };
    this.scan.advance(text);
    const tail = this.fresh(this.lead + text.slice(this.cut), false);
    let nodes: ParsedNode[];
    if (this.open === null) nodes = this.prefix.length === 0 ? tail : [...this.prefix, ...tail];
    else {
      const joined = joinOpen(this.open, tail[0]);
      if (joined === null) {
        this.dropCut();
        return { nodes: this.fresh(text, false), settled: 0 };
      }
      nodes = [...this.prefix, joined, ...tail.slice(1)];
    }
    return { nodes, settled: this.advanceCut(text, tail, nodes) };
  }

  /**
   * Moves the cut to the newest candidate line L that the rules at the top of this file allow, once the text has more
   * than whitespace after L's line (then `recoverStreamingTail` never reaches L). Returns how many of `nodes` sit
   * before the cut.
   */
  private advanceCut(text: string, tail: readonly ParsedNode[], nodes: readonly ParsedNode[]): number {
    const settled = this.prefix.length;
    let filled = text.length;
    while (filled > 0 && text[filled - 1]!.trim() === '') filled -= 1;
    const ready = this.scan.candidates.filter((c) => c.end + 1 < filled);
    if (ready.length === 0 || ready.length === this.tried) return settled;
    this.tried = ready.length;
    const newest = ready.at(-1)!;
    const tokens: BlockToken[] = [];
    const src = (this.lead + text.slice(this.cut, newest.end + 1)).replaceAll('\r\n', '\n');
    this.md.block.parse(src, this.md, { __markstreamFinal: false }, tokens);
    const shift = this.lead === '' ? 0 : 1;
    const starts = new Map<number, BlockToken>();
    /** The first token starting on a line inside a top-level block, by line, with that block's opening token type. */
    const inner = new Map<number, { type: string; parent: string }>();
    let parent = '';
    for (const token of tokens) {
      if (!token.map || token.nesting < 0) continue;
      if (token.level === 0) {
        parent = token.type;
        if (!starts.has(token.map[0])) starts.set(token.map[0], token);
      } else if (token.level === 1 && !inner.has(token.map[0])) inner.set(token.map[0], { type: token.type, parent });
    }
    const lastLt = this.lastLt;
    for (let index = ready.length - 1; index >= 0; index -= 1) {
      const candidate = ready[index]!;
      const line = candidate.line - this.cutLine + shift;
      const kind = this.cutKind(candidate, line, shift, starts, inner);
      if (kind === null) continue;
      // A `<` before the cut was settled when that cut was set.
      if (
        lastLt >= this.cut &&
        lastLt < candidate.at &&
        !tagStripSettled(this.lead, text, this.cut, lastLt, candidate.at)
      )
        continue;
      const lead = kind === 'fence' ? candidate.fence!.opener : '';
      const after = this.fresh(lead + text.slice(candidate.at), false);
      const moved = tail.length - after.length;
      const skip = kind === 'block' ? 0 : 1;
      if (moved < 0 || !sameFrom(tail, moved + skip, after, skip)) return settled;
      const open = kind === 'block' ? null : openAt(kind, candidate, nodes[settled + moved], after[0]);
      if (open === undefined) return settled;
      this.cut = candidate.at;
      this.cutLine = candidate.line;
      this.open = open;
      this.lead = lead;
      this.scan.candidates = this.scan.candidates.filter((c) => c.at > candidate.at);
      this.tried = 0;
      return settled + moved;
    }
    return settled;
  }

  /** How a cut at the candidate on relative line `line` would split the text, or null when it may not. */
  private cutKind(
    candidate: Candidate,
    line: number,
    shift: number,
    starts: ReadonlyMap<number, BlockToken>,
    inner: ReadonlyMap<number, { type: string; parent: string }>,
  ): 'block' | 'item' | 'child' | 'fence' | null {
    const start = starts.get(line);
    if (candidate.fence !== null) {
      const inOpen = this.open?.kind === 'fence' && this.open.line === candidate.fence.line;
      const opener = inOpen ? 0 : candidate.fence.line - this.cutLine + shift;
      const fence = starts.get(opener);
      const map = fence?.map;
      if (start !== undefined || opener < 0 || fence?.type !== 'fence' || fence.info.startsWith('diff') || !map)
        return null;
      return line > map[0] && line < map[1] ? 'fence' : null;
    }
    if (start !== undefined) return candidate.afterBlank && startsBlock(start.type) ? 'block' : null;
    const child = inner.get(line);
    if (child === undefined) return null;
    if (child.parent === 'bullet_list_open' || child.parent === 'ordered_list_open') return 'item';
    return child.parent === 'blockquote_open' && candidate.afterQuoteBlank && startsBlock(child.type) ? 'child' : null;
  }
}

/** Whether a block that opens with a token of `type` after a blank line takes nothing from the block above. */
function startsBlock(type: string): boolean {
  return type !== 'bullet_list_open' && type !== 'ordered_list_open' && type !== 'hr';
}

/**
 * The open block for a cut inside `node` (the whole block as parsed now) where `first` is the block's node parsed from
 * the cut, or undefined when the two do not join back into `node`.
 */
function openAt(
  kind: 'item' | 'child' | 'fence',
  candidate: Candidate,
  node: ParsedNode | undefined,
  first: ParsedNode | undefined,
): Open | undefined {
  if (kind === 'fence') {
    if (!isCode(node) || !isCode(first) || !node.code.endsWith(first.code)) return undefined;
    const code = node.code.slice(0, node.code.length - first.code.length);
    if (!sameNode(node, { ...first, code: node.code, raw: node.raw })) return undefined;
    return { kind: 'fence', line: candidate.fence!.line, code };
  }
  let whole: ListNode | BlockquoteNode;
  let from: ListNode | BlockquoteNode;
  if (kind === 'item') {
    if (!isList(node) || !isList(first) || node.ordered !== first.ordered) return undefined;
    whole = node;
    from = first;
  } else {
    if (!isQuote(node) || !isQuote(first)) return undefined;
    whole = node;
    from = first;
  }
  const all = partsOf(whole);
  const rest = partsOf(from);
  const head = all.length - rest.length;
  if (head < 1 || !sameFrom(all, head, rest, 0)) return undefined;
  return { kind: kind === 'item' ? 'list' : 'quote', node: whole, parts: all.slice(0, head) };
}
