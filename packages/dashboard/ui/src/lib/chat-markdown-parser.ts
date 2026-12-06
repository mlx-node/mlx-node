/**
 * ChatMarkdown's parser. For every text it returns the nodes a new markstream parser gives for that text, without
 * parsing the settled part of a streaming answer again.
 *
 * A text is cut at the start of a line L when nothing before L can change: L is complete, comes after a blank line,
 * starts at column 0 with a character no streaming fix-up reaches back over, and starts a top-level block. Then the
 * nodes of the text are the nodes before L (kept from the frame that set the cut) followed by the nodes of the text
 * from L, parsed on its own. That holds only when markstream treats the text from L the same alone as after the part
 * before it, so the cut also needs every line scanner markstream runs over the whole text before parsing
 * (stream-markdown-parser 1.2.32 `dist/index.js`) to be in its start state at L:
 *
 * - `isInsideOpenMarkdownFenceBeforeOffset` (17462), used by the dangling-tag strip (23073): `FenceScan`.
 * - `scanExplicitBracketMathLine` (17775), used by the open `$$` / `\[` strip (17753): `FenceScan` with math.
 * - `createLatexSplitMathScanner` (17869), used to rejoin `\n`-split LaTeX commands (23838): `LatexScan`.
 *
 * Their helpers are copied below (17288-17410). The dangling-tag strip can also start at a `<` before L, so the cut
 * waits until that `<` can no longer start it (`tagStripSettled`). Other whole-text rules have a guard: a text with
 * `\r` or NUL, or whose first non-space character is `<` (a standalone HTML document, 16733), is parsed whole; so is
 * a text whose last line is a `:::` admonition opener (17682). Reference and footnote definitions, math, containers and raw HTML
 * are off in `chatMarkdownIt`, so no later line changes how an earlier block parses. A finished text is parsed whole.
 */

import {
  getMarkdown,
  parseMarkdownToStructure,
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

/** A first character that no streaming fix-up of the text's last line reaches back over. */
function quietStart(ch: string | undefined): boolean {
  if (ch === undefined) return false;
  if (isLetter(ch)) return true;
  if (ch === '#' || ch === '`' || ch === '_' || ch === '!' || ch === '"' || ch === "'" || ch === '|' || ch === '@')
    return true;
  return ch.charCodeAt(0) >= 0x80 && ch.trim() !== '';
}

function firstFilled(text: string): string | undefined {
  for (const ch of text) if (ch.trim() !== '') return ch;
  return undefined;
}

function blankLine(line: string): boolean {
  for (let index = 0; index < line.length; index += 1) if (line[index] !== ' ' && line[index] !== '\t') return false;
  return true;
}

interface Candidate {
  /** Offset of L. */
  at: number;
  /** Line number of L. */
  line: number;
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
  private latexMathAtLineEnd = false;
  private readonly fences = new FenceScan(false);
  private readonly math = new FenceScan(true);
  private readonly latex = new LatexScan();

  advance(text: string): void {
    for (;;) {
      const end = text.indexOf('\n', this.at);
      if (end === -1) return;
      this.line(text, this.at, text.slice(this.at, end));
      this.at = end + 1;
      this.lines += 1;
    }
  }

  private line(text: string, at: number, line: string): void {
    const word = at >= 2 && text[at - 2] !== '\\' ? latexWord(line) : undefined;
    if (word !== undefined && (this.latexMathAtLineEnd || fenceLine(line.slice(word.length)) !== null))
      this.frozen = true;
    if (
      !this.frozen &&
      at > 0 &&
      this.prevBlank &&
      quietStart(line[0]) &&
      !this.fences.inFence &&
      this.math.idle &&
      this.latex.idle
    )
      this.candidates.push({ at, line: this.lines });
    this.fences.line(line);
    this.math.line(line);
    this.latex.line(line);
    this.latexMathAtLineEnd = this.latex.inMath;
    this.latex.lineBreak();
    this.prevBlank = blankLine(line);
  }
}

function fenceOpenAt(text: string, from: number, offset: number): boolean {
  const scan = new FenceScan(false);
  let index = from;
  while (index < offset) {
    const newline = text.indexOf('\n', index);
    const end = newline === -1 || newline >= offset ? offset : newline;
    scan.line(text.slice(index, end));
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
function tagStripSettled(text: string, from: number, lt: number, end: number): boolean {
  if (lt > 0) {
    const prev = text[lt - 1];
    if (!tagSpace(prev) && !((prev === 'n' || prev === 'r') && text[lt - 2] === '\\')) return true;
  }
  return notTagPrefix(text.slice(lt, end)) || fenceOpenAt(text, from, lt);
}

/** Whether the last line with text opens a `:::` admonition (markstream drops it while it streams). */
function admonitionTail(text: string): boolean {
  let end = text.length;
  while (end > 0) {
    const start = text.lastIndexOf('\n', end - 1) + 1;
    const line = text.slice(start, end);
    if (!blankLine(line)) return line.trimStart().startsWith(':::');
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

export interface ChatParse {
  nodes: ParsedNode[];
  /**
   * NodeRenderer's `parseOptions` (it never parses when it is given nodes). NodeRenderer draws the node it kept at an
   * index while `rendererKeeps` holds, and drops every kept node when `postTransformNodes` changes; a node can change
   * while `rendererKeeps` still holds, and then this is a new object.
   */
  rendererOptions: ParseOptions;
}

function rendererOptions(): ParseOptions {
  return { postTransformNodes: (nodes) => nodes };
}

export class ChatMarkdownParser {
  private readonly md: MarkdownIt;
  private text = '';
  private final = false;
  private result: ChatParse = { nodes: [], rendererOptions: rendererOptions() };
  private cut = 0;
  private cutLine = 0;
  private prefix: readonly ParsedNode[] = [];
  private scan = new LineScan();
  /** Offset up to which the text has no `\r` or NUL. */
  private clean = 0;
  private leadKnown = false;
  private unsafe = false;
  private tried = 0;

  constructor(cites: boolean, id: string) {
    const md = getMarkdown(id);
    this.md = cites ? chatCiteMarkdownIt(md) : chatMarkdownIt(md);
  }

  parse(text: string, final: boolean): ChatParse {
    if (text === this.text && final === this.final) return this.result;
    if (final || this.final || !text.startsWith(this.text)) this.reset();
    this.text = text;
    this.final = final;
    if (final) {
      this.result = this.keep(this.fresh(text, true));
      return this.result;
    }
    const { nodes, settled } = this.stream(text);
    this.result = this.keep(nodes);
    this.prefix = this.result.nodes.slice(0, settled);
    return this.result;
  }

  /** The nodes of `text` from a parser in its start state (new options drop markstream's caches). */
  private fresh(text: string, final: boolean): ParsedNode[] {
    return parseMarkdownToStructure(text, this.md, { final, postTransformNodes: (nodes) => nodes });
  }

  private reset(): void {
    this.cut = 0;
    this.cutLine = 0;
    this.prefix = [];
    this.scan = new LineScan();
    this.clean = 0;
    this.leadKnown = false;
    this.unsafe = false;
    this.tried = 0;
  }

  /** The nodes of a streamed text, and how many of them sit before the cut. */
  private stream(text: string): { nodes: ParsedNode[]; settled: number } {
    if (!this.unsafe) {
      if (text.indexOf('\r', this.clean) !== -1 || text.indexOf('\0', this.clean) !== -1) this.unsafe = true;
      this.clean = text.length;
      if (!this.leadKnown) {
        const first = firstFilled(text);
        this.leadKnown = first !== undefined;
        if (first === '<') this.unsafe = true;
      }
    }
    if (this.unsafe || admonitionTail(text)) return { nodes: this.fresh(text, false), settled: this.prefix.length };
    this.scan.advance(text);
    const tail = this.fresh(text.slice(this.cut), false);
    const nodes = this.prefix.length === 0 ? tail : [...this.prefix, ...tail];
    return { nodes, settled: this.prefix.length + this.advanceCut(text, tail) };
  }

  /**
   * Moves the cut to the newest candidate line that starts a top-level block; returns how many tail nodes now sit
   * before the cut, or 0 when the cut stays.
   */
  private advanceCut(text: string, tail: readonly ParsedNode[]): number {
    const candidates = this.scan.candidates.filter((c) => c.at > this.cut);
    if (candidates.length === 0 || candidates.length === this.tried) return 0;
    this.tried = candidates.length;
    const newest = candidates.at(-1)!;
    const blockEnd = text.indexOf('\n', newest.at) + 1;
    const tokens: BlockToken[] = [];
    this.md.block.parse(text.slice(this.cut, blockEnd), this.md, { __markstreamFinal: false }, tokens);
    const starts = new Set<number>();
    for (const token of tokens) if (token.level === 0 && token.nesting >= 0 && token.map) starts.add(token.map[0]);
    const lastLt = text.lastIndexOf('<');
    for (let index = candidates.length - 1; index >= 0; index -= 1) {
      const candidate = candidates[index]!;
      if (!starts.has(candidate.line - this.cutLine)) continue;
      // A `<` before the cut was settled when that cut was set.
      if (lastLt >= this.cut && lastLt < candidate.at && !tagStripSettled(text, this.cut, lastLt, candidate.at))
        continue;
      const after = this.fresh(text.slice(candidate.at), false);
      const moved = tail.length - after.length;
      if (moved < 0) return 0;
      for (let i = 0; i < after.length; i += 1) if (!sameNode(tail[moved + i], after[i])) return 0;
      this.cut = candidate.at;
      this.cutLine = candidate.line;
      this.scan.candidates = this.scan.candidates.filter((c) => c.at > candidate.at);
      this.tried = 0;
      return moved;
    }
    return 0;
  }

  /** Gives unchanged nodes their previous objects, so the renderer skips them. */
  private keep(nodes: readonly ParsedNode[]): ChatParse {
    const before = this.result.nodes;
    let stale = false;
    const out = nodes.map((node, index) => {
      const old = before[index];
      if (old === undefined || old === node) return node;
      if (sameNode(old, node)) return old;
      if (rendererKeeps(old, node)) stale = true;
      return node;
    });
    return { nodes: out, rendererOptions: stale ? rendererOptions() : this.result.rendererOptions };
  }
}
