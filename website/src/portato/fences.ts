// The fenced code blocks of a recorded answer, read as the app's Markdown renderer reads them. Shared by the
// code-tokens build plugin (which colors each block) and the mocks (which pick a block to draw), so both see the same
// text and the static highlighter finds every block by its key.

export interface Fence {
  /** The info text after the fence marks, trimmed. */
  info: string;
  /** The lines between the fences joined by line feeds: what the app's Markdown node passes to its code panel. */
  code: string;
}

function isFenceChar(ch: string | undefined): ch is '`' | '~' {
  return ch === '`' || ch === '~';
}

/** Leading spaces, at most 3 for a fence. */
function indentOf(line: string): number {
  let n = 0;
  while (line[n] === ' ') n += 1;
  return n;
}

/** The run of one fence char at `at`, or null under 3. */
function fenceRun(line: string, at: number): { ch: '`' | '~'; length: number } | null {
  const ch = line[at];
  if (!isFenceChar(ch)) return null;
  let end = at;
  while (line[end] === ch) end += 1;
  return end - at >= 3 ? { ch, length: end - at } : null;
}

function onlySpaces(text: string): boolean {
  for (const ch of text) if (ch !== ' ' && ch !== '\t') return false;
  return true;
}

/**
 * The fenced code blocks of a Markdown text, by CommonMark's fence rules: an opening run of 3 or more backticks or
 * tildes indented at most 3 spaces, closed by a run of the same char at least as long with nothing after it. A
 * block left open runs to the end of the text. Content lines lose up to the opening fence's indent.
 */
export function fencedBlocks(markdown: string): Fence[] {
  const lines = markdown.split('\n');
  const out: Fence[] = [];
  let open: { ch: '`' | '~'; length: number; indent: number; info: string; body: string[] } | null = null;
  for (const raw of lines) {
    const line = raw.endsWith('\r') ? raw.slice(0, -1) : raw;
    const indent = indentOf(line);
    if (open === null) {
      if (indent > 3) continue;
      const run = fenceRun(line, indent);
      if (run === null) continue;
      const info = line.slice(indent + run.length).trim();
      // A backtick fence's info text holds no backtick.
      if (run.ch === '`' && info.includes('`')) continue;
      open = { ...run, indent, info, body: [] };
      continue;
    }
    if (indent <= 3) {
      const run = fenceRun(line, indent);
      if (run !== null && run.ch === open.ch && run.length >= open.length) {
        if (onlySpaces(line.slice(indent + run.length))) {
          out.push({ info: open.info, code: open.body.join('\n') });
          open = null;
          continue;
        }
      }
    }
    open.body.push(line.slice(Math.min(indent, open.indent)));
  }
  if (open !== null) out.push({ info: open.info, code: open.body.join('\n') });
  return out;
}

/** The key the static highlighter looks a block up by. */
export function tokenKey(grammar: string, code: string): string {
  return `${grammar}\u0000${code}`;
}
