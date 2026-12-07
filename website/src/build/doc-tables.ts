// Runs after voidMarkdown(). Three changes to every table of a docs page:
// 1. `<!-- caption: Text -->` right before a table becomes that table's <caption> (J9). A marker that is not followed by
//    a table fails the build, so a typo never ships as a silent comment.
// 2. Each body cell gets data-label with its column's head text, so style.css can stack the rows on a phone with a
//    label on every value (J4). MeasureBars tables (class="measure") have their own phone layout and are left alone.
// 3. A hyphenated word in a table (outside code) is wrapped in <span class="nobr">, so a name like Qwen3.8-Flash-Next
//    never splits at a hyphen; the line breaks at spaces only. Code stays on one line (style.css), except code with
//    ", " in it: it gets data-wrap and one nobr span per argument, so a long call breaks only after a comma.
// And one change to every heading: its `#` anchor leaves the tab order. The anchor is aria-hidden, so a keyboard stop
// on it would be a stop with no name; every heading is reachable from the outline.
// And inline code with the punctuation right after it goes in one <span class="code-glue">: the code is an inline
// block (style.css), and a line could otherwise start with its comma.

const MARKER = '<!-- caption:';
const MARKER_END = '-->';
const HTML_KEY = '__html: ';

function isSpace(ch: string): boolean {
  return ch === ' ' || ch === '\n' || ch === '\t' || ch === '\r';
}

function escapeText(text: string): string {
  let out = '';
  for (const ch of text) {
    if (ch === '&') out += '&amp;';
    else if (ch === '<') out += '&lt;';
    else if (ch === '>') out += '&gt;';
    else if (ch === '"') out += '&quot;';
    else out += ch;
  }
  return out;
}

/** The text of an HTML fragment: everything outside tags. Entities stay escaped, so it is safe in an attribute. */
function textOf(fragment: string): string {
  let out = '';
  let inTag = false;
  for (const ch of fragment) {
    if (ch === '<') inTag = true;
    else if (ch === '>') inTag = false;
    else if (!inTag) out += ch;
  }
  return out.trim();
}

/** True when `html` has the tag `name` opening at `at` (`<td>` or `<td `, never `<tdx`). */
function opensTag(html: string, at: number, name: string): boolean {
  if (!html.startsWith(`<${name}`, at)) return false;
  const next = html[at + name.length + 1];
  return next === '>' || next === ' ';
}

function captionMarkers(html: string, where: string): string {
  let out = '';
  let from = 0;
  while (true) {
    const start = html.indexOf(MARKER, from);
    if (start < 0) return out + html.slice(from);
    const end = html.indexOf(MARKER_END, start);
    if (end < 0) throw new Error(`${where}: caption marker without "-->"`);
    const caption = html.slice(start + MARKER.length, end).trim();
    if (!caption) throw new Error(`${where}: empty caption marker`);
    let next = end + MARKER_END.length;
    while (next < html.length && isSpace(html[next])) next++;
    if (!opensTag(html, next, 'table')) {
      throw new Error(`${where}: caption marker "${caption}" is not followed by a table`);
    }
    const openEnd = html.indexOf('>', next);
    const tableEnd = html.indexOf('</table>', next);
    if (html.slice(openEnd, tableEnd).includes('<caption')) {
      throw new Error(`${where}: table "${caption}" has a caption already`);
    }
    out += html.slice(from, start) + html.slice(next, openEnd + 1) + `<caption>${escapeText(caption)}</caption>`;
    from = openEnd + 1;
  }
}

function headLabels(head: string): string[] {
  const labels: string[] = [];
  let at = 0;
  while (true) {
    const open = head.indexOf('<th', at);
    if (open < 0) return labels;
    if (!opensTag(head, open, 'th')) {
      at = open + 3;
      continue;
    }
    const contentStart = head.indexOf('>', open) + 1;
    const close = head.indexOf('</th>', contentStart);
    labels.push(textOf(head.slice(contentStart, close)));
    at = close + 5;
  }
}

function labelRows(body: string, labels: string[]): string {
  let out = '';
  let at = 0;
  let column = 0;
  while (true) {
    const rowOpen = body.indexOf('<tr', at);
    const cell = body.indexOf('<td', at);
    if (cell < 0) return out + body.slice(at);
    if (rowOpen >= 0 && rowOpen < cell) {
      out += body.slice(at, rowOpen + 3);
      at = rowOpen + 3;
      column = 0;
      continue;
    }
    if (!opensTag(body, cell, 'td')) {
      out += body.slice(at, cell + 3);
      at = cell + 3;
      continue;
    }
    const label = labels[column] ?? '';
    out += body.slice(at, cell + 3) + ` data-label="${label}"`;
    at = cell + 3;
    column++;
  }
}

/** A hyphenated word longer than this is a path or a sentence fragment, not a name: it may still break. */
const NOBR_MAX = 32;

function nobrWords(text: string): string {
  let out = '';
  let word = '';
  const flush = () => {
    out += word.includes('-') && word.length <= NOBR_MAX ? `<span class="nobr">${word}</span>` : word;
    word = '';
  };
  for (const ch of text) {
    if (isSpace(ch)) {
      flush();
      out += ch;
    } else word += ch;
  }
  flush();
  return out;
}

const ARG_BREAK = ', ';

/** Plain code text (no tags) with ", " in it: one nobr span per piece, so it breaks only after a comma. */
function argPieces(text: string): string {
  return `<span class="nobr">${text.split(ARG_BREAK).join(`,</span> <span class="nobr">`)}</span>`;
}

/** Wraps the hyphenated words of a table's text in nobr spans. Tags are copied as they are; code is left alone. */
function nobrTable(table: string): string {
  let out = '';
  let at = 0;
  let code = 0;
  while (at < table.length) {
    if (table[at] === '<') {
      const end = table.indexOf('>', at) + 1;
      const tag = table.slice(at, end);
      if (opensTag(tag, 0, 'code')) {
        code++;
        const close = table.indexOf('</code>', end);
        const text = table.slice(end, close);
        if (code === 1 && close > 0 && !text.includes('<') && text.includes(ARG_BREAK)) {
          out += `<code data-wrap${tag.slice(5)}${argPieces(text)}`;
          at = close;
          continue;
        }
      } else if (tag.startsWith('</code>')) code--;
      out += tag;
      at = end;
      continue;
    }
    const next = table.indexOf('<', at);
    const stop = next < 0 ? table.length : next;
    const text = table.slice(at, stop);
    out += code > 0 ? text : nobrWords(text);
    at = stop;
  }
  return out;
}

const ANCHOR = '<a class="header-anchor" ';

function anchorsOutOfTabOrder(html: string): string {
  return html.split(ANCHOR).join(`${ANCHOR}tabindex="-1" `);
}

function cellLabels(html: string): string {
  let out = '';
  let from = 0;
  while (true) {
    const open = html.indexOf('<table', from);
    if (open < 0) return out + html.slice(from);
    if (!opensTag(html, open, 'table')) {
      out += html.slice(from, open + 6);
      from = open + 6;
      continue;
    }
    const openEnd = html.indexOf('>', open);
    const close = html.indexOf('</table>', open);
    const tag = html.slice(open, openEnd + 1);
    const table = html.slice(openEnd + 1, close);
    const headStart = table.indexOf('<thead>');
    const headEnd = table.indexOf('</thead>');
    if (tag.includes('measure') || headStart < 0 || headEnd < 0) {
      out += html.slice(from, close);
      from = close;
      continue;
    }
    const labels = headLabels(table.slice(headStart, headEnd));
    out += html.slice(from, openEnd + 1) + nobrTable(table.slice(0, headEnd) + labelRows(table.slice(headEnd), labels));
    from = close;
  }
}

const GLUED = ',.:;)!?';
const CODE_CLOSE = '</code>';

/** A code block ends in `</code></pre>`, so only inline code is followed by punctuation. */
function glueCodePunctuation(html: string): string {
  let out = '';
  let from = 0;
  while (true) {
    const close = html.indexOf(CODE_CLOSE, from);
    if (close < 0) return out + html.slice(from);
    const after = close + CODE_CLOSE.length;
    let end = after;
    while (end < html.length && GLUED.includes(html[end])) end++;
    const open = html.lastIndexOf('<code', close);
    if (end === after || open < from || !opensTag(html, open, 'code')) {
      out += html.slice(from, after);
      from = after;
      continue;
    }
    out += `${html.slice(from, open)}<span class="code-glue">${html.slice(open, end)}</span>`;
    from = end;
  }
}

export function applyDocTables(html: string, where: string): string {
  return glueCodePunctuation(anchorsOutOfTabOrder(cellLabels(captionMarkers(html, where))));
}

/** The end of the JSON string literal that starts at `quote` (the index of its opening quote). */
function literalEnd(code: string, quote: number): number {
  for (let i = quote + 1; i < code.length; i++) {
    if (code[i] === '\\') i++;
    else if (code[i] === '"') return i;
  }
  throw new Error('unterminated string literal');
}

/** Rewrites the HTML of each `__html: "..."` literal in a compiled markdown module. */
export function transformDocModule(code: string, where: string): string {
  let out = '';
  let from = 0;
  while (true) {
    const key = code.indexOf(HTML_KEY, from);
    if (key < 0) return out + code.slice(from);
    const quote = key + HTML_KEY.length;
    if (code[quote] !== '"') {
      out += code.slice(from, quote);
      from = quote;
      continue;
    }
    const end = literalEnd(code, quote);
    const html = JSON.parse(code.slice(quote, end + 1)) as string;
    const next = applyDocTables(html, where);
    out += code.slice(from, quote) + (next === html ? code.slice(quote, end + 1) : JSON.stringify(next));
    from = end + 1;
  }
}

export function docTables() {
  return {
    name: 'doc-tables',
    enforce: 'post' as const,
    transform(code: string, id: string) {
      if (!id.endsWith('.md')) return null;
      const out = transformDocModule(code, id);
      return out === code ? null : { code: out, map: null };
    },
  };
}
