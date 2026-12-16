import { Fragment, type ReactNode } from 'react';

import styles from './phone.module.css';

/** The text with its `**bold**` and `code` drawn. */
function inline(text: string): ReactNode {
  const out: ReactNode[] = [];
  let plain = '';
  let at = 0;
  const flush = (): void => {
    if (plain !== '') out.push(<Fragment key={out.length}>{plain}</Fragment>);
    plain = '';
  };
  while (at < text.length) {
    const mark = text.startsWith('**', at) ? '**' : text[at] === '`' ? '`' : null;
    const end = mark === null ? -1 : text.indexOf(mark, at + mark.length);
    if (mark === null || end < 0) {
      plain += text[at];
      at += 1;
      continue;
    }
    flush();
    const inner = text.slice(at + mark.length, end);
    out.push(mark === '**' ? <strong key={out.length}>{inner}</strong> : <code key={out.length}>{inner}</code>);
    at = end + mark.length;
  }
  flush();
  return out;
}

function cells(line: string): string[] {
  return line
    .split('|')
    .slice(1, -1)
    .map((cell) => cell.trim());
}

type Block =
  | { kind: 'text'; text: string }
  | { kind: 'list'; ordered: boolean; items: { text: string; inner: string[] }[] }
  | { kind: 'table'; head: string[]; end: boolean[]; rows: string[][] };

/** "1. " or "- " at the start of a line: the length of the mark, or 0. */
function bullet(line: string): { length: number; ordered: boolean } {
  if (line.startsWith('- ')) return { length: 2, ordered: false };
  const dot = line.indexOf('. ');
  if (dot < 1 || dot > 2) return { length: 0, ordered: false };
  for (const ch of line.slice(0, dot)) if (ch < '0' || ch > '9') return { length: 0, ordered: false };
  return { length: dot + 2, ordered: true };
}

function parse(source: string): Block[] {
  const blocks: Block[] = [];
  const lines = source.trim().split('\n');
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i] ?? '';
    if (line.trim() === '') continue;
    if (line.startsWith('|')) {
      const head = cells(line);
      const end = cells(lines[i + 1] ?? '').map((cell) => cell.endsWith(':'));
      const rows: string[][] = [];
      for (i += 2; (lines[i] ?? '').startsWith('|'); i += 1) rows.push(cells(lines[i] ?? ''));
      i -= 1;
      blocks.push({ kind: 'table', head, end, rows });
      continue;
    }
    const mark = bullet(line);
    if (mark.length > 0) {
      const last = blocks[blocks.length - 1];
      const item = { text: line.slice(mark.length), inner: [] };
      if (last?.kind === 'list' && last.ordered === mark.ordered) last.items.push(item);
      else blocks.push({ kind: 'list', ordered: mark.ordered, items: [item] });
      continue;
    }
    if (line.startsWith('  - ')) {
      const last = blocks[blocks.length - 1];
      if (last?.kind === 'list') last.items[last.items.length - 1]?.inner.push(line.slice(4));
      continue;
    }
    blocks.push({ kind: 'text', text: line });
  }
  return blocks;
}

/** A recorded or example answer in the phone app's own text, list and table styles (apps/ios/Portato/Markdown). */
export function Answer({ text }: { text: string }) {
  return parse(text).map((block, index) => {
    if (block.kind === 'text')
      return (
        <p key={index} className={styles.text}>
          {inline(block.text)}
        </p>
      );
    if (block.kind === 'list') {
      const List = block.ordered ? 'ol' : 'ul';
      return (
        <List key={index} className={styles.list}>
          {block.items.map((item) => (
            <li key={item.text}>
              {inline(item.text)}
              {item.inner.length === 0 ? null : (
                <ul>
                  {item.inner.map((line) => (
                    <li key={line}>{inline(line)}</li>
                  ))}
                </ul>
              )}
            </li>
          ))}
        </List>
      );
    }
    return (
      <table key={index} className={styles.table}>
        <thead>
          <tr>
            {block.head.map((cell, column) => (
              <th key={cell} data-end={block.end[column] === true ? '' : undefined}>
                {cell}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {block.rows.map((row) => (
            <tr key={row[0]}>
              {row.map((cell, column) => (
                <td key={block.head[column]} data-end={block.end[column] === true ? '' : undefined}>
                  {inline(cell)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    );
  });
}
