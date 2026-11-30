import type { ReactNode } from 'react';

import styles from './FactTable.module.css';

export interface FactColumn {
  key: string;
  label: string;
  /** Right-aligned, tabular figures. */
  numeric?: boolean;
  /** Keeps short values on one line while the rows are a table. Stacked rows wrap as usual. */
  nowrap?: boolean;
}

interface FactTableProps {
  caption: string;
  columns: FactColumn[];
  /** One record per row, keyed by column. The first column heads the row. */
  rows: Record<string, ReactNode>[];
}

/**
 * A hyphenated word in a text cell stays on one line (a nowrap span), so a name like Qwen3.8-Flash-Next never splits
 * at its hyphen while the column has room; the line breaks at spaces. Other values pass as they are.
 */
function keepWords(value: ReactNode): ReactNode {
  if (typeof value !== 'string' || !value.includes('-')) return value;
  return value.split(' ').map((word, index) => (
    <span key={index}>
      {index > 0 ? ' ' : null}
      {word.includes('-') ? <span className={styles.word}>{word}</span> : word}
    </span>
  ));
}

/**
 * A small semantic table in a bordered card. Below 620 px of card width each row stacks: the first cell as a heading line, then the
 * other cells as "label: value" lines, so no table scrolls the page.
 */
export function FactTable({ caption, columns, rows }: FactTableProps) {
  const [head, ...rest] = columns;
  return (
    <div className={styles.card}>
      <table className={styles.table}>
        <caption className={styles.caption}>{caption}</caption>
        <thead>
          <tr>
            {columns.map((column) => (
              <th
                key={column.key}
                scope="col"
                data-numeric={column.numeric || undefined}
                data-nowrap={column.nowrap || undefined}
              >
                {column.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index}>
              <th scope="row">{keepWords(row[head.key])}</th>
              {rest.map((column) => (
                <td
                  key={column.key}
                  data-label={column.label}
                  data-numeric={column.numeric || undefined}
                  data-nowrap={column.nowrap || undefined}
                >
                  {keepWords(row[column.key])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
