import styles from './RepoMap.module.css';

export interface RepoRow {
  path: string;
  text: string;
  link: { label: string; href: string };
}

/** The repository in three rows: a path, what lives there, and where to read more. Static, no script. */
export function RepoMap({ rows }: { rows: RepoRow[] }) {
  return (
    <ul className={styles.map}>
      {rows.map((row) => (
        <li key={row.path} className={styles.row}>
          <code className={styles.path}>{row.path}</code>
          <p className={styles.text}>{row.text}</p>
          <a className={styles.link} href={row.link.href}>
            {row.link.label}
          </a>
        </li>
      ))}
    </ul>
  );
}
