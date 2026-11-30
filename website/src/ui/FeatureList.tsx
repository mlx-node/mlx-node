import styles from './FeatureList.module.css';

export interface Feature {
  term: string;
  href: string;
  detail: string;
}

/** Linked facts in one bordered group with hairlines: three columns wide, one on phones. No icons, no cards. */
export function FeatureList({ title, items }: { title: string; items: Feature[] }) {
  return (
    <div className={styles.root}>
      <h3 className={styles.title}>{title}</h3>
      <dl className={styles.list}>
        {items.map((item) => (
          <div key={item.term} className={styles.item}>
            <dt className={styles.term}>
              <a href={item.href}>{item.term}</a>
            </dt>
            <dd className={styles.detail}>{item.detail}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
