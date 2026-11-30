import { DocsNav } from '@/ui/DocsNav';
import { ChevronDown } from 'lucide-react';
import type { ReactNode } from 'react';

import styles from './DocsShell.module.css';
import type { OutlineItem } from './outline';

interface DocsShellProps {
  path: string;
  title: string;
  description: string;
  items: OutlineItem[];
  /** The outline island, rendered by the layout file so its island import is seen. */
  toc: ReactNode;
  children: ReactNode;
}

const chevron = <ChevronDown className={styles.chevron} size={16} strokeWidth={1.75} aria-hidden="true" />;

/**
 * The markdown copy button only swaps its icon when it has copied (it gains the class `copied`). This tells a screen
 * reader too: it watches the article's copy buttons and writes "Copied" into a polite live region.
 */
const COPY_STATUS = `(function(){var s=document.getElementById('copy-status'),a=document.querySelector('.docs-article');if(!s||!a||!window.MutationObserver)return;new MutationObserver(function(r){for(var i=0;i<r.length;i++){var b=r[i].target;if(b.classList.contains('copy')&&b.classList.contains('copied')){s.textContent='';setTimeout(function(){s.textContent='Copied'},50);return}}}).observe(a,{subtree:true,attributes:true,attributeFilter:['class']})})()`;

/**
 * The static docs frame (D0). Wide screens: the docs nav, the article and the outline side by side. Narrow screens:
 * the nav and the outline fold into two closed <details> above the article. Both copies are plain links. The nav and
 * the outline are plain boxes, not landmarks: each holds a named <nav> already.
 */
export function DocsShell({ path, title, description, items, toc, children }: DocsShellProps) {
  // A package page is known by its title, and its h1 is set in the code font like every package name.
  const packagePage = title.startsWith('@mlx-node/');
  return (
    <div className={styles.shell}>
      <div className={styles.nav}>
        <DocsNav current={path} />
      </div>
      <main id="content" className={styles.main}>
        <div className={styles.folds}>
          <details className={`${styles.fold} ${styles.menuFold}`}>
            <summary className={styles.summary}>
              Docs menu
              {chevron}
            </summary>
            <div className={styles.foldBody}>
              <DocsNav current={path} />
            </div>
          </details>
          <details className={styles.fold}>
            <summary className={styles.summary}>
              On this page
              {chevron}
            </summary>
            <ol className={styles.outline}>
              {items.map((item) => (
                <li key={item.id} data-level={item.level}>
                  <a href={`#${item.id}`}>{item.label}</a>
                </li>
              ))}
            </ol>
          </details>
        </div>
        <article className="void-md docs-article">
          <h1 data-package={packagePage || undefined}>{title}</h1>
          {description ? <p className="docs-lead">{description}</p> : null}
          {children}
        </article>
      </main>
      <div className={styles.toc}>{toc}</div>
      <p id="copy-status" className="sr-only" aria-live="polite" />
      <script dangerouslySetInnerHTML={{ __html: COPY_STATUS }} />
    </div>
  );
}
