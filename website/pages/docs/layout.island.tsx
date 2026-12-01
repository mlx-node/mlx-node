import { useFrontmatter } from '@void/md';
import pages from '@void/md/pages';
import type { ReactNode } from 'react';

import { routeFor } from '../../src/data/routes';
import { DocsShell } from '../../src/sections/docs/DocsShell';
import { outlineItems } from '../../src/sections/docs/outline';
import Toc from '../../src/sections/docs/Toc' with { island: 'visible' };
import SiteBottom from '../../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../../src/sections/SiteTop' with { island: 'load' };

/**
 * The docs layout (D0). Static HTML around the markdown body; the header, the outline and the theme switch are the only
 * islands. The page is found in the build-time page list by its frontmatter title (titles are unique), which gives its
 * path and its headings.
 */
export default function DocsLayout({ children }: { children: ReactNode }) {
  const fm = useFrontmatter();
  const title = typeof fm.title === 'string' ? fm.title : '';
  const description = typeof fm.description === 'string' ? fm.description : '';
  const page = pages.find((entry) => entry.title === title);
  if (!page) throw new Error(`No markdown page has the title "${title}"`);
  const route = routeFor(page.path);
  const items = outlineItems(page.headings);

  return (
    <>
      <SiteTop current={route.section} wide />
      <DocsShell path={page.path} title={title} description={description} items={items} toc={<Toc items={items} />}>
        {children}
      </DocsShell>
      <SiteBottom variant="minimal" wide />
    </>
  );
}
