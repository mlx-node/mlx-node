import { type CSSProperties, type ReactElement, useCallback } from 'react';
import { useSearchParams } from 'react-router-dom';

import { Tabs, TabsContent, TabsList, TabsTrigger } from '../components/arc/tabs/tabs';
import { SETTINGS } from '../lib/settings-strings';
import { Page, PageHeader } from '../shell/page';
import { stockTypeProperties } from '../theme/fonts';
import { AppearanceTab } from './settings/appearance';
import { CodingTab } from './settings/coding';
import { DataTab } from './settings/data';
import { LicensesTab } from './settings/licenses';
import styles from './settings/settings.module.css';

type Section = 'appearance' | 'coding' | 'data' | 'licenses';

const SECTIONS: ReadonlyArray<{ value: Section; label: string }> = [
  { value: 'appearance', label: SETTINGS.tabs.appearance },
  { value: 'coding', label: SETTINGS.tabs.coding },
  { value: 'data', label: SETTINGS.tabs.data },
  { value: 'licenses', label: SETTINGS.tabs.licenses },
];

const ZONE_STYLE = stockTypeProperties() as CSSProperties;

function isSection(value: string): value is Section {
  return value === 'appearance' || value === 'coding' || value === 'data' || value === 'licenses';
}

function SectionBody({ section }: { section: Section }): ReactElement {
  switch (section) {
    case 'appearance':
      return <AppearanceTab />;
    case 'coding':
      return <CodingTab />;
    case 'data':
      return <DataTab />;
    case 'licenses':
      return <LicensesTab />;
  }
}

/** `/settings`: Appearance (no `?section=`), Coding, Data and Licenses. Every setting applies at once. */
export default function Settings(): ReactElement {
  const [params, setSearch] = useSearchParams();
  const raw = params.get('section');
  const section: Section = raw !== null && isSection(raw) ? raw : 'appearance';
  const open = useCallback(
    (value: string) => {
      if (!isSection(value)) return;
      setSearch(
        (current) => {
          const next = new URLSearchParams(current);
          if (value === 'appearance') next.delete('section');
          else next.set('section', value);
          return next;
        },
        { replace: true },
      );
    },
    [setSearch],
  );
  return (
    <div className={styles.zone} style={ZONE_STYLE}>
      <Page width="reading">
        <PageHeader title={SETTINGS.title} />
        <Tabs value={section} onValueChange={open}>
          <TabsList aria-label={SETTINGS.tabs.label}>
            {SECTIONS.map((item) => (
              <TabsTrigger key={item.value} value={item.value}>
                {item.label}
              </TabsTrigger>
            ))}
          </TabsList>
          {SECTIONS.map((item) => (
            <TabsContent key={item.value} value={item.value}>
              {item.value === section ? <SectionBody section={section} /> : null}
            </TabsContent>
          ))}
        </Tabs>
      </Page>
    </div>
  );
}
