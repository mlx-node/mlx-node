import { type CSSProperties, type ReactElement, useCallback } from 'react';
import { useSearchParams } from 'react-router-dom';

import { Button } from '../components/arc/button/button';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../components/arc/tabs/tabs';
import type { WhatsNewAnswer } from '../lib/changelog';
import { fill } from '../lib/chat-strings';
import { SETTINGS } from '../lib/settings-strings';
import { useJson } from '../lib/use-api';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { Page, PageHeader } from '../shell/page';
import { openWhatsNew } from '../shell/whats-new';
import { stockTypeProperties } from '../theme/fonts';
import { AppearanceTab } from './settings/appearance';
import { CodingTab } from './settings/coding';
import { DataTab } from './settings/data';
import { IntegrationsTab } from './settings/integrations';
import { LicensesTab } from './settings/licenses';
import { NotificationsTab } from './settings/notifications';
import { PersonalTab } from './settings/personal';
import { RemoteSection } from './settings/remote';
import styles from './settings/settings.module.css';
import { UpdatesRow } from './settings/updates';

type Section = 'appearance' | 'personal' | 'notifications' | 'coding' | 'integrations' | 'remote' | 'data' | 'licenses';

const SECTIONS: ReadonlyArray<{ value: Section; label: string }> = [
  { value: 'appearance', label: SETTINGS.tabs.appearance },
  { value: 'personal', label: SETTINGS.tabs.personal },
  { value: 'notifications', label: SETTINGS.tabs.notifications },
  { value: 'coding', label: SETTINGS.tabs.coding },
  { value: 'integrations', label: SETTINGS.tabs.integrations },
  { value: 'remote', label: SETTINGS.tabs.remote },
  { value: 'data', label: SETTINGS.tabs.data },
  { value: 'licenses', label: SETTINGS.tabs.licenses },
];

const ZONE_STYLE = stockTypeProperties() as CSSProperties;

function isSection(value: string): value is Section {
  return (
    value === 'appearance' ||
    value === 'personal' ||
    value === 'notifications' ||
    value === 'coding' ||
    value === 'integrations' ||
    value === 'remote' ||
    value === 'data' ||
    value === 'licenses'
  );
}

function SectionBody({ section }: { section: Section }): ReactElement {
  switch (section) {
    case 'appearance':
      return <AppearanceTab />;
    case 'personal':
      return <PersonalTab />;
    case 'notifications':
      return <NotificationsTab />;
    case 'coding':
      return <CodingTab />;
    case 'integrations':
      return <IntegrationsTab />;
    case 'remote':
      return <RemoteSection />;
    case 'data':
      return <DataTab />;
    case 'licenses':
      return <LicensesTab />;
  }
}

/**
 * `/settings`: Appearance (no `?section=`), Personal, Notifications, Coding, Integrations, Remote, Data and Licenses. Every
 * setting applies at once.
 */
export default function Settings(): ReactElement {
  const [params, setSearch] = useSearchParams();
  const raw = params.get('section');
  const section: Section = raw !== null && isSection(raw) ? raw : 'appearance';
  const version = useJson<WhatsNewAnswer>('/app/whats-new').data?.current;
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
        <PageHeader
          title={SETTINGS.title}
          meta={
            version === undefined ? undefined : (
              <span className={styles.version}>{fill(WHATS_NEW.settings.version, { version })}</span>
            )
          }
          actions={
            <Button variant="secondary" size="sm" onClick={openWhatsNew}>
              {WHATS_NEW.settings.open}
            </Button>
          }
        />
        <UpdatesRow />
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
