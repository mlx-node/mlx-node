import type { ReactElement } from 'react';

import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { SETTINGS } from '../../lib/settings-strings';
import type { HealthResponse } from '../../lib/types';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import styles from './settings.module.css';

const DATA = SETTINGS.data;

function pathItem(key: string, label: string, path: string | undefined): KeyValueItem {
  if (path === undefined) return { key, label, value: null };
  return { key, label, value: <PathText path={path} />, mono: true, copy: path };
}

/** Settings, Data: the folders this app reads and writes. */
export function DataTab(): ReactElement {
  const health = useJson<HealthResponse>('/health');
  const paths = health.data;
  return (
    <div className={styles.body}>
      <PageSection title={DATA.title} description={DATA.description}>
        <div className={styles.group}>
          {paths === undefined && health.error !== undefined ? (
            <p className={styles.status}>{DATA.unavailable}</p>
          ) : (
            <div className={styles.rowsBody}>
              <KeyValue
                layout="rows"
                ariaLabel={DATA.label}
                loading={paths === undefined}
                items={[
                  pathItem('models', DATA.models, paths?.modelsDir),
                  pathItem('traces', DATA.traces, paths?.tracesDir),
                  pathItem('runtime', DATA.runtime, paths?.runtimeDir),
                ]}
              />
            </div>
          )}
        </div>
      </PageSection>
    </div>
  );
}
