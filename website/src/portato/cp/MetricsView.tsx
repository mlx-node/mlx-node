// The Metrics page with its Summary, Speed and Speculation tabs, put together as pages/metrics.tsx puts it: the same
// parts in the same order, the tab read from `?tab=` as the app reads it, with the 7-day range and all models fixed.
// That page itself imports all six tabs, the RPC client and the command list, so it is not drawn whole.
// check-portato-mock compares the shared labels of the two files.
import { useChartSize } from '@dashboard/components/arc-x/chart/use-chart-size';
import { CompactField } from '@dashboard/components/arc-x/compact-field/compact-field';
import { IconButton } from '@dashboard/components/arc-x/icon-button/icon-button';
import SegmentedControl from '@dashboard/components/arc/segmented-control/segmented-control';
import { Select } from '@dashboard/components/arc/select/select';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@dashboard/components/arc/tabs/tabs';
import { METRICS_TABS } from '@dashboard/lib/metrics-view';
import { alignedRange, RANGE_OPTIONS, RANGE_OPTIONS_SHORT } from '@dashboard/lib/range';
import { MetricsScopeContext, scopeQuery, type MetricsScope } from '@dashboard/pages/metrics/shared';
import { SpeculationTab } from '@dashboard/pages/metrics/speculation-tab';
import { SpeedTab } from '@dashboard/pages/metrics/speed-tab';
import { SummaryTab } from '@dashboard/pages/metrics/summary-tab';
import { Page, PageHeader } from '@dashboard/shell/page';
import { RefreshCw } from 'lucide-react';
import { useRef, type ReactElement } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';

import { cp } from './answers';

const ALL_MODELS = '__all__';
const noop = (): void => {};
const range = alignedRange('7d');
const scope: MetricsScope = {
  rangeKey: '7d',
  range,
  model: null,
  q: scopeQuery(range, null),
  setParams: noop,
  urlWith: () => '/metrics',
  reportTurns: noop,
  reportBusy: noop,
};
const modelOptions = [
  { value: ALL_MODELS, label: 'All models' },
  ...cp.metricsModels.models.map((row) => ({ value: row.model, label: row.model })),
];

/** The tabs the tour draws. The app's other three (Usage, Failures, Turns) are shown and off. */
export type DrawnMetricsTab = 'summary' | 'speed' | 'speculation';
function isDrawn(tab: string | null): tab is DrawnMetricsTab {
  return tab === 'summary' || tab === 'speed' || tab === 'speculation';
}

/** `TabBody` of the app's page, for the tabs the tour draws. */
function TabBody({ tab }: { tab: DrawnMetricsTab }): ReactElement {
  switch (tab) {
    case 'summary':
      return <SummaryTab />;
    case 'speed':
      return <SpeedTab />;
    case 'speculation':
      return <SpeculationTab />;
  }
}

export function MetricsView() {
  const sizer = useRef<HTMLDivElement>(null);
  const width = useChartSize(sizer, 1180);
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const asked = params.get('tab');
  const tab: DrawnMetricsTab = isDrawn(asked) ? asked : 'summary';
  return (
    <Page>
      <PageHeader
        title="Metrics"
        description="Throughput, latency and token use from recorded turns."
        sticky
        controls={
          <>
            <CompactField>
              <Select label="Model" options={modelOptions} value={ALL_MODELS} onValueChange={noop} disabled />
            </CompactField>
            <SegmentedControl
              label="Range"
              options={width < 640 ? RANGE_OPTIONS_SHORT : RANGE_OPTIONS}
              value="7d"
              onValueChange={noop}
            />
          </>
        }
        actions={
          <IconButton
            label="Refresh data"
            variant="secondary"
            icon={<RefreshCw size={16} aria-hidden="true" />}
            onClick={noop}
          />
        }
      />
      <MetricsScopeContext.Provider value={scope}>
        <div ref={sizer} className="min-w-0">
          <Tabs
            value={tab}
            onValueChange={(next) => {
              if (isDrawn(next)) void navigate(next === 'summary' ? '/metrics' : `/metrics?tab=${next}`);
            }}
          >
            <TabsList aria-label="Metrics views">
              {METRICS_TABS.map((item) => (
                <TabsTrigger key={item.value} value={item.value} disabled={!isDrawn(item.value)}>
                  {item.label}
                </TabsTrigger>
              ))}
            </TabsList>
            {METRICS_TABS.map((item) => (
              <TabsContent key={item.value} value={item.value}>
                {item.value === tab ? <TabBody tab={tab} /> : null}
              </TabsContent>
            ))}
          </Tabs>
        </div>
      </MetricsScopeContext.Provider>
    </Page>
  );
}
