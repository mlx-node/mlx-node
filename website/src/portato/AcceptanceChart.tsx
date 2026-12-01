import { speculation } from '@/data/portato-run';
import { ChartCard } from '@dashboard/components/arc-x/chart-card/chart-card';
import { StackedBarChart } from '@dashboard/components/arc-x/stacked-bar-chart/stacked-bar-chart';

import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';

/**
 * The chart's width is measured by script in the app (chart/use-chart-size.ts), so in server HTML it is its 640 px
 * fallback. The sheet is therefore a fixed box: 640 + the card's 2 x 16 padding and 2 x 1 border + the sheet's 2 x 12.
 */
export const CHART_SHEET = 698;

/** Bento, speculation: the Speculation tab's "Acceptance by draft position" chart, as speculation-tab.tsx builds it. */
export function AcceptanceChart() {
  return (
    <Fit min={CHART_SHEET} max={CHART_SHEET}>
      <PortatoScope sheet path="/metrics">
        <ChartCard
          title="Acceptance by draft position"
          subtitle="Share of drafts kept at each position · %"
          height={200}
          state="ready"
          footnote={speculation.footnote}
        >
          <StackedBarChart
            label="Acceptance by draft position"
            unit="%"
            mode="grouped"
            height={200}
            data={speculation.acceptance.map((rate, index) => ({
              key: String(index + 1),
              label: `Position ${index + 1}`,
              axisLabel: String(index + 1),
              values: { [speculation.series]: rate },
            }))}
            series={[{ key: speculation.series, label: speculation.series, color: 'var(--model-1)' }]}
            lowSampleBelow={5}
            formatValue={(value: number) => String(Math.round(value))}
          />
        </ChartCard>
      </PortatoScope>
    </Fit>
  );
}
