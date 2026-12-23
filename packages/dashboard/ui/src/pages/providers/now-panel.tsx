import type { ReactElement } from 'react';

import { KeyValue } from '../../components/arc-x/key-value/key-value';
import { LiveDot } from '../../components/arc-x/live-dot/live-dot';
import { Panel } from '../../components/arc-x/panel/panel';
import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import { PROVIDERS } from '../../lib/providers-strings';
import type { ProvidersResponse } from '../../lib/providers-types';
import { chatLines } from '../../lib/providers-view';

/** What Chat, Work and Personal get from the current selection. */
export function NowPanel({ data }: { data: ProvidersResponse }): ReactElement {
  const lines = chatLines(data);
  return (
    <Panel title={PROVIDERS.now}>
      <div className="grid gap-3">
        <KeyValue
          layout="rows"
          wrap
          ariaLabel={PROVIDERS.now}
          items={[
            {
              key: 'modes',
              label: PROVIDERS.nowModes,
              value: (
                <span className="grid gap-0.5">
                  {lines.map((line, index) => (
                    <span
                      key={index}
                      className={
                        line.tone === 'danger' ? 'text-danger' : line.tone === 'warning' ? 'text-warning' : undefined
                      }
                    >
                      <SwapText text={line.text} />
                    </span>
                  ))}
                </span>
              ),
            },
          ]}
        />
        {data.applyPending ? (
          <span className="text-body text-secondary">
            <LiveDot tone="accent" pulse label={PROVIDERS.pending} showLabel />
          </span>
        ) : null}
      </div>
    </Panel>
  );
}
