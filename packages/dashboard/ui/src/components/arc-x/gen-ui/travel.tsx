import type { UiNode } from '@mlx-node/genui/types';
import { MapPin } from 'lucide-react';
import { useContext, type ReactElement, type ReactNode } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import { Button } from '../../arc/button/button';
import { ChartCard } from '../chart-card/chart-card';
import { CoverPanel } from '../cover-panel/cover-panel';
import { DayForecast, type ForecastDay, type Sky } from '../day-forecast/day-forecast';
import type { KeyValueItem } from '../key-value/key-value';
import { InPanel } from '../panel/panel';
import { TicketCard, type TicketKind } from '../ticket-card/ticket-card';
import { readsOf } from './charts';
import styles from './gen-ui.module.css';
import { openMaps } from './open-maps';
import { CardTitle, kidsOf, numberProp, shown, stringProp, toneOf, useUiScope, words } from './scope';

export function UiCover({ node, children }: { node: UiNode; children: ReactNode }): ReactElement {
  const { fence } = useUiScope();
  return (
    <CoverPanel title={shown(node.props.title)} subtitle={stringProp(node, 'subtitle')} tone={toneOf(node.props.tone)}>
      {kidsOf(fence.nodes, node).length === 0 ? undefined : (
        <div className={cn(styles.stack, styles.coverRow)} data-direction="row" data-gap="s" data-align="center">
          {children}
        </div>
      )}
    </CoverPanel>
  );
}

export function UiMapLink({ node }: { node: UiNode }): ReactElement | null {
  const find = stringProp(node, 'find');
  if (find === undefined) return null;
  const label = words(node, 'label') || CHAT.genui.openInMaps;
  return (
    <Button
      variant="secondary"
      className={styles.mapLink}
      aria-label={label === find ? undefined : fill(CHAT.genui.mapsPlace, { label, place: find })}
      onClick={() => openMaps(find)}
    >
      <MapPin size={16} strokeWidth={1.75} aria-hidden="true" />
      {label}
    </Button>
  );
}

function ticketKind(node: UiNode): TicketKind {
  const kind = stringProp(node, 'kind');
  return kind !== undefined && Object.hasOwn(CHAT.genui.tickets, kind) ? (kind as TicketKind) : 'pass';
}

/** `children`: the items that could not be read. */
export function UiTicket({ node, children }: { node: UiNode; children: ReactNode }): ReactElement {
  const { fence } = useUiScope();
  const items: KeyValueItem[] = kidsOf(fence.nodes, node, 'Item').map((item) => {
    const value = words(item, 'value');
    return { key: item.id, label: shown(item.props.label), value: value === '' ? null : <span>{value}</span> };
  });
  const time = shown(node.props.time);
  const code = shown(node.props.code);
  return (
    <div className={styles.withBroken}>
      <TicketCard
        kind={ticketKind(node)}
        title={shown(node.props.title)}
        time={time === '' ? undefined : time}
        code={code === '' ? undefined : code}
        items={items}
      />
      {children}
    </div>
  );
}

function skyOf(node: UiNode): Sky | undefined {
  const sky = stringProp(node, 'sky');
  return sky !== undefined && Object.hasOwn(CHAT.genui.skies, sky) ? (sky as Sky) : undefined;
}

/** `children`: the days that could not be read. */
export function UiForecast({ node, children }: { node: UiNode; children: ReactNode }): ReactElement {
  const { fence, delays } = useUiScope();
  const inPanel = useContext(InPanel);
  const card = useContext(CardTitle);
  const days = kidsOf(fence.nodes, node, 'Day').map((day): ForecastDay => ({
    id: day.id,
    label: shown(day.props.label),
    sky: skyOf(day),
    low: numberProp(day, 'low') ?? null,
    high: numberProp(day, 'high') ?? null,
    rain: numberProp(day, 'rain'),
    delay: delays.get(day.id),
  }));
  const title = stringProp(node, 'title');
  const reads = readsOf(
    days.flatMap(({ low, high }) => [low, high]),
    stringProp(node, 'unit'),
  );
  return (
    <div className={styles.withBroken}>
      {days.length === 0 ? null : (
        <ChartCard
          title={title === undefined || title.toLowerCase() === card?.toLowerCase() ? '' : title}
          label={title ?? CHAT.genui.forecast}
          subtitle={reads.unitLine}
          state="ready"
          height="own"
          flat={inPanel}
          wrap
        >
          <DayForecast days={days} format={reads.label} />
        </ChartCard>
      )}
      {children}
    </div>
  );
}
