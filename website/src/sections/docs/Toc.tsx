import { TocProgress } from '@/components/arc/toc-progress/toc-progress';

import { IslandIds } from '../../ui/IslandIds';
import type { OutlineItem } from './outline';

/** Keeps the address in step with the chosen heading without adding a history entry. */
const onNavigate = (id: string) => history.replaceState(null, '', `#${id}`);

/**
 * The docs outline: Arc toc-progress behind a wrapper that takes plain data, because its onNavigate is a function and
 * an island boundary carries plain data only. Before hydration the list is plain anchors.
 */
export default function Toc({ items }: { items: OutlineItem[] }) {
  return (
    <IslandIds name="toc">
      <TocProgress
        items={items}
        offset={88}
        title="On this page"
        showTimeLeft={false}
        onNavigate={onNavigate}
        label="On this page"
      />
    </IslandIds>
  );
}
