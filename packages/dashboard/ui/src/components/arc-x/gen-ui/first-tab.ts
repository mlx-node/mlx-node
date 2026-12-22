import type { UiNode } from '@mlx-node/genui/types';

/** The day of the reader, as a `Tab` names it: "2027-03-05". */
export function dayOf(date: Date): string {
  const two = (value: number): string => String(value).padStart(2, '0');
  return `${String(date.getFullYear()).padStart(4, '0')}-${two(date.getMonth() + 1)}-${two(date.getDate())}`;
}

/** The tab that shows before somebody picks one: the one of today, else the one the answer opens, else the first. */
export function firstTab(tabs: readonly UiNode[], today: string): string | undefined {
  const tab =
    tabs.find(({ props }) => props.date === today) ?? tabs.find(({ props }) => props.open === true) ?? tabs[0];
  return tab?.id;
}
