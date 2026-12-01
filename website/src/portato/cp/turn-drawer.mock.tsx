// Served in place of the app's `components/turn-drawer.tsx` in the Control Panel frame: the frame never opens the
// turn drawer (PanelViews' `viewAt` goes to no `?turn=` of the Overview, so a turn row's link is off), and the
// drawer's dialog code stays out of the frame's script.
import type { KeyValueItem } from '@dashboard/components/arc-x/key-value/key-value';
import type { TurnRow } from '@dashboard/lib/types';
import type { ReactElement } from 'react';

export interface TurnDrawerProps {
  row: TurnRow | null;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  state?: 'ready' | 'loading' | 'missing';
  error?: string;
  returnFocusTo?: string | null;
}

const noop = (): void => {};
export function waitItems(_row: TurnRow): KeyValueItem[] {
  return [];
}
export function kernelItems(_row: TurnRow): KeyValueItem[] {
  return [];
}
export function TurnDrawer(_props: TurnDrawerProps): null {
  return null;
}
export function useTurnDrawer(_known: readonly TurnRow[]): { open(traceId: string): void; element: ReactElement } {
  return { open: noop, element: <></> };
}
