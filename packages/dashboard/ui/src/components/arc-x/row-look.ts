import { createContext } from 'react';

/**
 * How a step row draws. 'card': its own bordered box (every host by default). 'flush': a 36 px row with no box, its
 * glyph on the thread's mark column, set by the Chat thread around a run of work rows.
 */
export type RowLook = 'card' | 'flush';

export const RowLookContext = createContext<RowLook>('card');
