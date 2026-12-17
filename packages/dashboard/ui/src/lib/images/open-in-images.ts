import { createContext } from 'react';

/** Takes a picture shown elsewhere in the app to the Images page, in its prompt box. Null where there is no shell. */
export const OpenInImages = createContext<((blob: Blob, name: string) => void) | null>(null);
