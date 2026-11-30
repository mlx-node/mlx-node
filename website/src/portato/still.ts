// The handlers every mock passes to the app's parts. A mock is a picture (inert, static HTML), so none of them runs.

export const noop = (): void => {};

/** For a part whose handler must return a promise it never gets to resolve. */
export const never = async (): Promise<never> => {
  throw new Error('portato: a picture has no actions');
};
