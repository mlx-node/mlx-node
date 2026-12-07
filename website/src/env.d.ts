declare const __YEAR__: number;
declare const __SITE_URL__: string;

/** src/build/island-html.ts: the server renderer on the server, null in the browser. */
declare module 'virtual:island-html' {
  export const render: ((node: import('react').ReactNode) => string) | null;
}

/** src/build/code-tokens.ts: the demos' code blocks in the app's syntax roles, keyed `${language}\n${code}`. */
declare module 'virtual:code-tokens' {
  export const TOKENS: ReadonlyMap<
    string,
    readonly (readonly { role: import('@dashboard/lib/code-theme').CodeRole; text: string }[])[]
  >;
}
