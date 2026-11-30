/** src/build/code-tokens.ts: the tokens of every recorded code block, keyed by grammar + NUL + code. */
declare module 'virtual:portato-code-tokens' {
  const tokens: Record<string, Array<Array<{ role: string; text: string }>>>;
  export default tokens;
}
