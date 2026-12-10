/**
 * Words of the How it works card on Settings › Remote. `{x}` is filled by `fill()` in `chat-strings.ts`; `{self}` is
 * this device's kind (`deviceKindNoun`). Its first two
 * demos use `WHATS_NEW.demo`.
 */
export const REMOTE_HOW = {
  title: 'How it works',
  description: 'Use the models of a bigger device from this one. Work still edits the folders on this {self}.',
  hide: 'Hide',
  show: 'Show',
  dotsLabel: 'How it works steps',
  dotLabel: 'Step {n} of {count}: {title}',
  guide: 'Read the guide',
  guideLabel: 'Read the Remote guide on portato.si',
  guideUrl: 'https://portato.si/docs/portato#remote',
  steps: {
    pair: {
      title: 'Pair your devices',
      text: 'Turn on sharing on the device with the models. Click Pair on your other device, approve the request, then type the PIN and the verification code.',
    },
    switch: {
      title: 'Pick it in the title bar',
      text: "Click the pill in the title bar and pick Engine. Chat and Work on this {self} then run on that device's models.",
    },
    models: {
      title: 'Its models, your folders',
      text: "The model picker lists that device's models, each with its quantizations inside. Work still reads and edits the folders on this {self}.",
    },
    away: {
      title: 'Private on every path',
      text: 'On your network, your devices connect directly and skip Cloudflare. Away from home, your own relay carries the connection, encrypted end to end with post-quantum TLS, so Cloudflare cannot read it.',
    },
  },
  demo: {
    work: 'Work',
    folder: 'void',
    modelOn: 'Model on {host}',
    folderOn: 'Folder on {mac}',
    facts: '{n} quants · {ctx} ctx',
    /** The host's models as its picker lists them: `picked` is opened, `current` is in use at the start. */
    picked: { base: 'Qwen4-35B-A3B', quants: 6, ctx: '1M' },
    current: { base: 'Qwen3.8-27B', quants: 2, ctx: '256k' },
    other: { base: 'Inkling-2-Mini', quants: 3, ctx: '1M' },
    /** The build in use, before and after the pick. */
    variant: 'UD-Q4_K_XL',
    /** The first builds of `picked`; the second is picked. */
    quants: [
      { label: 'UD-Q4_K_M', size: '21 GB' },
      { label: 'UD-Q4_K_XL', size: '22 GB' },
      { label: 'UD-Q6_K', size: '29 GB' },
    ],
    more: '{n} more',
    cloud: 'Cloudflare',
    cipher: '7f3a 9c1e 04b2',
    cannotRead: 'Sees only encrypted data',
    home: 'On your network',
    direct: 'Direct',
    away: 'Away from home',
    relay: 'Through your relay',
    prompt: 'Summarize this folder',
  },
} as const;
