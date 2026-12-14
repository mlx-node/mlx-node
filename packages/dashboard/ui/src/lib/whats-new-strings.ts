/** Words of the What's new window. `{x}` is filled by `fill()` in `chat-strings.ts`. The notes are in `changelog.ts`. */
export const WHATS_NEW = {
  title: "What's new in Portato {version}",
  dotsLabel: 'Highlights',
  dotLabel: 'Highlight {n} of {count}: {title}',
  also: 'Also in this update ({n})',
  changesLabel: 'Other changes',
  fullChangelog: 'Full changelog',
  fullChangelogLabel: 'Open the full changelog in your browser',
  done: 'Got it',
  changelogUrl: 'https://portato.si/changelog',
  command: {
    label: "What's new",
    description: 'The notes of this version',
    keywords: ['changelog', 'release notes', 'update', 'version'],
  },
  settings: {
    version: 'Portato {version}',
    open: "What's new",
  },
  demo: {
    thisMac: 'This Mac',
    hostName: 'Mac Studio',
    clientName: 'MacBook Air',
    sharing: 'Sharing · {mode}',
    fullControl: 'Full control',
    nearbyMacs: 'Nearby Macs',
    waitingFor: 'Waiting for {host}',
    wantsToPair: '{device} wants to pair',
    access: 'Access',
    deny: 'Deny',
    approve: 'Approve',
    typeThisOn: 'Type this on {device}',
    pin: 'PIN',
    /** The example PIN, six digits; the host shows it in two groups of three. */
    pinDigits: '482913',
    verificationCode: 'Verification code',
    shortCode: '7F3A-C21E',
    pair: 'Pair',
    pairedWith: 'Paired with {host}',
    isPaired: '{device} is paired',
    pairedDevices: 'Paired devices',
    noDevices: 'No devices paired yet.',
    online: 'Online',
    chat: 'Chat',
    localEngine: 'Local engine',
    savedHosts: 'Saved hosts',
    hostAddress: '192.168.1.42:8443',
    useEngine: 'Engine',
    useControl: 'Control',
    onHostEngine: '{host} · Engine',
    remoteModel: 'Qwen4-35B-A3B',
    remoteAsk: 'Review this diff',
    remoteAnswer: 'The change moves the retry into one helper and keeps the old timeout.',
    /** What the person types in the install dialog's GitHub / Git tab; the plan names its source by it. */
    skillsRepo: 'acme/agent-skills',
    skillsSha: '4f9c2e1a7b3d5c8e9f0a1b2c3d4e5f6a7b8c9d0e',
    skillsTarget: '~/.mlx-agent/skills',
    skillHave: { name: 'commit-message', description: 'Write a commit message.' },
    /** The repository's skills: each file is [path, bytes, a helper script]. */
    skillsNew: [
      {
        name: 'pdf-forms',
        description: 'Fill in PDF forms.',
        files: [
          ['SKILL.md', 3400, false],
          ['scripts/fill_form.py', 5200, true],
          ['reference.md', 1900, false],
        ],
      },
      {
        name: 'release-notes',
        description: 'Draft release notes.',
        files: [
          ['SKILL.md', 2100, false],
          ['templates/notes.md', 800, false],
        ],
      },
    ],
    invoiceText:
      'Invoice INV-2041 from Northwind Supply\nTotal due: $1,284.50 by March 14, 2027\nPaid by bank transfer.',
    /** Each field: its name, type, the value, the text it was read from, and the model's confidence. */
    invoiceFields: [
      { name: 'invoice_number', type: 'text', value: 'INV-2041', from: 'INV-2041', confidence: 0.98 },
      { name: 'total', type: 'number', value: 1284.5, unit: 'USD', from: '$1,284.50', confidence: 0.96 },
      { name: 'due_date', type: 'date', value: '2027-03-14', from: 'March 14, 2027', confidence: 0.93 },
    ],
    clefModel: 'Clef-2-UD-Q6_K',
    clefVariant: 'UD-Q6_K',
    claimImage: 'parcel.jpg',
    /** Each question: its name, the question, and the model's chance of Yes. */
    claimQuestions: [
      { name: 'damaged', question: 'Is the package damaged?', yes: 0.94 },
      { name: 'opened', question: 'Was it opened on the way?', yes: 0.07 },
    ],
  },
} as const;
