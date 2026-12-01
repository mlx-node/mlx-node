import type { SampleId } from './samples';

/** Where a package sits in the header menu and the footer. */
export type PackageGroup = 'run' | 'more';

export interface PackageRow {
  /** The npm name, written in full in the code font. */
  name: `@mlx-node/${string}`;
  /** The short name: tab value and trigger, and the docs path segment. */
  short: string;
  /** The tab sentence of the repository section (C5). */
  sentence: string;
  /** One line under the label in the header menu (B2). */
  menu: string;
  /** "Use it for" in the Libraries table of /docs (D1). */
  useFor: string;
  /** The install line shown with the package's sample. It names every package the sample imports. */
  install: string;
  docs: `/docs/${string}`;
  sample: SampleId;
  group: PackageGroup;
}

/** The ten public packages, in the order of the tabs. `@mlx-node/core` is internal and has no row. */
export const packages: PackageRow[] = [
  {
    name: '@mlx-node/cli',
    short: 'cli',
    sentence: 'The mlx command. Download, convert and serve models, and run a coding agent on a local model.',
    menu: 'The mlx command',
    useFor: 'The mlx command',
    install: 'npm install --global @mlx-node/cli',
    docs: '/docs/cli',
    sample: 'S0',
    group: 'run',
  },
  {
    name: '@mlx-node/lm',
    short: 'lm',
    sentence:
      'Load a model and keep a chat session in your own process. Streaming, tool calls, images and embeddings use the same package.',
    menu: 'Chat sessions, tools, embeddings',
    useFor: 'Chat sessions, tool calls, images in chat, embeddings',
    install: 'npm install @mlx-node/lm',
    docs: '/docs/lm',
    sample: 'S1',
    group: 'run',
  },
  {
    name: '@mlx-node/server',
    short: 'server',
    sentence:
      'The OpenAI Responses API and the Anthropic Messages API on 127.0.0.1. mlx serve starts it; the package lets you start it from your own code.',
    menu: 'The HTTP server',
    useFor: 'The HTTP server, from the command or from your code',
    install: 'npm install @mlx-node/server',
    docs: '/docs/server',
    sample: 'S11',
    group: 'run',
  },
  {
    name: '@mlx-node/vlm',
    short: 'vlm',
    sentence: 'Read a page with PaddleOCR-VL. Qianfan OCR and the PP-StructureV3 pipeline cover layout and tables.',
    menu: 'OCR and documents',
    useFor: 'OCR and document pipelines',
    install: 'npm install @mlx-node/vlm',
    docs: '/docs/vlm',
    sample: 'S4',
    group: 'more',
  },
  {
    name: '@mlx-node/asr',
    short: 'asr',
    sentence: 'Speech to text with Qwen3-ASR, for audio files, live streams and meetings.',
    menu: 'Speech to text',
    useFor: 'Speech to text',
    // The sample reads the WAV file with a helper from @mlx-node/tts, which @mlx-node/asr does not depend on.
    install: 'npm install @mlx-node/asr @mlx-node/tts',
    docs: '/docs/asr',
    sample: 'S5',
    group: 'more',
  },
  {
    name: '@mlx-node/tts',
    short: 'tts',
    sentence: 'Qwen3-TTS streams audio while it is generated, with preset voices, designed voices and voice cloning.',
    menu: 'Text to speech',
    useFor: 'Text to speech',
    install: 'npm install @mlx-node/tts',
    docs: '/docs/tts',
    sample: 'S6',
    group: 'more',
  },
  {
    name: '@mlx-node/rerank',
    short: 'rerank',
    sentence: 'Order documents by relevance to a query with Jina Reranker v3 or v3.5.',
    menu: 'Rank documents for a query',
    useFor: 'Reranking',
    install: 'npm install @mlx-node/rerank',
    docs: '/docs/rerank',
    sample: 'S7',
    group: 'more',
  },
  {
    name: '@mlx-node/privacy',
    short: 'privacy',
    sentence:
      'Find and mask personal data on your own machine with a port of openai/privacy-filter. Eight kinds of entity.',
    menu: 'Find and mask personal data',
    useFor: 'Finding and masking personal data',
    install: 'npm install @mlx-node/privacy',
    docs: '/docs/privacy',
    sample: 'S9',
    group: 'more',
  },
  {
    name: '@mlx-node/trl',
    short: 'trl',
    sentence: 'GRPO with four loss types, and SFT. For Qwen3 and the Qwen3.5 family on Apple Silicon.',
    menu: 'GRPO and SFT training',
    useFor: 'Training',
    install: 'npm install @mlx-node/trl',
    docs: '/docs/trl',
    sample: 'S10',
    group: 'more',
  },
  {
    name: '@mlx-node/agent',
    short: 'agent',
    sentence:
      'The model catalog and the local model list that the mlx agent and Portato use. The agent itself runs through mlx agent.',
    menu: 'Model catalog for the agent',
    useFor: 'The model catalog and model discovery for the coding agent',
    install: 'npm install @mlx-node/agent',
    docs: '/docs/agent',
    sample: 'S12',
    group: 'run',
  },
];

/** The header menu and footer order inside each group (B2, B3): cli, lm, server, agent; then vlm to trl. */
export const packagesIn = (group: PackageGroup) => packages.filter((row) => row.group === group);
