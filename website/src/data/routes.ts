/** The header section that holds a page. `SiteTop` marks it; unset on `/` and `/404`. */
export type HeaderSection = 'product' | 'libraries' | 'docs' | 'models' | 'performance';

export interface RouteMeta {
  path: string;
  title: string;
  description?: string;
  /** The landing page: its title already names the site. */
  home?: boolean;
  /** `/404`, and `/panel-frame`, which only exists to be framed by the Control Panel tour on `/`. */
  noindex?: boolean;
  section?: HeaderSection;
}

/** Every route of the site, with its head title and description. Docs pages repeat both in their frontmatter. */
export const routes: RouteMeta[] = [
  {
    path: '/',
    home: true,
    title: 'Portato: run local models on your own device',
    description:
      'Portato is a desktop app for chat and coding work, with an iPhone app that uses it from your pocket. Models run in the unified memory of an Apple Silicon Mac, an NVIDIA DGX Spark or an NVIDIA RTX Spark. One download has it all, so you need no Node.js and no terminal.',
  },
  {
    path: '/legato',
    section: 'product',
    title: 'Legato',
    description:
      'Legato fixes, rewrites and translates text in the app you already write in, on the Mac, the iPhone and the iPad. It works with the model on your own computer, or with your own key for Claude, OpenAI or Gemini.',
  },
  {
    path: '/changelog',
    section: 'product',
    title: 'Changelog',
    description: 'What changed in Portato and mlx-node, release by release.',
  },
  {
    path: '/privacy',
    section: 'product',
    title: 'Privacy policy',
    description:
      'What Portato keeps on your computer, what leaves it, and how it accesses, uses, stores and shares Gmail data.',
  },
  {
    path: '/terms',
    section: 'product',
    title: 'Terms of service',
    description: 'The terms for using Portato and this website.',
  },
  {
    path: '/docs',
    section: 'libraries',
    title: 'Quickstart',
    description: 'Install the mlx command, download a small model and get a first answer.',
  },
  {
    path: '/docs/portato',
    section: 'docs',
    title: 'Portato guide',
    description: 'Install Portato, pick a model, and learn Chat, Work and the Control Panel.',
  },
  {
    path: '/docs/cli',
    section: 'libraries',
    title: '@mlx-node/cli',
    description: 'The mlx command: download, convert and serve models, and run coding agents from the terminal.',
  },
  {
    path: '/docs/lm',
    section: 'libraries',
    title: '@mlx-node/lm',
    description:
      'Load a model and keep a chat session in your own Node.js process. Streaming, tool calls, images and embeddings.',
  },
  {
    path: '/docs/server',
    section: 'libraries',
    title: '@mlx-node/server',
    description:
      'The OpenAI Responses and Anthropic Messages APIs on your own machine, from the mlx command or as a library.',
  },
  {
    path: '/docs/vlm',
    section: 'libraries',
    title: '@mlx-node/vlm',
    description: 'OCR and document pipelines: PaddleOCR-VL, Qianfan OCR and PP-StructureV3.',
  },
  {
    path: '/docs/asr',
    section: 'libraries',
    title: '@mlx-node/asr',
    description: 'Speech to text with Qwen3-ASR, for files and live audio.',
  },
  {
    path: '/docs/tts',
    section: 'libraries',
    title: '@mlx-node/tts',
    description: 'Text to speech with Qwen3-TTS, streamed while it is generated.',
  },
  {
    path: '/docs/rerank',
    section: 'libraries',
    title: '@mlx-node/rerank',
    description: 'Rank documents for a query with Jina Reranker v3 and v3.5 or BGE-v2-M3.',
  },
  {
    path: '/docs/privacy',
    section: 'libraries',
    title: '@mlx-node/privacy',
    description: 'Find and mask personal data in text on your own machine.',
  },
  {
    path: '/docs/trl',
    section: 'libraries',
    title: '@mlx-node/trl',
    description: 'GRPO and SFT training in TypeScript on Apple Silicon.',
  },
  {
    path: '/docs/agent',
    section: 'libraries',
    title: '@mlx-node/agent',
    description: 'The model catalog and local model discovery behind the mlx agent and Portato.',
  },
  {
    path: '/docs/models',
    section: 'models',
    title: 'Models',
    description: 'Which model families run, and what each one supports.',
  },
  {
    path: '/docs/performance',
    section: 'performance',
    title: 'Speed and memory',
    description: 'Measured numbers with the machine, the setup and the source for each one.',
  },
  {
    path: '/docs/platforms',
    section: 'docs',
    title: 'Platforms',
    description: 'What runs on macOS, and the state of the CUDA preview.',
  },
  { path: '/panel-frame', title: 'Portato Control Panel, example data', noindex: true },
  { path: '/404', title: 'Page not found', noindex: true },
];

export function routeFor(path: string): RouteMeta {
  const route = routes.find((r) => r.path === path);
  if (!route) throw new Error(`No route entry for ${path}`);
  return route;
}
