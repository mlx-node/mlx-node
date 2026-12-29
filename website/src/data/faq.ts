import type { FaqItem } from '@/components/arc/blocks/faq-section/faq-section';

// The .ts extension lets scripts/check-numbers.mjs import this file with plain node. The built HTML holds every answer
// only in the no-script list (Faq.tsx), so the check reads this data.
import { ISSUES } from './links.ts';

/** The landing FAQ (C8). Answers are plain text: the block cannot hold a link, so numbers name their source in words. */
export const faqTitle = 'Questions people ask first';

export const faqContact = {
  label: 'Open an issue',
  description: 'Ask on GitHub if your question is not here.',
  href: ISSUES,
};

export const faq: FaqItem[] = [
  {
    question: 'What is Portato?',
    answer:
      'Portato is the desktop app built on mlx-node. It has Chat, Work and a Control Panel for models, sessions, speed and caches. The engine, the mlx command and the agent come with it. Portato for iPhone uses the same models from your phone.',
  },
  {
    question: 'Is there a phone app?',
    answer:
      "Yes, for iPhone, as a beta. It pairs with Portato on your computer and gives you its Chat, Work, Images and Engine pages. No model runs on the phone. It needs iOS 26. It is not on the App Store yet, so you install it with TestFlight, Apple's free app for betas.",
  },
  {
    question: 'What is Legato?',
    answer:
      'Legato is a second app for the same model. It fixes, rewrites and translates text in the app where you type: beside a selection on the Mac, and as a keyboard on the iPhone. It also works without Portato, with your own key for Claude, OpenAI or Gemini.',
  },
  {
    question: 'Do I need Node.js or a terminal to use Portato?',
    answer:
      'No. Portato bundles the engine, the mlx command and the agent. The first run asks you to pick a model and downloads it. Node.js is needed only for the npm packages.',
  },
  {
    question: 'What is the difference between Portato and mlx-node?',
    answer:
      'Portato is the desktop app. mlx-node is the engine inside it, and it also installs from npm as the mlx command, an HTTP server and TypeScript packages. Both come from one repository and share one models folder.',
  },
  {
    question: 'What leaves my machine?',
    answer:
      'Inference runs on your machine. Models download from Hugging Face, and the first run of mlx agent downloads the agent. Portato checks GitHub Releases for updates on macOS and Linux. It also checks for a new version of the agent at launch and every 6 hours. Its web search stays off until you pick a provider (DuckDuckGo needs no key; other providers use your own key). Pages you or the agent open in Peek connect directly to those websites; agent tabs run in an isolated in-memory session cleared when closed. If you connect Gmail, Portato gets your mail from Google directly, with no server of ours between, and the model reads it on your machine. If you connect 1Password, Portato talks only to the 1Password app on your computer. If you pair two devices or add an mlx serve server and use its engine, prompts and replies go to that machine directly, with no server of ours between (or through a relay in your own Cloudflare account if you set up away-from-home Remote, encrypted end to end). Notifications on your iPhone are off until you turn them on. Then your computer sends them, encrypted for that phone, through the push service of Portato and Apple, and neither can read the words.',
  },
  {
    question: 'Which machines does it run on?',
    answer:
      'Apple Silicon Macs with macOS 26.2 or newer. The npm packages also need Node.js 22.19 or newer. There is a CUDA preview for Linux arm64 on NVIDIA DGX Spark and Windows ARM64 on NVIDIA RTX Spark, for inference only. x86_64 and Intel Macs are not supported.',
  },
  {
    question: "Can my laptop use a bigger computer's GPU?",
    answer:
      "Yes. Turn on sharing in Settings › Remote on the bigger computer, a Mac, a DGX Spark or an RTX Spark. Your laptop asks to pair, you approve on the bigger computer, then type the PIN it shows. The laptop then uses that computer's engine, or controls its whole Portato, over TLS 1.3 with a post-quantum key exchange.",
  },
  {
    question: 'Does it need Python?',
    answer:
      'No. The APIs are TypeScript and the native layer is Rust and C++ on top of MLX. Nothing at runtime starts a Python process.',
  },
  {
    question: 'Is the server OpenAI compatible?',
    answer:
      'It implements the OpenAI Responses API and the Anthropic Messages API. It does not have /v1/chat/completions, /v1/completions or /v1/embeddings. Embeddings are a library call.',
  },
  {
    question: 'Can I use my GGUF files?',
    answer:
      'Yes, for the families that load GGUF directly: Qwen3.5, 3.6 and 3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Gemma 4, Muse-Glimmer, Inkling-2, DeepSeek V4.1 Flash and Hy4-flash. Qwen3, LFM2, Nemotron and K2-Horizon load SafeTensors.',
  },
  {
    question: 'How does it compare with llama.cpp?',
    answer:
      'On one M5 Max in September 2026, with the same Qwen3.8-27B GGUF file, prefill ran at 1.268x to 1.569x the speed of llama.cpp and decode at 0.999x to 1.138x. With Gemma 4 12B, prefill was slower at a short prompt (0.921x at 7,733 tokens) and faster at long ones. The source is issue #142 on GitHub. The performance page has every row with its link.',
  },
  {
    question: 'Are these benchmarks current?',
    answer:
      'Each number carries its date. The llama.cpp comparison is from September 2026, against a pinned llama.cpp commit, on one machine. New runs are added to issue #142 on GitHub.',
  },
  {
    question: 'How fast is a model that is bigger than RAM?',
    answer:
      'Slow, but it runs. DeepSeek V4.1 Flash, about 500 GB on disk, decoded at 2.09 to 2.50 tokens per second on an M5 Max with 128 GB on 2026-10-28. The source is the DeepSeek V4.1 Flash section of the model notes on GitHub. The performance page links it.',
  },
  {
    question: 'Can it run Claude Code on a local model?',
    answer:
      'Yes. mlx launch claude starts the server and runs Claude Code against it. You need the claude command on your PATH. mlx agent runs a separate coding agent that ships with mlx-node.',
  },
  {
    question: 'Is it ready for production?',
    answer:
      'mlx-node is at version 0.0.x and its APIs can change between releases. The server listens on 127.0.0.1 by default. Its token is one shared secret, not multi-user access control.',
  },
];
