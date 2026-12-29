import type { FaqItem } from '@/components/arc/blocks/faq-section/faq-section';

export const legatoFaqTitle = 'Questions about Legato';

export const legatoFaq: FaqItem[] = [
  {
    question: 'Do I need Portato to use Legato?',
    answer:
      'No. With Portato on your Mac, DGX Spark or RTX Spark, Legato uses the model on that computer. Without it, you can add a key for Claude, OpenAI or Gemini. With neither, Legato only finds spelling mistakes.',
  },
  {
    question: 'What does it cost?',
    answer:
      'Legato is free and open source, and there is no account. When you use a key, the company of that key sends you its bill.',
  },
  {
    question: 'I type with another keyboard. Can I still use it?',
    answer:
      'Yes. Select the text in any app and tap Translate. The sheet opens with the translation and has the other actions beside it. For that, pick Legato once as the translation app: Settings › Apps › Legato › Default Translation App.',
  },
  {
    question: 'Why does the keyboard ask for Full Access?',
    answer:
      'iOS gives a keyboard no network without it, and the model is on your computer or at a company. If you leave it off, the keys, the autocorrect, the spelling and your own words still work.',
  },
  {
    question: 'Does it write the answer back by itself?',
    answer:
      'Never by itself. You press Replace, or you tap a fix, and Undo takes it back. In an app that does not let other apps change its text, you copy the answer.',
  },
  {
    question: 'Can I get it in the App Store?',
    answer:
      'Not yet. Legato for Mac is a download from this site, signed by us and checked by Apple. The public beta for the iPhone and the iPad is not open yet.',
  },
];
