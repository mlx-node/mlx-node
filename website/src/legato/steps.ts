import type { StepCopy } from '../portato/phone/steps';

/** The four screens of Legato on the iPhone (screens.tsx draws them, sections/PhoneSteps.tsx shows one). */
export const LEGATO_STEPS: StepCopy[] = [
  {
    id: 'type',
    tab: 'Type',
    title: 'Fix it while you type',
    text: 'Legato is a keyboard. It checks the sentence when you stop for a moment, and the first fix stands above the keys. One tap puts it in.',
  },
  {
    id: 'review',
    tab: 'Review',
    title: 'See what changes, and why',
    text: 'Tap the mark for each suggestion with its reason. Fix one, fix them all, or skip the ones you like as they are.',
  },
  {
    id: 'rewrite',
    tab: 'Rewrite',
    title: 'Rewrite it in one tap',
    text: 'Shorter, friendlier or more professional. Or tell it what to do in your own words, on the same keys.',
  },
  {
    id: 'translate',
    tab: 'Translate',
    title: 'Keep the keyboard you like',
    text: 'Select text in any app and tap Translate. Pick Legato as the translation app once, and it opens with every action.',
  },
];
