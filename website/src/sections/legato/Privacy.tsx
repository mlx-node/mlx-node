import { SectionHeader } from '@/ui/SectionHeader';
import { TermList, type Term } from '@/ui/TermList';

import l from '../landing.module.css';

const FACTS: Term[] = [
  {
    term: 'What you type',
    detail:
      'The keyboard writes it to no file. The sentences it checked are in memory only. On the Mac, the last 20 texts are in memory until you quit.',
  },
  {
    term: 'With your computer',
    detail:
      'The text goes to your own computer, encrypted, and to nobody else. Legato can run the models there. It cannot read your conversations or start the agent. Portato can keep the start of a text in its cache on that computer, and you can clear it on the Cache page.',
  },
  {
    term: 'With a key',
    detail:
      'The company gets the text, what you ask for, your rules and your words to keep. It can keep a text for some weeks to look for abuse. You can take your permission back at any time.',
  },
  { term: 'Your keys', detail: 'They are in the Keychain of the device where you typed them.' },
  {
    term: 'Text on the screen',
    detail: 'Your Mac reads the words itself. The picture goes to no model and to no file.',
  },
];

export default function LegatoPrivacy() {
  return (
    <section id="privacy" className={l.section} aria-labelledby="privacy-title">
      <div className={l.inner}>
        <SectionHeader
          id="privacy-title"
          title="Where your words go"
          lead="A writing assistant reads letters, contracts and messages to friends. So here is each place that your text can reach."
        />
        <TermList items={FACTS} />
      </div>
    </section>
  );
}
