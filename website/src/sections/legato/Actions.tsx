import { ACTIONS, type ActionId } from '@/legato/actions';
import { ActionIcon } from '@/legato/Panel';
import { SectionHeader } from '@/ui/SectionHeader';

import l from '../landing.module.css';
import styles from './Actions.module.css';

const LIST: { action: ActionId; text: string }[] = [
  { action: 'improve', text: 'Clear and natural, in about the same length.' },
  { action: 'check', text: 'Each mistake with its fix and the reason.' },
  { action: 'translate', text: 'What a native speaker would write, in the same tone.' },
  { action: 'explain', text: 'The point first, then the words a reader can miss.' },
  { action: 'shorten', text: 'About two thirds as long, with every fact kept.' },
  { action: 'friendly', text: 'Warmer words, with no praise you did not give.' },
  { action: 'professional', text: 'Full sentences and no slang.' },
  { action: 'confident', text: 'Without the sorry, the just and the maybe.' },
  { action: 'simplify', text: 'Common words and short sentences.' },
  { action: 'notes', text: 'Rough notes become a message that is ready to send.' },
  { action: 'sounds', text: 'How your words come across to the person who gets them.' },
  { action: 'define', text: 'A word as in a dictionary for learners, with examples.' },
];

/** The actions every app of Legato has, in one group with hairlines. */
export default function LegatoActions() {
  return (
    <section id="actions" className={l.section} aria-labelledby="actions-title">
      <div className={l.inner}>
        <SectionHeader
          id="actions-title"
          title="Twelve actions, and the ones you write"
          lead="An action is an instruction with a name. Change the order, hide the ones you do not need, or write your own and use it on the Mac or the iPhone."
        />
        <ul className={styles.list}>
          {LIST.map(({ action, text }) => (
            <li key={action} className={styles.item}>
              <ActionIcon action={action} size={20} />
              <h3 className={styles.name}>{ACTIONS[action].name}</h3>
              <p className={styles.text}>{text}</p>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
