export type PhoneStep = 'pair' | 'ask' | 'approve' | 'watch';

/** The words of one step beside a phone. `tab` is its short name on a narrow page. */
export interface StepCopy<Id extends string = string> {
  id: Id;
  tab: string;
  title: string;
  text: string;
}

/** The four screens of the phone section, in order (sections/Phone.tsx draws them, sections/PhoneSteps.tsx shows one). */
export const PHONE_STEPS: StepCopy<PhoneStep>[] = [
  {
    id: 'pair',
    tab: 'Pair',
    title: 'Pair once',
    text: 'The phone finds your computer on the network. You approve it there and type the PIN that the computer shows.',
  },
  {
    id: 'ask',
    tab: 'Ask',
    title: 'Ask your own models',
    text: 'Pick a model that is on your computer, attach a photo or a file, and read the answer as it comes in.',
  },
  {
    id: 'approve',
    tab: 'Approve',
    title: 'Answer the agent',
    text: 'Work stops when it needs you. Read the command or the edit on the phone, then allow it or deny it.',
  },
  {
    id: 'watch',
    tab: 'Watch',
    title: 'Watch the engine',
    text: 'See how fast it answers and how much memory it uses. Start or stop it from the sofa.',
  },
];

/** On the section's grid. */
export const PHONE_ATTRIBUTE = 'data-phone';
/** On each screen and each side of the computer's card, valued with its step. */
export const SCREEN_ATTRIBUTE = 'data-phone-screen';
/** On the ones that are not shown. They keep their room, so the section never changes height. */
export const SCREEN_OFF = 'data-off';
