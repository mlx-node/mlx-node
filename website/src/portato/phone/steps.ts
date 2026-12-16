/** The four screens of the phone section, in order (sections/Phone.tsx draws them, sections/PhoneSteps.tsx shows one). */
export type PhoneStep = 'pair' | 'ask' | 'approve' | 'watch';

export const PHONE_STEPS: readonly PhoneStep[] = ['pair', 'ask', 'approve', 'watch'];

/** On the section's grid. */
export const PHONE_ATTRIBUTE = 'data-phone';
/** On each screen and each side of the computer's card, valued with its step. */
export const SCREEN_ATTRIBUTE = 'data-phone-screen';
/** On the ones that are not shown. They keep their room, so the section never changes height. */
export const SCREEN_OFF = 'data-off';
