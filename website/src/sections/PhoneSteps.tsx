import { useEffect, useRef, useState } from 'react';

import { PHONE_ATTRIBUTE, PHONE_STEPS, SCREEN_ATTRIBUTE, SCREEN_OFF, type PhoneStep } from '../portato/phone/steps';
import { IslandIds } from '../ui/IslandIds';
import styles from './PhoneSteps.module.css';

const STEPS: Record<PhoneStep, { tab: string; title: string; text: string }> = {
  pair: {
    tab: 'Pair',
    title: 'Pair once',
    text: 'The phone finds your computer on the network. You approve it there and type the PIN that the computer shows.',
  },
  ask: {
    tab: 'Ask',
    title: 'Ask your own models',
    text: 'Pick a model that is on your computer, attach a photo or a file, and read the answer as it comes in.',
  },
  approve: {
    tab: 'Approve',
    title: 'Answer the agent',
    text: 'Work stops when it needs you. Read the command or the edit on the phone, then allow it or deny it.',
  },
  watch: {
    tab: 'Watch',
    title: 'Watch the engine',
    text: 'See how fast it answers and how much memory it uses. Start or stop it from the sofa.',
  },
};

/** Lets the app's scope move inside the stage (portato.css stops every animation elsewhere). */
const MOVING = 'data-portato-play';

/**
 * The steps of the phone section. A step shows its screen in the phone beside it. Until the reader picks one, the bar
 * of the shown step fills and its end goes to the next step; the fill is the timer, so it waits while the pointer or
 * the focus is in the section, off screen and in a hidden tab. With reduced motion nothing plays by itself. On a
 * narrow page the steps are four tabs over one text.
 */
export default function PhoneSteps() {
  const [step, setStep] = useState<PhoneStep>('pair');
  const [auto, setAuto] = useState(false);
  const [held, setHeld] = useState(true);
  const list = useRef<HTMLOListElement | null>(null);

  useEffect(() => {
    const section = list.current?.closest(`[${PHONE_ATTRIBUTE}]`);
    for (const screen of section?.querySelectorAll(`[${SCREEN_ATTRIBUTE}]`) ?? [])
      screen.toggleAttribute(SCREEN_OFF, screen.getAttribute(SCREEN_ATTRIBUTE) !== step);
  }, [step]);

  useEffect(() => {
    const section = list.current?.closest<HTMLElement>(`[${PHONE_ATTRIBUTE}]`);
    if (section === null || section === undefined) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    let hover = false;
    let focus = false;
    let seen = false;
    const apply = (): void => setHeld(hover || focus || !seen || document.hidden);
    const enter = (event: PointerEvent): void => {
      hover = event.pointerType === 'mouse';
      apply();
    };
    const leave = (): void => {
      hover = false;
      apply();
    };
    const focusIn = (event: FocusEvent): void => {
      focus = event.target instanceof Element && event.target.matches(':focus-visible');
      apply();
    };
    const focusOut = (): void => {
      focus = false;
      apply();
    };
    const observer = new IntersectionObserver(
      (entries) => {
        seen = entries.some((entry) => entry.isIntersecting);
        if (seen && !section.hasAttribute(MOVING)) {
          section.setAttribute(MOVING, '');
          setAuto(true);
        }
        apply();
      },
      { threshold: 0.3 },
    );
    observer.observe(section);
    section.addEventListener('pointerenter', enter);
    section.addEventListener('pointerleave', leave);
    section.addEventListener('focusin', focusIn);
    section.addEventListener('focusout', focusOut);
    document.addEventListener('visibilitychange', apply);
    return () => {
      observer.disconnect();
      section.removeEventListener('pointerenter', enter);
      section.removeEventListener('pointerleave', leave);
      section.removeEventListener('focusin', focusIn);
      section.removeEventListener('focusout', focusOut);
      document.removeEventListener('visibilitychange', apply);
    };
  }, []);

  const next = (): void => {
    setStep(PHONE_STEPS[(PHONE_STEPS.indexOf(step) + 1) % PHONE_STEPS.length] ?? 'pair');
  };

  return (
    <IslandIds name="phone-steps">
      <ol
        ref={list}
        className={styles.steps}
        data-phone-steps=""
        data-auto={auto ? '' : undefined}
        data-held={held ? '' : undefined}
      >
        {PHONE_STEPS.map((name) => {
          const { tab, title, text } = STEPS[name];
          return (
            <li key={name} className={styles.step} data-on={name === step ? '' : undefined}>
              <button
                type="button"
                className={styles.button}
                aria-pressed={name === step}
                onClick={() => {
                  setAuto(false);
                  setStep(name);
                }}
              >
                <span className={styles.title}>{title}</span>
                <span className={styles.tab}>{tab}</span>
                <span className={styles.track}>
                  <span className={styles.fill} onAnimationEnd={next} />
                </span>
              </button>
              <p className={styles.text}>{text}</p>
            </li>
          );
        })}
      </ol>
    </IslandIds>
  );
}
