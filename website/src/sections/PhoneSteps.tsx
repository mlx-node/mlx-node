import { useEffect, useRef, useState } from 'react';

import { PHONE_ATTRIBUTE, SCREEN_ATTRIBUTE, SCREEN_OFF, type StepCopy } from '../portato/phone/steps';
import { IslandIds } from '../ui/IslandIds';
import styles from './PhoneSteps.module.css';

/** Lets the app's scope move inside the stage (portato.css stops every animation elsewhere). */
const MOVING = 'data-portato-play';

/**
 * The steps beside a phone (sections/Phone.tsx and sections/legato/IPhone.tsx). A step shows its screen in the phone. Until the reader picks one, the bar
 * of the shown step fills and its end goes to the next step; the fill is the timer, so it waits while the pointer or
 * the focus is in the section, off screen and in a hidden tab. With reduced motion nothing plays by itself. On a
 * narrow page the steps are four tabs over one text.
 */
export default function PhoneSteps({ steps }: { steps: StepCopy[] }) {
  const [at, setAt] = useState(0);
  const step = steps[at]?.id;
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
    setAt((at + 1) % steps.length);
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
        {steps.map(({ id, tab, title, text }, index) => {
          return (
            <li key={id} className={styles.step} data-on={index === at ? '' : undefined}>
              <button
                type="button"
                className={styles.button}
                aria-pressed={index === at}
                onClick={() => {
                  setAuto(false);
                  setAt(index);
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
