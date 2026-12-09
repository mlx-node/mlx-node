import { ArrowUpRight } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type ReactElement, useId, useMemo, useState } from 'react';

import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { FeatureTour, type FeatureTourStep } from '../../components/arc-x/feature-tour/feature-tour';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Button } from '../../components/arc/button/button';
import { motionTokens } from '../../components/arc/motion-tokens';
import { fill } from '../../lib/chat-strings';
import { cn } from '../../lib/cn';
import { deviceKindNoun, type RemoteState } from '../../lib/remote';
import { REMOTE_HOW } from '../../lib/remote-how-strings';
import { PageSection } from '../../shell/page';
import {
  REMOTE_AWAY_POSTER,
  REMOTE_MODELS_POSTER,
  REMOTE_PAIR_POSTER,
  REMOTE_SWITCH_POSTER,
  RemoteAway,
  RemoteModels,
  RemotePair,
  RemoteSwitch,
} from '../../shell/remote-demo';
import styles from './remote-how.module.css';
import settingsStyles from './settings.module.css';

/** `shown` or `hidden`, once the person picked one; with none, the card follows whether this device has paired. */
const REMOTE_HOW_STORAGE_KEY = 'mlx-node:remote-how:v1';

type Choice = 'shown' | 'hidden';

const INSTANT = { duration: 0 } as const;

function readChoice(): Choice | null {
  try {
    const stored = globalThis.localStorage?.getItem(REMOTE_HOW_STORAGE_KEY);
    return stored === 'shown' || stored === 'hidden' ? stored : null;
  } catch {
    return null;
  }
}

function storeChoice(choice: Choice): void {
  try {
    globalThis.localStorage?.setItem(REMOTE_HOW_STORAGE_KEY, choice);
  } catch {
    // The choice still holds until the page closes.
  }
}

function remoteHowSteps(self: string): readonly FeatureTourStep[] {
  return [
    {
      id: 'pair',
      title: REMOTE_HOW.steps.pair.title,
      description: REMOTE_HOW.steps.pair.text,
      demo: (time) => <RemotePair time={time} />,
      posterTime: REMOTE_PAIR_POSTER,
    },
    {
      id: 'switch',
      title: REMOTE_HOW.steps.switch.title,
      description: fill(REMOTE_HOW.steps.switch.text, { self }),
      demo: (time) => <RemoteSwitch time={time} />,
      posterTime: REMOTE_SWITCH_POSTER,
    },
    {
      id: 'models',
      title: REMOTE_HOW.steps.models.title,
      description: fill(REMOTE_HOW.steps.models.text, { self }),
      demo: (time) => <RemoteModels time={time} />,
      posterTime: REMOTE_MODELS_POSTER,
    },
    {
      id: 'away',
      title: REMOTE_HOW.steps.away.title,
      description: REMOTE_HOW.steps.away.text,
      demo: (time) => <RemoteAway time={time} />,
      posterTime: REMOTE_AWAY_POSTER,
    },
  ];
}

/**
 * Settings › Remote: how one device uses another device's models, as the What's new tour. Hide and Show are kept; until the
 * person picks one, it is open on a device that has never paired either way, read once when the page opens so a pairing
 * made here does not fold it away. Folded, the tour is unmounted, so its clock stops.
 */
export function RemoteHowSection({ remote }: { remote: RemoteState }): ReactElement {
  const still = useStaticMotion();
  const bodyId = useId();
  const self = deviceKindNoun(remote.deviceKind);
  const steps = useMemo(() => remoteHowSteps(self), [self]);
  const [shown, setShown] = useState<boolean>(() => {
    const stored = readChoice();
    if (stored !== null) return stored === 'shown';
    return remote.savedHosts.length === 0 && remote.host.devices.length === 0;
  });

  const toggle = (): void => {
    const next = !shown;
    storeChoice(next ? 'shown' : 'hidden');
    setShown(next);
  };

  return (
    <div className={styles.root}>
      <PageSection
        title={REMOTE_HOW.title}
        description={fill(REMOTE_HOW.description, { self })}
        actions={
          <Button type="button" variant="ghost" size="sm" aria-expanded={shown} aria-controls={bodyId} onClick={toggle}>
            {shown ? REMOTE_HOW.hide : REMOTE_HOW.show}
          </Button>
        }
      >
        <AnimatePresence initial={false}>
          {shown ? (
            <motion.div
              key="body"
              id={bodyId}
              className={styles.reveal}
              initial={{ height: 0, opacity: 0 }}
              animate={{
                height: 'auto',
                opacity: 1,
                transition: still
                  ? INSTANT
                  : {
                      height: motionTokens.spring.smooth,
                      opacity: { duration: motionTokens.duration.fast, delay: 0.06, ease: motionTokens.ease.enter },
                    },
              }}
              exit={{
                height: 0,
                opacity: 0,
                transition: still
                  ? INSTANT
                  : {
                      height: motionTokens.spring.smooth,
                      opacity: { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard },
                    },
              }}
            >
              <div className={cn(settingsStyles.group, styles.card)}>
                <FeatureTour
                  steps={steps}
                  dotsLabel={REMOTE_HOW.dotsLabel}
                  dotLabel={(index, count, title) => fill(REMOTE_HOW.dotLabel, { n: index + 1, count, title })}
                />
                <div className={styles.footer}>
                  <ButtonLink href={REMOTE_HOW.guideUrl} label={REMOTE_HOW.guideLabel}>
                    {REMOTE_HOW.guide}
                    <ArrowUpRight size={14} strokeWidth={1.75} aria-hidden="true" />
                  </ButtonLink>
                </div>
              </div>
            </motion.div>
          ) : null}
        </AnimatePresence>
      </PageSection>
    </div>
  );
}
