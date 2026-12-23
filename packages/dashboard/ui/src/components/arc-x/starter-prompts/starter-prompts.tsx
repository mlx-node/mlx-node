// Adapted from the Arc Pro component starter-prompts (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Shuffle } from 'lucide-react';
import { AnimatePresence, motion, type Transition } from 'motion/react';
import { useId, useState, type ReactElement, type ReactNode } from 'react';

import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import SegmentedControl from '../../arc/segmented-control/segmented-control';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './starter-prompts.module.css';

export interface StarterPrompt {
  id: string;
  /** The id of its {@link StarterPromptGroup}. */
  group: string;
  title: string;
  /** One quiet line under the title. */
  description?: string;
  /** The text for the message box. */
  prompt: string;
}

export interface StarterPromptGroup {
  id: string;
  label: string;
  /** A 14px icon on each card of the group. */
  icon?: ReactNode;
}

export interface StarterPromptsWords {
  /** The first tab: every group. */
  all: string;
  /** The name of the tabs. */
  tabs: string;
  /** Brings the cards that are not on screen. */
  more: string;
  /** Read out after it. */
  showing: string;
}

export const STARTER_PROMPTS_WORDS: StarterPromptsWords = {
  all: 'All',
  tabs: 'Show ideas for',
  more: 'Shuffle',
  showing: 'Showing other ideas',
};

export interface StarterPromptsProps {
  /** The hello line. */
  title: string;
  /** One quiet line under it. */
  description?: ReactNode;
  /** The tabs, in order. A group with no prompt has no tab, and a prompt with no group does not show. */
  groups: readonly StarterPromptGroup[];
  /** Within a group they show in this order. */
  prompts: readonly StarterPrompt[];
  /** Cards on screen at once. Default 4. */
  count?: number;
  /** The card whose text is in the message box now. */
  pickedId?: string | null;
  disabled?: boolean;
  onPick: (prompt: StarterPrompt) => void;
  words?: Partial<StarterPromptsWords>;
}

const ALL = '';
const DEFAULT_COUNT = 4;

/** One prompt of each group in turn, so the first page shows the range. */
function interleave(prompts: readonly StarterPrompt[], groups: readonly StarterPromptGroup[]): StarterPrompt[] {
  const buckets = groups.map((group) => prompts.filter((prompt) => prompt.group === group.id));
  const out: StarterPrompt[] = [];
  for (let round = 0; buckets.some((bucket) => round < bucket.length); round += 1) {
    for (const bucket of buckets) if (round < bucket.length) out.push(bucket[round]!);
  }
  return out;
}

/**
 * The hello card of an empty thread: a greeting and starter cards in groups. A press on a card hands its text to the
 * page. Shuffle goes through the rest in order, so every card comes before one comes again.
 */
export function StarterPrompts({
  title,
  description,
  groups,
  prompts,
  count = DEFAULT_COUNT,
  pickedId = null,
  disabled = false,
  onPick,
  words: ownWords,
}: StarterPromptsProps): ReactElement {
  const words = { ...STARTER_PROMPTS_WORDS, ...ownWords };
  const still = useStaticMotion();
  const titleId = `${useId()}-title`;
  const [picked, setPicked] = useState(ALL);
  const [from, setFrom] = useState(0);
  const [turns, setTurns] = useState(0);

  const shownGroups = groups.filter((item) => prompts.some((prompt) => prompt.group === item.id));
  const group = shownGroups.some((item) => item.id === picked) ? picked : ALL;
  const mixed = interleave(prompts, shownGroups);
  const pool = group === ALL ? mixed : mixed.filter((prompt) => prompt.group === group);
  const start = pool.length === 0 ? 0 : from % pool.length;
  const visible = [...pool.slice(start), ...pool.slice(0, start)].slice(0, count);
  const canShuffle = pool.length > count;
  const groupLabel = shownGroups.find((item) => item.id === group)?.label ?? words.all;

  // Every card is written in place: the frames stay, and only what is in them crossfades, one after the other.
  const enter = (index: number): Transition =>
    still
      ? { duration: 0 }
      : { ...motionX.swap.in, delay: 0.06 + index * motionTokens.stagger.item, ease: [...motionTokens.ease.enter] };
  const leave = (index: number): Transition =>
    still
      ? { duration: 0 }
      : { ...motionX.swap.out, delay: index * motionTokens.stagger.item, ease: [...motionTokens.ease.standard] };

  return (
    <section className={styles.root} aria-labelledby={titleId}>
      <header className={styles.header}>
        <h2 id={titleId} className={styles.title}>
          {title}
        </h2>
        {description === undefined ? null : <p className={styles.description}>{description}</p>}
      </header>

      {pool.length === 0 ? null : (
        <>
          <div className={styles.toolbar}>
            {shownGroups.length < 2 ? null : (
              <SegmentedControl
                className={styles.tabs}
                label={words.tabs}
                options={[
                  { value: ALL, label: words.all },
                  ...shownGroups.map((item) => ({ value: item.id, label: item.label })),
                ]}
                value={group}
                onValueChange={(next) => {
                  setPicked(next);
                  setFrom(0);
                }}
              />
            )}
            {canShuffle ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className={styles.shuffle}
                aria-label={words.more}
                onClick={() => {
                  setFrom(start + count);
                  setTurns(turns + 1);
                }}
              >
                <Shuffle size={16} strokeWidth={1.75} aria-hidden="true" />
                <span className={styles.shuffleLabel}>{words.more}</span>
              </Button>
            ) : null}
          </div>

          <ul className={styles.grid} aria-label={groupLabel}>
            {visible.map((prompt, index) => {
              const info = shownGroups.find((item) => item.id === prompt.group);
              return (
                <li key={index} className={styles.slot}>
                  <button
                    type="button"
                    className={styles.card}
                    data-picked={pickedId === prompt.id || undefined}
                    disabled={disabled}
                    aria-label={
                      prompt.description === undefined ? prompt.title : `${prompt.title}. ${prompt.description}`
                    }
                    onClick={() => onPick(prompt)}
                  >
                    <AnimatePresence initial={false}>
                      <motion.span
                        key={prompt.id}
                        className={styles.content}
                        aria-hidden="true"
                        initial={still ? { opacity: 0 } : { opacity: 0, y: motionX.swap.rise }}
                        animate={{ opacity: 1, y: 0, transition: enter(index) }}
                        exit={{ opacity: 0, transition: leave(index) }}
                      >
                        <span className={styles.meta}>
                          {info?.icon === undefined ? null : <span className={styles.icon}>{info.icon}</span>}
                          {info?.label}
                        </span>
                        <span className={styles.cardTitle}>{prompt.title}</span>
                        {prompt.description === undefined ? null : (
                          <span className={styles.cardDescription}>{prompt.description}</span>
                        )}
                      </motion.span>
                    </AnimatePresence>
                  </button>
                </li>
              );
            })}
            {Array.from({ length: Math.min(count, mixed.length) - visible.length }, (_, index) => (
              <li key={`rest-${index}`} className={styles.slot} data-empty="" aria-hidden="true" />
            ))}
          </ul>
        </>
      )}
      <span className={styles.srOnly} role="status" aria-live="polite">
        {turns === 0 ? '' : <span key={turns}>{words.showing}</span>}
      </span>
    </section>
  );
}
