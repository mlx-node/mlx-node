"use client";
/* Adapted from the Arc free block changelog-feed (https://uiarc.dev/r/changelog-feed.json), MIT. PROVENANCE.md lists
   what changed: one entry per release, the page scrolls instead of a box, no subscribe form, and the server HTML holds
   every release and every change, so the page reads without a script. */

import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { AnimatePresence, motion, useReducedMotion, type Transition, type Variants } from "motion/react";
import { Check, ChevronDown } from "lucide-react";
import { motionTokens } from "../../lib/motion-tokens";
import styles from "./changelog-feed.module.css";

export type ChangelogKind = "new" | "improved" | "fixed";
type Kind = ChangelogKind;
export type ChangelogChange = {
  kind: Kind;
  text: string;
  /** A link after the text, such as the pull request. */
  link?: { href: string; label: string; name: string };
};
/** `media`: drawn under the text (the app's What's new demo of the highlight). */
export type ChangelogHighlight = { title: string; text: string; media?: ReactNode };
export type ChangelogRelease = {
  /** The element id of the release, also its anchor. */
  id: string;
  /** The key of its month in `months`. */
  month: string;
  /** `YYYY-MM-DD`. */
  iso: string;
  /** The date as shown. */
  date: string;
  title: string;
  highlights: ChangelogHighlight[];
  changes: ChangelogChange[];
};
/** `id` is the element id of the month's section, also its anchor. */
export type ChangelogMonth = { key: string; id: string; label: string; short: string };
type Release = ChangelogRelease;
type Month = ChangelogMonth;

const kinds: { id: Kind; label: string }[] = [
  { id: "new", label: "New" },
  { id: "improved", label: "Improved" },
  { id: "fixed", label: "Fixed" },
];
const kindLabel = (kind: Kind) => kinds.find((item) => item.id === kind)!.label;

const blurSoft = `blur(${motionTokens.blur.soft}px)`;
const blurSubtle = `blur(${motionTokens.blur.subtle}px)`;
const none = "blur(0px)";
const instant: Transition = { duration: 0 };

/** Values rise when they grow and fall when they shrink; the outgoing value leaves the opposite way. */
const roll: Variants = {
  enter: (direction: number) => ({ opacity: 0, y: `${direction * 55}%`, filter: blurSubtle }),
  center: { opacity: 1, y: "0%", filter: none },
  exit: (direction: number) => ({ opacity: 0, y: `${direction * -55}%`, filter: blurSubtle }),
};

function RollingNumber({ value, reduce }: { value: number; reduce: boolean }) {
  const [state, setState] = useState({ value, direction: 1 });
  if (state.value !== value) setState({ value, direction: value > state.value ? 1 : -1 });
  return <span className={styles.roll}>
    <AnimatePresence mode="popLayout" initial={false} custom={state.direction}>
      <motion.span key={value} custom={state.direction} variants={roll} initial="enter" animate="center" exit="exit" transition={reduce ? instant : motionTokens.spring.snappy}>{value}</motion.span>
    </AnimatePresence>
  </span>;
}

const plural = (count: number, word: string) => `${count} ${word}${count === 1 ? "" : "s"}`;

function kindSummary(changes: ChangelogChange[]) {
  return kinds
    .map((kind) => ({ kind, count: changes.filter((change) => change.kind === kind.id).length }))
    .filter((item) => item.count > 0)
    .map((item) => `${item.count} ${item.kind.label.toLowerCase()}`)
    .join(", ");
}

function ChangeList({ changes }: { changes: ChangelogChange[] }) {
  return <ul className={styles.changeList}>
    {changes.map((change, index) => <li key={index} className={styles.change}>
      <span className={styles.kind} data-kind={change.kind}><i aria-hidden="true" />{kindLabel(change.kind)}</span>
      <span className={styles.changeText}>
        {change.text}
        {change.link && <>
          {" "}
          <a className={styles.ref} href={change.link.href} aria-label={change.link.name}>{change.link.label}</a>
        </>}
      </span>
    </li>)}
  </ul>;
}

function ReleaseRow({ release, filters, open, onToggle, fadeIn, reduce }: { release: Release; filters: Kind[]; open: boolean; onToggle: (id: string, open: boolean) => void; fadeIn: boolean; reduce: boolean }) {
  const filtered = filters.length > 0;
  const shown = filtered ? release.changes.filter((change) => filters.includes(change.kind)) : release.changes;
  return <li className={styles.entry} id={release.id}>
    <article className={styles.row} aria-labelledby={`${release.id}-title`}>
      <div className={styles.meta}><time dateTime={release.iso}>{release.date}</time></div>
      <div className={styles.body}>
        <h3 id={`${release.id}-title`} className={styles.title}>{release.title}</h3>
        <motion.div
          key={filtered ? filters.join(" ") : "all"}
          className={styles.content}
          initial={fadeIn && !reduce ? { opacity: 0, y: 6, filter: blurSoft } : false}
          animate={{ opacity: 1, y: 0, filter: none }}
          transition={reduce ? instant : { y: motionTokens.spring.smooth, opacity: { duration: motionTokens.duration.standard }, filter: { duration: motionTokens.duration.standard } }}
        >
          {filtered ? <ChangeList changes={shown} /> : <>
            {release.highlights.length > 0 && <ul className={styles.highlights}>
              {release.highlights.map((highlight) => <li key={highlight.title}>
                <p className={styles.highlightTitle}>{highlight.title}</p>
                <p className={styles.highlightText}>{highlight.text}</p>
                {highlight.media !== undefined && <div className={styles.highlightMedia}>{highlight.media}</div>}
              </li>)}
            </ul>}
            <details className={styles.changes} open={open} onToggle={(event) => onToggle(release.id, event.currentTarget.open)}>
              <summary className={styles.summary}>
                <span className={styles.summaryLabel}>{plural(release.changes.length, "change")}</span>
                <span className={styles.summaryKinds}>{kindSummary(release.changes)}</span>
                <ChevronDown className={styles.chevron} size={16} strokeWidth={1.75} aria-hidden="true" />
              </summary>
              <ChangeList changes={release.changes} />
            </details>
          </>}
        </motion.div>
      </div>
    </article>
  </li>;
}

export interface ChangelogFeedProps {
  /** Releases, newest first. Each belongs to one of `months` by key. */
  releases: ChangelogRelease[];
  /** Months, newest first. */
  months: ChangelogMonth[];
  /** Closing line at the end of the list. */
  endNote?: string;
  /** Release ids whose change list is open on first render. Defaults to the newest release. */
  defaultOpen?: string[];
  /** The height of a sticky header above the page, in px: the filter bar sticks under it. */
  stickyTop?: number;
  className?: string;
}

export function ChangelogFeed({ releases, months, endNote, defaultOpen, stickyTop = 0, className }: ChangelogFeedProps) {
  const totalCount = useMemo(() => releases.reduce((sum, release) => sum + release.changes.length, 0), [releases]);
  const kindCounts = useMemo(() => kinds.reduce<Record<Kind, number>>((counts, kind) => ({ ...counts, [kind.id]: releases.reduce((sum, release) => sum + release.changes.filter((change) => change.kind === kind.id).length, 0) }), { new: 0, improved: 0, fixed: 0 }), [releases]);
  const reduce = useReducedMotion() ?? false;
  const [filters, setFilters] = useState<Kind[]>([]);
  const [open, setOpen] = useState<string[]>(() => defaultOpen ?? (releases[0] ? [releases[0].id] : []));
  // No month is marked until the script runs: without it the mark could not follow the scroll.
  const [active, setActive] = useState<string | null>(null);
  const [interacted, setInteracted] = useState(false);
  const barRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const groupRefs = useRef(new Map<string, HTMLElement>());
  const frame = useRef(0);

  const visible = useMemo(() => filters.length === 0 ? releases : releases.filter((release) => release.changes.some((change) => filters.includes(change.kind))), [releases, filters]);
  const shownCount = useMemo(() => filters.length === 0 ? totalCount : visible.reduce((sum, release) => sum + release.changes.filter((change) => filters.includes(change.kind)).length, 0), [filters, visible, totalCount]);
  const groups = useMemo(() => months.map((month) => ({ ...month, items: visible.filter((release) => release.month === month.key) })).filter((group) => group.items.length > 0), [months, visible]);

  /** Where the bar's bottom edge sits while it sticks. */
  const stuckBottom = useCallback(() => stickyTop + (barRef.current?.offsetHeight ?? 0), [stickyTop]);

  const sync = useCallback(() => {
    const list = listRef.current;
    if (!list || groups.length === 0) return;
    const line = stuckBottom() + 24;
    let key = groups[0]!.key;
    for (const group of groups) {
      const element = groupRefs.current.get(group.key);
      if (element && element.getBoundingClientRect().top <= line) key = group.key;
    }
    // A last month too short to reach the line is current once the end of the list is in view.
    if (window.scrollY > 0 && list.getBoundingClientRect().bottom <= window.innerHeight) key = groups[groups.length - 1]!.key;
    setActive(key);
  }, [groups, stuckBottom]);

  const onScroll = useCallback(() => {
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => { frame.current = 0; sync(); });
  }, [sync]);

  useEffect(() => {
    sync();
    window.addEventListener("scroll", onScroll, { passive: true });
    const list = listRef.current;
    const observer = list ? new ResizeObserver(() => onScroll()) : null;
    if (list) observer?.observe(list);
    return () => { window.removeEventListener("scroll", onScroll); observer?.disconnect(); };
  }, [onScroll, sync]);
  useEffect(() => () => cancelAnimationFrame(frame.current), []);

  function toggleFilter(kind: Kind) {
    setInteracted(true);
    setFilters((previous) => previous.includes(kind) ? previous.filter((item) => item !== kind) : kinds.map((item) => item.id).filter((id) => id === kind || previous.includes(id)));
  }
  function clearFilters() { setInteracted(true); setFilters([]); }
  const toggleRelease = useCallback((id: string, next: boolean) => setOpen((previous) => next ? previous.includes(id) ? previous : [...previous, id] : previous.filter((item) => item !== id)), []);
  function jumpTo(event: MouseEvent<HTMLAnchorElement>, key: string, id: string) {
    const element = groupRefs.current.get(key);
    if (!element) return;
    event.preventDefault();
    const top = window.scrollY + element.getBoundingClientRect().top - stuckBottom() - 8;
    window.scrollTo({ top: Math.max(0, top), behavior: reduce ? "auto" : "smooth" });
    history.replaceState(null, "", `#${id}`);
    element.querySelector<HTMLElement>("h2")?.focus({ preventScroll: true });
    setActive(key);
  }

  const shownLabel = filters.length === 0 ? plural(totalCount, "change") : `${shownCount} of ${plural(totalCount, "change")}`;

  return <div className={[styles.feed, className].filter(Boolean).join(" ")} style={{ ["--feed-sticky-top" as string]: `${stickyTop}px` }}>
    <div ref={barRef} className={styles.bar}>
      <div className={styles.chips} role="group" aria-label="Filter by type" data-js-only="">
        {kinds.map((kind) => {
          const on = filters.includes(kind.id);
          return <button key={kind.id} type="button" className={styles.chip} data-kind={kind.id} aria-pressed={on} onClick={() => toggleFilter(kind.id)}>
            <motion.span className={styles.chipMark} aria-hidden="true" initial={false} animate={{ width: on ? 16 : 7, height: on ? 16 : 7 }} transition={reduce ? instant : motionTokens.spring.morph}>
              <motion.span className={styles.chipTick} initial={false} animate={{ opacity: on ? 1 : 0, scale: on ? 1 : 0.7 }} transition={reduce ? instant : { ...motionTokens.spring.snappy, delay: on ? 0.05 : 0 }}><Check size={11} strokeWidth={2.6} /></motion.span>
            </motion.span>
            <span>{kind.label}</span>
            <span className={styles.chipCount}>{kindCounts[kind.id]}</span>
          </button>;
        })}
        <AnimatePresence initial={false}>
          {filters.length > 0 && <motion.button key="clear" type="button" className={styles.clear} onClick={clearFilters} initial={{ opacity: 0, x: reduce ? 0 : -6, filter: reduce ? none : blurSubtle }} animate={{ opacity: 1, x: 0, filter: none }} exit={{ opacity: 0, transition: { duration: reduce ? 0 : motionTokens.duration.instant } }} transition={reduce ? instant : motionTokens.spring.snappy}>Show all</motion.button>}
        </AnimatePresence>
      </div>
      <div className={styles.end}>
        <p className={styles.shown} aria-hidden="true">
          {filters.length > 0 && <><RollingNumber value={shownCount} reduce={reduce} /> of </>}
          {plural(totalCount, "change")}
        </p>
        <p className={styles.srOnly} role="status" aria-live="polite">{interacted ? `Showing ${shownLabel}` : ""}</p>
        <nav className={styles.monthNav} aria-label="Months">
          {groups.map((group) => {
            const selected = group.key === active;
            return <a key={group.key} href={`#${group.id}`} aria-label={group.label} aria-current={selected ? "true" : undefined} onClick={(event) => jumpTo(event, group.key, group.id)}>
              {selected && <motion.span layoutId="changelog-month" className={styles.monthPill} transition={reduce ? instant : motionTokens.spring.morph} />}
              <span className={styles.monthShort}>{group.short}</span>
            </a>;
          })}
        </nav>
      </div>
    </div>

    <div ref={listRef} className={styles.list}>
      {groups.map((group) => <section
        key={group.key}
        id={group.id}
        className={styles.group}
        aria-labelledby={`${group.id}-title`}
        ref={(element: HTMLElement | null) => { if (element) groupRefs.current.set(group.key, element); else groupRefs.current.delete(group.key); }}
      >
        <h2 id={`${group.id}-title`} className={styles.groupTitle} tabIndex={-1}>{group.label}</h2>
        <ol className={styles.entries}>
          {group.items.map((release) => <ReleaseRow key={release.id} release={release} filters={filters} open={open.includes(release.id)} onToggle={toggleRelease} fadeIn={interacted} reduce={reduce} />)}
        </ol>
      </section>)}
      {endNote && <p className={styles.endCap}>{endNote}</p>}
    </div>
  </div>;
}

export default ChangelogFeed;
