"use client";
/* Arc Pro (https://uiarc.dev). Licensed under the Arc Pro license, https://uiarc.dev/license.
   Not covered by this repository's MIT license. */

import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import type { PointerEvent as ReactPointerEvent, ReactNode, RefObject } from "react";
import { motion, useAnimationFrame, useMotionValue, useReducedMotion, useScroll, useSpring, useVelocity } from "motion/react";
import type { MotionValue } from "motion/react";
import { ArrowUp, ArrowUpRight, Pause, Play } from "lucide-react";
import { footerMarqueeColumns, footerMarqueeLegal } from "./footer-marquee-data";
import type { FooterMarqueeColumn, FooterMarqueeLink } from "./footer-marquee-data";
import styles from "./footer-marquee.module.css";

const noop = () => () => {};
/** Reduced motion, read only after hydration so the server and first client render agree. */
function useReducedFlag() {
  const hydrated = useSyncExternalStore(noop, () => true, () => false);
  return !!useReducedMotion() && hydrated;
}

export type { FooterMarqueeColumn, FooterMarqueeLink } from "./footer-marquee-data";

export interface FooterMarqueeProps {
  /** The word that scrolls across the footer. */
  wordmark?: string;
  /** One short line under the small brand name. */
  tagline?: string;
  columns?: FooterMarqueeColumn[];
  legal?: FooterMarqueeLink[];
  /** Company name in the copyright line. */
  company?: string;
  /** Headquarters shown with a live local time, e.g. { city: "Zurich", timeZone: "Europe/Zurich" }. Pass null to hide it. */
  location?: { city: string; timeZone: string } | null;
  /** Resting speed in pixels per second. Scroll and drag add to it. */
  speed?: number;
  /** Element whose scroll drives the marquee. Defaults to the window. */
  scrollContainer?: RefObject<HTMLElement | null>;
  /** Called for every link. Links without an href render as buttons and only call this. */
  onNavigate?: (link: FooterMarqueeLink) => void;
  /** Called by Back to top. Defaults to scrolling the scroll container or window to the top. */
  onBackToTop?: () => void;
  year?: number;
  className?: string;
  /** Local (F1): the picture before the small brand name, in place of the star. */
  mark?: ReactNode;
  /** Local (F3): controls at the start of the bottom row's actions, such as a theme switch. */
  tools?: ReactNode;
}

function Link({ link, onNavigate, className }: { link: FooterMarqueeLink; onNavigate?: (link: FooterMarqueeLink) => void; className?: string }) {
  const content = <><span>{link.label}</span>{link.external && <ArrowUpRight className={styles.external} size={13} strokeWidth={2} aria-hidden="true" />}</>;
  const onClick = () => onNavigate?.(link);
  if (link.href) return <a className={className ?? styles.link} href={link.href} onClick={onClick} {...(link.external ? { target: "_blank", rel: "noopener noreferrer" } : {})}>{content}</a>;
  return <button type="button" className={className ?? styles.link} onClick={onClick}>{content}</button>;
}

function Star({ rotate }: { rotate?: MotionValue<number> }) {
  return (
    <motion.svg className={styles.star} viewBox="0 0 100 100" aria-hidden="true" style={rotate ? { rotate } : undefined}>
      <path d="M50 0c3 26 12 38 50 50-38 12-47 24-50 50-3-26-12-38-50-50C38 38 47 26 50 0Z" fill="currentColor" />
    </motion.svg>
  );
}

function useClock(timeZone: string | undefined) {
  const [time, setTime] = useState("");
  useEffect(() => {
    if (!timeZone) return;
    const format = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit", timeZone });
    const tick = () => setTime(format.format(new Date()));
    tick();
    const id = window.setInterval(tick, 15000);
    return () => window.clearInterval(id);
  }, [timeZone]);
  return time;
}

const wrap = (min: number, max: number, value: number) => {
  const range = max - min;
  return ((((value - min) % range) + range) % range) + min;
};

/** Local (F2): neighbouring columns of one group, so they render under one title. */
function groupColumns(columns: FooterMarqueeColumn[]) {
  const units: { group?: string; columns: FooterMarqueeColumn[] }[] = [];
  for (const column of columns) {
    const last = units[units.length - 1];
    if (column.group && last?.group === column.group) last.columns.push(column);
    else units.push({ group: column.group, columns: [column] });
  }
  return units;
}

/**
 * A footer whose wordmark runs past in a giant, slow marquee. Scrolling speeds it up and leans it in the scroll
 * direction, dragging scrubs it and throws it with your release velocity, and hovering slows it to a crawl.
 */
export function FooterMarquee({
  wordmark = "Northwind",
  tagline = "Operations software for teams that move physical things.",
  columns = footerMarqueeColumns,
  legal = footerMarqueeLegal,
  company = "Northwind Labs",
  location = { city: "Zurich", timeZone: "Europe/Zurich" },
  speed = 56,
  scrollContainer,
  onNavigate,
  onBackToTop,
  year = new Date().getFullYear(),
  className,
  mark,
  tools,
}: FooterMarqueeProps) {
  const reduced = useReducedFlag();
  const [paused, setPaused] = useState(false);
  const [dragging, setDragging] = useState(false);
  const time = useClock(location?.timeZone);

  const track = useRef<HTMLDivElement>(null);
  const still = useRef<HTMLDivElement>(null);

  // With reduced motion the word stands still, sized to fit the width exactly.
  useLayoutEffect(() => {
    const el = still.current;
    if (!reduced || !el) return;
    const fit = () => {
      const word = el.firstElementChild as HTMLElement | null;
      if (!word) return;
      el.style.fontSize = "100px";
      const room = el.clientWidth - parseFloat(getComputedStyle(el).paddingLeft) - parseFloat(getComputedStyle(el).paddingRight);
      el.style.fontSize = `${(100 * room) / Math.max(1, word.offsetWidth)}px`;
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(el);
    document.fonts?.ready.then(fit).catch(() => {});
    return () => observer.disconnect();
  }, [reduced, wordmark]);
  const copy = useRef<HTMLDivElement>(null);
  const width = useRef(1);
  const x = useMotionValue(0);
  const direction = useRef(-1);
  const hover = useRef(false);
  const slow = useRef(1);
  const fling = useRef(0);
  const drag = useRef<{ id: number; last: number; t: number; v: number } | null>(null);

  const { scrollY } = useScroll(scrollContainer ? { container: scrollContainer } : undefined);
  const scrollVelocity = useVelocity(scrollY);
  // motion: physics springs smooth raw scroll velocity into the marquee speed and lean; they track input, not interface state.
  const smoothVelocity = useSpring(scrollVelocity, { stiffness: 380, damping: 50 });
  const lean = useMotionValue(0);
  const skew = useSpring(lean, { stiffness: 260, damping: 31 });
  // Stars turn with the distance travelled, not the wrapped offset, so they never snap when the loop wraps.
  const starRotate = useMotionValue(0);

  useLayoutEffect(() => {
    const el = copy.current;
    if (!el) return;
    const measure = () => { width.current = el.offsetWidth || 1; };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, [wordmark]);

  useAnimationFrame((_, delta) => {
    if (reduced) return;
    const dt = Math.min(delta, 64) / 1000;
    const scroll = smoothVelocity.get();
    if (Math.abs(scroll) > 20) direction.current = scroll > 0 ? -1 : 1;

    // Hover eases the resting speed down, release eases it back.
    const targetSlow = hover.current ? 0.22 : 1;
    slow.current += (targetSlow - slow.current) * Math.min(1, dt * 5);

    const resting = paused ? 0 : speed * slow.current * direction.current;
    const boost = paused ? 0 : -scroll * 0.35;
    fling.current *= Math.pow(0.04, dt);

    if (!drag.current) {
      const step = (resting + boost + fling.current) * dt;
      x.set(wrap(-width.current, 0, x.get() + step));
      starRotate.set(starRotate.get() + step * 0.25);
    }
    const moving = drag.current ? drag.current.v : resting + boost + fling.current;
    lean.set(Math.max(-14, Math.min(14, -moving / 90)));
  });

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (reduced || drag.current || (event.pointerType === "mouse" && event.button !== 0)) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { id: event.pointerId, last: event.clientX, t: performance.now(), v: 0 };
    fling.current = 0;
    setDragging(true);
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = drag.current;
    if (!state || state.id !== event.pointerId) return;
    const now = performance.now();
    const dx = event.clientX - state.last;
    const dt = Math.max(1, now - state.t);
    state.v = state.v * 0.6 + (dx / dt) * 1000 * 0.4;
    state.last = event.clientX;
    state.t = now;
    x.set(wrap(-width.current, 0, x.get() + dx));
    starRotate.set(starRotate.get() + dx * 0.25);
  };

  const onPointerUp = (event: ReactPointerEvent<HTMLDivElement>) => {
    const state = drag.current;
    if (!state || state.id !== event.pointerId) return;
    const idle = performance.now() - state.t > 90;
    const v = idle ? 0 : state.v;
    fling.current = Math.max(-5000, Math.min(5000, v));
    if (Math.abs(v) > 60) direction.current = v > 0 ? 1 : -1;
    drag.current = null;
    setDragging(false);
  };

  const backToTop = () => {
    if (onBackToTop) return onBackToTop();
    const behavior = reduced ? "auto" : "smooth";
    if (scrollContainer?.current) scrollContainer.current.scrollTo({ top: 0, behavior });
    else window.scrollTo({ top: 0, behavior });
  };

  const words = [0, 1, 2];
  const row = (key: string, ref?: RefObject<HTMLDivElement | null>) => (
    <div className={styles.copy} key={key} ref={ref}>
      {words.map(index => (
        <span className={styles.item} key={index}>
          <span className={index % 2 ? styles.ghost : styles.solid}>{wordmark}</span>
          <Star rotate={reduced ? undefined : starRotate} />
        </span>
      ))}
    </div>
  );

  const column = (item: FooterMarqueeColumn, Title: "h3" | "h4") => (
    <div className={styles.column} key={item.title}>
      <Title>{item.title}</Title>
      <ul>{item.links.map(link => <li key={link.label}><Link link={link} onNavigate={onNavigate} /></li>)}</ul>
    </div>
  );

  return (
    <footer className={`${styles.root}${className ? ` ${className}` : ""}`}>
      <div className={styles.top}>
        <div className={styles.brand}>
          <span className={styles.brandName}>{mark ?? <Star />}{wordmark}</span>
          <p>{tagline}</p>
        </div>
        <nav className={styles.columns} aria-label="Footer">
          {groupColumns(columns).map(unit => unit.group ? (
            <div className={styles.group} key={unit.group} style={{ gridColumn: `span ${unit.columns.length}` }}>
              <h3 className={styles.groupTitle}>{unit.group}</h3>
              {unit.columns.map(item => column(item, "h4"))}
            </div>
          ) : column(unit.columns[0], "h3"))}
        </nav>
      </div>

      {reduced ? (
        <div ref={still} className={styles.staticMark} aria-hidden="true"><span className={styles.solid}>{wordmark}</span></div>
      ) : (
        <>
          {/* Local (F4): without a script the word stands still; the marquee cannot move. */}
          <div className={styles.staticMark} aria-hidden="true" data-nojs-only=""><span className={styles.solid}>{wordmark}</span></div>
          <div
            className={styles.marquee}
            data-dragging={dragging || undefined}
            data-js-only=""
            aria-hidden="true"
            onPointerEnter={event => { if (event.pointerType === "mouse") hover.current = true; }}
            onPointerLeave={() => { hover.current = false; }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
          >
            <motion.div ref={track} className={styles.track} style={{ x, skewX: skew }}>
              {row("a", copy)}
              {row("b")}
            </motion.div>
          </div>
        </>
      )}

      <div className={styles.bottom}>
        <p className={styles.copyright}>© {year} {company}</p>
        <ul className={styles.legal}>{legal.map(link => <li key={link.label}><Link link={link} onNavigate={onNavigate} className={styles.legalLink} /></li>)}</ul>
        {location && <p className={styles.clock}>{location.city} <time data-pending={time ? undefined : ""}>{time || "00:00"}</time></p>}
        <div className={styles.actions} data-js-only="">
          {tools}
          {!reduced && (
            <button type="button" className={styles.iconButton} onClick={() => setPaused(value => !value)} aria-pressed={paused} aria-label={paused ? "Play wordmark motion" : "Pause wordmark motion"}>
              {paused ? <Play size={14} strokeWidth={2} aria-hidden="true" /> : <Pause size={14} strokeWidth={2} aria-hidden="true" />}
            </button>
          )}
          <button type="button" className={styles.pill} onClick={backToTop}><ArrowUp size={14} strokeWidth={2} aria-hidden="true" />Back to top</button>
        </div>
      </div>
    </footer>
  );
}

export default FooterMarquee;
