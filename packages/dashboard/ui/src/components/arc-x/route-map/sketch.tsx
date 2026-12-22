import { animate, AnimatePresence, frame, motion } from 'motion/react';
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { useFonts } from '../../../theme/fonts';
import { motionTokens } from '../../arc/motion-tokens';
import { useChartSize } from '../chart/use-chart-size';
import { useSprings, type Vectors } from '../chart/use-springs';
import { useTextSizes } from '../chart/use-text-sizes';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { useOwnHeight } from '../stage-swap/use-own-height';
import { WayIcon } from '../way-icon/way-icon';
import type { Way } from '../way-icon/ways';
import {
  areaNames,
  freeCorner,
  holds,
  legs,
  marks,
  names,
  on,
  type Box,
  type Corner,
  type Leg,
  type Mark,
  type Point,
  type Size,
} from './labels';
import { legPath, softPath } from './shapes';
import styles from './sketch.module.css';
import type { RouteArea, RouteMove, RoutePlace, RouteStop } from './types';

export interface SketchProps {
  stops: readonly RouteStop[];
  places: readonly (RoutePlace & Point)[];
  height: number;
  areas: readonly RouteArea[];
  picked: string;
  move: RouteMove | null;
  /** The stops were here before the map: it opens over them. */
  opens: boolean;
  onPick: (id: string) => void;
}

/** Under the map. */
const BELOW = 12;
/** The side of a mark with no words. */
const ICON = 20;
/** A press this far from the middle of a place still hits it. */
const REACH = 16;
/** The springs count in px: a share in hundredths moves as finely. */
const OPEN = 100;

const { route } = motionX;
const { duration, spring } = motionTokens;

type Line = 'road' | 'rail' | 'cable' | 'ship' | 'flight' | 'bike' | 'walk';

const LINES: Readonly<Record<Way, Line>> = {
  walk: 'walk',
  bike: 'bike',
  car: 'road',
  taxi: 'road',
  bus: 'road',
  train: 'rail',
  metro: 'rail',
  tram: 'rail',
  cablecar: 'cable',
  ship: 'ship',
  flight: 'flight',
};

/** A label that goes this far from its place beside a circle, a line or an area does not glide there: it comes in anew. */
const FAR = 12;

interface Layout {
  points: Point[];
  height: number;
  marks: (Mark | null)[];
  shapes: Point[][];
  /** What is under the middle of each name. */
  under: (RouteArea['kind'] | undefined)[];
  sketch: Corner;
  /** Where each label that has room stands, from the point it goes with. */
  labels: Map<string, Point & { middle: Point }>;
}

interface Spot extends Point {
  middle: Point;
  hidden: boolean;
  /** Another number is another place. */
  serial: number;
}

const middleOf = (shape: readonly Point[]): Point => ({
  x: shape.reduce((sum, p) => sum + p.x, 0) / shape.length,
  y: shape.reduce((sum, p) => sum + p.y, 0) / shape.length,
});

/** The map of a way: areas, a line for each leg, a numbered circle for each place, and the words that have room. */
export function Sketch(props: SketchProps): ReactElement {
  const { stops, places, height, areas, picked, move } = props;
  const still = useStaticMotion();
  const own = useOwnHeight();
  const stage = own.ref;
  const map = useRef<HTMLDivElement>(null);
  const probe = useRef<HTMLDivElement>(null);
  const elements = useRef(new Map<string, Element>());
  // 0 in a hidden tab: a label has no size there, so all are read again when it shows.
  const width = useChartSize(stage, 0);
  // The words of an answer have the family of the reading font.
  const { ui, reading } = useFonts().settings;
  const type = `${ui.family} ${reading.family} ${String(ui.size)}`;

  const signature = [
    width === 0 ? '' : type,
    ...places.map((place) => place.name),
    '',
    ...stops.map((stop) => `${stop.way ?? ''} ${stop.leg ?? ''}`),
    '',
    ...areas.map((area) => area.name ?? ''),
  ].join('\u0000');
  const sizes = useTextSizes(probe, signature);
  const layout = useMemo((): Layout | null => {
    if (width === 0 || sizes === null || sizes.signature !== signature) return null;
    const size = (key: string): Size => {
      const found = sizes.byKey.get(key);
      return { w: found?.width ?? 0, h: found?.height ?? 0 };
    };
    const frameOf = { w: width, h: Math.round(height * width) };
    const points = places.map((place) => ({ x: Math.round(place.x * width), y: Math.round(place.y * width) }));
    const lines = legs(
      points,
      stops.map((stop) => stop.place),
    );
    const nameBoxes = names(
      frameOf,
      points,
      places.map((_, i) => size(`name ${String(i)}`)),
      lines,
    );
    const wayMarks = marks(
      frameOf,
      points,
      stops
        .slice(1)
        .map((stop, i) => (stop.way === undefined && stop.leg === undefined ? null : size(`mark ${String(i + 1)}`))),
      ICON,
      lines,
      nameBoxes,
    );
    const shapes = areas.map((area) => area.shape.map((p) => ({ x: p.x * width, y: p.y * width })));
    const taken = [...nameBoxes, ...wayMarks.map((mark) => mark?.box ?? null)];
    const areaBoxes = areaNames(
      frameOf,
      shapes,
      areas.map((area, i) => (area.name === undefined ? null : size(`area ${String(i)}`))),
      points,
      lines,
      taken,
    );
    const labels: Layout['labels'] = new Map();
    const stand = (key: string, from: Point, box: Box | null | undefined): void => {
      if (box === null || box === undefined) return;
      labels.set(key, {
        x: Math.round(box.x) - from.x,
        y: Math.round(box.y) - from.y,
        middle: { x: box.x + box.w / 2 - from.x, y: box.y + box.h / 2 - from.y },
      });
    };
    places.forEach((place, i) => stand(`name ${place.name}`, points[i], nameBoxes[i]));
    lines.forEach((line, i) => stand(`mark ${stops[i + 1].id}`, on(line, 0.5), wayMarks[i]?.box));
    shapes.forEach((shape, i) => stand(`area name ${String(i)}`, middleOf(shape), areaBoxes[i]));
    return {
      points,
      height: frameOf.h,
      marks: wayMarks,
      shapes,
      labels,
      under: nameBoxes.map((box) => {
        if (box === null) return undefined;
        const middle = { x: box.x + box.w / 2, y: box.y + box.h / 2 };
        return areas.findLast((_, i) => holds(shapes[i], middle))?.kind;
      }),
      sketch: freeCorner(frameOf, size('sketch'), points, lines, [...taken, ...areaBoxes]),
    };
  }, [sizes, signature, width, height, places, stops, areas]);

  const [held, setHeld] = useState({ layout, width, spots: new Map<string, Spot>() });
  let { spots } = held;
  if (layout !== null && layout !== held.layout) {
    const before = spots;
    spots = new Map(Array.from(before, ([key, spot]) => [key, { ...spot, hidden: true }]));
    for (const [key, label] of layout.labels) {
      const old = before.get(key);
      const moved =
        old !== undefined &&
        !old.hidden &&
        width === held.width &&
        Math.hypot(label.middle.x - old.middle.x, label.middle.y - old.middle.y) > FAR;
      spots.set(key, { ...label, hidden: false, serial: (old?.serial ?? 0) + (moved ? 1 : 0) });
    }
    setHeld({ layout, width, spots });
  }

  /** The share of each line that is drawn, for those that still grow. */
  const shares = useRef(new Map<string, number>());
  const trip = useRef<{ id: string; share: number } | null>(null);
  const shown = useRef<Vectors>(new Map());
  const opening = useRef(false);

  const draw = (): void => {
    const at = shown.current;
    const find = (key: string): Element | undefined => elements.current.get(key);
    const put = (key: string, to: Point): void => {
      const element = find(key);
      if (!(element instanceof HTMLElement)) return;
      element.style.transform = `translate(${to.x.toFixed(2)}px, ${to.y.toFixed(2)}px)`;
    };
    const beside = (key: string, from: Point): void => {
      const spot = spots.get(key);
      if (spot !== undefined) put(key, { x: from.x + spot.x, y: from.y + spot.y });
    };
    const [tall] = at.get('height') ?? [];
    const [open] = at.get('open') ?? [];
    if (tall === undefined || open === undefined || stage.current === null || map.current === null) return;
    const share = open / OPEN;
    const moves = share < 1 || tall !== layout?.height;
    if (moves !== opening.current) {
      opening.current = moves;
      if (moves) own.onAnimationStart();
      else own.onAnimationComplete();
    }
    stage.current.style.height = share < 1 ? `${(tall * share).toFixed(2)}px` : '';
    stage.current.style.marginBottom = `${(BELOW * share).toFixed(2)}px`;
    stage.current.style.opacity = share < 1 ? share.toFixed(3) : '';
    map.current.style.height = `${tall.toFixed(2)}px`;

    areas.forEach((_, i) => {
      const flat = at.get(`area ${String(i)}`);
      if (flat === undefined) return;
      const points = Array.from({ length: flat.length / 2 }, (__, n) => ({ x: flat[2 * n], y: flat[2 * n + 1] }));
      find(`area ${String(i)}`)?.setAttribute('d', softPath(points));
      beside(`area name ${String(i)}`, middleOf(points));
    });
    const points: Point[] = [];
    for (const place of places) {
      const [x, y] = at.get(`place ${place.name}`) ?? [];
      if (y === undefined) return;
      const point = { x, y };
      points.push(point);
      put(`place ${place.name}`, point);
      beside(`name ${place.name}`, point);
    }
    const lines = legs(
      points,
      stops.map((stop) => stop.place),
    );
    lines.forEach((line, i) => {
      const { id } = stops[i + 1];
      find(`leg ${id}`)?.setAttribute('d', legPath(line, shares.current.get(id)));
      beside(`mark ${id}`, on(line, 0.5));
    });
    const dot = find('trip');
    if (!(dot instanceof HTMLElement)) return;
    const now = trip.current;
    const line: Leg | undefined = now === null ? undefined : lines[stops.findIndex((stop) => stop.id === now.id) - 1];
    dot.toggleAttribute('data-on', line !== undefined);
    if (now === null || line === undefined) return;
    put('trip', on(line, now.share));
  };
  const latest = useRef(draw);
  useLayoutEffect(() => {
    latest.current = draw;
  });
  const redraw = useCallback(() => latest.current(), []);
  const onShare = useCallback(
    (id: string, share: number) => {
      if (share < 1) shares.current.set(id, share);
      else shares.current.delete(id);
      frame.render(redraw);
    },
    [redraw],
  );

  const target =
    layout === null
      ? null
      : new Map<string, readonly number[]>([
          ['open', [OPEN]],
          ['height', [layout.height]],
          ...places.map((place, i) => [`place ${place.name}`, [layout.points[i].x, layout.points[i].y]] as const),
          ...layout.shapes.map((shape, i) => [`area ${String(i)}`, shape.flatMap(({ x, y }) => [x, y])] as const),
        ]);
  const { opens } = props;
  useSprings(target, {
    spring: route.glide,
    grain: 0.05,
    jump: `${String(width)} ${type}`,
    born: (key, _, first) => (first && key === 'open' && opens ? [0] : null),
    paint: (now) => {
      shown.current = now;
      draw();
    },
  });

  const [ping, setPing] = useState<{ place: string; serial: number } | null>(null);
  const travels = useRef(props.stops);
  useLayoutEffect(() => {
    travels.current = stops;
  });
  useEffect(() => {
    if (move === null || still) return;
    const { id, serial } = move;
    const index = travels.current.findIndex((stop) => stop.id === id);
    if (index === -1) return;
    const step = (share: number): void => {
      trip.current = { id, share };
      frame.render(redraw);
    };
    const end = (): void => {
      trip.current = null;
      frame.render(redraw);
    };
    const run = animate(0, 1, {
      ...route.trip,
      duration: index === 0 ? 0 : route.trip.duration,
      onUpdate: step,
      onComplete: () => {
        end();
        setPing({ place: travels.current.find((stop) => stop.id === id)?.name ?? '', serial });
      },
    });
    return () => {
      run.stop();
      end();
    };
  }, [move, still, redraw]);

  const at = (key: string) => (node: Element | null) => {
    if (node === null) elements.current.delete(key);
    else elements.current.set(key, node);
  };

  const now = stops.findIndex((stop) => stop.id === picked);
  const onClick = (event: MouseEvent<HTMLDivElement>): void => {
    const edge = event.currentTarget.getBoundingClientRect();
    const spot = { x: event.clientX - edge.left, y: event.clientY - edge.top };
    let hit = -1;
    let near = REACH;
    for (const [i, place] of places.entries()) {
      const [x, y] = shown.current.get(`place ${place.name}`) ?? [];
      const far = y === undefined ? Infinity : Math.hypot(spot.x - x, spot.y - y);
      if (far > near) continue;
      hit = i;
      near = far;
    }
    if (hit === -1) return;
    // A place with more than one visit: each press goes to the next one.
    const visits = stops.filter((stop) => stop.place === hit);
    const next = visits.find((stop) => stops.indexOf(stop) > now) ?? visits[0];
    props.onPick((stops[now]?.place === hit ? next : visits[0]).id);
  };

  const fade = still ? duration.instant : duration.standard;
  /** When the place a stop goes to is there: its line has come to it. */
  const arrival = (stop: RouteStop): number | undefined =>
    stop.delay === undefined ? undefined : stop.delay + (stops[0] === stop || still ? 0 : route.leg.duration);
  /** A label at another place comes in now, and one at its first place with what it goes with. */
  const anew = (spot: Spot | undefined, delay: number | undefined): number | undefined =>
    spot !== undefined && spot.serial > 0 ? 0 : delay;
  const named = areas.flatMap((area) => (area.name === undefined ? [] : [area.name]));

  return (
    <div ref={stage} className={styles.stage}>
      <div
        ref={map}
        className={styles.map}
        role="img"
        aria-label={[fill(CHAT.genui.sketchMap, { count: places.length }), ...named].join(', ')}
        onClick={onClick}
      >
        <svg className={styles.svg} aria-hidden="true" focusable="false">
          <AnimatePresence initial={false}>
            {areas.map((area, i) => (
              <motion.path
                key={i}
                ref={at(`area ${String(i)}`)}
                className={styles.area}
                data-kind={area.kind}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ duration: fade }}
              />
            ))}
          </AnimatePresence>
          <AnimatePresence>
            {stops.slice(1).map((stop, i) => (
              <LegLine
                key={stop.id}
                id={stop.id}
                line={stop.way === undefined ? 'road' : LINES[stop.way]}
                lit={now === i + 1 || now === i}
                delay={stop.delay}
                still={still}
                hold={at(`leg ${stop.id}`)}
                onShare={onShare}
              />
            ))}
          </AnimatePresence>
        </svg>
        <span ref={at('trip')} className={styles.trip} />
        {areas.map((area, i) => {
          const spot = spots.get(`area name ${String(i)}`);
          return area.name === undefined ? null : (
            <span
              key={`${String(i)} ${String(spot?.serial)}`}
              ref={at(`area name ${String(i)}`)}
              className={styles.spot}
              data-hidden={spot?.hidden === false ? undefined : ''}
            >
              <Fade delay={anew(spot, undefined)} time={fade}>
                <span className={styles.areaName} data-kind={area.kind}>
                  {area.name}
                </span>
              </Fade>
            </span>
          );
        })}
        {stops.slice(1).map((stop, i) => {
          const spot = spots.get(`mark ${stop.id}`);
          const words = layout?.marks[i]?.words !== false;
          const room = spot?.hidden === false && (words || stop.way !== undefined);
          return (
            <span
              key={`${stop.id} ${String(spot?.serial)}`}
              ref={at(`mark ${stop.id}`)}
              className={styles.spot}
              data-hidden={room ? undefined : ''}
            >
              <Fade
                delay={anew(spot, stop.delay === undefined ? undefined : stop.delay + route.leg.duration / 2)}
                time={fade}
              >
                <MarkFace way={stop.way} leg={words ? stop.leg : undefined} lit={now === i + 1 || now === i} />
              </Fade>
            </span>
          );
        })}
        {places.map((place, i) => {
          const first = stops.find((stop) => stop.place === i);
          const spot = spots.get(`name ${place.name}`);
          return (
            <span
              key={`${place.name} ${String(spot?.serial)}`}
              ref={at(`name ${place.name}`)}
              className={styles.spot}
              data-hidden={spot?.hidden === false ? undefined : ''}
            >
              <Fade delay={anew(spot, first === undefined ? undefined : arrival(first))} time={fade}>
                <span
                  className={styles.name}
                  data-over={layout?.under[i]}
                  data-picked={stops[now]?.place === i ? '' : undefined}
                >
                  {place.name}
                </span>
              </Fade>
            </span>
          );
        })}
        <AnimatePresence>
          {places.map((place, i) => {
            const visits = stops.filter((stop) => stop.place === i);
            return (
              <PlaceDot
                key={place.name}
                number={i + 1}
                tone={visits.find((stop) => stop.tone !== 'neutral')?.tone ?? 'neutral'}
                picked={stops[now]?.place === i}
                delay={visits[0] === undefined ? undefined : arrival(visits[0])}
                ping={ping?.place === place.name ? ping.serial : null}
                still={still}
                hold={at(`place ${place.name}`)}
              />
            );
          })}
        </AnimatePresence>
        <span key={layout?.sketch} className={styles.sketch} data-corner={layout?.sketch}>
          {CHAT.genui.sketch}
        </span>
      </div>
      <div ref={probe} className={styles.probe} aria-hidden="true">
        {places.map((place, i) => (
          <span key={place.name} className={styles.name} data-size={`name ${String(i)}`}>
            {place.name}
          </span>
        ))}
        {stops.map((stop, i) => (
          <MarkFace key={stop.id} way={stop.way} leg={stop.leg} size={`mark ${String(i)}`} />
        ))}
        {areas.map((area, i) => (
          <span key={i} className={styles.areaName} data-size={`area ${String(i)}`}>
            {area.name}
          </span>
        ))}
        <span className={styles.sketch} data-size="sketch">
          {CHAT.genui.sketch}
        </span>
      </div>
    </div>
  );
}

/** Words that come with a line or a place: they fade in when it is there. */
function Fade(props: { delay: number | undefined; time: number; children: ReactNode }): ReactElement {
  const [delay] = useState(props.delay);
  return (
    <motion.span
      className={styles.fade}
      initial={delay === undefined ? false : { opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: props.time, delay }}
    >
      {props.children}
    </motion.span>
  );
}

/** How a leg is made, in its middle: the icon and the words, or what of them has room. */
function MarkFace(props: { way: Way | undefined; leg?: string; lit?: boolean; size?: string }): ReactElement {
  const { way, leg } = props;
  return (
    <span
      className={styles.mark}
      data-words={leg === undefined ? undefined : ''}
      data-lit={props.lit === true ? '' : undefined}
      data-size={props.size}
    >
      {way === undefined ? null : <WayIcon way={way} />}
      {leg === undefined ? null : <span className={styles.leg}>{leg}</span>}
    </span>
  );
}

function LegLine(props: {
  id: string;
  line: Line;
  lit: boolean;
  delay: number | undefined;
  still: boolean;
  hold: (node: Element | null) => void;
  onShare: (id: string, share: number) => void;
}): ReactElement {
  const { id, still, onShare } = props;
  const [delay] = useState(props.delay);
  useLayoutEffect(() => {
    if (delay === undefined || still) return;
    onShare(id, 0);
    const run = animate(0, 1, { ...route.leg, delay, onUpdate: (share) => onShare(id, share) });
    return () => {
      run.stop();
      onShare(id, 1);
    };
  }, [id, delay, still, onShare]);
  return (
    <motion.path
      ref={props.hold}
      className={styles.line}
      data-line={props.line}
      data-lit={props.lit ? '' : undefined}
      initial={delay !== undefined && still ? { opacity: 0 } : false}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: still ? duration.instant : duration.fast }}
    />
  );
}

function PlaceDot(props: {
  number: number;
  tone: string;
  picked: boolean;
  delay: number | undefined;
  /** Another number sends the ring once more. */
  ping: number | null;
  still: boolean;
  hold: (node: Element | null) => void;
}): ReactElement {
  const { still } = props;
  const [delay] = useState(props.delay);
  const small = still ? { opacity: 0 } : { opacity: 0, scale: route.from };
  return (
    <span ref={props.hold} className={styles.place}>
      {props.ping === null || still ? null : (
        <motion.span
          key={props.ping}
          className={styles.ping}
          initial={{ opacity: route.ping.opacity, scale: 1 }}
          animate={{ opacity: 0, scale: route.ping.scale }}
          transition={{ duration: route.ping.duration, ease: route.ping.ease }}
        />
      )}
      <motion.span
        className={styles.pop}
        initial={delay === undefined ? false : small}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ ...small, transition: { duration: duration.exit } }}
        transition={still ? { duration: duration.instant, delay } : { ...spring.snappy, delay }}
      >
        <span className={styles.dot} data-tone={props.tone} data-picked={props.picked ? '' : undefined}>
          {props.number}
        </span>
      </motion.span>
    </span>
  );
}
