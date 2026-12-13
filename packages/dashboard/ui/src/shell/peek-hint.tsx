import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import { type CSSProperties, type ReactElement, useEffect, useLayoutEffect, useRef, useState } from 'react';

import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { motionTokens } from '../components/arc/motion-tokens';
import {
  HINT_WIDTH_MIN,
  type HintBox,
  hintKeyPlace,
  type HintModel,
  type HintPlace,
  hintPlace,
} from '../lib/peek-signin-view';
import { WEB } from '../lib/web-strings';
import { Row } from './peek-key';
import styles from './peek-signin.module.css';

export interface PeekHintProps {
  /** Null: no hint. */
  model: HintModel | null;
  /** The tab's `<webview>`: a field of its top frame maps onto its box. */
  page: HTMLElement | null;
  /** The key's slot in the address pill: the hint for a field of a subframe hangs under it. */
  keyAnchor: HTMLElement | null;
  /** A login row, by the show's {@link HintModel.key} and its book id. */
  onPick: (show: string, id: string) => void;
  /** A press on the hint began (true) or ended (false), so the field's blur it may cause keeps the hint until its click. */
  onPress: (down: boolean) => void;
}

const fade = { duration: motionTokens.duration.fast, ease: [...motionTokens.ease.enter] } as const;
const exit = { duration: motionTokens.duration.fast, ease: [...motionTokens.ease.standard] } as const;

/** A {@link HintPlace} in a layer this tall: a panel above its field hangs from its bottom edge. */
interface Spot extends HintPlace {
  layer: number;
}

function boxIn(element: Element, layer: DOMRect): HintBox {
  const box = element.getBoundingClientRect();
  return { x: box.left - layer.left, y: box.top - layer.top, width: box.width, height: box.height };
}

function sameSpot(a: Spot | null, b: Spot | null): boolean {
  if (a === null || b === null) return a === b;
  return (
    a.x === b.x &&
    a.y === b.y &&
    a.width === b.width &&
    a.maxHeight === b.maxHeight &&
    a.origin === b.origin &&
    a.layer === b.layer
  );
}

/**
 * The hint under a focused login field of the page: the book logins for its form, drawn by the app over the page. A
 * row opens the approval sheet, as the picker's does; the hint never fills. It never takes the focus, and a press on
 * it keeps the focus where it is (in the page's field): it is for the pointer, and ⌥⌘L opens the key menu for the
 * keyboard, which the live line says once per show.
 */
export function PeekHint({ model, page, keyAnchor, onPick, onPress }: PeekHintProps): ReactElement {
  const still = useStaticMotion();
  const layer = useRef<HTMLDivElement | null>(null);
  const [spot, setSpot] = useState<Spot | null>(null);
  /** Changes when the layer changes size: the pane was resized, or a line under the toolbar came or went. */
  const [resized, setResized] = useState(0);
  /** Ends the press in progress. */
  const release = useRef<(() => void) | null>(null);

  useEffect(() => {
    const node = layer.current;
    if (node === null) return;
    const observer = new ResizeObserver(() => setResized((n) => n + 1));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  useEffect(() => () => release.current?.(), []);

  useLayoutEffect(() => {
    const root = layer.current;
    if (model === null || root === null) return;
    const bounds = root.getBoundingClientRect();
    let place: HintPlace | null = null;
    if (page !== null && model.form.top) {
      const scale = page.clientWidth / model.field.viewport.width;
      place = hintPlace(boxIn(page, bounds), scale, model.field.rect);
    } else if (page !== null && keyAnchor !== null) {
      // A subframe does not know where it sits in the page, so its field's box maps onto nothing the app knows: the
      // hint hangs under the key instead. Its field's box only says whether the field is in the page's view: the frame
      // sends none while it is out of it, its own frame scrolled off the page included.
      place = hintKeyPlace(boxIn(page, bounds), boxIn(keyAnchor, bounds));
    }
    const next = place === null ? null : { ...place, layer: bounds.height };
    setSpot((was) => (sameSpot(was, next) ? was : next));
  }, [model, page, keyAnchor, resized]);

  const press = (): void => {
    release.current?.();
    const end = (): void => {
      window.removeEventListener('pointerup', end, true);
      window.removeEventListener('pointercancel', end, true);
      release.current = null;
      // After the click this press makes, which comes in the same task as its pointerup: the row is still there.
      setTimeout(() => onPress(false), 0);
    };
    window.addEventListener('pointerup', end, true);
    window.addEventListener('pointercancel', end, true);
    release.current = end;
    onPress(true);
  };

  // No spot: no room on the field's side for one row, so the panel stays hidden.
  const style: CSSProperties =
    spot === null
      ? { visibility: 'hidden', width: HINT_WIDTH_MIN }
      : {
          left: spot.x,
          ...(spot.origin === 'bottom left' ? { bottom: spot.layer - spot.y } : { top: spot.y }),
          width: spot.width,
          maxHeight: spot.maxHeight,
          transformOrigin: spot.origin,
        };

  return (
    <div ref={layer} className={styles.hintLayer}>
      <AnimatePresence>
        {model === null ? null : (
          <HintPanel
            key={model.key}
            model={model}
            style={style}
            still={still}
            onPick={onPick}
            onPress={press}
            onLeave={() => release.current?.()}
          />
        )}
      </AnimatePresence>
      <p className={styles.srOnly} role="status">
        {model?.live ?? ''}
      </p>
    </div>
  );
}

/**
 * One show of the hint. Once it is gone it keeps the props of its last render while it fades, so it takes no press
 * from then on: a row of it would name logins of a show that ended.
 */
function HintPanel({
  model,
  style,
  still,
  onPick,
  onPress,
  onLeave,
}: {
  model: HintModel;
  style: CSSProperties;
  still: boolean;
  onPick: (show: string, id: string) => void;
  onPress: () => void;
  onLeave: () => void;
}): ReactElement {
  const present = useIsPresent();
  return (
    <motion.div
      role="group"
      aria-label={WEB.signIn.hint.label}
      className={styles.hint}
      data-leaving={present ? undefined : ''}
      inert={!present}
      style={style}
      initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.98 }}
      animate={still ? { opacity: 1 } : { opacity: 1, scale: 1 }}
      exit={{ opacity: 0, transition: exit }}
      transition={still ? fade : { ...motionTokens.spring.snappy, opacity: fade }}
      // The press keeps the focus where it is: the page's field, not this panel.
      onMouseDown={(event) => event.preventDefault()}
      onPointerDown={onPress}
      // Off the hint, the press clicks no row: the field's blur may take the hint away now.
      onPointerLeave={onLeave}
    >
      {model.rows.map((row) => (
        <Row
          key={row.id}
          letter={row.letter}
          title={row.title}
          user={row.user}
          line={row.line}
          dimmed={row.missing}
          tabIndex={-1}
          onPick={() => onPick(model.key, row.id)}
        />
      ))}
      {model.more === null ? null : <p className={styles.pickHead}>{model.more}</p>}
      {model.foot === null ? null : <p className={styles.pickHead}>{model.foot}</p>}
    </motion.div>
  );
}
