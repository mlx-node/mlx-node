import type { ReactNode } from 'react';

import { Fit } from './Fit';
import mf from './MockFigure.module.css';
import {
  CAPTION_ATTRIBUTE,
  FIGURE_MODES,
  MODES_ATTRIBUTE,
  OFF_ATTRIBUTE,
  SCENE,
  VIEW_ATTRIBUTE,
  type FigureMode,
} from './modes';
import styles from './ModesFigure.module.css';
import { PHONE_WIDTH } from './phone/phone-size';

export interface ModeView {
  /** What a screen reader gets for this window: one image with this sentence. No numbers. */
  label: string;
  caption: ReactNode;
  /** The computer's window. */
  desktop: ReactNode;
  /** The same conversation on the phone. */
  phone: ReactNode;
}

/**
 * One conversation on two devices, Portato's window and the phone beside it, for Chat and for Work in one place: the
 * shown pair on top, the other hidden but still in the layout, so a switch never moves the page. The server HTML shows
 * Chat; `control` (the island that switches them) is drawn over the window's own switch. A page with no room for both
 * devices shows the window, and a phone shows the phone.
 */
export function ModesFigure({
  views,
  control,
  max,
}: {
  views: Record<FigureMode, ModeView>;
  control: ReactNode;
  max: number;
}) {
  return (
    <figure className={mf.figure} style={{ maxWidth: max }} {...{ [MODES_ATTRIBUTE]: '' }}>
      <div className={styles.stage}>
        {control}
        <div className={styles.views}>
          {FIGURE_MODES.map((mode) => (
            <div
              key={mode}
              className={styles.view}
              role="img"
              aria-label={views[mode].label}
              {...{ [VIEW_ATTRIBUTE]: mode, [OFF_ATTRIBUTE]: mode === 'chat' ? undefined : '' }}
            >
              <div className={`${mf.wide} ${styles.scene}`}>
                <Fit min={SCENE.width} max={SCENE.width}>
                  <div className={styles.devices} style={{ gap: SCENE.gap }}>
                    <div className={mf.frame} style={{ width: SCENE.window }}>
                      {views[mode].desktop}
                    </div>
                    <div className={styles.phone} style={{ zoom: SCENE.phone / PHONE_WIDTH }}>
                      {views[mode].phone}
                    </div>
                  </div>
                </Fit>
              </div>
              <div className={`${mf.wide} ${styles.alone}`}>
                <div className={mf.frame}>
                  <Fit min={SCENE.window} max={SCENE.window}>
                    {views[mode].desktop}
                  </Fit>
                </div>
              </div>
              <div className={styles.hand}>
                <Fit min={PHONE_WIDTH} max={PHONE_WIDTH}>
                  <div className={styles.phone}>{views[mode].phone}</div>
                </Fit>
              </div>
            </div>
          ))}
        </div>
      </div>
      <figcaption className={`${mf.caption} ${styles.captions}`}>
        {FIGURE_MODES.map((mode) => (
          <span
            key={mode}
            className={styles.caption}
            {...{ [CAPTION_ATTRIBUTE]: mode, [OFF_ATTRIBUTE]: mode === 'chat' ? undefined : '' }}
          >
            {views[mode].caption}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}
