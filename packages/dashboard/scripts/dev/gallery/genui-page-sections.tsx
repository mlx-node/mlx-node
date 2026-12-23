import { useMemo, useState, type ReactElement } from 'react';

import { UiViews, useUiPages } from '../../../ui/src/components/arc-x/gen-ui-page/gen-ui-page';
import { Button } from '../../../ui/src/components/arc/button/button';
import { Answers, fixture, settledOf, useEchoConfirm, useStandIn, withMeta, type SetUi } from './genui-sections';

/** The entry of the trip in the recording. */
const TRIP = 3;

/** A chat of one recording in a box, with a page over the box. */
function SmallChat({ label, width }: { label: string; width?: number }): ReactElement {
  const fx = fixture('travel');
  const [replay, setReplay] = useState(() => settledOf(fx));
  const [shown, setShown] = useState(true);
  const [cover, setCover] = useState<HTMLElement | null>(null);
  const setUi = useMemo<SetUi>(() => (change) => setReplay((now) => ({ ...now, ui: change(now.ui) })), []);
  const { echo, act } = useStandIn(setUi);
  useEchoConfirm(echo, replay.ui);
  const { pages, covered, page } = useUiPages({
    id: label,
    ui: replay.ui,
    act,
    echo,
    cover,
    fallbackFocus: () => null,
  });
  return (
    <div className="gallery-cell" style={{ width }}>
      <span>{label}</span>
      <div className="gallery-row">
        <Button size="sm" variant="secondary" onClick={() => setShown((now) => !now)}>
          {shown ? 'Take the answers off the chat' : 'Bring the answers back'}
        </Button>
        <Button
          size="sm"
          variant="secondary"
          onClick={() =>
            setUi((ui) => withMeta(ui, TRIP, 0, (meta) => ({ ...meta, key: `${meta.key ?? ''}, written again` })))
          }
        >
          Write the trip again
        </Button>
      </div>
      <div
        style={{
          position: 'relative',
          overflow: 'hidden',
          height: 720,
          border: '1px solid var(--border)',
          background: 'var(--background)',
        }}
      >
        <div inert={covered} style={{ height: '100%', overflowY: 'auto', padding: 16, boxSizing: 'border-box' }}>
          <UiViews echo={echo} pages={pages}>
            {shown ? <Answers replay={replay} act={act} /> : null}
          </UiViews>
        </div>
        <div
          ref={setCover}
          style={{ position: 'absolute', zIndex: 3, inset: 0, overflow: 'hidden', pointerEvents: 'none' }}
        />
        {page}
      </div>
    </div>
  );
}

export function GenUiPageSection(): ReactElement {
  return (
    <div className="gallery-stage">
      <SmallChat label="Three days in Kyoto (ui-travel)" />
      <SmallChat label="The same, 340 px wide" width={340} />
    </div>
  );
}
