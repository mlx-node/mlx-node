import PanelFrame from '../src/sections/portato/PanelFrame' with { island: 'load' };

// The Control Panel of the tour on /, framed there. The frame has the window's size: a taller page scrolls inside it.
// The layout's skip link is of no use in a frame with one region: it would only be a tab stop.
const FRAME_STYLE = 'html,body{margin:0;overflow:hidden}.skip-link{display:none}';

/** The page the tour on / frames: the Control Panel on example data, no site chrome, never indexed. */
export default function PanelFramePage() {
  return (
    <main id="content">
      <style>{FRAME_STYLE}</style>
      <h1 className="sr-only">Portato Control Panel, example data</h1>
      <PanelFrame />
    </main>
  );
}
