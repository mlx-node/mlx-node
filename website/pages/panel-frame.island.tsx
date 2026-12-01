import PanelFrame from '../src/sections/portato/PanelFrame' with { island: 'load' };

// The Control Panel pictures of /portato, framed there. The frame is as tall as the picture: nothing scrolls inside.
const FRAME_STYLE = 'html,body{margin:0;overflow:hidden}';

/** The page /portato frames (design 2): one picture, no site chrome, never indexed. */
export default function PanelFramePage() {
  return (
    <main id="content">
      <style>{FRAME_STYLE}</style>
      <h1 className="sr-only">Control Panel pictures</h1>
      <PanelFrame />
    </main>
  );
}
