// Served in place of @radix-ui/react-portal (src/build/portato-swap.ts `packages`); the site itself has no other
// portal. The app's hover card, picture viewer and tooltips portal onto <body>, outside every `.portato` element, and
// the app's styles apply only inside one (src/build/portato-scope.ts). This portal's default container is one
// `.portato` layer at the end of <body>, fixed and sized 0 so it takes no room.
// `export *` passes on the rest of the package: the popover also needs its portal registry. Keep the version in
// package.json in step with the one @radix-ui/react-popover uses.
import { Portal as RadixPortal, type PortalProps } from '@radix-ui/react-portal';
import { forwardRef } from 'react';

/** Marks the layer, and a live tile strip (LivePictures): portato.css lets both move. */
export const LIVE_ATTRIBUTE = 'data-portato-live';

let layer: HTMLElement | null = null;

function portatoLayer(): HTMLElement | undefined {
  if (typeof document === 'undefined') return undefined;
  if (layer === null || !layer.isConnected) {
    layer = document.createElement('div');
    layer.className = 'portato';
    layer.setAttribute(LIVE_ATTRIBUTE, '');
    layer.style.cssText = 'position:fixed;top:0;left:0;width:0;height:0;overflow:visible;background:none;z-index:70';
    document.body.appendChild(layer);
  }
  return layer;
}

export const Portal = forwardRef<HTMLDivElement, PortalProps>(function Portal(props, ref) {
  return <RadixPortal {...props} ref={ref} container={props.container ?? portatoLayer()} />;
});

export { Portal as Root };
export * from '@radix-ui/react-portal';
