import { readLinkTarget } from '../../../lib/link-target';
import { openInBrowser, openWebView, webViewAvailable } from '../../../lib/web-view';

/** A page that shows what `find` names: a place by its name, or a position. */
export function mapsUrl(find: string): string {
  return `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(find)}`;
}

/** Opens it as a plain click on a link does: in Peek or in the browser, by the choice in Settings. */
export function openMaps(find: string): void {
  const url = mapsUrl(find);
  if (webViewAvailable() && readLinkTarget() === 'peek') openWebView(url, { via: 'click' });
  else openInBrowser(url);
}
