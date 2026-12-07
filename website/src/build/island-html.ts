// Serves `virtual:island-html` for src/ui/IslandIds.tsx: react-dom/server's renderToString in the server build, and
// null in the browser, so the client bundle never holds the server renderer.
import type { Plugin } from 'vite-plus';

const ID = 'virtual:island-html';
const SERVER = '\0island-html:server';
const CLIENT = '\0island-html:client';

export function islandHtml(): Plugin {
  return {
    name: 'mlx-site-island-html',
    resolveId(source, _importer, options) {
      if (source !== ID) return null;
      return options?.ssr === true ? SERVER : CLIENT;
    },
    load(id) {
      if (id === SERVER) return "export { renderToString as render } from 'react-dom/server';";
      if (id === CLIENT) return 'export const render = null;';
      return null;
    },
  };
}
