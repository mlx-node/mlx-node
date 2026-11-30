# Arc components in this folder

Every file here comes from Arc (https://uiarc.dev). Free items are MIT; Arc Pro items are not.

|                    |                                                                         |
| ------------------ | ----------------------------------------------------------------------- |
| Free registry      | `https://uiarc.dev/r/{name}.json`                                       |
| Pro registry       | `https://uiarc.dev/r/pro/{name}.json`                                   |
| Fetched            | 2026-11-30                                                              |
| Free install       | shadcn CLI 4.23.1 (`vp dlx shadcn@4.23.1 add ...`) with `components.json` |
| Pro install        | the source the Arc MCP `get_component` tool returned, written at the registry paths; no token involved |
| Free license       | `LICENSE` in this folder (MIT, Copyright (c) 2026 Elia Kuratli)          |

Files land at the registry `target` paths under `src/components/arc/` and import each other with relative paths, as
shipped. The CLI drops the first comment of a file it writes (the same behavior is recorded for the Control Panel's
Arc folder), so these free files start one comment later than their registry JSON: `badge/badge.module.css`,
`button/button.module.css`, `copy-button/copy-button.module.css`, `segmented-control/segmented-control.module.css`,
`tabs/tabs.module.css`, `theme-switch/theme-switch.module.css`, `motion-tokens.ts`, `lib/motion-tokens.ts`,
`lib/media.ts`, `blocks/stats-band/stats-band-data.ts`, `blocks/stats-band/stats-band-world.ts`, and the
`hero-section`, `hero-mesh`, `hero-cadence`, `hero-relay` and `hero-lumen` stylesheets in `blocks/hero-section/`.
Every other byte of every free file equals the registry JSON.

## Free items (MIT)

| Item | Files | Registry URL |
| --- | --- | --- |
| arc-foundation | `foundation.css` | `https://uiarc.dev/r/arc-foundation.json` |
| arc-motion-tokens | `motion-tokens.ts`, `lib/motion-tokens.ts` | `https://uiarc.dev/r/arc-motion-tokens.json` (registry dependency) |
| hero-section (block) | `blocks/hero-section/hero-section.tsx`, `blocks/hero-section/hero-section.module.css`, `blocks/hero-section/hero-content.tsx`, `blocks/hero-section/hero-content.module.css`, `blocks/hero-section/hero-motion.ts`, `blocks/hero-section/hero-mesh.tsx`, `blocks/hero-section/hero-mesh.module.css`, `blocks/hero-section/hero-cadence.tsx`, `blocks/hero-section/hero-cadence.module.css`, `blocks/hero-section/hero-relay.tsx`, `blocks/hero-section/hero-relay.module.css`, `blocks/hero-section/hero-lumen.tsx`, `blocks/hero-section/hero-lumen.module.css`, `blocks/hero-section/hero-lumen-data.ts`, `lib/media.ts` | `https://uiarc.dev/r/hero-section.json` |
| code-block | `code-block/code-block.tsx`, `code-block/code-block.module.css` | `https://uiarc.dev/r/code-block.json` |
| copy-button | `copy-button/copy-button.tsx`, `copy-button/copy-button.module.css`, `lib/use-copy-feedback.ts` | `https://uiarc.dev/r/copy-button.json` |
| tabs | `tabs/tabs.tsx`, `tabs/tabs.module.css` | `https://uiarc.dev/r/tabs.json` |
| stats-band (block) | `blocks/stats-band/stats-band.tsx`, `blocks/stats-band/stats-band-data.ts`, `blocks/stats-band/stats-band.module.css`, `blocks/stats-band/stats-band-world.ts` | `https://uiarc.dev/r/stats-band.json` |
| badge | `badge/badge.tsx`, `badge/badge.module.css` | `https://uiarc.dev/r/badge.json` |
| button | `button/button.tsx`, `button/button.module.css` | `https://uiarc.dev/r/button.json` |
| faq-section (block) | `blocks/faq-section/faq-section.tsx`, `blocks/faq-section/faq-section.module.css` | `https://uiarc.dev/r/faq-section.json` |
| cta-section (block) | `blocks/cta-section/cta-section.tsx`, `blocks/cta-section/cta-section-data.ts`, `blocks/cta-section/cta-section.module.css` (and `lib/media.ts`, listed above) | `https://uiarc.dev/r/cta-section.json` |
| site-footer (block) | `blocks/site-footer/site-footer.tsx`, `blocks/site-footer/site-footer.module.css` | `https://uiarc.dev/r/site-footer.json` |
| theme-switch | `theme-switch/theme-switch.tsx`, `theme-switch/theme-switch.module.css` | `https://uiarc.dev/r/theme-switch.json` |
| empty-state | `empty-state/empty-state.tsx`, `empty-state/empty-state.module.css` | `https://uiarc.dev/r/empty-state.json` |
| avatar | `avatar/avatar.tsx`, `avatar/avatar.module.css`, `lib/arc-provider.tsx` | `https://uiarc.dev/r/avatar.json` (registry dependency) |
| line-chart | `line-chart/line-chart.tsx`, `line-chart/line-chart.module.css` | `https://uiarc.dev/r/line-chart.json` (registry dependency) |
| sparkline | `sparkline/sparkline.tsx`, `sparkline/sparkline.module.css` | `https://uiarc.dev/r/sparkline.json` (registry dependency) |
| search-field | `search-field/search-field.tsx`, `search-field/search-field.module.css` | `https://uiarc.dev/r/search-field.json` (registry dependency) |
| segmented-control | `segmented-control/segmented-control.tsx`, `segmented-control/segmented-control.module.css` | `https://uiarc.dev/r/segmented-control.json` (registry dependency) |

`lib/media.ts` names sample images under `/media/` that this site does not ship. Nothing the site renders reads them.

## Arc Pro items (Arc Pro license, NOT MIT)

These files are licensed under the Arc Pro license (https://uiarc.dev/license).
They are part of this website and are not covered by the repository's MIT license.
Do not copy them out of this project. Each file keeps its Arc Pro notice.

| Item | Files |
| --- | --- |
| mega-menu-morph | `mega-menu-morph/mega-menu-morph.tsx`, `mega-menu-morph/mega-menu-morph.module.css` |
| feature-bento (block) | `blocks/feature-bento/feature-bento.tsx`, `blocks/feature-bento/feature-bento-data.ts`, `blocks/feature-bento/feature-bento.module.css` |
| typewriter-terminal | `typewriter-terminal/typewriter-terminal.tsx`, `typewriter-terminal/typewriter-terminal.module.css` |
| lightbox-gallery | `lightbox-gallery/lightbox-gallery.tsx`, `lightbox-gallery/lightbox-gallery.module.css` |
| toc-progress | `toc-progress/toc-progress.tsx`, `toc-progress/toc-progress.module.css` |
| orbit-logos | `orbit-logos/orbit-logos.tsx`, `orbit-logos/orbit-logos.module.css` |

Two Pro items also ship a file under `lib/`: `feature-bento` ships `lib/media.ts` and `lightbox-gallery` ships
`lib/arc-provider.tsx`. Both are the same files the free registry ships (`lib/arc-provider.tsx` compared byte for
byte with the free `avatar` item, `lib/media.ts` compared by reading with the free `hero-section` item), so the free
copies above stay and no Pro file lives outside the six Pro folders.

## Local changes

- `code-block/code-block.module.css`: the block background, the text color and the token colors read the site's
  `--syn-*` variables (the Portato code palette, written by `scripts/syntax-palette.mjs`); the comment is no longer
  italic; the seven dark token lines are removed, because the variables carry the dark values.

  | Selector | Upstream | Here |
  | --- | --- | --- |
  | `.block` | `background: var(--surface)` | `background: var(--syn-bg)` |
  | `.pre` | `color: var(--foreground)` | `color: var(--syn-variable)` |
  | `.comment` | `color: var(--text-muted); font-style: italic;` | `color: var(--syn-comment);` |
  | `.string` | `color: oklch(46% .13 150);` | `color: var(--syn-string);` |
  | `.number` | `color: oklch(50% .14 55);` | `color: var(--syn-number);` |
  | `.keyword` | `color: oklch(48% .15 285);` | `color: var(--syn-keyword);` |
  | `.type` | `color: oklch(46% .13 230);` | `color: var(--syn-type);` |
  | `.function` | `color: oklch(43% .12 25);` | `color: var(--syn-function);` |
  | `.property` | `color: oklch(44% .12 85);` | `color: var(--syn-property);` |
  | `.tag` | `color: oklch(46% .13 230);` | `color: var(--syn-tag);` |
  | `.punctuation` | `color: var(--text-secondary);` | `color: var(--syn-punctuation);` |
  | the seven `:global(:root[data-theme="dark"]) .<class>` lines | one `oklch(...)` color each | removed |

- None of the thirteen Pro files came with a notice, so each got this comment as its first line, or as its second line
  after a `"use client";` directive:

  ```
  /* Arc Pro (https://uiarc.dev). Licensed under the Arc Pro license, https://uiarc.dev/license.
     Not covered by this repository's MIT license. */
  ```

- `LICENSE` is added: the MIT license of the free items, a copy of the Control Panel's Arc `LICENSE`.

- `blocks/site-footer/site-footer.module.css`: one rule added at the end, so a wide footer holds its five link columns
  in one row beside the brand instead of three plus two. Nothing upstream is changed.

  ```css
  @container site-footer (min-width: 960px) {
    .top { grid-template-columns: minmax(0, 1fr) minmax(0, 2.6fr); }
    .columns { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  }
  ```

- `blocks/feature-bento/feature-bento.tsx` (Arc Pro): one new prop, `animateIn?: boolean` (default `true`), so the
  landing's bento can be static HTML with no script. With `false` a cell passes `initial={false}` and no `animate`, so
  its server HTML carries no opacity and no transform. With the default the block behaves as shipped. Five lines
  change: the prop and its comment in `FeatureBentoProps`, its default in `FeatureBento`, its pass to `Cell`, and the
  two motion props of `Cell`:

  | Line | Upstream | Here |
  | --- | --- | --- |
  | `Cell` `initial` | `reduced ? false : { opacity: 0, y: 14 }` | `reduced \|\| !animateIn ? false : { opacity: 0, y: 14 }` |
  | `Cell` `animate` | `seen \|\| reduced ? { opacity: 1, y: 0 } : undefined` | `animateIn && (seen \|\| reduced) ? { opacity: 1, y: 0 } : undefined` |

- `lightbox-gallery/lightbox-gallery.tsx` and `.module.css` (Arc Pro): one new prop, `rows?: boolean` (default
  `false`), so `/portato`'s four captures sit in the page in the order they are seen and numbered. The masonry deals
  photos into columns, so the page holds them column by column (1, 3, 2, 4 in two columns; 1, 4, 2, 3 in the three
  the server renders before the width is measured) while they read row by row, and Tab and a screen reader followed
  the page. With `rows` the thumbnails are one CSS grid in image order, and its column count is a CSS rule with the
  masonry's own formula (as many as fit at `minColumnWidth`, at least two), so the server HTML and the hydrated page
  agree. With the default the gallery behaves as shipped. The changes: the prop and its comment in
  `LightboxGalleryProps`, its default in `LightboxGallery`, `CSSProperties` in the type import, the thumbnail button
  moved unchanged into a local `thumb(index)` that both layouts call, the `rows` branch of the grid, and one rule in
  the stylesheet:

  ```css
  .rows { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(var(--gallery-min), calc((100% - var(--gallery-gap)) / 2)), 1fr)); align-items: start; }
  ```

- `lightbox-gallery/lightbox-gallery.tsx` (Arc Pro): focus returns to the grid photo when the viewer closes. Upstream
  `onClosed` calls `setViewer(null)` and then focuses the photo the viewer showed last, in the same tick. That photo
  still carries `data-hidden` (`visibility: hidden`) until React commits, so it cannot take focus, and focus falls to
  `<body>` after Escape, the Close button or a click beside the photo (Chromium and WebKit). Here the close is
  committed first, so the photo is visible when it is focused. Which photo gets focus is unchanged: the one the
  viewer showed last, the slot the photo flies back to. Two lines change, with a `Local:` comment in the file:

  | Line | Upstream | Here |
  | --- | --- | --- |
  | `react-dom` import | `import { createPortal } from "react-dom";` | `import { createPortal, flushSync } from "react-dom";` |
  | `onClosed` | `setViewer(null);` | `flushSync(() => setViewer(null));` |

- `orbit-logos/orbit-logos.tsx` and `.module.css` (Arc Pro): the landing page's orbit of model makers. L1, L7, L8,
  L9, L11, L12 and L13 change the component for every use (the landing page is the only one). L2 to L6 and L10 add four
  optional props and one optional logo field; without them the component behaves as shipped.

  | | Kind | Upstream | Here |
  | --- | --- | --- | --- |
  | L1 | CSS | the card foot always shows the status text and, while not connected, the Connect button | `.cardFoot { display: none; }`. The green dot and `, connected` need `connected: true` or the Connect button, so neither shows |
  | L2 | TSX + CSS | the detail side shows a built-in summary ("N integrations, M connected") that `AnimatePresence` swaps with the card | new prop `idle?: ReactNode`. When set, `<div className={styles.idle} data-slot="" data-away={card ? "" : undefined}>` holds it (`card` is the logo whose card shows, see L10) before `AnimatePresence`, always mounted (so the cell keeps its height while a card is open), and the built-in summary is not rendered. While a card is open the slot is `opacity: 0; visibility: hidden` |
  | L3 | TSX | the card's buttons are named `Previous integration` and `Next integration` | new prop `stepLabels?: { previous: string; next: string }`, passed to `DetailCard`; its default is the upstream pair |
  | L4 | TSX + CSS | a name tag is centered on its chip (`left: 50%`, `translate(-50%, ...)`), so a long name on an edge chip leaves the stage | `paint()` keeps `data-edge="start"` on a chip whose center is in the left 30% of the stage and `data-edge="end"` in the right 30%; a hovered or keyboard-focused chip keeps its flag, so a showing tag does not jump. The four `translate(-50%, ...)` of the `.tag` rules read `translate(var(--tag-x, -50%), ...)`, and two new rules line a start tag up with the chip's left edge and an end tag with its right edge |
  | L5 | CSS | before the width is measured the root is laid out as `stack` at every width, so a wide root is taller before hydration than after | `.root` is a size container; at 760 px of root width or more, four `.root:not([data-ready])` rules give the body, stage, panel and idle slot their wide values (`400px` is the script's `PANEL + GAP`) |
  | L6 | TSX + CSS | the card shows `description` as one paragraph, and the live message appends it | new logo field `items?: readonly string[]`. With items the card draws `<ul role="list">`, one `<li>` per item (no `min-height`, so a one-item card is not bottom heavy), and the live message joins them with `; ` |
  | L7 | CSS | before the width is measured the center disc is drawn at the stage's top-left corner, half outside it | the disc is hidden until `data-ready`, then fades in with the chips (`opacity` joins its transition) |
  | L8 | CSS | the chip button is square, so the shared keyboard focus ring (`foundation.css`) draws a square around a round chip | `.chip { border-radius: 50%; }`, so the ring follows the circle |
  | L9 | TSX | chips are `clamp(size * .112, 40, 56)` px, and a small stage packs the inner ring onto the center disc | chips are at least 44 px (a touch target). A stage under 288 px (page zoom) gets the 288 px orbit scaled down whole (`FIT`), so the rings never overlap |
  | L10 | TSX | choosing a logo opens the card in both layouts | new prop `stackedCard?: boolean` (default `true`). With `false`, a chosen logo in the stacked layout turns its ring and marks its chip, but no card opens, the idle slot stays shown, and the live message drops `open` |
  | L11 | TSX | the connector is drawn whenever it has any length | no connector shorter than 8 px: with 44 px chips on a 288 px stage an inner chip sits 1 px from the disc, and the line would be a dot |
  | L12 | CSS | the mark is 46% of the chip | `clamp(46%, 22px, 54%)`: 22 px on a 44 px chip, 46% from a 48 px chip up, at most 54% on a zoomed, scaled down stage |
  | L13 | CSS | the stacked panel is at most 460 px wide and centered under the stage | `max-width: none`, so the idle side starts at the same left edge as the text above and below it |

  One more CSS rule lets a long name in the card title wrap instead of ending in an ellipsis. The local block at the
  end of the stylesheet, after the four in-place `var(--tag-x, -50%)` edits:

  ```css
  /* ---- Local changes, listed in PROVENANCE.md ---- */
  .cardFoot { display: none; }
  .chip { border-radius: 50%; }
  .chip[data-edge="start"] .tag { left: 0; --tag-x: 0%; }
  .chip[data-edge="end"] .tag { left: 100%; --tag-x: -100%; }
  .cardTitle .cardName { overflow: visible; text-overflow: clip; white-space: normal; text-wrap: balance; }
  .cardItems { min-height: 0; padding: 0; list-style: none; }
  .face .mark { width: clamp(46%, 22px, 54%); height: clamp(46%, 22px, 54%); }
  .root[data-layout="stack"] .panel { max-width: none; }
  .idle[data-slot] { transition: opacity var(--duration-standard) var(--ease-standard), visibility 0s; }
  .idle[data-slot][data-away] { opacity: 0; visibility: hidden; transition: opacity var(--duration-fast) var(--ease-standard), visibility 0s linear var(--duration-fast); }
  .core { transition: border-color var(--duration-standard) var(--ease-standard), opacity var(--duration-considered) var(--ease-standard); }
  .root:not([data-ready]) .core { visibility: hidden; opacity: 0; }
  .root { container: orbit-logos / inline-size; }
  @container orbit-logos (min-width: 760px) {
    .root:not([data-ready]) .body { grid-template-columns: auto 22rem; justify-content: center; align-items: center; column-gap: var(--space-12); }
    .root:not([data-ready]) .stage { width: min(520px, 100cqw - 400px); max-width: none; }
    .root:not([data-ready]) .panel { max-width: none; min-height: 0; align-items: normal; }
    .root:not([data-ready]) .idle { align-self: center; justify-items: normal; padding-top: 0; text-align: start; }
  }
  @media (prefers-reduced-motion: reduce) { .idle[data-slot], .core { transition-duration: var(--duration-instant); } }
  ```

  Each TSX change carries a `Local (Ln)` comment in the file.

Nothing else in this folder differs from what the registry and the Arc MCP tool returned.

## Portato's own components

The Portato pictures on `/` and `/portato` (`src/portato/`) are drawn at build time with the Control Panel's own
components, imported from `packages/dashboard/ui/src/`, not copied here. The Arc files they reach are the Control
Panel's free (MIT) copies in `packages/dashboard/ui/src/components/arc/`, listed in that folder's `PROVENANCE.md`. The
one Arc Pro adaptation there, `components/arc-x/activity-terrain/`, is not imported by any picture, and no file of it
is in the site's build. Only the pictures' HTML and CSS ship; none of their script does.

## Formatting and linting

Formatting and linting skip this folder so every file stays diffable against upstream.
