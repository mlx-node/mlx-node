# Provenance of `components/arc/`

Every file in this folder is copied from Arc, the free (MIT) component library.

| | |
|---|---|
| Source registry | `https://uiarc.dev/r/<item>.json` |
| Repository | https://github.com/kuratlielia/arc-library (MIT, branch `main`, pushed 2026-11-01T14:16:10Z) |
| Fetched | 2026-11-10 |
| License | `LICENSE` in this folder (MIT, Copyright (c) 2026 Elia Kuratli) |

Files are copied by hand (no CLI) to the paths the registry names under `components/arc/`. Imports between items stay
relative, as shipped. Formatting and linting skip this folder so every file stays diffable against upstream.

`combobox` and `number-field` were added on 2026-11-27 with the shadcn CLI 4.23.1 in a scratch project
(`shadcn add https://uiarc.dev/r/combobox.json https://uiarc.dev/r/number-field.json`, the command the Arc MCP tool
`get_install_command` gives) and copied from there. That CLI writes `number-field.module.css` without the two comment
lines the registry file starts with. It also wrote newer `motion-tokens.ts` and `lib/motion-tokens.ts` (shorter durations
and springs); those were not taken, the copies here stay as fetched on 2026-11-10.

`expanding-button-group` was added on 2026-12-06 the same way, with the shadcn CLI 4.24.1
(`shadcn add https://uiarc.dev/r/expanding-button-group.json`). The CLI writes `expanding-button-group.module.css`
without the comment line the registry file starts with, and again wrote the newer motion tokens, which were not taken:
the item reads only keys the copies here already have.

## Vendored items (30)

| Item | Files |
|---|---|
| arc-foundation | `foundation.css` |
| arc-motion-tokens | `motion-tokens.ts`, `lib/motion-tokens.ts` |
| button | `button/button.tsx`, `button/button.module.css` |
| badge | `badge/badge.tsx`, `badge/badge.module.css` |
| segmented-control | `segmented-control/segmented-control.tsx`, `segmented-control/segmented-control.module.css` |
| tabs | `tabs/tabs.tsx`, `tabs/tabs.module.css` |
| tooltip | `tooltip/tooltip.tsx`, `tooltip/tooltip.module.css` |
| dialog | `dialog/dialog.tsx`, `dialog/dialog.module.css` |
| drawer | `drawer/drawer.tsx`, `drawer/drawer.module.css` |
| popover | `popover/popover.tsx`, `popover/popover.module.css` |
| select | `select/select.tsx`, `select/select.module.css` |
| input | `input/input.tsx`, `input/input.module.css` |
| search-field | `search-field/search-field.tsx`, `search-field/search-field.module.css` |
| progress | `progress/progress.tsx`, `progress/progress.module.css`. Note: `components/download-progress.module.css` paints the running download's shine on `[role="progressbar"] > :last-child`, so it depends on the track being the last child of the progressbar element; if an update moves the track, the shine disappears and nothing else breaks |
| alert | `alert/alert.tsx`, `alert/alert.module.css` |
| empty-state | `empty-state/empty-state.tsx`, `empty-state/empty-state.module.css` |
| scroll-area | `scroll-area/scroll-area.tsx`, `scroll-area/scroll-area.module.css` |
| toast-stack | `toast-stack/toast-stack.tsx`, `toast-stack/toast-stack.module.css` |
| copy-button | `copy-button/copy-button.tsx`, `copy-button/copy-button.module.css`, `lib/use-copy-feedback.ts` |
| command-palette (block) | `command-palette/command-palette.tsx`, `command-palette/command-palette.module.css` |
| breadcrumb | `breadcrumb/breadcrumb.tsx`, `breadcrumb/breadcrumb.module.css`, `lib/arc-provider.tsx` |
| animated-counter | `animated-counter/animated-counter.tsx`, `animated-counter/animated-counter.module.css` |
| text-shimmer | `text-shimmer/text-shimmer.tsx`, `text-shimmer/text-shimmer.module.css` |
| expandable-text | `expandable-text/expandable-text.tsx`, `expandable-text/expandable-text.module.css` |
| switch | `switch/switch.tsx`, `switch/switch.module.css` (dependency `@radix-ui/react-switch` 1.4.1) |
| combobox | `combobox/combobox.tsx`, `combobox/combobox.module.css` |
| number-field | `number-field/number-field.tsx`, `number-field/number-field.module.css` |
| hover-card | `hover-card/hover-card.tsx`, `hover-card/hover-card.module.css` (dependency `@radix-ui/react-popover` 1.3.1), fetched 2026-11-30 |
| expanding-button-group | `expanding-button-group/expanding-button-group.tsx`, `expanding-button-group/expanding-button-group.module.css`, fetched 2026-12-06 |
| slider | `slider/slider.tsx`, `slider/slider.module.css`, fetched 2026-12-21 from the registry file (no CLI); the generated views' `Slider` |

## Local changes

Every `.ts` / `.tsx` file that shipped with a first line `"use client";` has that line removed (the bundler warns on
module-level directives): `lib/arc-provider.tsx`, `lib/use-copy-feedback.ts`, and the `.tsx` file of every item above
except `arc-foundation` and `arc-motion-tokens`. No other file changed except the regex replacements below
(this app commits no regex; the replacements are hand-written scanners in `ui/src/lib/text-scan.ts`, or a plain
list where the pattern matched four fixed key names), the `button/button.module.css` overflow clip, the
`number-field/number-field.tsx` draft fix in the row for line 400, the `combobox/combobox.tsx` fixes, the one
`drawer/drawer.tsx` fix, the `select` menu width option, the `hover-card/hover-card.tsx` `clickOpens` prop, the
`toast-stack` layout for a long action label, and the snap at the maximum of `slider` and `number-field` in the last
rows of the table.

| File | Line (here) | Upstream | Here |
|---|---|---|---|
| `button/button.module.css` | 2–3 | `.button { position: relative; display: inline-flex; … }` | comment line above `.button` plus `overflow: clip;` on `.button` |
| `button/button.tsx` | 7 | — | `import { hasNonWhitespace, stripTags } from "../../../lib/text-scan";` |
| `button/button.tsx` | 122 | `icon={!/\S/.test(key.replace(/<[^>]*>/g, ""))}` | `icon={!hasNonWhitespace(stripTags(key))}` |
| `input/input.tsx` | 6 | — | `import { isNumericWord, stripCommas } from "../../../lib/text-scan";` |
| `input/input.tsx` | 21 | `const isNumber = (word: string) => /^\d[\d.,/:]*%?$/.test(word);` | `const isNumber = (word: string) => isNumericWord(word);` |
| `input/input.tsx` | 27 | `parseFloat(word.replace(/,/g, "")) < parseFloat(shown.word.replace(/,/g, ""))` | `parseFloat(stripCommas(word)) < parseFloat(stripCommas(shown.word))` |
| `command-palette/command-palette.tsx` | 8 | — | `import { isWordChar, splitShortcut, splitWhitespace } from "../../../lib/text-scan";` |
| `command-palette/command-palette.tsx` | 25 | `!/[\p{L}\p{N}]/u.test(text.charAt(at - 1))` | `!isWordChar(text.charAt(at - 1))` |
| `command-palette/command-palette.tsx` | 32 | `/[\p{L}\p{N}]/u.test(text.charAt(start - 1))` | `isWordChar(text.charAt(start - 1))` |
| `command-palette/command-palette.tsx` | 59 | `query.trim().toLowerCase().split(/\s+/).filter(Boolean)` | `splitWhitespace(query.trim().toLowerCase())` |
| `command-palette/command-palette.tsx` | 91 | `shortcut.split(/\s+\|\+(?=.)/).filter(Boolean)` | `splitShortcut(shortcut)` |
| `hover-card/hover-card.tsx` | 7 | — | `import { splitWhitespace } from "../../../lib/text-scan";` |
| `hover-card/hover-card.tsx` | 196 | `const initials = name.trim().split(/\s+/).slice(0, 2)…` | `const initials = splitWhitespace(name.trim()).slice(0, 2)…` |
| `number-field/number-field.tsx` | 7 | — | `import { hasAsciiDigit, keepDigitsAnd } from "../../../lib/text-scan";` |
| `number-field/number-field.tsx` | — | line 63: `const escape = (text: string) => text.replace(/[.*+?^${}()\|[\]\\-]/g, "\\$&");` | removed: `keepDigitsAnd` takes its characters as they are, so nothing needs escaping |
| `number-field/number-field.tsx` | 138 | `const digits = word?.replace(/[^\d.-]/g, "");` | `const digits = word === undefined ? undefined : keepDigitsAnd(word, ".-");` |
| `number-field/number-field.tsx` | 138 | `return digits && /\d/.test(digits) && …` | `return digits && hasAsciiDigit(digits) && …` |
| `number-field/number-field.tsx` | 287 | `….replace(symbols.decimal, ".").replace(/[^\d.-]/g, "");` | `keepDigitsAnd(….replace(symbols.decimal, "."), ".-");` |
| `number-field/number-field.tsx` | 288 | `if (!/\d/.test(normalized)) return null;` | `if (!hasAsciiDigit(normalized)) return null;` |
| `number-field/number-field.tsx` | 400 | ``const allowed = new RegExp(`[^0-9${escape(symbols.group)}${decimals \|\| maxFraction ? escape(symbols.decimal) : ""}${min < 0 ? "\\-" : ""}]`, "g");`` | ``const allowed = `${symbols.group}${symbols.decimal}-`;`` (the draft keeps the decimal point and the minus sign, see below) |
| `number-field/number-field.tsx` | 401 | `const next = text.replace(allowed, "");` | `const next = keepDigitsAnd(text, allowed);` |
| `number-field/number-field.tsx` | 468 | `if (/^(Arrow(Up\|Down)\|Page(Up\|Down))$/.test(event.key)) stopHold();` | `if (["ArrowUp", "ArrowDown", "PageUp", "PageDown"].includes(event.key)) stopHold();` |
| `combobox/combobox.tsx` | 81 | `const [activeIndex, setActiveIndex] = useState(-1);` | `const [activeValue, setActiveValue] = useState<string \| null>(null);` |
| `combobox/combobox.tsx` | 108 | — | `const activeIndex = filteredOptions.findIndex((option) => option.value === activeValue);` |
| `combobox/combobox.tsx` | 109 | — | `const setActiveIndex = (index: number) => setActiveValue(filteredOptions[index]?.value ?? null);` |
| `combobox/combobox.tsx` | 199 | `<div ref={rootRef} className={styles.field}>` | the same `div` with `onBlur` that closes the menu and clears the query when focus moves outside it |
| `combobox/combobox.tsx` | 258 | — | `onMouseDown={(event) => event.preventDefault()}` on the popover |
| `drawer/drawer.tsx` | 97 | — | the comment line above the `offset` value |
| `drawer/drawer.tsx` | 98 | `const offset = useMotionValue<number \| string>(0);` (four lines higher, above `pan`) | ``const offset = useMotionValue<number \| string>(reduced ? 0 : `${sign * 100}%`);`` |
| `select/select.tsx` | 18–19 | — | the `menuWidth?: "trigger" \| "content"` prop and its comment line |
| `select/select.tsx` | 32 | `…, disabled, onValueChange, ...rootProps },` | `…, disabled, onValueChange, menuWidth = "trigger", ...rootProps },` |
| `select/select.tsx` | 69 | `<SelectPrimitive.Content className={styles.content} position="popper" …>` | the same with `data-menu-width={menuWidth === "content" ? "content" : undefined}` after `className` |
| `select/select.module.css` | 18 | — | `.content[data-menu-width="content"] { width: max-content; }` |
| `hover-card/hover-card.tsx` | 52–53 | — | the `clickOpens?: boolean` prop and its doc line in `HoverCardProps` |
| `hover-card/hover-card.tsx` | 57 | `SurfaceProps … { instant: boolean; reduced: boolean }` | the same with `exitNow: { current: boolean }` |
| `hover-card/hover-card.tsx` | 61 | `function Surface({ instant, reduced, className, … })` | the same with `exitNow` after `reduced` |
| `hover-card/hover-card.tsx` | 85–86 | — | a comment line, then: when the card leaves with `exitNow.current` set, clear it, `opacity.jump(0)`, `safeToRemove()` and return before any exit animation |
| `hover-card/hover-card.tsx` | 96 | `}, [isPresent, still, reduced, progress, …]);` | the same with `exitNow` after `reduced` |
| `hover-card/hover-card.tsx` | 103 | `…, closeDelay = CLOSE_DELAY, className }: HoverCardProps)` | the same with `clickOpens = true` before `className` |
| `hover-card/hover-card.tsx` | 115 | — | `const exitNow = useRef(false);` |
| `hover-card/hover-card.tsx` | 146 | — | first line of the trigger's `onClick`: with `clickOpens` false, clear the timers, close an open card with `exitNow.current = true`, and return |
| `hover-card/hover-card.tsx` | 164 | `<Surface instant={state.instant} reduced={reduced} className={className}>` | the same with `exitNow={exitNow}` |
| `toast-stack/toast-stack.tsx` | 367 | `<motion.div ref={contentRef} className={styles.content} style=…>` | the same with `data-wide-action` after `className`, set when the action's label is longer than 14 characters |
| `toast-stack/toast-stack.module.css` | 54–56 | — | a comment line and the two rules of the narrow-toast container query again, for `.content[data-wide-action]` |
| `slider/slider.tsx` | 339 | `event.shiftKey && /^Arrow/.test(event.key)` | `event.shiftKey && event.key.startsWith("Arrow")` |
| `slider/slider.tsx` | 166 | `const snap = (input: number) => Number((min + …).toFixed(decimals));` | `input >= max ? max : input <= min ? min : ` before `Number(`, and the steps count from the new prop `stepBase` (default `min`) |
| `slider/slider.tsx` | 337 | `wanted = now + (… : moves[event.key]!)` | an arrow key without Shift goes to the next grid line (`stepFrom`, the rule of `number-field`) |
| `number-field/number-field.tsx` | 282 | `const snap = (next: number) => round(base + …);` | the same with `next >= max ? max : next <= min ? min : ` before `round(` |
| `number-field/number-field.tsx` | 266 | `const base = Number.isFinite(min) ? min : 0;` | `const base = stepBase ?? (…);` with the new prop `stepBase` |

The button fix: `Button` crossfades labels inside `<AnimatePresence mode="popLayout">`. Motion's `PopChild` measures
past `position: sticky` ancestors, so when a button inside a sticky bar swaps children during a scroll-root reset, the
exiting `.labelPhase` can be positioned hundreds of pixels below `.button` and inflate the scroll root's `scrollHeight`.
`overflow: clip;` on `.button` contains exiting labels without clipping focus outlines or box shadows.

The drawer fix: the panel's motion value started at 0 while the entrance starts at `100%`. Motion writes that first
frame into the value when the panel mounts, the jump read as a velocity of 100 % in 30 ms, and the entrance spring
inherited it, so the first open of each drawer went about 30 % of the panel width past its resting edge (143 px on a
480 px panel) and came back. Later opens were right because the exit leaves the value at `100%`.

The number field fix: upstream lets the decimal point into the draft only when `step` or `formatOptions` has fraction
digits, and the minus sign only when `min` is below 0. With whole steps from 11, typing "13.5" left the draft "135",
which Enter clamped to the maximum, and "-16" left "16", which applied at once. The draft now keeps both characters,
so the commit snaps "13.5" to 14 and clamps "-16" to the minimum.

The hover card change: upstream opens the card on every click of its trigger. A sent picture's tile opens the picture
viewer on click, so the card would open over the viewer, or fade out over its scrim. With `clickOpens={false}` a click
or tap never opens the card, cancels a pending open, and removes an open card at once with no exit animation (a ref the
trigger sets and `Surface` reads for that one exit). The default `true` keeps upstream's behaviour, which the GitHub
link card uses.

The combobox fixes: upstream keeps the highlighted option as an index, so when `options` changed under an open menu
(a list that arrives while the menu is open) Enter picked whatever option then sat at that index. The highlight is now
kept by value, and an option that left the list has none. Upstream also closed the menu only on a pointer press
outside it, so Tab left the open list over the next control. The menu now closes when focus moves outside the field,
and a press on the popover (its padding, or the list's scrollbar when scroll bars always show) no longer takes focus
from the input, so that press does not close it and the arrow keys still work after it.

The select menu width: upstream makes the menu exactly as wide as its trigger, so an option longer than a narrow
trigger wraps to two lines inside the fixed 36 px item. `menuWidth="content"` (Settings, Licenses: SPDX ids such as
`GPL-2.0-only WITH Font-exception-2.0`) lets the menu grow to its longest option, still at least the trigger's width
and at most `max-width`. Without the prop the menu and its markup are as upstream.

The snap at the maximum: upstream snaps a value to the step grid, then clamps it, so a maximum off the grid (0 to 10
in steps of 3) could never be picked: the end of the slider, End, and a typed 10 all gave 9. A value at or past the
maximum is now the maximum, as the generated views' engine keeps it (docs/intelligent-ui.md 5.4). Where the maximum
is on the grid, as in every other field of the app, nothing changes.

`stepBase` is for a minimum that is only a limit: 1,000 to 1,000,000 by 5,000 goes 5,000, 10,000. Without it a plus
button asked for 6,000, the engine made that 5,000, and the field never left it.

All files compile under `ui/tsconfig.json` as shipped; no type fix was needed.

## Adapted from Arc Pro

`components/arc-x/context-panel/context-window.tsx` follows the layout of the Arc Pro block `context-window` (the grid with its legend beside it, the threshold key in the legend). No Arc Pro source is copied: the grid is our `arc-x/cell-grid`.

The System One page (`pages/system-one/`: the source and answer panes, the run strip, the Batch summary and case strip, the API drawer steps) and `components/arc-x/source-link/` follow the layout of the Arc Pro blocks `document-extract`, `generation-stats`, `ticket-router`, `eval-suite` and `install-snippet`. No Arc Pro source is copied.

`components/arc-x/activity-terrain/` is adapted from the Arc Pro block `activity-terrain`. That block is Arc Pro source,
licensed with the owner's Arc Pro plan. It is not MIT: the first line of this file and `LICENSE` in this folder do not
cover it, and its files are not vendored here. The folder lives under `arc-x` because most of every file changed, so it
follows the app's rules (CSS modules, tokens, springs from `arc-x/motion/motion.ts`, counters through `NumberValue`)
instead of staying diffable against upstream.

| | |
|---|---|
| Source | Arc Pro block `activity-terrain` (https://uiarc.dev/components/blocks/activity-terrain): `activity-terrain.tsx`, `terrain-engine.ts`, `terrain-data.ts`, `activity-terrain.module.css` |
| Taken | 2026-11-29 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `terrain-data.ts` | `terrain-grid.ts` | Replaced. Only the cell type and the index math stay; the seeded week, `Metric` and its helpers are gone. Cells are `{ row, col }` with a kind (`value`, `empty`, `off`). |
| `terrain-engine.ts` | `terrain-engine.ts` | Grid size from the caller instead of 7 by 24 constants. `springOf` moved to `motion.ts` as `springCoefficients`; the springs are `motionX.terrain`. A color channel per cell beside the height. Top view frames the cells alone inside fixed label bands, draws rounded flat cells and no floor, takes no drag, zoom or fly-in, and has no fog. Axis labels come from the caller (weekdays, month ticks). The readout is a fixed layer on the body, placed with `lib/float-box.ts`. No camera intro; ramp from `--series-1` only. |
| `activity-terrain.tsx` | `activity-terrain.tsx` | Props instead of module data. The header, toolbar, stats aside, `Delta` and `Rise` are gone, and with them the direct `animated-counter` import. The readout content comes from the caller (`TerrainReadout`). `useId()` is used as it is (upstream stripped it with a regex). Loading and error states. |
| `activity-terrain.module.css` | `activity-terrain.module.css` | No card, header, stats or spark rules. Plot height per camera; tokens only, durations through `var()`. |

`components/arc-x/update-card/` is adapted from the Arc Pro component `trial-banner` (its `card` and `pill`
variants). Like `activity-terrain` it is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not
vendored here; it follows the app's rules (CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `trial-banner` (https://uiarc.dev/components/trial-banner): `trial-banner.tsx`, `trial-banner-marks.tsx`, `trial-banner.module.css` |
| Taken | 2026-12-03 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `trial-banner.tsx` | `update-card.tsx` | Kept: the ring, the tones (here progress, ready, out), `Swap`, `MorphText`, the card to pill collapse with its focus moves, the live region, the reduced-motion branch (`useStaticMotion`). Gone: the banner variant, the feature list, the snooze menu and its Radix dropdown, billing and its simulated calls, the sample dates and all copy (the caller passes it). The pill variant's Radix popover is the app's `arc/popover`, opened from a rail icon with a dot. The action is a slot (a Button or a ConfirmPopover), with a link under it. The card's height springs between states. |
| `trial-banner-marks.tsx` | none | Not taken. |
| `trial-banner.module.css` | `update-card.module.css` | Card, pill, ring and icon button rules only, tokens and `var()` durations; no banner, list, menu or warning rules. |

`components/arc-x/step-sheet/` is adapted from the Arc Pro component `multi-step-form`, and
`components/arc-x/redaction-review/` from the Arc Pro component `pii-redaction`. Like `update-card` they are Arc Pro
source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; they follow the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `multi-step-form` (https://uiarc.dev/components/multi-step-form): `multi-step-form.tsx`, `multi-step-form.module.css`. Arc Pro component `pii-redaction` (https://uiarc.dev/components/pii-redaction): `pii-redaction.tsx`, `pii-redaction-data.ts`, `pii-redaction-marks.tsx`, `pii-redaction.module.css` |
| Taken | 2026-12-03 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `multi-step-form.tsx` | `step-sheet.tsx` | Kept: the progress list with numbered markers that turn into drawn checks, the step count, the step that slides in the direction of travel while the body springs to its height (clipped only while it resizes), focus on the step title after a move, the reduced-motion branch (`useStaticMotion`). Gone: the form, its fields and validation, `SwapText`, `MorphLabel`, the success state and all copy. It sits in the app's `arc/dialog`; the content and the buttons are slots. |
| `multi-step-form.module.css` | `step-sheet.module.css` | Progress, marker, viewport and actions rules only, tokens and `var()` durations; no field rules. |
| `pii-redaction.tsx` | `redaction-review.tsx` | Kept: one tinted summary cell per kind, the kind as a placeholder chip, the found value as a tinted mark that keeps the line wrapping. Gone: the playground, the editor, the detection in the page (the host finds and redacts; the page shows masked values only), the sample text and all copy. Added: rows with where, the text around the value and a Redacted or Keep choice; a locked row; a bulk choice per kind. |
| `pii-redaction-data.ts`, `pii-redaction-marks.tsx`, `media.ts` | none | Not taken. |
| `pii-redaction.module.css` | `redaction-review.module.css` | Kind colors from the app's tones, summary cells, chip, mark and row rules; tokens and `var()` durations. |

`components/arc-x/connector-list/` is adapted from the Arc Pro component `connector-setup`. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `connector-setup` (https://uiarc.dev/components/connector-setup): `connector-setup.tsx`, `connector-setup-data.ts`, `connector-setup-marks.tsx`, `connector-setup.module.css` |
| Taken | 2026-12-04 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `connector-setup.tsx` | `connector-list.tsx` | Kept: the row (mark, name, a status line that crossfades in one grid cell, an action slot), the shimmer while live, the error line, the accent Connect and Retry, the Connected toggle with its chevron, the progress hairline, the details that spring open ("can" checks, then a foot row), the inline Keep / Disconnect question, the reduced-motion branch (`useStaticMotion`). Gone: the simulated OAuth flow and its phases, the sample apps, the search field and its empty state, the connected count, the scripted autoplay, the rolling sync number and all copy. It is controlled: the caller passes each row's line, action, progress and details. Added: a notice line under a row, a question note under Keep / Disconnect, one polite live region per row that stays quiet on load. |
| `connector-setup.module.css` | `connector-list.module.css` | Rows, swap, actions, hairline, details, foot and footer rules; no header, search, count or empty rules. Lines wrap instead of ending in an ellipsis. Tokens and `var()` durations. |
| `connector-setup-data.ts`, `connector-setup-marks.tsx` | none | Not taken. The marks are the app's own (`GithubMark`, lucide `Mail`). |

`components/arc-x/pane-divider/` is adapted from the Arc item `resizable-panels` (MIT, like the vendored items above).
It is not vendored: only the divider is taken, and it follows the app's rules (CSS modules, tokens, springs from
`arc-x/motion/motion.ts` and `arc/motion-tokens.ts`, `useStaticMotion`).

| | |
|---|---|
| Source | Arc item `resizable-panels` (https://uiarc.dev/r/resizable-panels.json): `resizable-panels.tsx`, `resizable-panels.module.css` |
| Taken | 2026-12-06 |
| License | MIT |

| Upstream file | Here | What changed |
|---|---|---|
| `resizable-panels.tsx` | `pane-divider.tsx` | Kept: the handle that follows the pointer 1:1, the rubber band past the limits (`STRETCH`, `rubber`, `band`), the release velocity and momentum projection (`velocityOf`, `project`), the snappy spring to rest, the separator role with its value, arrow steps of 16 px and 64 px with Shift, Home and End, Escape that puts a drag back. Gone: the panel group, its layout and storage, collapse to a rail, the chevron buttons and all copy. Added: one pane on the divider's right whose width is a motion value the caller owns; a drag or flick 96 px past the minimum hides the pane, Enter hides it, a double-click springs back to the default width; the caller hears when a drag starts and ends (to shield `<webview>` pages). |
| `resizable-panels.module.css` | `pane-divider.module.css` | The handle only: an 8 px grab area over a 1 px `--border` line, 2 px of `--border-strong` on hover and while dragged, `col-resize`; tokens and `var()` durations. |

`components/arc-x/code-field/` is adapted from the free Arc block `otp-input` (MIT, like the vendored items above). It
is not vendored: most of the file changed, and it follows the app's rules (CSS modules, tokens, springs from
`arc/motion-tokens.ts`, `useStaticMotion`, no regex).

| | |
|---|---|
| Source | Arc block `otp-input` (https://uiarc.dev/r/otp-input.json): `otp-input.tsx`, `otp-input.module.css` |
| Taken | 2026-12-07 |
| License | MIT |

| Upstream file | Here | What changed |
|---|---|---|
| `otp-input.tsx` | `code-field.tsx` | Kept: one input per cell with transparent text and a copy of the character that rises in and unblurs, the wave of a paste, the one focus border that glides between cells, one shake on a new error, the helper and error rows that spring open word by word, the labelled `role=group`, arrow keys, Backspace and Delete, the reduced-motion branch. Changed: `inputMode` is replaced by `charset` (`digits`, or `hex` that turns lower case to upper case); the `/\D/g` strip is a hand-written scanner that keeps only the charset's characters, so a paste of `a1b2 c3d4` or `482-913` fills the cells; a focused filled cell selects its character so typing replaces it; a cell emptied by Backspace or Delete keeps its place instead of the later characters moving left (upstream joins the cells into one string, so `123456` less its third digit became `12456`), and the value reaches `length` only when every cell holds a character; the shake's duration is `standard + instant` from the tokens (0.36 s, as upstream). Added: `groups` (cells per group, drawn with a gap), `separator` (a decorative character between groups), `readOnly` (the same cells with no inputs, read out as the label and the characters, rising in one after another), `size` (`sm`, `md`, `lg`), and a `ref` handle with `focus(index)`. |
| `otp-input.module.css` | `code-field.module.css` | Cell size and type size as custom properties per `size`; group, separator and read-only box rules; mono tabular characters; the description in `--text-secondary`; tokens for every space and color. |

`components/arc-x/check-steps/` is adapted from the free Arc item `onboarding-checklist` (MIT, like the vendored items
above). It is not vendored: only the check's motion and the step row are taken, and it follows the app's rules (CSS
modules, tokens, durations from `arc/motion-tokens.ts`, `useStaticMotion`).

| | |
|---|---|
| Source | Arc item `onboarding-checklist` (https://uiarc.dev/r/onboarding-checklist.json): `onboarding-checklist.tsx`, `onboarding-checklist.module.css` |
| Taken | 2026-12-09 |
| License | MIT |

| Upstream file | Here | What changed |
|---|---|---|
| `onboarding-checklist.tsx` | `check-steps.tsx` | Kept: `CheckButton`'s fill that grows from the centre (scale .6 to 1) and the tick that draws after it, unchecking that fades both, the reduced-motion branch. Gone: the card, its title, progress ring and count, the collapsing completed group, hide, the per-step panels and actions, and checking by hand (the app checks a step when it sees it done). Changed: the fill is 160 ms on the standard ease instead of a spring, the tick 240 ms on the enter ease 60 ms after the fill, and steps that check at once start 60 ms apart. Added: a vertical `<ol>` of 20 px numbered dots in three states (done, current with `aria-current="step"`, todo), a hidden "done" after a done step's title, a sub line, and an `extra` slot that checks a mark of its own at the same moment as its step; `CheckMark` is exported for that mark, in a success or control tone. |
| `onboarding-checklist.module.css` | `check-steps.module.css` | The dot and fill rules only: a `--surface` dot with a 1 px `--border-strong` ring, 1.5 px `--foreground` when current, a `--success` fill (or `--control-on`) with a `--background` tick; tokens and `var()` durations. |

`components/arc-x/kbd/` is adapted from the free Arc item `shortcut-recorder` (MIT, like the vendored items above). Only
its `ShortcutKbd` keycap is taken, smaller, for keys named in running text.

| | |
|---|---|
| Source | Arc item `shortcut-recorder` (https://uiarc.dev/r/shortcut-recorder.json): `shortcut-recorder.tsx`, `shortcut-recorder.module.css` |
| Taken | 2026-12-09 |
| License | MIT |

| Upstream file | Here | What changed |
|---|---|---|
| `shortcut-recorder.tsx` | `kbd.tsx` | Kept: a `<kbd>` per key. Gone: the recorder, its conflict warnings, the pressed state, sizes and the cheatsheet. Added: `KbdKeys`, the caps of one shortcut read as one label. |
| `shortcut-recorder.module.css` | `kbd.module.css` | The `.kbd` look at 18 px: mono 11 px, a 1 px `--border` with a 2 px bottom, 5 px radius, `--surface`; no transitions. |

`components/arc-x/agent-timeline/` is adapted from the Arc Pro component `agent-timeline`. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `agent-timeline` (https://uiarc.dev/components/agent-timeline): `agent-timeline.tsx`, `agent-timeline-model.ts`, `agent-timeline.module.css`, `agent-timeline-data.ts`, `agent-timeline-marks.tsx` |
| Taken | 2026-12-06 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `agent-timeline.tsx` | `agent-timeline.tsx` | Kept: span bars with a square leading edge and 2px edge while they grow, the elbow handoff connector with a horizontal leg to the target span, the span card, header counts with the value in `--foreground` and the unit in `--text-secondary`, legend swatches, a memoized span button with stable handlers, and replay renders capped at about 20 a second. Gone: sample run, cost and speedup, hover path highlight, the Pro data model (lanes, spans and handoffs come from the timeline route). |
| `agent-timeline-model.ts` | `agent-timeline-lib.ts`, `agent-timeline.tsx` | Only the connector leg idea (handoff time to target span start, source span end to handoff time); computed from our spawn/return handoffs, no shape inference. |
| `agent-timeline.module.css` | `agent-timeline.module.css` | Tokens and `var()` durations; span fill by kind from the app's phase tones; growing edge from the `--now` var. |
| `agent-timeline-data.ts`, `agent-timeline-marks.tsx` | none | Not taken. |

`components/arc-x/tool-call/` is adapted from the Arc Pro component `tool-call`. Like `update-card` it is Arc Pro
source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS modules,
tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `tool-call` (https://uiarc.dev/components/tool-call): `tool-call.tsx`, `tool-call.module.css`, `tool-call-output.tsx`, `tool-call-data.ts`, `tool-call-types.ts`, `tool-call-marks.tsx` |
| Taken | 2026-12-06 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `tool-call.tsx` | `tool-call.tsx` | Kept: the row grid (mark, name, title, meta, status, chevron), body aligned to the title column, the group head with a stack of distinct tool marks (4 and `+N`), group meta with failed count and total time, the 450 ms auto fold once the group is no longer active unless touched, a failure opening a closed group, stack items entering on the morph spring. Gone: approval buttons, sample calls, brand `ToolMark`s, `TextShimmer` (we keep `LiveLabel`). |
| `tool-call.module.css` | `tool-call.module.css` | Flush row, stack pill ring, the rail; tokens and `var()` durations. |
| `tool-call-output.tsx`, `tool-call-data.ts`, `tool-call-types.ts`, `tool-call-marks.tsx` | none | Not taken. |

`components/arc-x/reasoning-block/` is adapted from the Arc Pro component `reasoning-block`. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `reasoning-block` (https://uiarc.dev/components/reasoning-block): `reasoning-block.tsx`, `reasoning-block.module.css`, `reasoning-block-data.ts`, `reasoning-block-marks.tsx` |
| Taken | 2026-12-06 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `reasoning-block.tsx` | `reasoning-block.tsx` | Kept: "Thought for 12s" label, chevron at the row end, a rail on the mark column with a ring dot per heading, the icon-only "Copy reasoning" foot. Gone: the regex step parser and steps model, the counter, Stop and Retry, the Done foot, the Claude mark, the self-playing preview. |
| `reasoning-block.module.css` | `reasoning-block.module.css` | Rail and 7px ring dot rules (dots on markdown headings); tokens and `var()` durations. |
| `reasoning-block-data.ts`, `reasoning-block-marks.tsx` | none | Not taken. |

The step rows of the Chat thread (`components/arc-x/event-row/`, `components/arc-x/tool-call/`,
`components/arc-x/reasoning-block/`, in their flush look) follow the Arc Pro block `agent-run`. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `agent-run` (https://uiarc.dev/components/blocks/agent-run): `agent-run.module.css`, `run-steps.tsx` |
| Taken | 2026-12-06 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `agent-run.module.css` | the three row modules | Kept: 36px flush step rows on one mark column, muted marks, body indented to the label column. |
| `run-steps.tsx` | `reasoning-block.tsx` | Kept: `Sparkle` as the thinking mark. |
| all other files | none | Not taken. |

## Generated views

`components/arc-x/gen-ui/` (the parts of a generated view, docs/intelligent-ui-components.md) adds no Arc source of its
own. It draws each catalog tag with the vendored items above (`badge`, `button`, `input`, `number-field`,
`progress`, `segmented-control`, `select`, `slider`, `switch`, `tabs`) and the app's own `arc-x` parts
(`panel`, `data-table`, `chart-card`, `trend-chart`, `stacked-bar-chart`, `key-value`, `check-steps`,
`option-list`, `notice-line`, `stage-swap`, `live-label`, `code-panel`, `stat-tile`). A `Choice` of two to four options is
drawn as buttons in the look of `arc-x/choice-card`, since picking one sends a message.
