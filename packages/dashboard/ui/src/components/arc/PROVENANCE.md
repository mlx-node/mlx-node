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

`textarea`, `time-picker` and `toggle-group` were added on 2026-12-22 from the registry's version 1,
`https://uiarc.dev/r/v1/<item>.json`. The address without `v1` serves version 2 of Arc now, whose tokens and
packages this app does not have.

## Vendored items (33)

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
| textarea | `textarea/textarea.tsx`, `textarea/textarea.module.css`, fetched 2026-12-22 |
| time-picker | `time-picker/time-picker.tsx`, `time-picker/time-picker.module.css`, fetched 2026-12-22 |
| toggle-group | `toggle-group/toggle-group.tsx`, `toggle-group/toggle-group.module.css`, fetched 2026-12-22 |
| slider | `slider/slider.tsx`, `slider/slider.module.css`, fetched 2026-12-21 from the registry file (no CLI); the generated views' `Slider` |

## Local changes

Every `.ts` / `.tsx` file that shipped with a first line `"use client";` has that line removed (the bundler warns on
module-level directives): `lib/arc-provider.tsx`, `lib/use-copy-feedback.ts`, and the `.tsx` file of every item above
except `arc-foundation` and `arc-motion-tokens`. No other file changed except the regex replacements below
(this app commits no regex; the replacements are hand-written scanners in `ui/src/lib/text-scan.ts`, or a plain
list where the pattern matched four fixed key names), the `button/button.module.css` overflow clip, the
`number-field/number-field.tsx` draft fix in the row for line 400, the `combobox/combobox.tsx` fixes, the one
`drawer/drawer.tsx` fix, the `select` menu width option, the `hover-card/hover-card.tsx` `clickOpens` prop, the
`toast-stack` layout for a long action label, the `time-picker/time-picker.tsx` fixes, the height of a new panel in
`tabs/tabs.tsx`, and the snap at the maximum of `slider` and `number-field` in the last rows of the table.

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
| `textarea/textarea.tsx` | 5 | — | `import { isNumericWord, stripCommas } from "../../../lib/text-scan";` |
| `textarea/textarea.tsx` | 14 | `const isNumber = (word: string) => /^\d[\d.,/:]*%?$/.test(word);` | `const isNumber = (word: string) => isNumericWord(word);` |
| `textarea/textarea.tsx` | 20 | `parseFloat(word.replace(/,/g, "")) < parseFloat(shown.word.replace(/,/g, ""))` | `parseFloat(stripCommas(word)) < parseFloat(stripCommas(shown.word))` |
| `time-picker/time-picker.tsx` | 69–70 | `setActiveIndex(selectedIndex >= 0 ? selectedIndex : 0);` | a comment line, then the same with the step nearest to the value instead of `0` |
| `time-picker/time-picker.tsx` | 86–90 | — | in `onKeyDown`: with the menu open, Page Down and Page Up move the highlight by one hour |
| `time-picker/time-picker.tsx` | 93 | `<div ref={rootRef} className=…>` | the same with `onBlur` that closes the menu when focus moves outside the field |
| `time-picker/time-picker.tsx` | 96 | `<button type="button" className={styles.trigger} …>` | the same with `role="combobox"` and `aria-activedescendant` (the highlighted option while the menu is open) |
| `time-picker/time-picker.tsx` | 102 | — | `onMouseDown={event => event.preventDefault()}` on the menu |
| `time-picker/time-picker.tsx` | 106 | `<button … role="option" aria-selected=…>` | the same with `tabIndex={-1}` |
| `slider/slider.tsx` | 339 | `event.shiftKey && /^Arrow/.test(event.key)` | `event.shiftKey && event.key.startsWith("Arrow")` |
| `slider/slider.tsx` | 166 | `const snap = (input: number) => Number((min + …).toFixed(decimals));` | `input >= max ? max : input <= min ? min : ` before `Number(`, and the steps count from the new prop `stepBase` (default `min`) |
| `slider/slider.tsx` | 337 | `wanted = now + (… : moves[event.key]!)` | an arrow key without Shift goes to the next grid line (`stepFrom`, the rule of `number-field`) |
| `slider/slider.tsx` | 113 | `{DIGITS.map(item => <Glyph … />)}` in `Wheel` | before hydration only the digit that shows, so server markup holds no hidden digits |
| `number-field/number-field.tsx` | 282 | `const snap = (next: number) => round(base + …);` | the same with `next >= max ? max : next <= min ? min : ` before `round(` |
| `number-field/number-field.tsx` | 266 | `const base = Number.isFinite(min) ? min : 0;` | `const base = stepBase ?? (…);` with the new prop `stepBase` |
| `tabs/tabs.tsx` | 15–16, 28, 117–151 | `animate(node, { height: [from, to] }, { …, onComplete: release })` | `animate(height, to, { …, onUpdate: value => { node.style.height = …; }, onComplete: release })` on a `motionValue`: the height is not a value of the `motion.div`, which wrote it back after `release`, so a panel that opened while its content still came stayed 0 px high. A second `ResizeObserver` gives the glide a new end when what is in the panel gets another height (a map that measures its words first). `holdHeight` keeps the height of the tabs while a new panel is measured: with less content the browser cut the scroll position |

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

The time picker fixes: upstream opens at midnight when the value lies between two steps (a time from a conversation,
such as 07:05), and now it opens at the nearest one. Focus stays on the trigger while the arrow keys move the highlight,
so a screen reader heard nothing: the trigger is now a combobox that names the highlighted option, as `combobox` does.
The options were tab stops too, 96 of them, and Tab left the open list over the next control; now Tab goes to the next
control and the menu closes. Page Up and Page Down move by an hour, because a day is 96 steps long.

The snap at the maximum: upstream snaps a value to the step grid, then clamps it, so a maximum off the grid (0 to 10
in steps of 3) could never be picked: the end of the slider, End, and a typed 10 all gave 9. A value at or past the
maximum is now the maximum, as the generated views' engine keeps it (docs/intelligent-ui.md 5.4). Where the maximum
is on the grid, as in every other field of the app, nothing changes.

`stepBase` is for a minimum that is only a limit: 1,000 to 1,000,000 by 5,000 goes 5,000, 10,000. Without it a plus
button asked for 6,000, the engine made that 5,000, and the field never left it.

The drawn check of `copy-button` and `expanding-button-group` sets `pathSpacing: 1` beside each `pathLength`: motion 15
makes the gap `1 - pathLength` without it, and a half-drawn check then shows a stray dot at its far end.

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
| `connector-setup.tsx` | `connector-list.tsx` | Kept: the row (mark, name, a status line that crossfades in one grid cell, an action slot), the shimmer while live, the error line, the accent Connect and Retry, the Connected toggle with its chevron, the progress hairline, the details that spring open ("can" checks, then a foot row), the inline Keep / Disconnect question, the reduced-motion branch (`useStaticMotion`). Gone: the simulated OAuth flow and its phases, the sample apps, the search field and its empty state, the connected count, the scripted autoplay, the rolling sync number and all copy. It is controlled: the caller passes each row's line, action, progress and details. Added: a notice line under a row, a question note under Keep / Disconnect, one polite live region per row that stays quiet on load, and `nested`, a row under another one with an elbow line between the marks. |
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

`components/arc-x/agent-routines/` is adapted from the Arc Pro block `agent-routines`, version 1. Like `update-card` it
is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules
(CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `agent-routines` (https://uiarc.dev/components/blocks/agent-routines?version=1): `agent-routines.tsx`, `routine-item.tsx`, `routine-details.tsx`, `routine-ticks.tsx`, `routine-composer.tsx`, `routine-schedule.tsx`, `routine-report.tsx`, `routine-ui.tsx`, `agent-routines-data.ts`, `agent-routines-marks.tsx`, `agent-routines.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `agent-routines.tsx` | `agent-routines.tsx` | Kept: the card of rows that spring open in place, one open at a time. Gone: the simulated runs, the clock and all state; every list, run and change comes from the caller. Added: a card per kind (routines, monitors, reminders, tasks), one polite line when a run ends, the empty state. |
| `routine-item.tsx` | `routine-row.tsx` | Kept: the row grid with its switch, arrow keys, Home and End between rows, the label that swaps while it runs, the result marks at the end. Changed: the light under a running row has no measured end, so it moves without one. Gone: brand and model marks. Added: words for the plan, the next time, a pause, a wait and a fault; Run now or Stop; a menu with Change and Delete. |
| `routine-ticks.tsx` | `routine-ticks.tsx` | Kept: the row of small bars. Changed: the last 14 results, each told by shape as well as color, still one tab stop that the arrow keys walk. |
| `routine-details.tsx` | `routine-details.tsx` | Kept: the task, the facts and the last runs. Added: a fault with its way out, "What it did" per run, a loading state. |
| `routine-composer.tsx`, `routine-schedule.tsx` | `routine-form.tsx`, `routine-chips.tsx`, `routine-plan.ts` | Kept: the plan as a sentence of chips that open a small choice. Gone: the field that reads a sentence with a simulated parser, and cron. Added: four kinds, what a monitor looks at, what it reads, when it tells and stops, the next three times from the caller, the missing field. |
| `routine-ui.tsx` | `routine-parts.tsx` | Kept: `Fade`, `AutoWidth`, `AutoHeight` and `Collapse`, on `motionX` and `useStaticMotion`. |
| none | `routine-types.ts`, `routine-words.ts` | The types and all copy. |
| `agent-routines.module.css` | `agent-routines.module.css`, `routine-form.module.css` | Split in two; tokens and `var()` durations; narrow rules as container queries. |
| none | all of them | Added for the Routines page: Pause with a time in the menu, "Turn on again" and "Set again" for what ended, a card that mixes the kinds under one title, a note under a card, the "Change suggested" badge, the looks of today, the user's answers, runs that did not load, and in the form the gap of a template. |
| `routine-report.tsx`, `agent-routines-data.ts`, `agent-routines-marks.tsx` | none | Not taken. |

`components/arc-x/memory-notes/` is adapted from the Arc Pro block `agent-memory`, version 1. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `agent-memory` (https://uiarc.dev/components/blocks/agent-memory?version=1): `agent-memory.tsx`, `memory-toolbar.tsx`, `memory-add.tsx`, `memory-row.tsx`, `memory-parts.tsx`, `agent-memory-data.ts`, `media.ts`, `agent-memory.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `agent-memory.tsx` | `memory-groups.tsx` | Kept: groups by kind that fold when they empty, a new note that flies from the field to its row. Gone: the "Memory updated" pill, the card header, the storage meter, the list with its own scroll, the undo bars in the list (`arc-x/undo-toast` does it), the sample notes and all state. The setting rows are one switch, for learning from what the person types (`MemoryLearn` in `memory-toolbar.tsx`). Added: totals and "Show more" from the caller, a line in the place of a deleted note, no motion when many rows change. |
| `memory-toolbar.tsx` | `memory-toolbar.tsx` | Kept: the filter, and the search that widens from a button over it. In a wide place the search field is always there. |
| `memory-add.tsx` | `memory-add.tsx` | Kept: the field in the list. Gone: the guess of the kind from keywords; the person picks it. |
| `memory-row.tsx` | `memory-row.tsx` | Kept: the row that turns into its editor, pin and delete. Gone: portraits. Added: the words it came from with a link to them, who wrote it, how long it holds, a mark for "In the current conversation". |
| `memory-parts.tsx` | `memory-parts.tsx` | Kept: `AutoHeight`, the search marks. Gone: `CountdownRing`, `StorageMeter`. The search is a scanner over words, without a regex. |
| none | `memory-learned.tsx`, `memory-words.ts` | The changes of the last days, each with Undo, and one Undo for a whole tidy; all copy. |
| `agent-memory.module.css` | `memory-notes.module.css` | Tokens and `var()` durations; no header, meter or portrait rules. |
| `agent-memory-data.ts`, `media.ts` | none | Not taken. |

`components/arc-x/undo-toast/` is adapted from the Arc Pro component `undo-toast`, version 1. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `undo-toast` (https://uiarc.dev/components/undo-toast?version=1): `undo-toast.tsx`, `undo-toast.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `undo-toast.tsx` | `undo-toast.tsx` | Kept: one toast for all removals, words that merge their count, the ring with the seconds left, the faces for undoing and undone, the pause while the pointer or the focus is on it, Cmd+Z or Ctrl+Z, Escape. Gone: the list and its rows, archive, the commit step (the caller deletes at once and Undo restores), the state of its own and the imperative handle. Added: entries of several kinds in one toast. |
| `undo-toast.module.css` | `undo-toast.module.css` | The toast rules only, fixed at the foot of the window or in the flow of its place; tokens and `var()` durations. |

`components/arc-x/catch-up/` is adapted from the Arc Pro block `catch-up`, version 1. Like `update-card` it is Arc Pro
source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS modules,
tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `catch-up` (https://uiarc.dev/components/blocks/catch-up?version=1): `catch-up.tsx`, `catch-up-data.ts`, `catch-up-marks.tsx`, `catch-up.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `catch-up.tsx` | `catch-up.tsx` | Kept: the card, the numbered points, gray bars while it is written, the words that come in one after another, the foot with its actions. Gone: the range select, the counts, the apps read, the simulated generation with its phases, people and "mark as read". Added: a lead sentence, three points with "N more", the full text that opens in place, sources through `arc-x/source-cards`, the state with nothing to say, the time in the caller's words. |
| `catch-up.module.css` | `catch-up.module.css` | Card, points, bars and foot only; tokens and `var()` durations. |
| `catch-up-data.ts`, `catch-up-marks.tsx` | none | Not taken. |

`components/arc-x/activity-feed/` is adapted from the Arc Pro block `activity-feed`, version 1. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `activity-feed` (https://uiarc.dev/components/blocks/activity-feed?version=1): `activity-feed.tsx`, `activity-feed-data.ts`, `media.ts`, `activity-feed.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `activity-feed.tsx` | `activity-feed.tsx` | Kept: the card with its filter row, day headings, the rail with a mark and a badge per row, rows that spring open, the before and after of a text, the "N new" pill, the empty state. Gone: people, photos, comments, unread dots, "mark all read", the simulated arrivals and the list with its own scroll. Added: runs with why, how long, model and tokens, their sources and their steps from the caller; changes to notes with Undo; many quiet looks as one row; "Show earlier"; gray bars while it loads. Added for the Activity page: a button that hands the steps to the caller, a line when the list does not load, and no "N new" for what the user did here. |
| `activity-feed.module.css` | `activity-feed.module.css` | Rail, row, badge, diff and filter rules; tokens and `var()` durations; a container query for a narrow place. |
| `activity-feed-data.ts`, `media.ts` | none | Not taken. |

`components/arc-x/agent-status/` is adapted from the Arc Pro component `agent-status`, version 1. Like `update-card` it
is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules
(CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `agent-status` (https://uiarc.dev/components/agent-status?version=1): `agent-status.tsx`, `agent-status-parts.tsx`, `agent-status-clock.ts`, `agent-status-types.ts`, `agent-status-sim.tsx`, `agent-status-marks.tsx`, `agent-status.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `agent-status.tsx`, `agent-status-parts.tsx` | `agent-status.tsx` | Kept: the pill that springs to the width of its words, the ring, the text that rolls to the next, the shimmer, the clock, the round button. Gone: the panel with the list of steps, approvals and the done state. Changed: four states (running, waiting, paused, problem) with one button each; a failed press shows beside or under the words. |
| `agent-status-clock.ts` | none | The app's `WaitClock`. |
| `agent-status.module.css` | `agent-status.module.css` | Pill, ring and roll rules only; tokens and `var()` durations. |
| `agent-status-types.ts`, `agent-status-sim.tsx`, `agent-status-marks.tsx` | none | Not taken. |

`components/arc-x/starter-prompts/` is adapted from the Arc Pro component `starter-prompts`, version 1. Like
`update-card` it is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows
the app's rules (CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `starter-prompts` (https://uiarc.dev/components/starter-prompts?version=1): `starter-prompts.tsx`, `starter-prompts-data.ts`, `starter-prompts-marks.tsx`, `starter-prompts.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `starter-prompts.tsx` | `starter-prompts.tsx` | Kept: the greeting, the tabs, the grid of cards that deal in, Shuffle, the mix of groups. Changed: controlled, the tabs are the app's `SegmentedControl`, Shuffle goes through the prompts in order so none comes twice before all were seen. Gone: the composer with its simulated answer, app and model marks, the skeleton and the sample prompts. |
| `starter-prompts.module.css` | `starter-prompts.module.css` | Greeting, tabs and card rules only, icons in one quiet color; tokens and `var()` durations. |
| `starter-prompts-data.ts`, `starter-prompts-marks.tsx` | none | Not taken. |

`components/arc-x/onboarding-survey/` is adapted from the Arc Pro block `onboarding-survey`, version 1. Like
`update-card` it is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows
the app's rules (CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `onboarding-survey` (https://uiarc.dev/components/blocks/onboarding-survey?version=1): `onboarding-survey.tsx`, `onboarding-survey-data.tsx`, `onboarding-survey-marks.tsx`, `onboarding-survey.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `onboarding-survey.tsx` | `onboarding-survey.tsx` | Kept: the progress line, one question at a time that crossfades while the card springs to its height, option cards picked with number keys, Enter to go on, Skip. Changed: five fixed questions of the app (name and language, wishes, style, times, consent), of which the caller picks the set and the order; the caller holds the first answers and saves the last. Gone: the sample questions, the marks, the setup checklist, the summary and the autoplay. |
| `onboarding-survey.module.css` | `onboarding-survey.module.css` | Progress, question, option and foot rules, new rules for the switch rows; tokens and `var()` durations. |
| `onboarding-survey-data.tsx`, `onboarding-survey-marks.tsx` | none | Not taken. |

`components/arc-x/source-cards/` is adapted from the Arc Pro component `source-cards`, version 1. Like `update-card` it
is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules
(CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `source-cards` (https://uiarc.dev/components/source-cards?version=1): `source-cards.tsx`, `source-cards-view.tsx`, `source-cards-data.ts`, `source-cards-marks.tsx`, `source-cards-simulation.tsx`, `source-cards-simulation.module.css`, `source-cards.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `source-cards.tsx`, `source-cards-view.tsx` | `source-cards.tsx` | Kept: the 84 px card, the grid, the last card with stacked marks and a count that opens the others. Changed: the host is always shown, cut at its start so the real domain stays; the mark is `arc-x/site-mark` and no picture is loaded. Gone: citations in a text, the hover preview, the status, search and error states. |
| `source-cards.module.css` | `source-cards.module.css` | Card, stack and grid rules only; tokens and `var()` durations. |
| `source-cards-data.ts`, `source-cards-marks.tsx`, `source-cards-simulation.tsx`, `source-cards-simulation.module.css` | none | Not taken. |

`components/arc-x/agent-plan/` is adapted from the Arc Pro component `agent-plan`, version 1. Like `update-card` it is
Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro component `agent-plan` (https://uiarc.dev/components/agent-plan?version=1): `agent-plan.tsx`, `agent-plan-parts.tsx`, `agent-plan-data.ts`, `agent-plan-marks.tsx`, `agent-plan.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `agent-plan.tsx` | `agent-plan.tsx` | Kept: the card with a status glyph, the foot that swaps between a question and its answer, the body that folds. Changed: from a list of steps with progress to one proposal, with its task, times, what it reads, when it tells and when it stops, in five states (waiting, on, done, not turned on, replaced). Added: the old value under each fact that a change replaces, other words for its times, and no Change button where the caller has none. Gone: the steps with their drag, edit and retry, substeps, streamed text, the rolling count, the simulated run. |
| `agent-plan-parts.tsx` | `agent-plan.tsx`, `auto-height.tsx` | Kept: `StatusGlyph`, in the app's tones, and `AutoHeight`. |
| `agent-plan.module.css` | `agent-plan.module.css` | Card, glyph and foot rules, new rules for the facts; tokens and `var()` durations. |
| `agent-plan-data.ts`, `agent-plan-marks.tsx` | none | Not taken. |

`components/arc-x/notification-preferences/` is adapted from the Arc Pro block `notification-preferences`, version 1.
Like `update-card` it is Arc Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it
follows the app's rules (CSS modules, tokens, springs from `arc-x/motion/motion.ts`).

| | |
|---|---|
| Source | Arc Pro block `notification-preferences` (https://uiarc.dev/components/blocks/notification-preferences?version=1): `notification-preferences.tsx`, `notification-preferences-data.ts`, `notification-preferences.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `notification-preferences.tsx` | `notification-preferences.tsx` | Kept: rows with a note, the tick that rises beside a saved row, the failed save with "Try again". Changed: from a matrix of channels to three rows (quiet hours, notifications a day, the words of a notification), controlled, with one callback for each change. Gone: channels, projects and their overrides, the sample notification, the simulated save. |
| `notification-preferences.module.css` | `notification-preferences.module.css` | Row and tick rules only; tokens and `var()` durations. |
| `notification-preferences-data.ts` | none | Not taken. |

`components/arc-x/recording-bar/` is adapted from the Arc Pro component `dictation-button`. Like `update-card` it is Arc
Pro source, licensed with the owner's Arc Pro plan, not MIT, and not vendored here; it follows the app's rules (CSS
modules, tokens, reduced motion through `arc-x/motion/use-static-motion.ts`, `lucide-react` icons).

| | |
|---|---|
| Source | Arc Pro component `dictation-button` (https://uiarc.dev/components/dictation-button): `dictation-button.tsx`, `use-dictation.ts`, `dictation-button-recognizer.ts`, `dictation-button-web-speech.ts`, `dictation-button-marks.tsx`, `dictation-button.module.css` |
| Taken | 2026-12-27 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `dictation-button.tsx` | `recording-bar.tsx` | Kept: the recording face with cancel, wave, clock and the round confirm button; the wave of 3 px bars that eases each bar in one frame loop without React renders, and its outline for reduced motion. Changed: the bar is as wide as its place, the level comes from the caller, faster rise and fall, no frame is asked for while the page is hidden, the clock is the app's. Added: levels as a function of time for a drawn wave, the warning tone of the last seconds. Gone: the pill that grows out of the microphone, the retry face, the composer around it and the autoplay. |
| `dictation-button.module.css` | `recording-bar.module.css` | Bar, wave and clock rules only; tokens and `var()` durations. |
| `use-dictation.ts`, `dictation-button-recognizer.ts`, `dictation-button-web-speech.ts`, `dictation-button-marks.tsx` | none | Not taken. |

## Generated views

`components/arc-x/gen-ui/` (the parts of a generated view, docs/intelligent-ui-components.md) adds no Arc source of its
own. It draws each catalog tag with the vendored items above (`badge`, `button`, `input`, `number-field`,
`progress`, `segmented-control`, `select`, `slider`, `switch`, `tabs`) and the app's own `arc-x` parts
(`panel`, `data-table`, `chart-card`, `trend-chart`, `stacked-bar-chart`, `key-value`, `check-steps`,
`option-list`, `notice-line`, `stage-swap`, `live-label`, `code-panel`, `stat-tile`). A `Choice` of two to four options is
drawn as buttons in the look of `arc-x/choice-card`, since picking one sends a message.

### Chart parts of a generated view

`components/arc-x/share-bar/`, `radar-chart/`, `funnel-chart/`, `flow-chart/` and `ring-dial/` are adapted from the Arc Pro
components `split-bar`, `radar-chart`, `funnel-chart`, `sankey-flow` and `activity-rings`. Those are Arc Pro source, licensed
with the owner's Arc Pro plan. They are not MIT: the first line of this file and `LICENSE` in this folder do not cover them,
and their files are not vendored here. The folders live under `arc-x` because most of every file changed, so they follow the
app's rules (CSS modules, tokens, reduced motion through `arc-x/motion/use-static-motion.ts`, rolling digits through
`NumberValue`, words in `lib/chat-strings.ts`). All five share `arc-x/chart/`: the figure around the plot, the tip, the legend,
the hidden table, the percent text, the keys and one spring hook (`use-springs.ts`). The math is in plain files with tests
(`__test__/gen-ui-charts.test.ts`), and the iPhone app runs the same steps.

| | |
|---|---|
| Source | Arc Pro components `split-bar` (https://uiarc.dev/components/split-bar), `radar-chart` (https://uiarc.dev/components/radar-chart), `funnel-chart` (https://uiarc.dev/components/funnel-chart), `sankey-flow` (https://uiarc.dev/components/sankey-flow), `activity-rings` (https://uiarc.dev/components/activity-rings): `<name>.tsx` and `<name>.module.css` of each |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `split-bar.tsx` | `share-bar/share-bar.tsx`, `share.ts` | Kept: the bar of tinted parts with a solid edge, the picked part that gets 4.5% wider while the others give way, names inside where they fit, the readout, edges on the smooth spring. Gone: switching parts off, the lane of labels with leader lines, title and description, the canvas text measurer, `RollingNumber`. Added: a list of every part under the bar; whole percents when all are whole, `<0.1%`; a thin part opens for its label when picked; one tab stop with arrow keys. |
| `split-bar.module.css` | `share-bar/share-bar.module.css` | Bar, part, edge and readout rules on the app's tokens; the list is new. |
| `radar-chart.tsx` | `radar-chart/radar-chart.tsx`, `radar.ts` | Kept: the hairline web, outlines with a light fill, markers on the axis in focus, a key that brings its profile forward, shapes that morph. Gone: its tooltip card and the column with the distance to the best, the size of 320 px, `rings`. Changed: five rings; the web takes 140 to 240 px from its card and the longest word of the labels; the height ends under the lowest label; the tip stands outside the web, or across the center in a narrow card. |
| `radar-chart.module.css` | `radar-chart/radar-chart.module.css` | Web, shape, marker and label rules only, tokens and `var()` durations. |
| `funnel-chart.tsx` | `funnel-chart/funnel-chart.tsx`, `funnel.ts` | Kept: `thicknessAt` (flat stages, eased steps), the loss at each step, the solid piece that slides to the stage in focus, level when wide and upright when narrow. Gone: the dots and their canvas loop, the split by segment, the word "Start", `Rolling`. Changed: the rule for level or upright (420 px, and 96 px for each stage), rows as high as the longest name needs, a gain with its arrow up, a line of 2 px for a stage of 0. |
| `funnel-chart.module.css` | `funnel-chart/funnel-chart.module.css` | Written anew for the words over or beside the band; tokens only. |
| `sankey-flow.tsx` | `flow-chart/flow-chart.tsx`, `flow-layout.ts` | Kept: bars, ribbons, the six passes of `computeLayout`, the trace that pours the share of a picked mark through its whole way. Gone: the drifting grains and their button, the names of the columns, the halo behind labels, the upright form. Changed: a name owns a slot as high as its label, so no label is hidden or covered; the scale is found by halving; the height comes from the labels, not from the values; each column has its own width and the plot scrolls sideways; hues for the first column only. |
| `sankey-flow.module.css` | `flow-chart/flow-chart.module.css` | Ribbon, bar and label rules only, tokens and `var()` durations. |
| `activity-rings.tsx` | `ring-dial/ring-dial.tsx`, `rings.ts` | Kept: the rings of ticks with a mask that opens over them, the marker, the second lap, a row that brings its ring forward. Gone: the row of days, the average in the middle, the event when a goal closes, the number that counts up. Changed: one to four rings (four are thinner), the middle is empty at rest with two or more, the check keeps its place, a goal without a value draws an empty ring. |
| `activity-rings.module.css` | `ring-dial/ring-dial.module.css` | Dial, tick, marker and row rules; the list stands beside the dial from 480 px and under it below that. |
| `icons.tsx` of `activity-rings` | none | Not taken; the check is `lucide-react`. |

The `trend` line of a `Stat` is the app's own `arc-x/mini-spark` with three more props (`endColor`, `base`, `trace`) and a dot
that goes with the line to new data. The free Arc component `sparkline` (MIT) was only the model for its look; none of its
code is here.

### Content and input parts of a generated view

`components/arc-x/time-line/`, `details-row/`, `star-rating/`, `check-row/`, `picker-field/` and `date-field/` are adapted from
free Arc items (MIT, like the vendored items above; `LICENSE` in this folder covers them). They live under `arc-x` because most
of every file changed. No Arc file is vendored for them; the icons are `lucide-react`, the springs the app's motion tokens,
reduced motion goes through `arc-x/motion/use-static-motion.ts`, and the words are in `lib/chat-strings.ts`.

| | |
|---|---|
| Source | `https://uiarc.dev/r/<item>.json`: `timeline`, `accordion`, `rating`, `checkbox`, `date-picker`, `calendar` (with `lib/use-today.ts`) |
| Taken | 2026-12-22 |
| License | MIT |

| Upstream file | Here | What changed |
|---|---|---|
| `timeline.tsx`, `.module.css` | `time-line/time-line.tsx`, `.module.css` | Kept: the ordered list with a mark for each event, a line that draws itself to the next one, the time at the end of the title's line. Gone: day groups with sticky labels, clock times and relative times, actors, avatars, icons, expanding rows, arrow keys, the scroll area. Changed: events stay in the given order, the time is any short text, the mark is a dot in one of five tones on the grid of `check-steps`, and an event comes in with the delays of the view. Added: a disc with the icon of a way to travel, a line of its own for that way, parts under the detail. |
| `accordion.tsx`, `.module.css` | `details-row/details-row.tsx`, `.module.css` | Kept: the panel and content variants (height on the smooth spring, 6 px of travel, subtle blur), the chevron that turns 180°, the closed panel out of the accessibility tree. Gone: the Radix accordion, the item list, one row open at a time, the large size, the grey answer text. Added: the content is drawn at the first opening and stays; two rows after each other share one rule; reduced motion fades. |
| `rating.tsx`, `.module.css` | `star-rating/star-rating.tsx`, `.module.css`, `score.ts` | Kept: the clipped star over an empty one, the kept score under a preview, the press scale, the second press that clears, Backspace and Delete, the preview that waits after a pick. Gone: half stars as input, word labels ("Great"), sizes, the description, the form field, the uncontrolled value. Changed: the score of a pointer comes from the width of the row (`score.ts`), left of the first star is none, digits pick a star. Added: `StarScore`, a picture of a score with halves; stars shrink in a narrow card. |
| `checkbox.tsx`, `.module.css` | `check-row/check-row.tsx`, `.module.css` | Kept: the check path, the fill from .85 and the check that draws with it, both fading out. Gone: the Radix checkbox, the dash, the description, the uncontrolled value. Changed: the whole row is the control, the box goes to .95 under a press, and the words of a done row turn grey. |
| `date-picker.tsx`, `.module.css` | `picker-field/picker-field.tsx`, `.module.css`, `date-field/date-field.tsx` | Kept: the field with an icon, a value that crossfades and a chevron, Arrow Down that opens, Clear, the 180 ms before a pick closes the calendar, the focus on the day with the tab stop. Changed: the popover is the vendored `popover`; Tab past an end closes it. Gone: the status text in the footer, `locale`, `format`, disabled dates. Split, so that the time field shares the field. |
| `calendar.tsx`, `.module.css` | `date-field/month-panel.tsx`, `calendar-day.ts`, `date-field.module.css` | Kept: six weeks always, the disk placed by week and weekday that glides with the morph spring, the numbers that change color as it passes, the month crossfade, the keys. Changed: days are year, month and day numbers and never a `Date`, so a time zone cannot move one; names are fixed English. Added: the title opens reels for the month and the year. Gone: disabled dates, `locale`, the uncontrolled month. |
| `lib/use-today.ts` | `date-field/use-today.ts` | The same clock; it returns a day of `calendar-day.ts`. No server value. |

`components/arc-x/reels/` is adapted from the Arc Pro component `date-reel`; `components/arc-x/time-field/` and the month and
year reels of `date-field/` use it. That component is Arc Pro source, licensed with the owner's Arc Pro plan. It is not MIT: the
first line of this file and `LICENSE` in this folder do not cover it, and its files are not vendored here.

| | |
|---|---|
| Source | Arc Pro component `date-reel` (https://uiarc.dev/components/date-reel): `date-reel.tsx`, `date-reel.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `date-reel.tsx` (physics) | `reels/reel-motion.ts` | Kept: eleven rows on a cylinder of 20° steps, the flick that runs out on a row, the spring at the end, the give past an end, the easing of the wheel. Changed: pure functions on one reel; the spring at the end of a flick is a little stiffer, so a reel lands sooner. |
| `date-reel.tsx` (columns, pointer, keys) | `reels/reels.tsx` | Kept: the rows painted by script into a drum and a lens window, drag, click on a row, wheel, arrow, Page, Home and End keys, typing. Gone: the summary, quick picks, confirm, intro, `speed`, `paused`, `accent`, the AM and PM reel, all date logic. Changed: any columns with entry numbers in and out. Added: `land()` for a popover that closes while a reel turns; a value from outside turns the reels. |
| `date-reel.module.css` | `reels/reels.module.css` | The drum, its mask, the lens and the window. A flat lens with no glass edge or shadow, the focus ring on the lens row, tokens only. |
| none | `time-field/time-field.tsx`, `day-time.ts` | New: a 24 hour time on two reels in the shared field, with the steps 1, 5, 10, 15 and 30. |

`components/arc-x/code-steps/` is adapted from the Arc Pro component `code-magic-move`. That component is Arc Pro source, licensed
with the owner's Arc Pro plan. It is not MIT: the first line of this file and `LICENSE` in this folder do not cover it, and its
files are not vendored here.

| | |
|---|---|
| Source | Arc Pro component `code-magic-move` (https://uiarc.dev/components/code-magic-move): `code-magic-move.tsx`, `code-magic-move.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `code-magic-move.tsx` (tokens, pairs) | `code-steps/words.ts` | Kept: words paired by the longest sequence both versions share, then the nearest equal word that is left; bands of changed lines; lines added and removed. Gone: the regex tokenizer, its kinds and colors. Changed: a small parser that knows words of any script. |
| `code-magic-move.tsx` (engine) | `code-steps/stage.ts`, `move-times.ts` | Kept: glide, lift, typing behind a caret, the scrub of a drag, the rubber at the ends, a move back that runs backwards. Changed: places are measured in the real text, not worked out in `ch` and `em`; words that go the same way share one element; the layer is there only during a move, and real text with the app's highlighter at rest; new words are cut at whole characters; no frame runs at rest. Gone: `speed`, `paused`, the clock that always runs. |
| `code-magic-move.tsx` (component) | `code-steps/code-steps.tsx` | Kept: header with counts, caption, dots with a pill that fills, arrow keys, drag. Changed: Play starts only by a press and walks once; a mouse on words selects them; steps can arrive and grow. Added: Copy, Home and End, words for screen readers. Gone: the default steps, `autoPlay`, `accent`, the uncontrolled index. |
| `code-magic-move.module.css` | `code-steps/code-steps.module.css` | Panel, header, bands, caption and dots on the app's tokens; a line of 20 px at any size of the type. |
| `icons.tsx` | none | Not taken; the icons are `lucide-react`. |

`components/arc-x/ticket-card/` is adapted from the Arc Pro component `ticket-tear`. That component is Arc Pro source, licensed
with the owner's Arc Pro plan. It is not MIT: the first line of this file and `LICENSE` in this folder do not cover it, and its
files are not vendored here.

| | |
|---|---|
| Source | Arc Pro component `ticket-tear` (https://uiarc.dev/components/ticket-tear): `ticket-tear.tsx`, `ticket-tear.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `ticket-tear.module.css` | `ticket-card/ticket-card.module.css` | Kept: the notches as masks at the corners of two halves. Changed: the line lies across the ticket, its holes are drawn dots, an edge of 1 px goes around the notches in place of a shadow. |
| `ticket-tear.tsx` | `ticket-card/ticket-card.tsx` | Only the split in a body and a stub. Gone: the tear, the fall, the keys, the paper fibers. New: icon, title, time, code with a copy button, facts. |

`components/arc-x/route-map/` is adapted from the Arc Pro component `offices-map`. That component is Arc Pro source, licensed with
the owner's Arc Pro plan. It is not MIT: the first line of this file and `LICENSE` in this folder do not cover it, and its files are
not vendored here.

| | |
|---|---|
| Source | Arc Pro component `offices-map` (https://uiarc.dev/components/offices-map): `offices-map.tsx`, `offices-map.module.css` |
| Taken | 2026-12-22 |
| License | Arc Pro license (not MIT) |

| Upstream file | Here | What changed |
|---|---|---|
| `offices-map.tsx` (component) | `route-map/route-map.tsx`, `stop-strip.tsx`, `stop-card.tsx` | Kept, of its narrow layout: a map, a row of chips with a fill that glides, a card whose words change in their place while its height follows. Changed: stops of a trip in place of offices, a place can come twice, there can be no map; the card holds any parts. Gone: the card that floats beside a place, photos, faces, clocks, working hours, the sample data. |
| `offices-map.tsx` (map) | `route-map/sketch.tsx`, `labels.ts`, `shapes.ts` | Kept: a curve from place to place, something that goes along it once, the ring that pings where it lands, 32 px to press, the halo behind a name. Changed: numbered places at the positions of the answer; the lines are the legs of the trip and stay; one dot goes to a new pick, not one to every place; springs outside React, no frame at rest. New: areas of water and park, names and marks that find a free place, lines that draw while the answer comes. Gone: the dots of the land and where the sun is up, the projection, pulses, arcs that start by themselves. |
| `offices-map.module.css` | `route-map/*.module.css` | Chips, card, ring and halo on the app's tokens. A quiet grid of dots as the ground, in a panel. |
| `offices-map-data.ts`, `offices-land.ts`, `icons.tsx`, `v2-avatars.ts` | none | Not taken; the icons are `lucide-react`. |
