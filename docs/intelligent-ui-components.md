# Intelligent UI components: look, interaction and motion

This file is the visual design of the UI catalog. The engine, the grammar and the wire are in
[intelligent-ui.md](intelligent-ui.md). Each tag has one design. The desktop draws it with Arc parts. The phone draws
it with SwiftUI views that match the same look, interaction and motion (owner rule: "The swift UI implementation should
match the Arc design UI/UX/Motion").

Sources: the Arc MCP (searched Pro first, then free; no Arc block is a generated-UI catalog, so the catalog reuses the
app's `arc-x` parts and adds the free Arc `slider`; the parts of [Parts in detail](#parts-in-detail) follow the Arc items
named there), `packages/dashboard/ui/src/components/arc/motion-tokens.ts`,
`apps/ios/Portato/Design/{Theme,Motion,Parts,Buttons}.swift`, `docs/dashboard.md:4405-4434`, `docs/ios-app.md:300-330`.

## Rules for every tag

| Rule                            | Desktop                                                                                             | Phone                                         |
| ------------------------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| Colors                          | Arc semantic tokens only (`--surface`, `--foreground`, `--text-secondary`, `--border`, tone tokens) | `Theme` and `Tone` only                       |
| Tones the model may name        | `neutral`, `info`, `success`, `warning`, `danger`. Any other value is `neutral`                     | The same five `Tone` cases                    |
| A hue means a state or a series | Buttons, links and progress bars have no hue                                                        | Same (`docs/ios-app.md`)                      |
| Chart series colors             | The app's series palette in order. The model never names a color                                    | `Theme.series` in order                       |
| Type                            | The chat answer's type scale. Regular and medium weights only                                       | `.ui`, `.display`, `.code`, with Dynamic Type |
| Copy the app writes             | Sentence case, no em dashes, verbs on buttons                                                       | Same                                          |
| Width                           | The block fills the answer column, like a code panel                                                | Full readable width of the row                |
| Never cut key text              | Labels and values wrap. A table scrolls sideways; it never cuts a cell with "..."                   | Same                                          |
| Focus                           | Keyboard focus gets the shared `:focus-visible` ring; pointer focus gets none                       | System focus                                  |

## Motion

The motion values are the Arc presets. The phone uses springs with the same duration and bounce.

| Name    | Arc (`motion-tokens.ts`)                                                                                                                                                              | SwiftUI                                                                                                                                       | Used for                                               |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| press   | `spring.snappy`: 0.26 s, bounce 0                                                                                                                                                     | `.spring(duration: 0.26, bounce: 0)` (add `Motion.press`; the existing `Motion.snappy` has bounce 0.12 and is not this)                       | Button press scale 0.97, toggle thumb, selected choice |
| smooth  | `spring.smooth`: 0.4 s, bounce 0                                                                                                                                                      | `Motion.smooth` (already 0.4, 0)                                                                                                              | Part entrance, block height, tab content               |
| morph   | `spring.morph`: 0.42 s, bounce 0                                                                                                                                                      | `.spring(duration: 0.42, bounce: 0)` (add `Motion.morph`)                                                                                     | Tab and segment indicator, chart reshape, bar width    |
| stagger | `stagger.item`: 0.035 s, total under 0.4 s                                                                                                                                            | the same delays                                                                                                                               | Parts that arrive in one batch                         |
| blur    | `blur.soft`: 4 px                                                                                                                                                                     | `.blur(radius: 4)`                                                                                                                            | Entrance only                                          |
| sweep   | `duration.considered` 0.48 s: `ease.standard` for `Rings`, `ease.inOut` for the trend line of `Stat`                                                                                  | `.timingCurve(0.22, 1, 0.36, 1, duration: 0.48)` and `.timingCurve(0.65, 0, 0.35, 1, duration: 0.48)` (add `Motion.sweep` and `Motion.trace`) | The arc of a ring, the first draw of a trend line      |
| reel    | The wheel of the Arc `date-reel` runs its own physics: the flick keeps its speed, then a spring without overshoot (stiffness 260, about 0.39 s; 300 for a key) puts a row in the lens | The system wheel                                                                                                                              | `TimeField`, the month and year of `DateField`         |
| reduced | opacity only, `duration.instant` 0.12 s, no move, no blur, no number roll                                                                                                             | `Motion.reduced` (0.15 s ease out) through `Motion.pick(_, reduce:)`                                                                          | Every case above                                       |

### What moves, and when

| Event                                           | Motion                                                                                                                                                                                                           |
| ----------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A part arrives while the answer streams         | Opacity 0 to 1, rise 4 px to 0, blur 4 px to 0, `smooth`. Parts of one batch stagger by 0.035 s                                                                                                                  |
| The block grows                                 | Its height follows with `smooth`. Text under the block never jumps. While a part inside springs its own height (`Details`, "Show source"), the block is as high as the part in each frame, with no second spring |
| A row, step or item is appended to an open list | The new item enters like a part. Old items do not move                                                                                                                                                           |
| A number changes (phase 3, phase 4)             | Digits roll: `NumberValue` with `countUp` on the desktop; `.contentTransition(.numericText())` with `smooth` on the phone                                                                                        |
| Chart data changes                              | Paths and bars reshape with `morph` (the desktop `chart` already has `morph-path` and `reshape-bar`); Swift Charts with `.animation(Motion.morph, value:)`                                                       |
| Tab or segment change                           | The indicator slides with `morph` (shared layout; `matchedGeometryEffect` on the phone). Content crossfades with `smooth`                                                                                        |
| Press on a button or choice                     | Scale 0.97 with `press`, back on release                                                                                                                                                                         |
| A choice is picked                              | The picked card takes the selected look with `press`. Others fade to 0.6 opacity with `smooth`. They stay readable                                                                                               |
| The UI pass starts                              | A placeholder with reserved height and shimmer text "Building the view" (`arc/text-shimmer`; a phone shimmer with the same sweep). On result: crossfade with `smooth` (`arc-x/stage-swap`)                       |
| A part cannot be drawn                          | It shows a `NoticeLine` in `warning` with "This part could not be drawn" and a "Show source" disclosure (`smooth` height)                                                                                        |

## Block states

```
 streaming ──► settled ──► (phase 3) live ──► sent (a Button or Choice started a turn)
     │             │
     │             └─► broken: some parts failed → notice per part; whole block failed → the code panel + "Fix"
     └─► the source is still arriving: only complete start tags draw; no spinner inside the block
```

- While the answer streams, no part shows a spinner. A part draws when its start tag is complete.
- Sessions and other read-only views keep the code panel in this build ([intelligent-ui.md](intelligent-ui.md) 10.4).
- After a Button or Choice sends, the block stays live. The sent control shows a small `DrawnCheck` beside its label for
  1.2 s (`arc-x/check-steps` `CheckMark` on the desktop, `DrawnCheck` on the phone).

## The catalog

| Tag                                   | What it is                                                                                                                                                                                                                                                                                       | Desktop part                                                                                              | Phone view                                                                                                                                                                                           |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Card`                                | A titled surface that groups parts. A card inside a card has no surface of its own. Cards side by side end on one line                                                                                                                                                                           | `arc-x/panel` `Panel` with a header: title medium, subtitle `--text-secondary`                            | A rounded `Theme.surface` card with `CardHeading` and the panel corner and border of the desktop                                                                                                     |
| `Stack`                               | Parts in a column or a row, gap `s`/`m`/`l` (8/12/20 px). A row of only `Stat` parts stays a row (min 140 px each)                                                                                                                                                                               | Flex. Under 480 px of block width each wide part of a row takes its own line; badges and buttons flow     | `HStack` inside `ViewThatFits`, so a row falls back to a column; `FlowLayout` for badges and buttons                                                                                                 |
| `Columns`                             | Equal side-by-side children, such as two cities. Min 220 px a column, 140 px when all are `Stat`                                                                                                                                                                                                 | CSS grid, `auto-fit`                                                                                      | The same auto-fit as a `Layout`                                                                                                                                                                      |
| `Heading`                             | A short section title                                                                                                                                                                                                                                                                            | The answer's `h3` style                                                                                   | `.display` at the answer's heading size                                                                                                                                                              |
| `Text`                                | A paragraph with inline marks (bold, italic, code, link)                                                                                                                                                                                                                                         | The chat Markdown inline renderer                                                                         | `MarkdownInline` (only `https`, `http`, `mailto` links stay)                                                                                                                                         |
| `Stat`                                | A label, a big value, a unit, an optional delta. The tone colors the delta, or the value when there is no delta. A currency sign stands before the value (`-$3,250`). `trend` draws a small line beside it ([Stat trend](#stat-trend))                                                           | `arc-x/stat-tile` `StatReading`, value in `NumberValue`                                                   | A stat view: label `.ui` secondary, value `.display` tabular, delta with tone ink and an arrow SF Symbol                                                                                             |
| `KeyValue`                            | Label and value rows                                                                                                                                                                                                                                                                             | `arc-x/key-value` `KeyValue`                                                                              | `Grid` rows: label secondary, value primary, both wrap                                                                                                                                               |
| `Table`                               | Columns and rows of data                                                                                                                                                                                                                                                                         | `arc-x/data-table` `DataTable`. Numbers right-aligned and tabular. Sort on header click. Sideways scroll  | A `ScrollView(.horizontal)` with a `Grid`: header row in secondary medium, row rules `Theme.border`, numbers right-aligned                                                                           |
| `Chart`                               | `bar`, `line` or `area` over x labels, one or more series. The axis is compact from 10,000 (`3M`). Bars under 0 go down from the zero line. A line whose low is over half of its high does not start at 0. With no title, one series gives its name; a title that the card has is not said twice | `arc-x/chart-card` with `trend-chart` (line, area) or `stacked-bar-chart` (bar); legend and hover tooltip | Swift Charts (`BarMark`, `LineMark`, `AreaMark`), `Theme.series`, legend under the chart; a drag along the chart or a tap shows the values over it (a still long press opens the menu of the answer) |
| `Chart` of `share`, `radar`, `funnel` | Parts of one whole on one bar; 1 to 3 profiles on a web; stages that get smaller. [share](#share), [radar](#radar), [funnel](#funnel)                                                                                                                                                            | `arc-x/chart-card` with new parts after the Arc Pro `split-bar`, `radar-chart` and `funnel-chart`         | `Canvas` and `Shape` views in the frame of `UiChart`: the same title, unit line and tip                                                                                                              |
| `Flow`                                | Where an amount goes: names in columns, ribbons between them. [Flow](#flow)                                                                                                                                                                                                                      | `arc-x/chart-card` with a new part after the Arc Pro `sankey-flow`, without its moving grains             | The same layout in a `Canvas`, sideways scroll when it is wider than the card                                                                                                                        |
| `Rings` + `Ring`                      | 1 to 4 goals as rings of small ticks. More than 100% draws a second lap. [Rings](#rings)                                                                                                                                                                                                         | A new part after the Arc Pro `activity-rings`: the dial and its list, no days                             | A `Canvas` dial with the list under it                                                                                                                                                               |
| `Steps`                               | Ordered steps, with an optional current step                                                                                                                                                                                                                                                     | `arc-x/steps` `Steps` (`current`, `done`)                                                                 | A numbered list with the same step dots and rule; the current step in `foreground`, done steps with `DrawnCheck`                                                                                     |
| `Timeline` + `Event`                  | Events in the order the model gives, each with a time and a detail. With `by` the dot is an icon and the line under it is the ride; parts stand under the detail. [Timeline](#timeline)                                                                                                          | A new part after the free Arc `timeline`, on the grid of `arc-x/check-steps`                              | The grid of `UiSteps` with `StatusDot`; the disc of a way is a `Circle` with the SF Symbol of the way                                                                                                |
| `Diff`                                | Before and after text                                                                                                                                                                                                                                                                            | `arc-x/diff-view` `DiffView`, word level                                                                  | Word segments: removed in `Tone.danger` fill with strike, added in `Tone.success` fill. The host sends the segments, so both sides match                                                             |
| `CodeSteps` + `CodeStep`              | Code in versions: words that stay go to their new place, new ones are typed. [Code steps](#code-steps)                                                                                                                                                                                           | A new part after the Arc Pro `code-magic-move`, with the app's own highlighter                            | `UiCodeSteps`: one `Text` for each version, colored by `CodePainter`. A `TextRenderer` draws its words where they are now                                                                            |
| `Cover`                               | The head of a page: title, subtitle and a row of parts on a soft tone. [Cover](#cover)                                                                                                                                                                                                           | `arc-x/cover-panel` `CoverPanel`                                                                          | A `RoundedRectangle` in the tone's fill with a `Canvas` of dots                                                                                                                                      |
| `Route` + `Stop` + `Area`             | A way with its stops: a sketch map, a chip for each stop, a card for the picked one. [Route](#route)                                                                                                                                                                                             | `arc-x/route-map` `RouteMap`, after the Arc Pro `offices-map`                                             | A `Canvas` for the ground, areas and legs, views for the places and words, a chip row, a card                                                                                                        |
| `MapLink`                             | A button that shows a place in a map app. [Map button](#map-button)                                                                                                                                                                                                                              | `arc/button` `Button`, secondary, with `MapPin`                                                           | `PortatoButtonStyle` `.secondary` with `mappin.and.ellipse`                                                                                                                                          |
| `Ticket` + `Item`                     | A booking: what, when, its code and its facts. [Ticket](#ticket)                                                                                                                                                                                                                                 | `arc-x/ticket-card` `TicketCard`, after the shape of the Arc Pro `ticket-tear`                            | A `Shape` with two notches                                                                                                                                                                           |
| `Forecast` + `Day`                    | Days with the sky, the rain, and a bar from the low to the high. [Forecast](#forecast)                                                                                                                                                                                                           | `arc-x/day-forecast` `DayForecast` in `arc-x/chart-card`; the bar is the track of `arc-x/range-bar`       | A `Grid` in the frame of `UiChart`                                                                                                                                                                   |
| `Callout`                             | A note with a tone and a title. Inside a card: only the rule, the icon and the words                                                                                                                                                                                                             | A `Panel` with a 2 px leading rule in the tone ink and the tone icon                                      | The same card with a leading `Rectangle` in `Tone.ink` and the matching SF Symbol                                                                                                                    |
| `Badge`                               | A short tag                                                                                                                                                                                                                                                                                      | `arc/badge` `Badge` with the tone                                                                         | `Badge` from `Parts.swift` with `Tone.fill` and `Tone.ink`                                                                                                                                           |
| `Progress`                            | A value out of a max, with a label                                                                                                                                                                                                                                                               | `arc/progress` `Progress` (no hue until it is full)                                                       | The same 7 pt bar. Full, it turns `Theme.success` with a check, as Arc's does                                                                                                                        |
| `Tabs` + `Tab`                        | Views to switch between; the choice stays in the client                                                                                                                                                                                                                                          | `arc/tabs` with the sliding indicator                                                                     | A custom tab strip: labels in a row, an indicator capsule with `matchedGeometryEffect` and `morph`. Not the system segmented picker, so it matches the desktop                                       |
| `Details`                             | A line that opens parts under it; open or closed stays in the client. [Details](#details)                                                                                                                                                                                                        | A new part after the free Arc `accordion`                                                                 | A button row with a chevron, the parts under it                                                                                                                                                      |
| `Rating`                              | A score in stars. With `bind` it is a control. [Rating](#rating)                                                                                                                                                                                                                                 | A new part after the free Arc `rating`                                                                    | `star.fill` symbols with a mask                                                                                                                                                                      |
| `Choice`                              | Options the person picks to answer; the pick sends a message                                                                                                                                                                                                                                     | `arc-x/choice-card` `ChoiceCard` (2-4 options) or `arc-x/option-list` (5 or more)                         | `ChoiceRow` from `Buttons.swift` in a card list; the same selected look                                                                                                                              |
| `Button`                              | An action that sends a message                                                                                                                                                                                                                                                                   | `arc/button`: `neutral` = secondary, `info` = primary, `danger` = destructive                             | `PortatoButtonStyle` `.secondary`, `.primary`, `.danger` with `press`                                                                                                                                |

### Inputs (phase 3)

| Tag                                          | Desktop part                                                                                                                                   | Phone view                                                                                                                                                                                                                                                                                                                                                     |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Slider` (bind, min, max, step, label, unit) | The free Arc `slider` (add it as `components/arc/slider/` with its provenance line). Value bubble springs up while dragging; the readout rolls | A custom slider with Arc's sizes and `--control-*` colors: a 6 pt track, a 22 pt thumb that grows to 1.16 under the finger, the bubble 18 pt above it. Not the system `Slider`, which has no bubble. A drag along the track moves it (`SidewaysPan`); a drag up or down scrolls the thread. The bubble springs with `press`; the readout uses `.numericText()` |
| `Toggle` (bind, label)                       | `arc/switch` `Switch`                                                                                                                          | A `ToggleStyle` drawn like the Arc switch: 42 by 24 pt, an 18 pt thumb that gets 5 pt wider under the finger and slides in 0.3 s, no hue (`Theme.controlOn`). The label leads and the switch trails, as in an iOS list                                                                                                                                         |
| `Select` (bind, options)                     | `arc/select` `Select`                                                                                                                          | A system `Menu` (system menus stay, `docs/ios-app.md`), labelled like the desktop trigger                                                                                                                                                                                                                                                                      |
| `Segmented` (bind, options)                  | `arc/segmented-control`                                                                                                                        | The same custom strip as `Tabs`                                                                                                                                                                                                                                                                                                                                |
| `Input` (bind, label, placeholder)           | `arc/input` `Input`                                                                                                                            | A field with Arc's outline on the card's surface, 44 pt high for a finger                                                                                                                                                                                                                                                                                      |
| `NumberField` (bind, min, max, step, unit)   | `arc/number-field` `NumberField`                                                                                                               | A field with minus and plus `IconButton`s and a rolling value. A tap on the value opens it to type                                                                                                                                                                                                                                                             |
| `Check` (bind, label)                        | A new part after the free Arc `checkbox`. [Check](#check)                                                                                      | A row with the box at its start, 44 pt high, no gap to the next one                                                                                                                                                                                                                                                                                            |
| `DateField` (bind, label, min, max)          | A new part after the free Arc `date-picker` and `calendar`, in `arc/popover`. [DateField](#datefield)                                          | Our field; a tap opens the system calendar (`UICalendarView`) in a popover                                                                                                                                                                                                                                                                                     |
| `TimeField` (bind, label, step)              | The same field; the popover holds two reels after the Arc Pro `date-reel`. [TimeField](#timefield)                                             | Our field; a tap opens the system wheels in a popover                                                                                                                                                                                                                                                                                                          |
| `Rating` (bind, label, max)                  | See [Rating](#rating)                                                                                                                          | See [Rating](#rating)                                                                                                                                                                                                                                                                                                                                          |

- A bound control moves at once in the client (local echo). The host sends the computed values back; they roll in with
  the number and chart motion above.
- A control that the host has not confirmed for 2 s shows nothing special. Only an error shows a `NoticeLine`.

### Logic errors (phase 4)

A `<Logic>` part has no look. If it fails or runs past its deadline, the block shows a `NoticeLine` in `danger` at
its top: "This view's logic stopped: <short reason>". The parts keep their last values.

Changed in K5 (the iPhone build):

- Buttons are not full width, to match the desktop.
- A `Table` puts a column's unit in its header as "Label (unit)", and sorts on a header tap.
- The check of a Done step does not animate.

## Parts in detail

The parts of this section have more shape than the ones above, so each has its numbers here. They come from the Arc
sources and from the app's tokens. "Width" is the width of the part itself, not of the window. Two widths are worked out
for each part: **wide** is a card about 700 px across (660 px inside its padding), **narrow** is a phone card of 340 pt
(308 pt inside its padding).

### Common rules

| Use                                   | Desktop                            | Phone                               |
| ------------------------------------- | ---------------------------------- | ----------------------------------- |
| Title of a chart                      | `--text-base` (14 px) medium       | `.ui(.subheadline, .medium)`        |
| Label of a field                      | `--text-sm` (13 px) medium         | `.ui(.subheadline, .medium)`        |
| Words of a row                        | `--text-sm`, line 20 px            | `.ui(.subheadline)`                 |
| Second words of a row, numbers beside | `--text-sm`                        | `.ui(.footnote)`                    |
| Small words: axis, unit, tip, time    | `--text-xs` (11 px)                | `.ui(.caption)`                     |
| A number that leads its place         | `--text-base` medium               | `.ui(.subheadline, .medium)`        |
| `--foreground`                        | words that lead, a picked mark     | `Theme.foreground`                  |
| `--text-secondary`                    | names, second words                | `Theme.secondary`                   |
| `--text-muted`                        | time, unit, a hint                 | `Theme.tertiary`                    |
| `--border`, `--border-strong`         | web, rules; empty box, empty star  | `Theme.border`, `borderStrong`      |
| `--surface-muted`                     | an empty track                     | `Theme.muted`                       |
| `--accent`                            | a mark with no series and no state | `Theme.accent`                      |
| `--control-on`, `--control-glyph`     | a checked box and its check        | `Theme.controlOn`, `controlThumbOn` |
| `--model-1` to `--model-8`            | series colors, in order            | `Theme.series`                      |
| `--model-other`                       | a part past the eighth             | `Theme.seriesOther`                 |

- "42% of a hue" is `color-mix(in oklab, <hue> 42%, var(--surface))` on the desktop, and the hue at 42% opacity over
  `Theme.surface` on the phone. Both themes use the same shares.
- All digits are tabular. A number that changes rolls as in "What moves, and when".
- **First draw.** The small extra motion of a part (a web that unfolds, an arc that sweeps, a line that traces) runs
  only when the part arrives while the answer streams. A part that was there at the first look stands still. After the
  first draw nothing moves until a value changes or a person touches it. No part has a loop.
- **Numbers.** All values of one part share one number style (`numberStyle`, `UiNumberStyle`), with `years` off. A value
  in a label carries its unit when the unit is a money sign, starts with `%` or starts with `°`. Any other unit stands
  once, in the unit line over the part, and behind each value in a tip.
- **Percent.** `Flow`, `Rings` and `funnel` write a percent this way: 0 is `0%`; under 0.05 is `<0.1%`; under 10 has one
  decimal, without `.0`; from 10 it is whole; from 99.5 to just under 100 is `>99%`; over 100 is whole (`112%`). So
  nothing reads as full before it is. `share` has its own rule, below.
- **Signs.** iOS draws a sign that its font does not have ("↔") as an emoji. `UiSigns` puts U+FE0E behind each one that can be
  both, in every text of a view and in the title of its page. What is copied, sent or searched has the text of the answer.
- **Tickets.** `Ticket` after `Ticket` in a column stands 8 px from it, whatever the gap of the column is.
- **Neighbors.** `Check` after `Check`, and `Details` after `Details`, in a column (a `Card`, a `Tab`, a `Details` or a
  `Stack`) have no gap between them, whatever the gap of the column is: they read as one list.
- **Row parts.** `Cover`, `Route`, `Ticket`, `Forecast`, `Flow`, `Rings`, `Timeline`, `Details`, `DateField` and `TimeField` fill the width of a `Stack` (the
  `FILLS` set). `Rating` and `Check` keep their own width there, as `Toggle` does.
- **Reduced motion.** Shapes, edges, arcs, disks and chevrons go to their end in one frame. What appears or goes fades
  with `reduced`. Digits change without a roll.

#### What changes when the Arc code is adapted

The registry has a newer token set than the app (see `components/arc/PROVENANCE.md`). The app keeps its own, so the
values of the Motion table hold.

| In the Arc source                          | Here                                                                                               |
| ------------------------------------------ | -------------------------------------------------------------------------------------------------- |
| `motionTokensV2`                           | `motionTokens` of `components/arc/motion-tokens.ts`                                                |
| `--series-1` to `--series-4`               | `--model-1` to `--model-8`. `--series-1` is the neutral accent in this app                         |
| `--link-accent`                            | `--accent`                                                                                         |
| `--accent-soft`                            | `--row-active`                                                                                     |
| `--v2-text-numeric`                        | `--text-base`                                                                                      |
| `--press-scale`, `--press-scale-icon`      | 0.97; 0.95 for the box of `Check`                                                                  |
| `RollingDigit`, `Rolling`, `RollingNumber` | `NumberValue` with `countUp={false}`                                                               |
| Hugeicons                                  | `lucide-react`: `Star`, `Calendar`, `Clock`, `ChevronDown`, `ChevronLeft`, `ChevronRight`, `Check` |
| Radix checkbox and accordion               | A `button` with `role="checkbox"` or `aria-expanded`. Two states do not need a new package         |
| Regular expressions                        | Hand-written scanners, the rule of this repository                                                 |
| Own tooltip, legend and hidden table       | `ChartTooltip`, `ChartLegend`, `ChartTable` of `arc-x/chart`                                       |

### The chart card around `share`, `radar`, `funnel` and `Flow`

They sit in the same `ChartCard` (`flat` inside a card) and in the same frame of the phone's `UiChart`.

| Piece       | Same as the present charts                                                                                                                                                  | Different                                                                                                                                                                                    |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Title       | `title`, else the name of the only series; not said again when the card has it                                                                                              | A `Flow` has no series: with no `title` it draws none, and its accessible name is the card's title, else "Flow"                                                                              |
| Unit line   | `--text-xs`, `--text-muted` on the desktop; `.caption`, `Theme.secondary` on the phone                                                                                      | It stands at the start of the line, not over an axis. It is left out when there is no unit or the labels carry it. For `radar` it says the scale: "0 to 10", or "0 to 10 points" with a unit |
| Height      | Reserved before the marks draw                                                                                                                                              | Each kind has its own height, below. The 244 px minimum of the card body does not apply                                                                                                      |
| Axis        | none                                                                                                                                                                        | No y gutter, no grid, no x labels                                                                                                                                                            |
| Legend      | Key 8 by 8 px (`LegendKey` `square`), 9 by 9 pt on the phone, `--text-xs`, `--text-secondary`. Over the plot on the desktop, under it on the phone                          | `share` has a list with numbers under the bar on both sides. In `radar` a key brings its profile forward instead of hiding it. `funnel` and `Flow` have none: the names stand at the marks   |
| Tip         | `ChartTooltip`: 1 px `--border`, `--radius-control`, `--surface-raised`, 6 by 10 px padding, title `--text-xs`, value `--text-sm` medium. The phone's `tip`                 | `share` has a readout line instead, and an upright `funnel` needs none. A tip jumps to the next mark and fades in with `duration.fast`, as now; Arc's tips glide                             |
| Focus       | One tab stop with `role="slider"` and `aria-valuetext`; arrow keys step, Home and End go to the ends, Escape lets go                                                        | `Flow` moves in two directions, so it is `role="group"` with a live region                                                                                                                   |
| Hidden data | `ChartTable` on the desktop                                                                                                                                                 | The phone gives one accessibility element for each part, axis, stage or name                                                                                                                 |
| Touch       | `SidewaysPan` reads along the plot and lets go at the end; a tap picks, a second tap lets go; up and down scrolls the chat; a still long press opens the menu of the answer | `radar` needs both coordinates of the finger: `SidewaysPan` gives the whole point, not only `x`                                                                                              |

### share

After the Arc Pro `split-bar`: one bar of 100%, cut into parts.

Keep: the bar and its tinted parts with a solid edge, the readout, a picked part that gets wider, edges on a spring.
Drop: switching parts off from the legend (the answer talks about this whole, so the shares stay shares of it), the lane
of labels with leader lines under the bar (it opens and closes as values change; the list names every part), the title
and description of its own.

| Piece           | Size and look                                                                                                                                                                                                                                                                                                                                                                                                |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Readout         | One line, 20 px high (22 pt), 8 px over the bar. At its end when wide, at its start under 541 px. At rest "Total" (`--text-sm`, `--text-secondary`) and the sum (`--text-base` medium). With a part picked: its key, its name, its share (`--text-base` medium), its value (`--text-sm`, `--text-muted`), 8 px apart. A long name ends in "..." here only: its lit row in the list has it in full            |
| Bar             | 44 px high, radius 12, track `--surface-muted`                                                                                                                                                                                                                                                                                                                                                               |
| Part            | Full height, radius 4, 2 px between two parts (1 px from each). Body 42% of its hue; a solid edge of the hue, 3 px wide, at its end. Picked: 62%. The others: 0.5 opacity                                                                                                                                                                                                                                    |
| Label in a part | Starts 10 px in, on the middle line. Name `--text-xs` regular, 5 px, share `--text-xs` medium, both `--foreground`. Name and share when the part is at least their text plus 30 px; the share alone from its text plus 26 px; else none                                                                                                                                                                      |
| List            | 12 px under the bar. Two columns with 24 px between from 541 px, one under it, read row by row. A row: key 8 px, name (`--text-secondary`, wraps), value (`--foreground`), share (3.4 em, at the end, `--text-secondary`), gaps 8 px, 28 px high (32 pt), 2 px between rows, `--text-sm`. The row of the picked part has `--row-hover` and `--radius-chip`; the row reaches 8 px past the text on both sides |
| Colors          | `--model-1` to `--model-8` in order. Parts 9 to 12 take `--model-other` and 55% of it in turn, so two neighbors always differ                                                                                                                                                                                                                                                                                |
| Height, 4 parts | Wide 142 px; narrow about 220 pt                                                                                                                                                                                                                                                                                                                                                                             |

**Percent.** When every share is a whole percent, no decimals (`50%`). Else one decimal for all (`35.7%`), as Arc has it.
A share over 0 that rounds to `0.0%` is `<0.1%`. A value of 0 or less, or `null`, is `0%`.

**Interaction.** Desktop: the pointer on a part, or on its row, picks it; leaving lets go. A picked part gets 4.5% of the
bar wider, or as wide as its name and share need, up to 42% of the bar; the others give way in proportion. The places that
react to the pointer do not move with it. Keys: the focus rules above; the bar is the tab stop, the rows are not. Phone: a
sideways drag over the bar reads part after part, a tap picks one and a second tap lets go. The bar is 44 pt, so it is its
own touch area. A tick of `.sensoryFeedback(.selection)` marks each new part.

**Motion.** Edges move with `smooth`, also when a part is picked. A name inside a part opens and closes with `morph`. The
readout crossfades with 6 px of rise and 2 px of blur (`press`, opacity `duration.fast`). Shares and values roll. The bar
has no first draw of its own.

**Cases.** Total 0: the empty track, "Total 0", every row at `0%`, nothing to pick. One part with a value: one full part,
`100%`. 12 parts: two columns of 6 rows (262 px in all) or 12 rows on the phone (about 490 pt); parts that are too thin
have no label. A part under 4 px shows less and less of its solid edge, as in Arc; its row still names it.

**Accessible.** Desktop: slider "Budget", value "Rent, 35.7%, $1,500". Phone: the bar is hidden; each row is one element
with the label "Rent" and the value "$1,500, 35.7%"; "Total" is one element before them.

### radar

After the Arc Pro `radar-chart`: 1 to 3 profiles on one web of 3 to 8 axes.

Keep: the hairline web, the outlines with a light fill, markers on the axis in focus, a key that brings its profile
forward, shapes that morph. Drop: its own tooltip card and the column with the distance to the best (too wide for a phone;
the values are there), and the 320 px size.

| Piece      | Size and look                                                                                                                                                                                                                                                                                                                                                         |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Web        | Diameter `D` = 240 at most, 140 at least: width minus twice the room for labels. The room is the longest word of the side labels plus 10, from 46 to 84. Wide: 240 px. Narrow: 140 to 216 pt. Centered. The first axis points up, then clockwise                                                                                                                      |
| Rings      | 5 closed outlines at 1/5 to 5/5 of the radius, 1 px `--border`; the tops 5, 10 and 100 then have a ring at each 1, 2 and 20 (Arc draws 4). Spokes 1 px `--border`; the spoke in focus is 45% of `--foreground`                                                                                                                                                        |
| Profile    | Outline 2 px, round joins, `--model-1` to `--model-3`. Fill: 12% opacity for the first, 6% for the others, 20% for the one brought forward. A profile that steps back has 0.22 opacity. The first series is drawn first, under the others                                                                                                                             |
| Marker     | Radius 4.5, the profile's hue, 2 px edge in `--surface`. Only on the axis in focus                                                                                                                                                                                                                                                                                    |
| Axis label | `--text-xs`, `--text-secondary`, line 1.25; `--foreground` in focus, and the other labels at 0.55 opacity. 10 px past the end of the axis sideways, 12 px up or down. Centered over and under the web, 120 px wide at most; at the sides aligned to the web, as wide as the free room, 160 px at most. It wraps at words; a word that is too long breaks. Never "..." |
| Box        | 40 px over the top point and 40 px under the lowest point of the web (two lines of a label and its distance). A top or bottom label of three lines or more makes its side higher                                                                                                                                                                                      |
| Legend     | For 2 or 3 profiles. The present look; each key is a button with `--radius-chip`                                                                                                                                                                                                                                                                                      |
| Height     | Wide: 320 px for an even number of axes, plus 36 px for the legend. Narrow: about 296 pt at 216 pt, plus the legend                                                                                                                                                                                                                                                   |

**Interaction.** Desktop: the pointer picks the axis nearest to its angle from the center; within 12% of the radius the
last one stays. The tip shows the axis and one row for each profile, highest first, with the key, the name and the value.
From 480 px of width it stands outside the web, past the label: over it for an axis in the upper half, under it in the
lower half, beside it at the top and the bottom. Under 480 px it stands on the other side of the center (its middle at 0.55
of the radius), so the point and the finger on it stay free. It never leaves the box. Keys: arrows go around the web. A
key of the legend brings its profile forward while the pointer is on it; a click keeps it (`aria-pressed`), a second click
lets go. Phone: a drag that starts sideways reads the axis under the finger and may then go anywhere; a tap picks an axis;
a tap on a key brings its profile forward. A key has a touch area of 44 pt that reaches past its line, so the legend keeps
its height.

**Motion.** First draw: the web fades in with `smooth` and the shapes open from the center with `smooth`. New values: each
point goes along its axis with `morph`. Markers go from axis to axis with `press`. Stepping back and coming forward: opacity
`duration.fast`.

**Cases.** A label has 3 lines at most and then "…", fewer with large text on the phone, so two of eight never touch; the tip has the whole name. One profile: no legend, its name is the title when there is none. A profile of zeros: a point at the center, no
outline; its row says `0`. Values are held in 0 to `max`; the tip says the real value. 3 axes: a triangle, the box ends
under its base. 8 axes: every label keeps its place, because the side labels are at three heights. Equal profiles lie on
each other: the key brings one forward.

**Accessible.** Desktop: slider "Headphones", value "Comfort: Sony 9, Bose 8". Phone: one element for each axis, label
"Comfort", value "Sony 9, Bose 8". The keys are buttons with the selected trait.

### funnel

After the Arc Pro `funnel-chart`: one band that gets thinner from stage to stage.

Keep: the band with flat stages and eased steps between them, the loss at each step, the solid piece that slides to the
stage in focus, level when wide and upright when narrow. Drop: the dots that stream through the band and fall out of it,
the split by segment, the word "Start".

The band is level when it is at least 420 px wide and has at least 96 px for each stage; else it is upright. So a wide card
is level up to 6 stages and upright with 7 or 8. A phone is always upright.

| Piece     | Level                                                                                                                                                                                                                                       | Upright                                                                                             |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Stage     | A column, all the same width                                                                                                                                                                                                                | A row, all the same height: 60 px, or the highest text plus 24 px                                   |
| Words     | Over the band, 12 px from it, at the start of the column, 8 px free at its end, lined up at the bottom: name (`--text-xs`, `--text-secondary`, wraps), value (`--text-base` medium), share of the first stage (`--text-xs`, `--text-muted`) | 20 px beside the band, on the middle of the row: name, then value and share on one line, 6 px apart |
| Band area | 200 px high                                                                                                                                                                                                                                 | 44% of the width, 120 to 220 px. Wide 220 px, narrow 135 pt                                         |
| Band      | Centered, 8 px free on both sides of the thickest stage. A stage is flat for 26% of the way to the next one, then an eased step (`thicknessAt` of the source). 24% of `--model-1`                                                           | The same, turned                                                                                    |
| Loss      | Under the band, 8 px from it, centered on the border of two stages, in a line 26 px high: an arrow down (8 px) and the lost percent, `--text-xs`, `--text-muted`                                                                            | At the border of two rows, at the start of the words                                                |
| Focus     | The stage in full `--model-1`, over a column of 3.5% `--foreground` with radius 14; the words of the others at 0.5 opacity                                                                                                                  | The same, a row over the whole width                                                                |
| Height    | Words (about 48 px), 12, 200, 8 and 26: about 294 px                                                                                                                                                                                        | 60 px for each stage: 240 pt for 4, 480 pt for 8                                                    |

Values in the level form are short from 10,000 (`12.35K`), as on an axis; the tip and the upright form have them in full.

**Interaction.** Desktop: the pointer on a column or a row brings the stage forward. The level form shows the tip beside
the band: the stage, its value, and as a note "62% of Visits" (the stage before). The upright form has no tip: all of it is
in the row already. Arrow keys go through the stages. Phone: a tap brings a stage forward, a second tap lets go; a row is
60 pt. There is no drag, because the stages run the way the chat scrolls.

**Motion.** First draw: the band opens from its middle line with `smooth`. New values: the band goes to its new shape with
`morph`; values, shares and losses roll. The solid piece and its column slide with `morph`; for an arrow key they jump.

**Cases.** The first stage is 100%. The thickest stage fills the area, also when it is not the first: then a share reads
`112%` and the arrow points up with the gain. No change between two stages: no arrow. The stage before is 0: no arrow. The
first stage is 0: no shares. A stage of 0 keeps a line 2 px thick. All 0: a line 2 px thick, `0` at each stage. 2 stages:
two columns or two rows. 8 stages with long names: upright, and every row grows with the longest name.

**Accessible.** Desktop: slider "Sign-ups", value "Trial, 4,200, 42% of Visits, 58% lost". Phone: one element for each
stage, label "Trial", the same value.

### Flow

After the Arc Pro `sankey-flow`: names in columns, ribbons as thick as their value.

Keep: the bars, the ribbons, the layout that pulls a name toward the ones it is tied to, the trace that pours its share
through the whole way of a picked name. Drop: the grains that drift along the ribbons and their "Flow" button, the names of
the columns, the soft halo behind labels (words are readable on these tints), and the upright form for phones: it hides the
names of thin bars, and a name must always show. A `Flow` that needs more room scrolls sideways, as a table does.

| Piece    | Size and look                                                                                                                                                                                                                                                                                                                                                                                   |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Bar      | 10 px wide, radius 2.5, as high as its value, 2 px at least. A name in the first column takes `--model-1` to `--model-8` in order; past 8, and in all later columns, 72% of `--foreground`                                                                                                                                                                                                      |
| Ribbon   | Two curves with their handles at the middle between the bars, 1 px at least. From a colored bar: 22% of its hue. Else 9% of `--foreground`                                                                                                                                                                                                                                                      |
| Label    | 7 px after its bar, centered on it: name (`--text-xs`, `--text-secondary`) over value (`--text-sm` medium). With more than 8 names in one column all labels are on one line, name and value 6 px apart, both `--text-xs`. A name is 120 px wide at most and wraps. Label height: 30 px on two lines (14 and 16), 16 px on one, more when a name wraps; the phone measures it with its text size |
| Column   | Its own width: 10, 7 and its widest label, then at least 16 px of free ribbon. The free width of the card goes to the space after each column but the last, in equal parts                                                                                                                                                                                                                      |
| Sideways | When the columns need more than the card, the plot is as wide as they need and scrolls, first column first, with no scroll bar on the phone                                                                                                                                                                                                                                                     |
| Height   | 220 px, or 1.25 times the sum of (label height + 4) of the column that needs most. 8 names in one column: about 340 px (Arc's own height). 23 names: about 575 px                                                                                                                                                                                                                               |

**Layout.** Both clients run the same steps, so both draw the same picture. `column` comes from the engine, the order in a
column is the order of `nodes`.

1. The value of a name is the larger of what comes in and what goes out.
2. A name owns a slot: `max(value × scale + 10, label height) + 4`. The scale is the largest one with which every column
   fits the height; find it by halving, 30 rounds.
3. Put the slots of a column under each other, the column in the middle of the height, each bar in the middle of its slot.
4. Run the 6 passes of `computeLayout` in the source, with slots instead of bars and a fixed gap: each pass pulls a slot to
   the middle of the names it is tied to and then pushes slots apart in their order.
5. Place the ribbons at each bar in the order of the names at their other end.

**Interaction.** Desktop: the pointer on a bar, its label or a ribbon picks it. The ribbons step back (7% of a hue, 5% of
`--foreground`), the bars too (40% and 28%), and the traced share fills in at 34% of a color: the hue of a colored name, else
`--accent`. The names on the way go to `--foreground`. Tip of a name: its value, "30% of all" as the note, then up to 4 rows
"to Rent" with their share of it ("from" for a name at the end), and "3 more" when there are more. Tip of a ribbon: "Salary to
Rent", the value, "30% of Salary". Keys: arrows up and down go through a column, left and right go to the nearest name in the
next column, Home and End to the ends, Escape lets go; a name that is out of sight scrolls in. Phone: a tap picks the mark
under the finger, else the nearest bar within 22 pt; a second tap, or a tap on a free place, lets go. A sideways drag
scrolls when the plot is wider than the card.

**Motion.** First draw: bars and ribbons open from their middle with `smooth`. New values: all go to their new places with
`smooth`. The trace fills and drains with `smooth`. Steps back: `duration.fast`. The height of the plot is fixed by the names,
not the values, so a slider never changes it.

**Cases.** One link: two bars and one ribbon, 220 px high. 40 links and 24 names: 23 names in one column stay readable on
one line each. 24 names in a chain: 24 columns, scrolls sideways. One source: one hue, all later ribbons neutral. A value
that drops to 0 leaves with the engine's node list; its bar closes to its middle.

**Accessible.** Desktop: group "Budget", `aria-roledescription="flow diagram"`; a polite live region reads "Rent, $1,500,
30% of all, from Salary"; the hidden table has From, To, Value. Phone: one element for each name, by column and top to
bottom, label "Rent", value "$1,500, 30% of all, from Salary". A name with more than one way in says the amount of each:
"from Salary $4,200, Side work $800".

### Rings

After the Arc Pro `activity-rings`: up to 4 rings inside each other, each made of small ticks.

Keep: the ticks, the marker at the end of an arc, the second lap, the list where a row brings its ring forward. Drop: the
row of days, the average of all goals in the middle (nobody stated it), the event when a goal closes.

| Piece      | Size and look                                                                                                                                                                                                                                                                                                                                                                    |
| ---------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dial       | Drawn in a box of 220 units. 216 px from 480 px of width, 184 px under it                                                                                                                                                                                                                                                                                                        |
| Ring       | 1 to 3 rings: outer radius 106, band 13, gap 7. 4 rings: band 11, gap 6, so a number still fits in the middle                                                                                                                                                                                                                                                                    |
| Ticks      | From 1 unit inside the inner edge to 1 unit inside the outer edge, round ends. `4 × round(2π × middle radius / 44)` of them: 56, 44 and 32, or 56, 48, 36 and 28. Empty: 2.2 wide, 11% of `--foreground`. Filled: 2.6 wide, the ring's hue. The fill starts at the top, clockwise                                                                                                |
| Marker     | 3 px wide, 2 units past the band on both sides, `--foreground`, with a 2 px edge in `--surface`. At 0.5% and less it is hidden                                                                                                                                                                                                                                                   |
| Second lap | A line 1.5 wide in the hue, 4 units inside the band, from the top, for the part over 100%. At 200% and more it is closed                                                                                                                                                                                                                                                         |
| Colors     | `--model-1` to `--model-4`, from the outside in                                                                                                                                                                                                                                                                                                                                  |
| Middle     | The percent of the only ring, or of the ring in focus; empty with 2 rings or more at rest. `--font-display`, `--text-3xl` (32 px); `--text-2xl` (24 px, `.display(.title2)`) under 480 px and with 4 rings                                                                                                                                                                       |
| List       | Beside the dial, 28 px from it, in the middle, from 480 px. Under it, 16 px, below that. A row: a bar 3 by 32 px in the hue, 12 px, then name (`--text-sm` medium) over "8,200 / 10,000 steps" (`--text-xs`, `--text-secondary`), then a check and the percent (`--text-sm`, `--text-secondary`). Padding 8 by 12 px, `--radius-control`, 2 px between rows; at least 44 pt high |
| Check      | 14 px in the hue, from 100%. Its place is always kept, so the percent does not move                                                                                                                                                                                                                                                                                              |
| Height     | Wide: 216 px. Narrow: 184 + 16 + 52 pt for each ring; 3 rings about 360 pt                                                                                                                                                                                                                                                                                                       |

In the narrow form the rows reach 12 px past the text on both sides, so the bars stand on the text line of the card.

**Interaction.** Desktop: the pointer or the focus on a row brings its ring forward: the others go to 0.22 opacity in the
dial and 0.5 in the list, the row gets `--surface-muted`, the middle shows its percent. A click keeps it, a second click lets
go. The dial does not react. Phone: a tap on a row does the same.

**Motion.** Arcs, markers and the second lap go from the value on the screen to the new one with `sweep`, also over 100%:
first the arc closes, then the lap starts. A new value on the way starts from where the arc is. First draw: from 0. The check
appears with `press` from 0.6 scale. The middle crossfades with `duration.fast`.

**Cases.** 0: empty ticks, no marker, `0%`. 112%: a full ring, a lap of 12%, the marker at 12%, the check, `112%`. A value
with a fail ("—"): empty ring, "—" for the percent. One ring: the percent stays in the middle. 4 rings with long names: names
wrap, the row grows, the dial keeps its place at the top when the list is higher than it.

**Accessible.** The dial is hidden. Each row is a toggle button: label "Steps", value "8,200 of 10,000 steps, 82 percent",
and "full" from 100%. The group has the `title`, else "Rings".

### Timeline

After the free Arc `timeline`. Keep: a dot column with a line, the time at the end of the title's line, dots that pop in.
Drop: days and their counts, times like "9 minutes ago", faces, rows that open, newest first (the order is the one the model
gives), a scroll area of its own.

| Piece         | Size and look                                                                                                                                                                                                                                                                                                                        |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Grid          | That of `Steps`, so both lists line up: a column of 20 px (22 pt), 12 px, the words. 12 px between rows (14 pt)                                                                                                                                                                                                                      |
| Dot           | 8 px, on the middle of the capitals of the title's first line. `neutral`: `--surface` with an edge of 1.5 px `--border-strong`. Any other tone: filled with the tone (`--ui-hue`, `Tone.color`)                                                                                                                                      |
| Line          | 1 px `--border`, in the middle of the column, from 4 px under a dot to 4 px over the next one. The last row has none                                                                                                                                                                                                                 |
| Title         | `--text-sm`, line 20 px, `--foreground`, wraps                                                                                                                                                                                                                                                                                       |
| Time          | At the end of the title's first line, 12 px from it (8 pt when narrow), 44 px wide at least, 40% of the row at most, then it wraps. `--text-xs`, line 20 px, `--text-muted`, aligned to the end. A row with no time gives the width to the title                                                                                     |
| Detail        | 2 px under the title, over the whole width of the words: `--text-sm`, `--text-secondary`                                                                                                                                                                                                                                             |
| Way (`by`)    | The dot is a disc of 20 px (22 pt), the whole column, over the first line of the title. `neutral`: `--surface` with an edge of 1.5 px `--border-strong`, the icon in `--text-muted`. Any other tone: filled with the tone, the icon in `--surface`. Icon 14 px, line 1.75                                                            |
| Line of a way | The line down from such a disc: 2 px in the tone (`neutral`: `--border-strong`), round ends, from 4 px under the disc to 4 px over the next dot or disc. `walk`: dots of 2 px, one every 4 px. An event with a way has 8 px more under it when another one follows, so the line of a row with only a title is still about 12 px long |
| Parts         | 8 px under the detail (or the title), over the whole width of the words, 8 px between them. `Check` after `Check` has no gap                                                                                                                                                                                                         |

It has no hover, no press and no tab stop of its own. A link in a detail is a link, and the parts of an event keep their controls.

**Motion.** While the answer streams, an event enters like a part. Its dot goes from 0.7 to 1 with `press`; when the next
event comes, the line opens from its top down to it with `smooth` (it is uncovered, not stretched, so the dots of a walk stay
round). The rows above do not move. The parts of an event come after its text, one by one, as parts do.

**Cases.** One event: a dot and no line. 50 events: all drawn; the chat scrolls. A long time ("Late March 2027") wraps at the
end. Tones color the dot, the disc and the line of a way, so the title must say what happened; the tone is not read aloud. An
event with no `by` after one with `by` keeps the small dot.

**Accessible.** An ordered list. The disc is a picture with the words of the way: "By train", "On foot". Phone: one element for
each event: "09:00, Check in, Bring the passports", with the way after the title: "09:10–11:25, Tokyo to Kyoto, By train". An
event with parts: that element for its words, then the parts as they are.

### Code steps

After the Arc Pro `code-magic-move`. Keep: the words that glide, lift away and are typed behind a caret, the bands on changed
lines, the counts, the dots with their pill, the drag, Play. Drop: its colors and its split into tokens (the app's highlighter
colors the code), places worked out in `ch` (a Chinese comment is not a whole number of `ch` wide), Play that starts by itself
and goes round for ever.

| Piece    | Desktop                                                                                                                                                                                                                                                                | Phone                                                                                                                                                                                          |
| -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Panel    | `--surface`, 1 px `--border`, `--radius-panel`; in a `Card` `--radius-inset`                                                                                                                                                                                           | `.card`, radius 20 pt; in a `Card` 10 pt                                                                                                                                                       |
| Header   | 44 px at least, `--surface-raised`. `FileCode` 16 px and the name of the file (else of the language, else "Code"), `--text-sm` medium. A long path wraps after a slash. At the end the counts "+2 −1" (`--text-xs`, code font, `--success` and `--danger`), Play, Copy | 48 pt at least, no fill of its own. `doc.text` and the name (`.subheadline`, medium), the counts (`.caption`, code font), Play and Copy with 44 pt each. The icons grow up to `accessibility1` |
| Code     | The code font at 12 px, a line is 20 px at any size of the type. 14 px over and under it, 16 px at its sides (12 px up to 400 px of width). Numbers in `--text-muted`, room for two digits from the start                                                              | The code font at 13 pt and with the text size of the person, a line is 1.7 of it. 16 pt around it (12 pt in a `Card`). Numbers in `Theme.tertiary`, room for two digits from the start         |
| Too wide | One size for all steps: the type shrinks to 11 px so the widest line fits. Wider than that, the code scrolls sideways. No line wraps                                                                                                                                   | The same, down to 11 pt; with a larger text size the least size grows too                                                                                                                      |
| Bands    | On the lines the step changed, over the whole width: `--accent` at 7%, dark 11%                                                                                                                                                                                        | The same with `Theme.accent`                                                                                                                                                                   |
| Footer   | Title medium (without one "Step 2"), note `--text-secondary`, both wrap. Beside it back, dots, next; up to 520 px of width under it, over the whole width                                                                                                              | `.subheadline` medium and `.footnote`, both wrap. The same 520 pt                                                                                                                              |
| Dots     | 6 px every 16 px, the shown one is a pill of 24 px. Only steps that are ready have one                                                                                                                                                                                 | 6 pt and 24 pt, with room for a finger: 44 pt high, and up to 44 pt wide when there is space                                                                                                   |

One step has no counts, no Play, no dots and no arrows. The first step has no counts.

**The step on view.** The step the reader picked; it stays when a tab hides the block and shows it again. Else, in an answer that
was seen while it came, the last ready step: the code goes on with each one. Else the first. A step that still grows shows only
when none is ready, with no move.

**Interaction.** Desktop: a click on a dot or an arrow. With the focus on the code, the arrow keys go one step, Home and End to the
ends. A mouse that starts on words selects them (`text`); from the free place it drags the code through the change (`grab`), a
finger does it from anywhere. The drag keeps the step past 36% or after a flick, else it goes back; past an end it pulls like
rubber. Code that scrolls sideways has no drag, and Left and Right scroll it. Play rests 3.2 s on each step, goes once to the last one and stops; from the last
one it starts at the first. It waits while the block is off the screen or the window is hidden, and ends with any act of the reader.
Copy takes the code of the step on view. Phone: a tap on a dot or an arrow, or a sideways drag from anywhere on the code. A drag
up or down scrolls the chat. Code that scrolls sideways goes back to the start of its lines with the move.

**Motion.** `motionX.codeSteps`, the same numbers on both sides.

| What                                          | When, in seconds                                                                                                     |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| Words that stay, line numbers, height         | 0 to 0.6, `ease.inOut`                                                                                               |
| Words that go: up by 0.28 of a line, and fade | 0 to 0.18                                                                                                            |
| New words, in reading order                   | From 0.24 (from 0 when nothing else moves): 0.012 for each character, 0.16 to 0.9 in all. Only whole characters show |
| A band                                        | 0.16, from its first new word                                                                                        |
| The caret after the last character            | Fades in 0.2                                                                                                         |
| Pill of the dots; title and note              | `morph`; the crossfade of a page                                                                                     |

A step picked during a move starts from where each word is. Going straight back runs the same move backwards. Off the screen a step
changes at once. Reduced: every step shows at once, and Play still walks.

At rest the code is real text. For a move the desktop reads the place of every word of both versions once, hides the text and moves
a layer of words between those places; in its last frame the words stand in the page like the text, so the text comes back with no
jump. Colors that come late from the highlighter go to the moving words too. The phone has no second layer: the text itself draws
its words out of place, and a word that only goes up or down stays on whole pixels, like the text at rest.

**Cases.** A step that cannot be read is no step; its notice stands under the panel. A language the highlighter does not know has
plain code and its own word as the name.

**Accessible.** The code is a group with the name "Step 2 of 4: Track the pending state. 2 lines added, 0 removed.", which is also
said after a change. Numbers, bands and the moving layer are hidden from it. Phone: the code is one element that is read as it is,
with that sentence as its value; a swipe up or down goes one step. The dots are hidden, the arrows are buttons.

### Cover

Our own part, in the look of the app: no picture, no gradient of colors.

| Piece    | Size and look                                                                                                                                                                                                                                 |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Panel    | `--radius-surface`, padding 20 px. In a card `--radius-panel` and 16 px. Ground: the tone at 10% over `--surface`, dark 12%, as a `Badge`. Edge 1 px: the tone at 14% over `--border`, dark 22%. `neutral`: `--surface-muted` with `--border` |
| Dots     | 1.5 px every 12 px, from the top end corner, in the tone at 36% (`neutral`: `--border-strong`), under the words. Full at the end edge, gone after 45% of the width                                                                            |
| Title    | The biggest heading of the answer: 16 px medium at the answer's 13 px (`.display(.title3)`), `--foreground`, wraps                                                                                                                            |
| Subtitle | The answer's size (`.ui(.subheadline)`), `--text-secondary`, 2 px under the title, wraps                                                                                                                                                      |
| Parts    | 12 px under the words, a row that wraps, 8 px apart, on the middle of the row. Wide parts take a line of their own up to 480 px. A `Badge` in it has the ground `--surface`, because one in the tone of the cover would not stand out         |

It has no hover and no press. It enters like a part; its parts come after it with the stagger.

**Cases.** No subtitle: the title alone, 64 px high. No parts, or all of them hidden: no row and no gap. A long title wraps over
the dots. A `Card` in it has no surface of its own, as in a card.

**Accessible.** A region named by its title, which is a heading of level 2. The dots are hidden. Phone: the title has the header
trait; the panel is a container.

### Route

After the narrow layout of the Arc Pro `offices-map`: a map, a row of chips, a card. Keep: the curve something goes along once,
the ring that pings where it lands, the chips whose fill glides, the card whose words change in their place. Drop: the land of the
world, clocks and faces, the card that floats beside a place, everything that starts by itself.

The engine does the geography: positions come in units of the width of the map. The client places the words.

| Piece      | Desktop                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | Phone                                                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Panel      | A `Panel` with the title. In a card it is flat and has its title at `--text-base` medium, but not when the card has the same one                                                                                                                                                                                                                                                                                                                                        | `.card` with 16 pt; in a `Card` flat                                                                                    |
| Map        | The width of the part, 560 px at most, then in the middle. `--radius-panel`, 1 px `--border` over everything in it, cut at its edge. Ground `--surface-muted` with dots of 1.5 px every 12 px, `--foreground` at 13%                                                                                                                                                                                                                                                    | The same in points, `Theme.muted`, continuous corners                                                                   |
| Water      | `--info` at 16% over `--surface`, dark 20% over the ground. It covers the dots                                                                                                                                                                                                                                                                                                                                                                                          | `Tone.info.color` with the same shares                                                                                  |
| Park       | `--success` at 14%, see-through: the dots stay                                                                                                                                                                                                                                                                                                                                                                                                                          | `Tone.success.color`                                                                                                    |
| Area name  | `--text-xs`, one line, 132 px at most, the hue at 70% with `--text-muted`                                                                                                                                                                                                                                                                                                                                                                                               | `.ui(.caption)`                                                                                                         |
| Leg        | 2 px, round ends, `--text-muted`. The one to the picked stop and the one from it: `--accent`                                                                                                                                                                                                                                                                                                                                                                            | 2 pt, `Theme.tertiary`, `Theme.accent`                                                                                  |
| Mark       | In the middle of a leg. A pill, 20 px high, `--surface`, 1 px `--border`: the icon at 14 px, 4 px, the words (`--text-xs`, `--text-secondary`, 132 px at most), 6 px before and 8 px after. Without room for the words a disc of 20 px with the icon at 12 px, then nothing. On a leg with `--accent`: `--foreground` and an edge of `--border-strong`                                                                                                                  | The same. It grows with the text size of the person, and the disc with it                                               |
| Place      | A circle of 22 px, `--surface`, 1.5 px `--text-muted`, or the tone of its stop, with the number at 11 px medium. Picked: filled with `--accent`, the number in `--accent-foreground`. 32 px to press; under the pointer the edge is `--accent`                                                                                                                                                                                                                          | 22 pt. 44 pt to press: the nearest place within 22 pt of the finger takes it, because places can stand closer than that |
| Name       | `--text-xs`, one line, 132 px at most, `--text-secondary`, picked `--foreground`. A halo of 2 px and 4 px in the color of what is under it, so a line behind it does not touch the letters                                                                                                                                                                                                                                                                              | `.ui(.caption)`, the halo as two shadows                                                                                |
| "Sketch"   | `--text-xs`, `--text-muted`, 8 px from the edge of the map, bottom end, else the first free corner: bottom start, top end, top start. The positions come from the model                                                                                                                                                                                                                                                                                                 | The same                                                                                                                |
| Chips      | 12 px under the map, 32 px high, 12 px at the sides, 4 px apart, `--radius-pill`, `--text-sm`: the number in `--text-muted`, 6 px, the name, 240 px at most. Picked: `--row-active`, `--foreground`. They scroll sideways and fade over 24 px at an end that has more                                                                                                                                                                                                   | 36 pt high, 44 pt to press, `.ui(.subheadline)`, over the whole width of the card                                       |
| Card       | 8 px under the chips. `--surface`, 1 px `--border`, `--radius-panel`, 16 px at the top and the sides, 8 px at the bottom. The name (`--text-base` medium, wraps), the time at the end of its line as a `Badge` in the tone of the stop (one wider than 20 letters is a line in `--text-secondary` under the name), under them the icon and the words of the leg ("20 min") in `--text-secondary`, or "By cable car" when it has none. Then the parts, 12 px between all | The same with `.ui(.subheadline, .medium)`, `.ui(.footnote)` for the way. A `Text` in it has the size of the name       |
| Map button | "Open in Maps" with the pin at 14 px, a quiet small button whose pin stands on the line of the words. [Map button](#map-button)                                                                                                                                                                                                                                                                                                                                         | A quiet button, 44 pt to press                                                                                          |

A leg by its way: dashes of a 2 px line with round ends, so a dash is 2 px longer than its number and a gap 2 px shorter.

| `by`                     | Dashes      | Icon                                          | SF Symbol                                                             |
| ------------------------ | ----------- | --------------------------------------------- | --------------------------------------------------------------------- |
| `walk`                   | `0 5`       | `Footprints`                                  | `figure.walk`                                                         |
| `bike`                   | `2.5 5`     | `Bike`                                        | `bicycle`                                                             |
| `car`, `taxi`, `bus`     | a full line | `Car`, `CarTaxiFront`, `Bus`                  | `car`, `car.side`, `bus`                                              |
| `train`, `metro`, `tram` | `12 5`      | `TrainFront`, `TrainFrontTunnel`, `TramFront` | `tram`, `tram.fill.tunnel`, `lightrail`                               |
| `cablecar`               | `9 5 0 5`   | `CableCar`                                    | none: the system's runs on rails, so the icon of the desktop is drawn |
| `ship`                   | `5 6`       | `Ship`                                        | `ferry`                                                               |
| `flight`                 | `1.5 7`     | `Plane`                                       | `airplane`                                                            |
| none                     | a full line | none                                          | none                                                                  |

**Where things stand.** `route-map/labels.ts` and `UiRouteLabels` have the same steps, and one file of cases tests both
(`__test__/fixtures/route-labels.json`; `route-areas.json` for the names of areas and the corner). The sizes of the words are
measured on the page, in the font and size the person set, and everything is placed again when one of them or the width changes.

- Positions are whole px: `round(x × width)`. The height of the map is `round(height × width)`.
- Two legs between the same places bow 14 px to both sides.
- A name has eight places around its circle: right, left, under, over, then the corners. The one that covers least of the legs wins.
  With no free place the name is left out; the chip has it.
- A mark stands on its own leg only: it covers no other one, and 16 px of its leg stay in sight. It tries 0.5, 0.42, 0.58, 0.34 and
  0.66 of the leg, first with the middle of its words there, then with their icon, then with their end (so the words stand beside
  a steep leg), last as the icon alone.
- An area is a closed curve through its points. At a point it goes in the direction of the line between its two neighbors; the
  handles of a side are 0.3 of its length. It is cut at the edge of the map.
- The name of an area goes on a grid of 8 px, only where the whole box is over the area, free of circles (15 px from their
  middle), names and marks (3 px), and 6 px from the edge. The least of this wins: the way to the middle of the part of the area
  that is on the map, plus 15 px for each of the 95 points of a leg that the box covers and 5 px for each that it covers when it
  is 4 px wider on all sides. No such place: no name.

Phone: the words on the map grow with the text size of the person up to `xxxLarge`; the chips and the card have no limit.

**Interaction.** The first look has the first stop. A press on a chip or a place picks it, and the chip scrolls to the middle of
the row. A place that is visited more than once has one circle and a chip for each visit: a press goes to its first visit, and each
press after it to the next one, round. The pick stays when a tab hides the block and shows it again. When a stop goes away, the
first one is picked. Desktop: arrow keys go through the stops and stop at both ends, Home and End go to them; after a press on the
map the focus is on the chip. Phone: `.selection` haptic for a new pick.

**Motion.** `motionX.route`, the same numbers on both sides.

| What                                     | When                                                                                                                                                                                                                                         |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The map comes over stops that were there | Its height and its opacity from 0, `smooth`; the chips and the card go down with it                                                                                                                                                          |
| A stop comes                             | Its leg draws from its start in 0.48 s, `ease.inOut`; the dashes stay where they are. After 0.24 s its mark fades in. At the end its circle goes from 0.7 to 1 with `press`, and its name fades in with it                                   |
| A new stop changes the scale             | Circles, legs, areas and the height of the map glide with `smooth`. Words go with their circle, leg or area; words that must stand more than 12 px from there fade in at their new place, 0.24 s                                             |
| A pick                                   | A dot of 8 px, `--accent` with an edge of 2 px in the ground, goes once along the leg to the stop in 0.6 s, `ease.inOut`. Then a ring goes from the circle to 1.9 of its size in 0.9 s, `ease.enter`, from 0.9 to 0. Colors change in 0.24 s |
| The fill of the chips                    | `morph`                                                                                                                                                                                                                                      |
| The words of the card                    | In: opacity and 2 px of blur in 0.24 s. Out: the same in 0.16 s, at the same time. The height with `smooth`; what is under the card goes with it in each frame                                                                               |
| A press on a circle                      | Scale 0.9, back with a spring                                                                                                                                                                                                                |

A map that was there at the first look, or that comes back with its tab, stands still. Off the pick and the stream no frame runs.
Another width or size of the words puts everything in its place at once. Reduced: legs, circles and words fade in, the rest is there
at once; no dot, no ring, no blur.

**Cases.** No positions: the chips and the card, with no map and no gap. The first stop of an answer has no map yet: the chips and the
card stand there, and the map opens over them with the second position. 24 stops: the names that have room. A way with no words:
the icon alone. Words with no way: the words alone, on a full line. A stop with no parts: the name and the button. Long and Chinese
names: "..." on the map and in a chip, whole on the card.

**Accessible.** The map is a picture: "Sketch map with 6 places, Blue Lake". The chips are tabs ("Stop 2: Hill Top") and the card
is their panel, so all that the map shows is said there. Phone: the map is one element with that label; the chips are buttons with
the selected trait, and the card is a container named by its stop.

### Map button

`MapLink`. A secondary button (32 px high; phone 44 pt to press) with the pin at 16 px and "Open in Maps", or the words of the tag.
A long label wraps, the pin stays on its middle. The map in a `Route` card has the same words on a quiet button.

**Interaction.** Desktop: `https://www.google.com/maps/search/?api=1&query=…` with the words of `find`, on the way a click on a
link takes: Peek or the browser, by the choice in Settings. Phone: Google Maps when it is installed (`comgooglemaps://?q=`), else
Apple Maps (`https://maps.apple.com/?q=`). It sends no message and needs no host: it works while the answer streams, in an old
answer and with no connection to the computer.

**Motion.** The press of a button: 0.97 with `press`.

**Accessible.** The name says the place too: "Open in Maps: Kyoto Station".

### Ticket

After the Arc Pro `ticket-tear`: only its shape, a paper with a notch at both ends of a dotted line. Drop: the stub at the side
(here the line lies across, so a phone has the whole width for the words), the tear and its fall, the shadow.

| Piece       | Size and look                                                                                                                                                                                                                                                                                             |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Paper       | `--surface`, 1 px `--border`, `--radius-panel`; in a card `--radius-inset`. Padding 12 px over and under, 16 px at the sides                                                                                                                                                                              |
| Head        | A tile of 32 px (`--surface-muted`, `--radius-inset`) with the icon of the kind at 16 px in `--text-secondary`; 12 px; the title (`--text-base` medium) over the time (`--text-sm`, `--text-secondary`), both wrap. The tile stays at the top; with only one line of words, the words stand on its middle |
| Notches     | Half circles of 8 px radius at both edges, on the dotted line, cut out: what is behind the ticket shows. The edge goes around them                                                                                                                                                                        |
| Dotted line | Dots of 2.5 px every 8 px in `--border-strong`, from 16 px to 16 px, 14 px from the words on both sides                                                                                                                                                                                                   |
| Code        | First under the line, `--text-base` medium in the code font, with the plain copy button 4 px after it (28 px, phone 44 pt to press). It breaks anywhere                                                                                                                                                   |
| Items       | Under the code, the rows of `KeyValue`: one column of labels, a hairline between rows                                                                                                                                                                                                                     |

Icons by `kind`: the ways of a `Route` for `flight`, `train`, `bus`, `ship`, `car`; `BedDouble` (`bed.double`) for `hotel`,
`CalendarDays` (`calendar`) for `event`, `Utensils` (`fork.knife`) for `food`, `Ticket` (`ticket`) for `pass`.

**Interaction.** Only the copy button: the icon changes to a drawn check for its usual time. Phone: the same, with the haptic of
the other copy buttons.

**Motion.** It enters like a part. The code comes with it, so the items that arrive later stand under it and nothing moves.

**Cases.** No code and no items: only the head, with no dotted line and no notches. No code: the items stand under the line. No
time: the title alone. An item with no value: "—". Items that cannot be read: their notice stands 8 px under the ticket. Phone:
at the accessibility text sizes the tile stands over the words, 8 pt from them.

**Accessible.** A region named by its title (a heading of level 4). The icon is a picture with the kind: "Flight", "Hotel",
"Restaurant". The button is "Copy the code". Phone: the head is one element "Flight, Zurich → Oslo, Fri 5 Mar 2027"; the code is
the next one, with the action "Copy the code".

### Forecast

Arc has no weather part. The bar is the track of the app's `range-bar`, the frame that of the other charts.

| Piece     | Size and look                                                                                                                                                                                                                                                                               |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Frame     | That of `Flow`: a panel with 16 px on the page, flat in a card. The title when it is not the title of the card. A unit that starts with `°` stands at each value; any other one stands once, under the title                                                                                |
| Row       | 36 px at least, 8 px over and under, a hairline `--border-subtle` between rows; the first and the last one end with their words. `--text-sm`, line 20 px, tabular digits. 12 px between columns, all rows share the columns                                                                 |
| Day       | `--foreground`, 40% of the width at most, then it wraps                                                                                                                                                                                                                                     |
| Sky       | 16 px in `--text-secondary`: `Sun`, `CloudSun`, `Cloud`, `CloudFog`, `CloudRain`, `CloudLightning`, `CloudSnow`, `Wind`. Phone: `sun.max`, `cloud.sun`, `cloud`, `cloud.fog`, `cloud.rain`, `cloud.bolt.rain`, `cloud.snow`, `wind`, all in one color                                       |
| Rain      | `Droplet` 12 px (`drop`) in `--text-muted`, then "60%" in `--text-xs`, `--text-secondary`                                                                                                                                                                                                   |
| Low, high | At the end of their columns: `--text-secondary` before the bar, `--foreground` after it                                                                                                                                                                                                     |
| Track     | 8 px high, `--surface-muted` with an edge of 1 px `--border-subtle`, all the width that is left, 40 px at least                                                                                                                                                                             |
| Bar       | From the low to the high: `--model-1` at 28% with an edge of 1 px at 65%, round ends. The scale goes from the lowest to the highest value of all days: `x = share × (width − 8 px)`, and the bar is 8 px longer than its share, so a single value is a disc of 8 px that stays in the track |

No sky, no rain or no low in any day: no such column.

It has no hover and no press.

**Motion.** While the answer streams a day enters like a part and its bar opens from its middle with `smooth`. When a new day
changes the scale, the bars glide to their new places with `smooth`. Reduced: they stand there at once.

**Cases.** Only highs: discs on the track. One day with a low and a high: a full bar. One value in all, or all the same: no
track, the numbers stay at the end. A low over its high: the bar goes between the two. A day with nothing but its name: the name.
14 days: 14 rows, about 520 px.

Phone: when a day, its numbers and a bar of 40 pt do not fit in one row, the numbers and the bar stand under the day.

**Accessible.** A list. Each day is one text: "Wed, Snow, -3°C to 4°C, 60% rain"; the icons, numbers and bars are hidden. The
region has the title, else "Forecast".

### Details

After the free Arc `accordion`. Keep: the rules over and under, the chevron at the end that turns, the height on a spring.
Drop: one row open at a time (each `Details` is its own), the grey answer text (the parts inside keep their colors).

| Piece  | Size and look                                                                                                                                                                      |
| ------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Rules  | 1 px `--border` over the row and under the whole part. Two `Details` after each other share one                                                                                    |
| Row    | 44 px high at least, 8 px of padding over and under, no padding at the sides, 20 px to the chevron. Label `--text-sm` medium (`.ui(.subheadline, .medium)`), `--foreground`, wraps |
| Mark   | `ChevronDown` 18 px (`chevron.down`, `.footnote`), `--text-muted`; `--foreground` when open                                                                                        |
| Inside | The parts with the gap of a card (16 px), 4 px under the row, 16 px free at the end, over the full width                                                                           |

**Interaction.** Desktop: the whole row is the button; under the pointer the label goes to `--text-secondary` and the
chevron to `--foreground`. Enter or Space opens and closes. Phone: a tap; the row dims under the finger (`.row`).

**Motion.** The height goes with `smooth`; the parts come from 6 px above and out of 2 px of blur, opacity
`duration.standard`, and go in `duration.fast`. The chevron turns 180° with `press`. A second press on the way turns back from
where it is. What is under the part follows the height.

**Cases.** `open` from the model decides the first look only, with no motion. Closed parts are not drawn before the first
opening and stay after it; their controls keep their values, because the state is the fence's. A chart inside takes its width
when it opens. A `Details` with no parts draws its row and opens to nothing.

**Accessible.** A button with `aria-expanded` that names its region. Phone: a button, value "Open" or "Closed"; closed parts
are not read.

### Rating

After the free Arc `rating`. Keep: stars that fill, the drag over them, a second click that clears, the words beside. Drop:
"Poor" to "Excellent" (the app does not judge for the model), the amber or blue fill (a score is no state and no series), half
stars as an input (the bound value is whole).

| Piece              | With `bind`                                                                                                                                                                                | Display only                                                  |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------- |
| Label              | `--text-sm` medium, 6 px over the stars                                                                                                                                                    | The same                                                      |
| Star               | `Star`, 24 px (`star.fill`), in a cell of 36 px, 2 px between cells. The first star lines up with the label                                                                                | 18 px in a cell of 20 px, 2 px between cells                  |
| Cells on the phone | 44 pt high; as wide as fits: `min(44, (width - 2 × (max - 1)) / max)`. The star is `min(24, cell - 6)`. 5 stars: 44 pt cells. 10 stars at 308 pt: cells 29 pt, stars 23 pt                 | The same as on the desktop                                    |
| Fill               | `--accent`. While the drag or the pointer shows less than the value, the stars between keep 30% of it                                                                                      | `--accent`; half a star is a star cut at its middle           |
| Empty              | An outline of 1.5 px `--border-strong` when nothing is rated; a filled `--border` star when there is a value, so a half star reads as one shape                                            | Filled `--border`                                             |
| Words              | 8 px after the stars, `--text-sm`, `--text-secondary`: "4 of 5"; "Not rated" at 0, `--text-muted`. The place is as wide as the longest of them. Goes under the stars when there is no room | "4.3 of 5": the number as sent, the stars at the nearest half |

**Interaction.** Desktop: the pointer shows the score it would give; a click gives it; a click on the present score clears
it to 0. Keys: arrows by one, Home to 1, End to `max`, digits 1 to 9, Backspace clears. Phone: the whole row of stars is one
control. A tap gives a score, on the present one it clears; a sideways drag follows the finger, left of the first star is 0,
and gives the score when the finger lifts. `.sensoryFeedback(.selection)` at each star. Only the score that is given goes to the
host, not each star on the way. Before the view settled the control has 0.5 opacity and does not react.

**Motion.** The fill of a star changes in `duration.instant`, all at once; Arc has no wave any more. A pressed star goes to
0.97. The words crossfade in `duration.instant`. Display only: no motion but the fill.

**Cases.** `max` 10 when narrow: above; the words go under the stars. 0 of 5: outlines and "Not rated". A value that failed
("—"): outlines and "—".

**Accessible.** With `bind`: a radio group with one radio for each star, "4 of 5 stars". Phone: one adjustable element, label,
value "4 of 5". Display only: an image "Comfort: 4.3 out of 5".

### Stat trend

The free Arc `sparkline` in the size of our own `arc-x/mini-spark`, which the stat tiles of the app use already. Keep: the line
through every point, the dot at the end, the trace on the first draw. Drop: the fill under the line, the reading along it (the
`Stat` says the number that counts) and its caption.

| Piece | Size and look                                                                                                                                                                                                         |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Box   | 64 by 24 px on both sides, 3 px free around the line                                                                                                                                                                  |
| Place | From 200 px of width: at the end of the line of the value, its middle on the middle of the digits. Under 200 px: on a line of its own under the value and the delta, 8 px from them, over the whole width, 24 px high |
| Line  | 1.5 px, round, `--text-muted`, a curve that does not swing past a point (monotone). No line at the bottom                                                                                                             |
| Dot   | Radius 2.5 at the last point, `--accent`; in the tone when the `Stat` has one (`--ui-hue`, `Tone.color`)                                                                                                              |

All `Stat` parts of one row have the same width, so they have the trend in the same place. The width decides, not the length of
the value, so a new value never moves the line. On a phone two `Stat` columns are 146 pt each: the trend is under the value.

**Motion.** First draw: the line traces with `sweep` (`ease.inOut`), then the dot comes from half its size with `press`. New
numbers: the line goes to its new shape with `smooth`.

**Cases.** All numbers equal: a line in the middle. 2 numbers: a straight line. 60 numbers: a point each 1 px. No trend: the
`Stat` is as before.

**Accessible.** An image: "Trend of 12 values, from 40 to 64". On the phone these words are a part of the one element of the
`Stat`.

### Check

After the free Arc `checkbox`. Keep: the box, the fill, the check that draws. Drop: the third state (a dash), the text under the
label, the medium weight of the label (ten medium lines are loud).

| Piece | Desktop                                                                                                                          | Phone                                                            |
| ----- | -------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| Row   | 28 px high at least (`--row-height-dense`), 5 px of padding over and under, words on a line of 18 px, no gap to the next `Check` | 44 pt high at least, 12 pt of padding over and under, no gap     |
| Box   | 18 by 18 px, radius 5, 1 px `--border-strong` on `--surface`, on the first line of the label                                     | 20 by 20 pt, radius 6, grows with the text (`@ScaledMetric`)     |
| Mark  | The check path of the source, 1.75 px, round, `--control-glyph` on `--control-on`                                                | The same path, 2 pt, `Theme.controlThumbOn` on `Theme.controlOn` |
| Label | 10 px after the box, `--text-sm` regular, `--foreground`, wraps                                                                  | 12 pt after the box, `.ui(.subheadline)`                         |

- **A list.** 20 rows are 560 px on the desktop and 880 pt on the phone, where a row is no higher than the touch area it must
  have. The box stands at the start, so the words line up; a `Toggle` keeps its switch at the end.
- **A done row.** The box is filled with its check and the label goes to `--text-secondary`. No line through the words: the
  same tag is also a plain yes or no ("Include breakfast"), where a line would say the opposite. A done row keeps its place.
- Off and on differ by the check, not only by the color.

**Interaction.** The whole row is the control. Desktop: under the pointer the edge of the box goes to `--text-muted`; Space
toggles; each row is a tab stop. Phone: a tap, with `.sensoryFeedback(.selection)`. Before the view settled: 0.5 opacity.

**Motion.** Press: the box goes to 0.95 in `duration.instant` and back with `press`; the words stay. On: the fill goes from 0.85
to 1 with `press` and fades in with `duration.instant`, the check draws with `press`. Off: both fade in `duration.fast`. The
label changes its color in `duration.fast`.

**Cases.** One `Check`: a row between other parts, with the gap of the column. A label of three lines: the box stays at the
first.

**Accessible.** `role="checkbox"` with `aria-checked`, named by the label. Phone: the representation of a `Toggle`, as `UiToggle`.

### DateField

After the free Arc `date-picker` and `calendar`. Keep: the field with the calendar mark, the month with its disk that glides,
Today, the short stay after a pick. Drop: the hint line, the sentence at the bottom of the popover (the field shows the date).

| Piece     | Desktop                                                                                                                                                                                                                                                                                                                                   | Phone                                                                                                                                                                                    |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Label     | `--text-sm` medium, 8 px over the field, as `Select`                                                                                                                                                                                                                                                                                      | `FieldLabel`, 6 pt over it                                                                                                                                                               |
| Field     | The trigger of `Select`: `--control-height-md` (32 px), 1 px `--border`, `--radius-control`, 12 px of padding. `Calendar` 16 px `--text-muted`, 9 px, the date (`--text-sm`), `ChevronDown` 16 px at the end                                                                                                                              | `FieldBox(border: Theme.border)`, 44 pt high, radius 10. `calendar` in `Theme.tertiary`, the date `.ui(.subheadline)`, `chevron.down` `.caption`                                         |
| Words     | "Jan 5, 2027", the text of `format(x, "date")`. Not set: "Pick a date" in `--text-muted`                                                                                                                                                                                                                                                  | The same                                                                                                                                                                                 |
| Popover   | `arc/popover`, 320 px wide, 16 px of padding, `--radius-panel`, `--shadow-floating`, 6 px under the start of the field; over it when there is no room. It is drawn over the page, not in the card: a card cuts off what reaches past its edge                                                                                             | `.popover` with `.presentationCompactAdaptation(.popover)`: the system calendar (`DatePicker`, `.graphical`, labels hidden) 320 pt wide, in the system's colors, as the menu of `Select` |
| Month     | Title `--text-base` medium; "Today", back and next as `sm` ghost buttons; days of the week `--text-xs` medium `--text-muted`, 24 px; always 6 weeks, 7 cells of about 37 px, 4 px between, so the height never changes. Picked: a disk in `--accent` with `--accent-foreground`. Today: a dot of 4 px                                     | The system's                                                                                                                                                                             |
| Far dates | The title is a button with a small chevron: it puts two reels (month, year; see [TimeField](#timefield)) in the place of the days, with the same height. At rest they set the month on view, not the date. A second press brings the days back. Years: 100 back to 10 ahead of today, cut or widened to `min`, `max` and the present date | The system calendar has this itself                                                                                                                                                      |
| Bottom    | 1 px `--border-subtle`, 11 px, "Clear" (`sm` ghost), off when not set                                                                                                                                                                                                                                                                     | "Clear" at the start, "Done" at the end, `.ui(.subheadline)`, 44 pt                                                                                                                      |

**Interaction.** Desktop: a click, Enter, Space or the down arrow opens it, with the focus on the picked day, else today.
Arrows go by day and week, Home and End to the ends of the week, Page Up and Down by month, with Shift by year; Enter picks.
A pick sets the date, the popover closes 180 ms later. Escape, Tab past the end or a click outside closes it; the focus goes
back to the field. The field answers a press with its color, never its size, because the popover hangs on it. Phone: a tap on
the field opens it. The date in the field follows each pick; "Done" or a tap outside closes. It does not close by itself: the
month and year wheels of the system calendar set the date too. With the phone on its side the picker is a sheet: a popover has no
room there.

**Not set.** Opening never sets a value. Desktop: no disk, the month of today, "Pick a date" until a day is picked. Phone: the
system calendar cannot show "no date", so it shows today, held in `min` to `max`, while the field still says "Pick a date". The
first pick sets the date, and "Done" sets the marked day. The arrows take the mark to the same day of the next month and set
nothing. A tap outside with no pick leaves the field unset. It is `UICalendarView` and not `DatePicker`: `DatePicker` does not
report a tap on the day that it marks, so nobody could pick today.

**Limits.** Days before `min` and after `max` are dim (0.42) and cannot be picked; the arrows stop at their months; Today is off
when it is outside. The phone gives the same range to the picker.

**Motion.** The popover comes with 5 px of way and from 0.97 (`--ease-spring`), and goes in `duration.fast`. The disk glides with
`morph`; months crossfade with `press`; the date in the field crossfades with `press`. Reduced: fades, and the popover closes at
once after a pick.

**Days, not moments.** A date is a year, a month and a day of the Gregorian calendar, never a time stamp, so a time zone cannot
move it. On the desktop a year under 100 needs `setFullYear`. The phone sets the picker's calendar to Gregorian and its locale to
`en_US`, the one style of the view; both sides start the week on Sunday.

**Accessible.** Desktop: the field is a button with `aria-haspopup="dialog"`, named by the label, and says the date or "Pick a
date"; the calendar is a grid whose days say their full date. Phone: a button, label, value "January 5, 2027" or "Not set", hint
"Opens a calendar".

### TimeField

The same label and field as `DateField`, with `Clock` (`clock`), and "Pick a time" when it is not set. The time shows as it is
kept, `09:30`, with 24 hours on both sides: the same text stands wherever the view uses the value.

After the Arc Pro `date-reel` in its time mode, with 24 hours. Keep: the reels with their curve, the flick, the lens, the keys.
Drop: the headline over the reels (the field shows the time), the quick picks, the "Schedule" button, the spin when it appears.

| Piece   | Desktop                                                                                                                                                                                                                                                                            | Phone                                                                                                                                                                  |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Popover | `arc/popover`, 200 px wide, 12 px of padding                                                                                                                                                                                                                                       | `.popover` with the system wheels, 216 pt high, 240 pt wide, "Clear" and "Done" under them                                                                             |
| Reels   | Hours 00 to 23, minutes by `step`, both without an end. Rows of 36 px (the base size of the source, not its large form), 5.6 rows high: 202 px. `--text-lg` (16 px), tabular. The hours are aligned to their end, the minutes to their start, 8 px of space at each side of a reel | `UIDatePicker` with `.wheels` and `minuteInterval` = `step`, in a small `UIViewRepresentable`: SwiftUI's `DatePicker` has no step. Its locale is `en_GB`, for 24 hours |
| Lens    | A band of 36 px in the middle, `--row-active`, `--radius-control`. The row in it is `--foreground` medium, the others `--text-secondary`; far rows turn away and fade out at the top and the bottom                                                                                | The system's                                                                                                                                                           |
| Bottom  | As `DateField`: "Clear" at the start, and "Done" (`sm` secondary) at the end, because a reel has no pick that could close it                                                                                                                                                       | As `DateField`                                                                                                                                                         |

**Interaction.** Desktop: a drag, the wheel of the mouse or a click on a row turns a reel. Arrows up and down go by one row, Page
Up and Down by 6 hours or 15 minutes, digits go to a value, left and right to the other reel. The time is set each time the
reels come to rest. Enter, Escape, "Done" or a click outside closes. The page behind does not scroll while the pointer is over a
reel. Phone: the system wheels; the field follows them.

**Not set.** Opening never sets a value. A reel always stands on a time, so the reels of an unset field show the time of now,
down to the `step`, on both sides. The first turn sets the time, and "Done" or Enter sets the time on view. Escape or a click
outside with no turn leaves the field unset. "Clear" sets it back to unset and closes.

**Motion.** `reel`. The chosen row does not change size. Reduced: a drag moves the reel with the finger and it lands at once.

**Cases.** `step` 30: two rows of minutes that repeat. `step` 1: 60 rows. A value from the logic of the view turns the reels to it
when the popover is open.

**Accessible.** Desktop: two spin buttons "Hour" and "Minute" in a dialog with the name of the field. Phone: a button as in
`DateField`, value "09:30" or "Not set", hint "Opens a time picker"; the wheels are the system's.

## A view as a page

A settled view that draws something opens as a page with its own title bar. It is the same view, not a copy: the page draws the
same fence with the same values, and the two share what the person picked (the tab, the stop, the step, the open `Details`).
What changes in one changes in the other at once.

**The title.** The `title` of the first `Cover` that shows, else the first title in reading order: of a `Card`, of a `Route`, or
the words of a `Heading`. Else "View". Empty titles and hidden parts are passed over.

| Piece     | Desktop                                                                                                                                                                                                | Phone                                                                                                               |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| Button    | `Maximize2` 14 px, `--text-secondary`, in a square of 24 px (`--surface-raised`, 1 px `--border`, `--radius-inset`), half over the top edge of the view, 20 px from its end: over no words and no icon | `arrow.up.left.and.arrow.down.right`, `.footnote`, `Theme.secondary`, in a row of its own over the view, at the end |
| In sight  | At all times for a view with a `Cover`, `Tabs` or `Route`. Any other view: with the pointer on it, with the keyboard focus, and at all times where there is no pointer                                 | At all times for the same three. Any view: "Open as a page" in the menu of a long press                             |
| Page      | All of the chat with its list and its bar, `--background`, `--shadow-floating`. The sidebar, the title bar of the window and Peek stay free. It is as wide as the chat and follows it                  | A full-screen cover, `Theme.background`                                                                             |
| Title bar | 44 px at least, stays at the top, 1 px `--border` under it. Title `--font-display`, `--text-sm`, medium, wraps. Close (`X`, 16 px) at the end                                                          | The navigation bar with the title inline. Close (`xmark`) at the start, More (`ellipsis`) at the end                |
| Column    | 860 px at most, in the middle, 24 px at its sides and over it, 48 px under it, 16 px between the parts. The type of the answer. A row becomes a column up to 480 px, as in the chat                    | The readable width, 16 pt at its sides, 8 pt over it, 28 pt under it, 12 pt between the parts                       |

**Interaction.** Desktop: the button, or Enter or Space on it, opens the page. Close or Escape closes it. A part that uses Escape
itself has it first: an open picker or menu, a number that is being typed, a picked mark of a chart. The arrow keys, Space, Page
Up and Page Down scroll the page. The chat under it takes no input and does not move. A `Button` or an `Option` that sends its
words closes the page first, so the person sees the answer; sliders, checks and the other controls leave it open. Phone: Close, or
the drag of the system, down or from the edge; a drag to the side on a slider, a chart or the tabs stays with them. A message
closes the page and goes to the end of the chat.

**The tabs stay.** `Tabs` that are in no `Card` and in no other `Tab` stay under the title bar while their content scrolls, on
`--background` with 8 px over and under them, and 1 px `--border` when they are off their place. Another tab that is picked then
shows from its start. In the chat they scroll away: there a press on a tab, or on a `Details`, keeps the row in its place, also
at the end of the chat, which the page follows otherwise.

**A row with one pick** (`Tabs`, `Segmented`, the stops of a `Route`) shows the picked item in its middle when it does not fit, and
fades over 24 px at an end that has more; the tabs of the desktop have arrows there. A press on the tab that shows holds it: no
tab that comes later takes its place.

Phone, the long press: it lifts the view on a sheet of `Theme.background`, 10 pt around it, with "Open as a page" over the menu
of the answer. A slider, a chart and a code step keep a drag that begins without a wait.

**Motion.** Desktop: it comes from the bottom edge with `smooth`, over its whole height, and goes back in `duration.standard` with
`ease.standard`. The parts in it are there from the start: they do not enter one by one. The button of a view that was seen while
it streamed fades in with `duration.standard`, the others are there; it comes and goes with the pointer in `duration.fast`. Phone:
the zoom of the system, out of the view and back into it. Reduced, desktop: the page only fades, in
`duration.instant`, and the button is there at once. Reduced, phone: the page only fades.

**It closes by itself** when its answer is written again, taken back or deleted, when nothing in it shows any more, when another
conversation opens, and when the person goes to another part of the app. It stays open when the view leaves the thread for a
reason of the list (only the newest turns are drawn); a view that comes back has the picks of its open page.

**Cases.** No button while the view streams (the phone keeps its row free from the start, so nothing moves down at the end), for a
view that is broken or is being built, and for one that draws nothing. Play of
`CodeSteps` ends in the chat when the page covers it. A card that asks for a permission waits under the page.

**Accessible.** Desktop: the button is named "Open as a page: Kyoto in winter" and comes before the parts of its view. The page is
a dialog named by its title, not a modal one: Tab goes on into the sidebar, never into the covered chat. The focus goes to the
page and back to the button, or to the message box when the button is gone; it stays where it is when the person has moved on.
Phone: the button is "Open as a page", the focus comes back to it, and the two-finger scrub closes the page.

### Keep on this iPhone

Only on the phone; an iPad says "Keep on this iPad". More on the page has "Keep on this iPhone", or "Remove from this iPhone" when
there is a copy. The copy does not follow the chat any more, and it opens with no connection. Each one is a file on the phone
(`KeptPages`). "Forget" of a computer removes its pages and says so. A copy from the demo goes with the demo.

| Piece     | Look                                                                                                                                                                                                     |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kept      | The three dots become a check for 1.6 s, with the haptic of success                                                                                                                                      |
| Copy      | The page of a view, with "Kept on 22 Dec · Studio Mac" under the title                                                                                                                                   |
| Last line | "Sliders, totals and buttons work in the chat.", `.footnote`, `Theme.tertiary`, 20 pt under the parts. Only when there is such a control                                                                 |
| List      | "Pages" in the sidebar, over the conversations, in both modes: the rows of a conversation, the newest first. 3 rows, then "Show all 12" and "Show less". No page: no section. A long title ends with "…" |

**What works in a copy.** Links, "Open in Maps", tabs, `Details`, the stops of a map, code steps and the copy buttons. A control
works when no expression reads its name (`meta.reads`), and its value goes into the file. The other controls, `Button` and `Choice`
are disabled. The tab of today opens first, each time the page opens. A part that did not draw has no "Show source".

**Interaction.** A tap on a row opens the copy out of the row. A long press on it has "Remove from this iPhone". There is no
swipe: a drag to the left closes the sidebar. The search finds pages by their title, over the conversations.

**Accessible.** "Pages" is a heading. A row says "Kyoto in winter, kept 2 days ago". "Kept on this iPhone" is announced. The focus
comes back to the row.

## Gallery and debug screens

- Desktop: a "Generated UI" section in the dev gallery (`packages/dashboard/scripts/dev/gallery/`) shows every tag in
  three states: settled, streaming (a replay of a recorded answer), and broken.
- Phone: a `chat-ui` debug screen (`Demo/Debug/`) and a `genui` scene in `chat-harness.json` (listed by
  `dev-dashboard.ts`) show the same answers.
- Copy and Share drop the UI source on both clients.
- The owner compares the two side by side. No committed UI tests (owner rule).
