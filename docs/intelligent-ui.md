# Intelligent UI

Status: design spec for phases 1-3 and the UI pass. Phase 4 (model JS logic) and phase 5 (training) are out.

The look, interaction and motion of every tag are in [intelligent-ui-components.md](intelligent-ui-components.md).
This file does not repeat them. It holds the grammar, the engine, the wire, the host wiring, the client contracts,
the prompts, the build and the build plan.

Rule for citations: every `file:line` here was opened when this spec was written. A claim that was not opened is
marked (unverified).

## 1. Summary

The chat model writes a small declarative UI inside its Markdown answer. The Mac turns it into a tree. The clients
draw the tree.

````
 model answer (Markdown)                         Control Panel runtime (Mac, utilityProcess)
 ┌───────────────────────────┐   ACP stream   ┌─────────────────────────────────────────────┐
 │ text ... ```ui            │ ─────────────► │ Conversation ──► @mlx-node/genui (Rust NAPI)│
 │ <Card title="Tokyo">      │                │   flush 33 ms     parse ► reconcile ► ops   │
 │   <Stat label=.. value=../│                │   + ui-state store (values, sent marks)     │
 │ </Card>                   │                │   + UI pass (second sidecar call)           │
 │ ```  ... text             │                └──────────┬──────────────────────┬───────────┘
 └───────────────────────────┘                  ops + ui │ (opted sinks only)   │ ops only
                                                         ▼                      ▼
                                              page (React, app://)      old phone: code block
                                              phone (SwiftUI, phase 2)
````

| Item            | Decision                                                                                                                                                                                             |
| --------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Format          | A JSX subset in a ` ```ui ` fence. Props are literals or `{…}` expressions from a closed grammar (section 4)                                                                                         |
| Where it runs   | One Rust crate, `crates/mlx-genui`, as the NAPI addon `@mlx-node/genui`, in the Control Panel runtime. It never loads `@mlx-node/core`                                                               |
| What clients do | Draw the tree from host ops. Echo a control at once. Send events. No parser, no evaluator on any client                                                                                              |
| Wire            | Optional `ui` fields on the existing `sync`, `ops` and `runs` events. A sink gets them only when its subscribe scope asks (`ui: 1`). `seq` becomes per sink. No new event type, no new transcript op |
| Phase 1         | Read-only UI on the desktop page. `Button` and `Choice` send plain text through `POST …/prompt` with `whenBusy: 'queue'`                                                                             |
| Phase 2         | iPhone renderer, opt-in by a `/remote/ping` flag. Old phones keep the code block and their text fast path                                                                                            |
| Phase 3         | `<State>`, `bind`, expressions evaluated in Rust on the host, `ui/input` events, `uiEvent` on prompt, values in `ui-state/<conversation>.json`                                                       |
| UI pass         | The main model may write a ` ```ui-request ` marker. The host then asks the sidecar for the UI in a second call (`POST /v1/messages`, thinking off, fixed cached prompt, up to 2 repair rounds)      |
| Out             | Phase 4 (`<Logic>`, any JS engine) and phase 5 (training). See section 19                                                                                                                            |

## 2. Words

| Word       | Meaning                                                                                                                                           |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Entry      | One transcript entry of a conversation, by index (`TranscriptEntry`, `packages/dashboard/src/chat/types.ts:714-722` holds the ops that change it) |
| Fence      | A top-level Markdown code fence whose first info word is `ui` (inline fence) or `ui-request` (marker fence)                                       |
| Ordinal    | The 0-based place of a fence among the UI fences of one entry, counted by the engine                                                              |
| Fence key  | `<entry>:<ordinal>:<hash>`. `hash` is the first 16 hex digits of SHA-256 of the settled fence body. It names stored state                         |
| Node       | One drawn part: a tag, its resolved props, its children or its text                                                                               |
| Tree       | The flat node table of one fence, with its root ids                                                                                               |
| Op         | One change to a tree (`UiOp`, section 9)                                                                                                          |
| Snapshot   | All trees of a conversation, sent in `sync` (`UiEntry[]`, section 9)                                                                              |
| Streaming  | The fence is still open and the entry is still open text (`Conversation.open` holds it, `conversation.ts:726-733`)                                |
| Settled    | The fence closed, or the entry left `Conversation.open` (a later push or the turn end closes it, `conversation.ts:727`, `:564-565`, `:801-807`)   |
| Live       | Settled, and the fence has a state value or a control that can send                                                                               |
| Sent mark  | The record that a `Button` or `Option` sent a message                                                                                             |
| Sink       | One subscriber of a conversation stream (`ConversationSink`, `packages/dashboard/src/chat/conversation.ts:57`; the set at `:159`)                 |
| Opted sink | A sink whose subscribe scope has `ui: 1`                                                                                                          |
| Host       | The Control Panel runtime (`packages/dashboard/src`). It owns the conversations                                                                   |
| Sidecar    | The local inference server the host already calls (`packages/dashboard/src/chat/agent/select-model.ts:1-10`)                                      |
| UI pass    | The second model call that writes the UI for a marker fence                                                                                       |

## 3. Pipeline

```
 agent (ACP)                 host: Conversation (conversation.ts)                         clients
 ───────────                 ────────────────────────────────────                         ───────
 agent_message_chunk ──► applyLine ─► commit(op) ─► queue ──┐
                                                  33 ms timer│
                                                             ▼
                                   flush(): mergeTextOps(queue)
                                       │
                                       ├─ touched assistant entries ─► UiDocs.update(changes)
                                       │                                   │ (genui addon, sync call)
                                       │                                   ▼
                                       │                               UiOp[] (may be empty)
                                       ▼
                         broadcast per sink:
                           opted sink   ─► { type:'ops', seq:<own>, ops, ui } ───────────► page store / phone UiStore
                           other sink   ─► { type:'ops', seq:<own>, ops }      ───────────► old phone (unchanged)
                           (ops empty, ui only: other sinks get nothing)

 events back (phase 1):  Button/Option ─► POST …/prompt {text, whenBusy:'queue'}
 events back (phase 3):  control move  ─► POST …/ui/input {entry, ordinal, key, name, value, client, n}
                                            └► UiDocs.input() ─► re-evaluate ─► ui ops to all opted sinks
                         Button/Option ─► POST …/prompt {text, whenBusy:'queue', uiEvent}
                                            └► hidden resource block "Portato ui event 1" in the prompt
 UI pass:                turn end ─► marker fence found ─► POST /v1/messages (sidecar, stream)
                                            └► text into ui-state store ─► UiDocs.pass() ─► ui ops
```

- The tree is a pure function of the entry text in phases 1 and 2.
- In phase 3 the tree is a pure function of the entry text and the stored values.
- Node ids come from the text alone (section 6). A rebuild gives the same ids.

## 4. Grammar (A)

### 4.1 Which fences count

The engine reads the entry text after it removes the bidi controls that the page removes (U+202A-U+202E,
U+2066-U+2069, U+200E, U+200F, U+061C; `packages/dashboard/ui/src/lib/link-rule.ts:24-45`).

| Rule         | Value                                                                                                                                                                                                                            |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Opener       | A line with 0-3 spaces, then 3 or more `` ` `` or `~`, then the info string                                                                                                                                                      |
| Info word    | The `fenceWord` rule of the page, copied exactly: skip spaces, one optional `{`, one optional `.`, then `0-9 A-Z a-z + # - _` up to 16 characters, lowercased (`packages/dashboard/ui/src/lib/code-lang.ts:204-211`, `:235-252`) |
| Inline fence | Info word `ui`                                                                                                                                                                                                                   |
| Marker fence | Info word `ui-request` (one word: `-` is a word character)                                                                                                                                                                       |
| Closer       | A line with 0-3 spaces, the same fence character, at least the opener's count, then only spaces                                                                                                                                  |
| Not counted  | A line inside another open fence of any language. A line that starts with `>` (a quote)                                                                                                                                          |
| No closer    | The fence ends at the end of the text. It is settled only when the entry is settled                                                                                                                                              |
| Per entry    | At most 16 UI fences. Later ones stay code panels                                                                                                                                                                                |

The engine counts a superset of what the page counts. The page aligns its own fences to the engine's fences by the
`head` field (section 10.2). A fence that the page does not see is skipped. A fence inside a list item is an example.

Changed in K1:

- A `` ` `` opener's info may not hold a `` ` `` (CommonMark; the page's markdown-it reads the same). A closer may
  end in spaces or tabs.
- The body is the content lines with up to the opener's indentation (0-3 spaces) removed, `\r\n` read as `\n`,
  joined by `\n`, with no final line break. A partial last line that could still become the closer is held.

### 4.2 Body grammar

The body is a sequence of nodes. EBNF; `ws` is space, tab, CR, LF.

```
body        = { ws | comment | element | text } ;
comment     = "{/*" { any } "*/}" | "<!--" { any } "-->" ;
element     = start-tag [ children end-tag ] ;
start-tag   = "<" [ tag-name ] { ws+ attr } ws* ( "/>" | ">" ) ;     (* "<>" is a fragment *)
end-tag     = "</" [ tag-name ] ws* ">" ;
children    = { ws | comment | element | text } ;
tag-name    = letter { letter | digit } ;
attr        = attr-name [ ws* "=" ws* attr-value ] ;                (* no value means true *)
attr-name   = ( letter | "_" ) { letter | digit | "_" | "-" } ;
attr-value  = string | "{" ws* expr ws* "}" ;
string      = '"' { char | escape } '"' | "'" { char | escape } "'" ;
escape      = "\" ( '"' | "'" | "\" | "n" | "t" ) ;
text        = { text-char | entity | "{" ws* expr ws* "}" } ;
entity      = "&lt;" | "&gt;" | "&amp;" | "&quot;" | "&apos;" | "&nbsp;" | "&#" digit+ ";" | "&#x" hex+ ";" ;
```

| Case                                                           | Rule                                                                                                   |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `<` not followed by a letter, `/` or `>`                       | Literal text                                                                                           |
| A tag name followed by a character other than `ws`, `/` or `>` | Literal text. So `<tool_call>` is never a tag                                                          |
| Other `&name;`                                                 | Kept as typed                                                                                          |
| Duplicate attribute                                            | The last one wins, as in JSX                                                                           |
| `{...spread}` attribute                                        | Skipped, with error `syntax`                                                                           |
| `</X>` while `X` is open but not innermost                     | Closes every element down to `X`                                                                       |
| `</X>` while no `X` is open                                    | Ignored, with error `syntax`                                                                           |
| `</>`                                                          | Closes the innermost element                                                                           |
| Open elements at the fence end                                 | Closed. No error                                                                                       |
| Whitespace in text                                             | Trimmed at both ends. A run with 2 or more line breaks becomes `\n\n`. Any other run becomes one space |

Changed in K1:

- The whole text of a node is trimmed at both ends after its `{…}` parts are evaluated, so an empty value leaves no
  space. In text, `null`, `true` and `false` draw nothing (as in JSX); an array draws its items joined; an object
  draws as JSON.
- The text of a `CodeStep` is raw: it is code, so `<`, `{`, `&` and quotes in it are never markup. It ends at
  `</CodeStep>`. When that tag was forgotten, it ends at a line that starts with the next `<CodeStep`, or at
  `</CodeSteps>`. This also holds where a `CodeStep` draws nothing (outside its list), so its code never becomes parts.
- A line of the body that is only a fence mark, with or without `ui`, draws nothing: a model sometimes opens the next
  view before it ended this one. Both are then one view.
- An unclosed `{` at settle is a literal `{` plus error `syntax`. An unclosed `{/*` drops the rest, with error
  `syntax`.

### 4.3 Expressions

One closed grammar. It has no function values, no user calls, no assignment and no loops.

```
expr      = cond ;
cond      = or [ "?" expr ":" expr ] ;
or        = and { "||" and } ;
and       = eq { "&&" eq } ;
eq        = cmp { ( "===" | "!==" | "==" | "!=" ) cmp } ;
cmp       = add { ( "<" | "<=" | ">" | ">=" ) add } ;
add       = mul { ( "+" | "-" ) mul } ;
mul       = unary { ( "*" | "/" | "%" ) unary } ;
unary     = { "!" | "-" | "+" } power ;
power     = post [ "**" unary ] ;
post      = primary { "." name | "[" expr "]" | "." method "(" [ expr { "," expr } ] ")" } ;
primary   = number | string | template | "true" | "false" | "null" | name | builtin | array | object | "(" expr ")" |
            element ;
element   = (* a tag of 4.2 up to its closing tag *) ;
builtin   = [ "Math." ] ( "round" | "min" | "max" | "abs" | "floor" | "ceil" | "pow" | "sqrt" | "format" | "Number" |
            "parseFloat" | "days" | "addDays" | "minutes" | "addMinutes" ) "(" [ expr { "," expr } ] ")" ;
method    = "toFixed" | "toLocaleString" ;
template  = "`" { char | "${" expr "}" } "`" ;
array     = "[" [ expr { "," expr } [ "," ] ] "]" ;
object    = "{" [ prop { "," prop } [ "," ] ] "}" ;
prop      = ( name | string ) ":" expr ;
number    = JSON number, also with a leading "." ;
string    = '"' … '"' | "'" … "'" ;          (* JS escapes: \n \t \r \" \' \\ \uXXXX *)
name      = ( letter | "_" | "$" ) { letter | digit | "_" | "$" } ;
```

| Item                        | Semantics                                                                                                                                                                                                                                                                                                                                                                                                                   |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Values                      | `null`, boolean, number (f64), string, array, object. A non-finite number becomes `null`                                                                                                                                                                                                                                                                                                                                    |
| `name`                      | A state name of the fence (phase 3). An unknown name is `null`, with error `name`                                                                                                                                                                                                                                                                                                                                           |
| Constant                    | An expression with no `name` is folded once at parse time                                                                                                                                                                                                                                                                                                                                                                   |
| `+`                         | Concat when either side is a string; a number then reads as text does (5.1) and `null` adds nothing. Else numeric add                                                                                                                                                                                                                                                                                                       |
| Numbers                     | Arithmetic, `<` and the number functions read a numeric string (also `"1,250"`) as its number, `true` as 1, `false` and a blank string as 0, as JS does. `null` is no number: the result is `null`, with error `expr`                                                                                                                                                                                                       |
| `===`, `==`                 | `===` is strict: same type and same value, deep for arrays and objects. `==` is the same, but a number equals its text (`30 == "30"`). `!==` and `!=` are their negations                                                                                                                                                                                                                                                   |
| `<` etc.                    | Two strings by code point, else as numbers. Else `false`                                                                                                                                                                                                                                                                                                                                                                    |
| `&&`, `\|\|`, `!`           | JS truthiness (`false`, `null`, `0`, `""` are falsy). `&&` and `\|\|` return an operand                                                                                                                                                                                                                                                                                                                                     |
| `.name`, `[i]`              | Member or index. A miss gives `null`. Member access on `null` gives `null`. `.length` works on a string (UTF-16 units) and an array                                                                                                                                                                                                                                                                                         |
| `round(x, d?)`              | Round half away from zero to `d` digits (0-6, default 0). `floor`, `ceil`, `abs`, `sqrt` and `pow(x, y)` (also `x ** y`) are those of JS                                                                                                                                                                                                                                                                                    |
| `toFixed`, `toLocaleString` | `x.toFixed(d)` as JS. `x.toLocaleString(locale, options)` reads `style` (`currency`, `percent`), `currency` and the fraction digits; the locale is always `en-US`                                                                                                                                                                                                                                                           |
| element                     | A part cannot be a value, so `["Web", <Badge>Up</Badge>]` reads as `["Web", "Up"]`: the text between the tags, with its `{…}`                                                                                                                                                                                                                                                                                               |
| `min(...)`, `max(...)`      | Over numbers; an array argument is spread. No number gives `null`                                                                                                                                                                                                                                                                                                                                                           |
| `format(x, kind, arg?)`     | Text for a number. Kinds: `"number"` (arg = digits, grouping with `,`), `"percent"` (x = 0.25 gives `25%`), `"currency"` (arg = ISO code; `USD $`, `EUR €`, `GBP £`, `JPY ¥`, `CNY ¥`, `INR ₹`, `KRW ₩`; other codes print as a prefix), `"bytes"`, `"duration"` (seconds to `1 h 5 min`). For a date: `"date"` (`Jan 5, 2027`) and `"weekday"` (`Tue`); a text that is no date prints as it is. An unknown kind prints `x` |
| dates                       | A date is the text `"2027-01-05"`: a real day of the years 1 to 9999, in exactly this form; the functions also read `Jan 5, 2027`. A time is `"09:30"`, 24 hours. Both compare with `<` and `>` as text. There is no "today"                                                                                                                                                                                                |
| `days(a, b)`                | Whole days from date `a` to date `b`, negative when `b` is earlier. A bad date gives `null`, with error `expr`                                                                                                                                                                                                                                                                                                              |
| `addDays(a, n)`             | The date `n` days after `a` (before it for a negative `n`). A bad date, an `n` that is not whole, or a result outside the years 1 to 9999 gives `null`, with error `expr`                                                                                                                                                                                                                                                   |
| `minutes(a, b)`             | Minutes from time `a` forward to time `b`, past midnight too: `minutes("23:00", "07:00")` is 480; 0 to 1,439. A bad time gives `null`, with error `expr`                                                                                                                                                                                                                                                                    |
| `addMinutes(a, n)`          | The time `n` minutes after `a` (before it for a negative `n`), past midnight too; `n` is rounded to a whole number. A bad time or `n` gives `null`, with error `expr`                                                                                                                                                                                                                                                       |
| `""` for a date or a time   | The value of a `DateField` or a `TimeField` that nobody picked yet. The four functions and `format(…, "date")` and `format(…, "weekday")` give `null` for it, and neither that nor what the rest of the expression makes of the `null` is an error. A `Stat` shows "—"                                                                                                                                                      |
| Budget                      | 10,000 evaluation steps per prop. 8 KiB per string result. 1,000 items per array result. Over budget gives `null` and error `limit`                                                                                                                                                                                                                                                                                         |

Changed in K1:

- `undefined` reads as `null`. Object keys may also be numbers.
- `round` and the digits of `format` round the shortest decimal text of the number, so `round(1.005, 2)` is `1.01`.
- Reading a whole array or object state value costs one step per item. Without it, 4,096 syntax nodes can never
  reach 10,000 steps, and a large value read many times is never stopped.

### 4.4 Streaming rules

| Rule                                  | Effect                                                                                                                                                                            |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A start tag draws when it is complete | Its `>` or `/>` arrived. An attribute value still open holds the whole tag                                                                                                        |
| Children append                       | A child draws when its own start tag is complete. Old children never move                                                                                                         |
| Text grows                            | A text run draws as it grows. The engine holds back a trailing `&…`, an open `{…}`, a `<` that may start a tag, and trailing whitespace                                           |
| Tail                                  | The bytes after the last complete token are the tail. The tail is hidden while streaming                                                                                          |
| Settle                                | At settle, open elements close. A non-blank tail that does not parse becomes error `syntax`                                                                                       |
| No re-parse of settled bytes          | The parser keeps its state at the last complete token. An append re-reads only the tail. A replace (the text no longer starts with the old text) re-parses the body (section 6.3) |

### 4.5 Limits

| Item                  | Limit                          | Over the limit                                                                                                                     |
| --------------------- | ------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| Fence body            | 64 KiB UTF-8                   | The rest is tail, shown as code at settle                                                                                          |
| UI fences per entry   | 16                             | Later ones stay code                                                                                                               |
| Nodes per fence       | 2,000                          | Later nodes are skipped, error `limit`                                                                                             |
| Depth                 | 24                             | Deeper elements become their parent's text, error `limit`                                                                          |
| Attributes per tag    | 32                             | Later ones skipped                                                                                                                 |
| String value          | 8 KiB                          | Cut at a character edge, error `limit`                                                                                             |
| Text of one node      | 16 KiB                         | Later text dropped, error `limit`                                                                                                  |
| Array literal         | 1,000 items                    | Later items dropped                                                                                                                |
| Expression            | 4,096 syntax nodes, nesting 64 | `null`, error `limit`                                                                                                              |
| `Flow`                | 40 links, 24 names             | Later links are dropped, one error `limit`. A link with the ends of a kept one still adds up                                       |
| `Rings`, `Timeline`   | 4 `Ring`, 50 `Event`           | Later ones are hidden nodes with no props, one error `limit`. The place in the list decides, also when `when` hides an earlier one |
| `CodeSteps`           | 12 `CodeStep`                  | As `Rings` and `Timeline`                                                                                                          |
| Code of a `CodeStep`  | 200 lines, 8 KiB               | Cut after a whole line, one error `limit`                                                                                          |
| Errors kept per fence | 20                             | Later errors counted, not kept                                                                                                     |

The chat answer cap is 8,192 tokens (`packages/dashboard/src/chat/agent/env.ts:57`), about 32 KB of text. One
fence can therefore use the whole answer. The limits stop a looping model, not a normal answer.

Changed in K1:

- Depth counts elements. The implicit `Text` node of stray text inside a depth-24 container sits at depth 25.
- The node count includes implicit `Text` nodes and `State`.
- Text past 16 KiB is cut at the last character edge that fits, so every split of the stream gives the same text.
- Past 20 errors, the list ends with one more error: code `limit`, message `N more errors`.

Changed in review 1:

- 4.3: a state read costs one step per value inside it plus one step per 32 bytes of text. A `format` result over
  8 KiB gives `null` and a `limit` error.
- 4.5: a node's text stops evaluating its `{…}` parts once it passes 16 KiB; later parts report no errors. At settle,
  one search to the end of the body records the result for every unclosed `{` it passes, so a body full of
  unclosed braces settles in linear time.
- 5.4: a control's range is evaluated with the values of the same refresh (`recompute` starts from the stored and
  declared values, fixes one name after the other in the order of the text, and repeats until nothing changes, at most
  8 passes), so the settled values do not depend on chunking. Of two controls that limit each other the first gives way. Snapping rounds float noise only below 1e6.
- 7.2: `input` and `new UiDocs(stored)` read their argument as `JSON.stringify` text parsed by serde_json, so numbers
  above 2^63 keep their value. A value `JSON.stringify` cannot write gives `bad-input` on input, or a throw on the
  constructor.
- 14.5: a round is blocked by any `syntax`, `required` or `name` error, also one past the 20 shown. After `passFailed`, the
  next `pass` always starts a new round.
- Accepted (not reachable from the host): a batch whose later change appends to an entry the engine has not seen
  throws after it applied the earlier changes (the feed sends a whole text for every unseen entry); memory and a
  reload can read different values after three pass rounds on one marker with different state names (Try again is
  offered only for `failed`); an append cut between the two halves of an emoji gives U+FFFD (agent deltas carry
  whole characters, and `redact.ts` never cuts a surrogate pair).

Changed in review 2:

- 4.1: a `ui` or `ui-request` fence is a view fence only when its opener starts at column 0. An opener with 1-3
  spaces still opens and closes a code block; its content is skipped and it gets no ordinal (a closer may still be
  indented). A fence in a list item is usually indented, so it stays code on every side. Copy on both clients
  strips only column-0 fences.
- 4.3: an expression is at most 256 levels deep (a flat chain is one level per operator); a taller one is a `limit`
  error. Numbers in `input` and in stored files are read with exact rounding (serde_json `float_roundtrip`, in
  `crates/mlx-genui/Cargo.toml` only).
- 4.4: at settle, brace searches read at most 8 bytes per body byte; after that, an unanswered `{` is text with the
  error "a { is never closed".
- 4.5: the `{…}` parts of one node's text share one 10,000-step budget; blanks at the start are dropped as they
  arrive.
- 5.4: the range rule gives the same value when applied twice. If x >= max, max. If x <= min, min. Else snap from
  `min` (or 0; also 0 when 0 < `min` < `step` and whole steps from `min` do not reach `max`, so 1,000 to 1,000,000 by
  5,000 goes 5,000, 10,000), round float noise below 1e6, then clamp (the rounding comes before the clamp, so a `min` with more
  than 9 decimals is kept). Both clients show the host's value as it is and apply the rule only to the person's own
  changes (page `gen-ui/range.ts` `fixRange`, phone `UiRange.snap`). A plus, a minus or an arrow key goes to the next
  line of that grid, from a value off the grid too (Arc's `stepBase`, phone `UiRange.next`).
- 12.2: an engine record's `values` are the values a reload starts from: the input, else the stored value, else the
  `State` value. A name that has only a control's default is left out. Session and reload then agree.

Changed in review 3:

- 5: stripping Markdown marks in inline text reads the text in place; it stops at 8 levels of marks inside marks and
  8 reads per byte of text (+8 KiB); past either bound the rest stays plain text. Image marks in tags that keep
  Markdown use the same budget.
- 5: a Table holds at most 10,000 cells after padding. Later rows are sent as hidden nodes with `cells: []`; the
  first one adds the `limit` error "a Table has more than 10,000 cells; the rows past them are not drawn".
  Streaming, a whole-text replace and a reload agree.
- 9: when a fence's live state goes away (a repair round or a whole-text edit with no State and no senders), the
  entry sends `drop` from that fence, then that fence and the later ones again, whole. There is no new op: both
  clients build a fresh fence with no `live` on `fence`.
- 14: the engine keeps its per-key pass cache in step with finished passes (settled at done, failed when the pass
  had a run). A marker that comes back draws the newest result with no ask, as a cold reload does.
  `passFailed(ref, 'not run')` with no run is not cached.
- Accepted: range steps below 1e-9 can drift on a second pass, and a step of 1e-310 overflows to null.
- 4.2: quoted attribute strings decode the entity set of text; other `&name;` stay as typed. Inside inline text,
  `<br>` and `<br/>` are a break (`\n\n` between the texts around them, trimmed at the ends); `<br>` never opens a
  tag. An empty constant `{…}` part keeps the space before it, as an empty value read from state does.
- 4.3: `format` with fixed decimals (`number` with digits, `percent` with digits, `currency`) prints the shortest
  decimal digits padded with zeros, as JS Intl does. `bytes` gives `1 KB` from 1023.5 B up. A `percent` whose ×100
  overflows prints all its digits.
- 4.5: at most 256 tags open at once; later start tags are skipped with one `limit` error. The review 1 rule that
  parts past the 16 KiB text cut report no errors covers constant parts too. At settle and on a whole-text parse,
  the lexer reuses the last comment end it found, so `{/*` loops settle in linear time.
- 6.2: a key is at most 128 bytes after escaping; a longer key gives a `prop` error and the node's segment is its
  place index. An id is at most 3,249 bytes (25 segments of up to 129 bytes and 24 slashes).

Changed in review 4:

- 6.3: a Table's number columns read each Row's cells once, when that Row resolves, and a Row reads its Table's
  column count from the Table's resolve. A refresh that adds a Row no longer evaluates every Row, so a streamed Table
  costs about twice its whole text. What the clients see does not change.
- Accepted: `remember` treats a record with no `values` as a clear while the host merges field by field; only
  `pass()` on a settled marker reaches it, and the route refuses that with 409.
- Accepted in review 5: a Row that changes a column's inferred alignment makes the Table read its Rows again (2.3 ms
  at worst on a 16.6 KB table whose number columns appear one at a time). A pass, like an answer, is redacted before
  the engine removes bidi controls, so a key with such a control inside it is not matched. A failed ui state write
  that the close tries again can bring back a record that a rewind removed in between.

### 4.6 How errors degrade

```
 parse error in a tag ──► skip to the next "<" at text level ──► error { line, col, code, message }
 unknown tag          ──► node "Group": draws nothing itself; its children draw. Self-closing: also an error, since its
                          content is lost
 child tag, no parent ──► the same Group (`<Row>` around two `Stat`), and an error
 text of an expression that gives none now ──► the part is hidden, no error (`{over && "Over budget"}`)
 a Stat value that is null ──► "—"
 unknown prop         ──► ignored (no error shown; kept for Fix)
 bad prop value       ──► the prop's default (a tone outside the five is "neutral")
 required prop absent ──► node "Broken" { reason }: the client shows the part notice of the components doc
 settled, no node drawn, body not blank ──► status "broken": the client shows the code panel + "Fix"
```

Error codes: `syntax`, `limit`, `expr`, `name`, `prop`, `state`, `required`. Lines and columns count from 1 in the fence
body.

### 4.7 What the grammar never does

- No tag or prop loads a URL. No prop takes a URL. `Text` links open only on a click, through the page's link rule.
  An inline image (`![alt](…)`) draws its alt text.
- No tag name can be a tool-call tag string. The tool-call buffer watches `<tool_call>`, `<|tool_call>`,
  `<|channel>`, `<｜DSML｜ calls>`, `<tool_calls:` and others (`packages/lm/src/tool-call-buffer.ts:18-35`). Tag names
  are letters and digits only, so none of them parses as a tag. The prompt also forbids them (section 15).
- `Button` and `Option` `send` text that starts with `/` is refused (the control draws disabled, error `prop`). The
  page reads a leading `/` as a command (`packages/dashboard/ui/src/pages/chat.tsx:1357-1362` in `send`, `:1606-1611` in
  `queueMessage`).

## 5. Catalog and prop contract (G)

The look of each tag is in [intelligent-ui-components.md](intelligent-ui-components.md) ("The catalog"). This
section is the prop contract: what the engine accepts and what it sends.

### 5.1 Common rules

| Rule               | Value                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Tone`             | `neutral`, `info`, `success`, `warning`, `danger`. Common words of other libraries are read as one of them (`error` = `danger`, `positive` = `success`, `primary` = `info`); any other value is `neutral`. The phone `Tone` also has `violet` (`apps/ios/Portato/Design/Theme.swift:84-85`); the engine never sends it                                                                                                                  |
| Main text          | A tag marked "inline" takes its main text from its children. If the children have no text, it takes the fallback prop of the table                                                                                                                                                                                                                                                                                                      |
| Inline marks       | Only `Text`, `Callout`, `Step` and `Event` text keep inline Markdown (bold, italic, code, strike, links). Other inline tags send plain text. Titles, labels, `Stat` values and cells drop `**`, code and link marks; a lone `*` or `_` stays                                                                                                                                                                                            |
| Stray text         | Text directly inside a container (`Card`, `Stack`, `Columns`, `Tab`, `Group`, the body) becomes a `Text` node                                                                                                                                                                                                                                                                                                                           |
| `key`              | Any tag. A string. It replaces the path segment of the node id (section 6.2)                                                                                                                                                                                                                                                                                                                                                            |
| `when`             | Any tag (phase 3). Falsy hides the node and its children. Default `true`                                                                                                                                                                                                                                                                                                                                                                |
| Enum aliases       | Read without case, `_` and space as `-`. `direction`: `horizontal`, `vertical`. `kind`: `column`, `bars` = `bar`; `split`, `pie`, `donut`, `doughnut`, `ring` = `share`; `spider`, `web`, `polar` = `radar`; `pipeline` = `funnel`. `gap`: `small`, `medium`, `large`. `align`: `left`, `right`, `top`, `bottom`, `flex-start`, `flex-end`. `status`: `completed`, `in-progress`, `pending` and the like. The lists are in `catalog.rs` |
| Tag aliases        | `Accordion`, `Collapsible` = `Details`; `Checkbox` = `Check`; `DatePicker` = `DateField`; `TimePicker` = `TimeField`; `Sankey` = `Flow`; `Stars` = `Rating`; `CodeMagicMove`, `MagicMove` = `CodeSteps`; `Map`, `RouteMap` = `Route`; `Hero`, `Banner` = `Cover`; `OpenInMaps` = `MapLink`; `Voucher`, `BoardingPass` = `Ticket`; `Weather` = `Forecast`. No error. The node has the name of the catalog                                |
| Numbers as strings | A numeric prop given as a numeric string (`"12.5"`, `"1,250"`) is read as the number                                                                                                                                                                                                                                                                                                                                                    |
| Numbers as text    | A number in a text shows up to 4 decimals as they are. A longer tail is cut to 2 decimals, or to 3 digits when the number is under 1. Thousands are grouped with `,`, but an integer from 1900 to 2100 is a year and is not. In a list (chart labels, options) all are years or none is. The clients show `Stat` values, cells and chart values by the same rule                                                                        |
| Control labels     | A control with no `label` shows its state name as words: `monthlyRate` is "Monthly rate". A `Segmented` shows a label only when the model wrote one                                                                                                                                                                                                                                                                                     |

### 5.2 Display tags

| Tag                         | Props (default)                                                                                                                                                                     | Children                                       | Required                   | Sent props                                                                                                                                                                                             |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `Card`                      | `title`, `subtitle`, `tone` (`neutral`)                                                                                                                                             | parts                                          | none                       | as given                                                                                                                                                                                               |
| `Stack`                     | `direction` (`column`), `gap` (`m`: `s`/`m`/`l`), `align` (`start`: `start`/`center`/`end`)                                                                                         | parts                                          | none                       | as given                                                                                                                                                                                               |
| `Columns`                   | none                                                                                                                                                                                | parts; each child is one column                | none                       | none                                                                                                                                                                                                   |
| `Heading`                   | `text`                                                                                                                                                                              | inline, plain                                  | text                       | `text` in `node.text`                                                                                                                                                                                  |
| `Text`                      | `muted` (`false`), `text`                                                                                                                                                           | inline, marks                                  | text                       | `muted`                                                                                                                                                                                                |
| `Stat`                      | `label`, `value` (number or string), `unit`, `delta` (number or string), `tone` (`neutral`, for the delta), `trend`: 2 to 60 numbers                                                | none                                           | `label`, `value`           | as given; `trend` without its `null` items. Any other `trend` is dropped, with error `prop`                                                                                                            |
| `KeyValue`                  | none                                                                                                                                                                                | `Item`                                         | 1 `Item`                   | none                                                                                                                                                                                                   |
| `Item` (in `KeyValue`)      | `label`, `value`                                                                                                                                                                    | inline, plain (the value)                      | `label`                    | `label`; value in `node.text`                                                                                                                                                                          |
| `Table`                     | `columns`: array of `string` or `{label, align?, unit?}`; `sort` (`true`)                                                                                                           | `Row`                                          | `columns`                  | `columns` normalized to `{label, align, unit}`; `align` is `end` when every cell of the column is a number or reads as one (`4%`, `$1,200`); the first of several columns names the row and is `start` |
| `Row` (in `Table`)          | `cells`: array of string, number or `null`; `tone`                                                                                                                                  | none                                           | `cells`                    | as given; a short row pads with `null`, a long row is cut to the column count                                                                                                                          |
| `Chart`                     | `kind` (`bar`/`line`/`area`/`share`/`radar`/`funnel`), `labels`: string array, `series`: array of `{name, values: number[]}`, `unit`, `stacked` (`false`), `max` (`radar`), `title` | none                                           | `kind`, `labels`, `series` | as given; `stacked` only for `bar`, `line` and `area`; `max` always for `radar` and only there; max 8 series, 500 labels; `values` pad with `null` to the label count                                  |
| `Steps`                     | none                                                                                                                                                                                | `Step`                                         | 1 `Step`                   | none                                                                                                                                                                                                   |
| `Step` (in `Steps`)         | `title`, `status` (`todo`/`current`/`done`, default `todo`)                                                                                                                         | inline, marks (the detail)                     | `title`                    | as given                                                                                                                                                                                               |
| `Diff`                      | `before`, `after`                                                                                                                                                                   | none                                           | both                       | `segments`: array of `{op, text}`, `op` one of `same`, `add`, `del`; `before` and `after` are not sent (section 6.6)                                                                                   |
| `Callout`                   | `tone` (`info`), `title`, `text`                                                                                                                                                    | inline, marks                                  | text or title              | as given                                                                                                                                                                                               |
| `Badge`                     | `tone` (`neutral`), `text`                                                                                                                                                          | inline, plain                                  | text                       | `tone`                                                                                                                                                                                                 |
| `Progress`                  | `value`, `max` (100), `label`                                                                                                                                                       | none                                           | `value`                    | `value` clamped to `0..max`                                                                                                                                                                            |
| `Flow`                      | `links`: array of `[from, to, value]` or `{from, to, value}` (also `source`, `target`); `title`, `unit`                                                                             | none                                           | `links` with 1 good link   | `title`, `unit`, `nodes`: array of `{name, column}`, `links`: array of `{from, to, value}` with `from` and `to` as indexes into `nodes`                                                                |
| `Rings`                     | `title`                                                                                                                                                                             | `Ring`                                         | 1 `Ring`                   | `title`                                                                                                                                                                                                |
| `Ring` (in `Rings`)         | `label`, `value`, `max` (100), `unit`                                                                                                                                               | none                                           | `label`, `value`           | as given; `value` at least 0 and not clamped to `max`: a second lap shows more than 100%                                                                                                               |
| `Timeline`                  | none                                                                                                                                                                                | `Event`                                        | 1 `Event`                  | none                                                                                                                                                                                                   |
| `Event` (in `Timeline`)     | `title`, `time` (any short text), `end`, `by`, `tone` (`neutral`)                                                                                                                   | inline, marks (the detail), and parts after it | `title`                    | `title`, `tone`; `time` with `end` in it ("09:00–10:30"); `by` when it is a known way to travel (5.7)                                                                                                  |
| `Details`                   | `label`, `open` (`false`)                                                                                                                                                           | parts                                          | `label`                    | as given; open or closed then stays in the client                                                                                                                                                      |
| `CodeSteps`                 | `language`, `file`                                                                                                                                                                  | `CodeStep`                                     | 1 `CodeStep`               | `language` (a lower-case word; without one, the ending of `file`), `file`                                                                                                                              |
| `CodeStep` (in `CodeSteps`) | `title`, `note`, `file`                                                                                                                                                             | raw code; or the prop `code`                   | code                       | `title`, `note`, `file`, `code` (no common indent, no empty line at an end, a tab is two spaces), and `partial: true` until the end tag came. A partial step after the first one has an empty `code`   |
| `Rating`                    | `value`, `max` (5, whole, 3 to 10), `label`; or `bind` (5.4)                                                                                                                        | none                                           | `value` or `bind`          | `value` clamped to `0..max`, `max`, `label`. Clients show halves (`4.3` as 4.5)                                                                                                                        |
| `Tabs`                      | none                                                                                                                                                                                | `Tab`                                          | 1 `Tab`                    | none; the picked tab stays in the client                                                                                                                                                               |
| `Tab` (in `Tabs`)           | `label`, `date`, `open` (`false`)                                                                                                                                                   | parts                                          | `label`                    | `label`; `date` as `2027-03-05`; `open: true`                                                                                                                                                          |
| `Cover`                     | `title`, `subtitle`, `tone` (`neutral`)                                                                                                                                             | parts                                          | `title`                    | as given                                                                                                                                                                                               |
| `Route`                     | `title`, `areas`: array of `{kind, name, shape}`                                                                                                                                    | `Stop`                                         | 1 `Stop`                   | `title`, `stops`, `places`, and `height` and `areas` when there is a map (5.7)                                                                                                                         |
| `Stop` (in `Route`)         | `name`, `at` (`[lat, lng]`), `time`, `end`, `by`, `leg`, `place`, `tone` (`neutral`)                                                                                                | parts                                          | `name`                     | `name`, `time`, `by`, `leg`, `tone`, and `find`: `place`, else `name`, 120 characters at most. `at` is not sent                                                                                        |
| `MapLink`                   | `place`, `label`                                                                                                                                                                    | inline, plain (the label)                      | `place` or text            | `find`                                                                                                                                                                                                 |
| `Ticket`                    | `title`, `kind` (`pass`: `flight`/`train`/`bus`/`ship`/`car`/`hotel`/`event`/`food`/`pass`), `code`, `time`, `end`                                                                  | `Item`                                         | `title`                    | `kind`, `title`, `code`, `time`                                                                                                                                                                        |
| `Forecast`                  | `title`, `unit`                                                                                                                                                                     | `Day`                                          | 1 `Day`                    | as given                                                                                                                                                                                               |
| `Day` (in `Forecast`)       | `label`, `sky` (`sun`/`partly`/`cloud`/`fog`/`rain`/`storm`/`snow`/`wind`), `low`, `high`, `rain`                                                                                   | none                                           | `label`                    | as given; `rain` clamped to `0..100`                                                                                                                                                                   |
| `Choice`                    | `prompt`                                                                                                                                                                            | `Option`                                       | 1 `Option`                 | `prompt` (sent marks are in `live`, 12.6)                                                                                                                                                              |
| `Option` (in `Choice`)      | `detail`, `send`, `label`                                                                                                                                                           | inline, plain (the label)                      | label                      | `detail`; `send` resolved (default: the label)                                                                                                                                                         |
| `Button`                    | `tone` (`neutral`: `neutral`/`info`/`danger`; others are `neutral`), `send`, `label`                                                                                                | inline, plain (the label)                      | label                      | `tone`; `send` resolved (default: the label)                                                                                                                                                           |

A child-only tag outside its parent (`Row` outside `Table`, for example) is a `Group`: only its content draws, and it
gives the error "<Row> goes inside <Table>". A boolean cell of a `Row` and a boolean `Item` value read "Yes" or "No".

Changed in K1:

- A `Chart` `kind` that is no kind and no alias is `bar`, with error `prop`. A missing `kind` is
  `Broken`.
- A `Button` or `Option` whose resolved `send` starts with `/` (also the label default) has no `send` prop and gets
  `disabled: true`, with error `prop`.
- A `Progress` or `Ring` `max` of 0 or less is 100, with error `prop`. A `value` that is `null` now is 0 for a `Progress`; a `Ring` and a `Rating` keep the `null` and show "—".
- `Table` `columns` items send `unit: null` when absent.

The chart kinds `share`, `radar` and `funnel`:

| Kind     | Draws                              | Series | Labels                | Values                                                                                 |
| -------- | ---------------------------------- | ------ | --------------------- | -------------------------------------------------------------------------------------- |
| `share`  | Parts of one whole                 | 1      | 2 to 12               | `null`, 0 or less has no part and is 0% in the legend. A total of 0 is the empty track |
| `radar`  | 1 to 3 profiles over the same axes | 1 to 3 | 3 to 8, one per axis  | `null` is 0; clamped to `0..max`                                                       |
| `funnel` | Stages from top to bottom          | 1      | 2 to 8, one per stage | `null` or less than 0 is 0. The first stage is 100%                                    |

- Counts that do not fit give `kind: "bar"` and one error `prop` that says why (`share` with 2 or more series: also
  `stacked: true`). So a client never gets counts that a kind cannot draw. The values never decide the kind.
- The engine sends the values as the model gave them; the rules of the last column are the clients'.
- `max` of a `radar` is the model's when it is a number over 0. Else it is 5, 10 or 100, the first that no value is
  over; past 100, the next of 1, 2, 2.5 and 5 times a power of ten.

`Flow`:

- A link needs two names and a value over 0. A link without them, one that goes to itself and one that closes a circle
  with the links before it are dropped, with one error `prop` each. A name that only dropped links have is no node.
- Links with the same two ends are one link with the sum of the values. Names are compared after their marks and the
  spaces at their ends are gone.
- `nodes` are in the order the links name them. `column` is the longest way from a node with no link into it, so every
  link goes to a later column and the clients do no graph work.

A `Rating` `max` that is not whole or not in 3 to 10 is the nearest one that is, with error `prop`.

### 5.3 Long lists: child elements

Table rows, steps, choice options, key-value items, rings, events and code steps are child elements. They are not array props.

| Form                   | Example                                 | Streams item by item                                               | Token cost per item (estimate, no tokenizer run)                                                                                             |
| ---------------------- | --------------------------------------- | ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Child element (chosen) | `<Row cells={["Tokyo", 14, "Clear"]}/>` | Yes: each item is one start tag, and a complete start tag draws    | About 5 tokens more than the array item for a table row. About the same for `Step`, `Option` and `Item`, where an object needs the same keys |
| Tolerant array         | `rows={[["Tokyo", 14, "Clear"], …]}`    | Only with a second rule: complete array items of an open prop draw | Cheapest                                                                                                                                     |

Why the child form:

- One streaming rule covers everything: a start tag draws when it is complete (4.4). The array form needs a second
  rule, and every prop could then be half there.
- The model writes JSX children well. Nested arrays of arrays are where small models drop a bracket.
- The extra cost is small. A 20-row table costs about 100 more tokens, about 1% of the answer cap.

`Chart` keeps array props. A chart is not useful half drawn, and its data is small.

### 5.4 Inputs (phase 3)

| Tag           | Props (default)                                             | Bound value                                             | Default value when `bind` names no state |
| ------------- | ----------------------------------------------------------- | ------------------------------------------------------- | ---------------------------------------- |
| `Slider`      | `bind`, `min` (0), `max` (100), `step` (1), `label`, `unit` | number, clamped and snapped to `step`                   | `min`                                    |
| `Toggle`      | `bind`, `label`                                             | boolean                                                 | `false`                                  |
| `Select`      | `bind`, `options`, `label`                                  | one option value                                        | the first option value                   |
| `Segmented`   | `bind`, `options`, `label`                                  | one option value                                        | the first option value                   |
| `Input`       | `bind`, `label`, `placeholder`                              | string, at most 500 characters                          | `""`                                     |
| `NumberField` | `bind`, `min`, `max`, `step` (1), `label`, `unit`           | number, clamped and snapped                             | `min`, else 0                            |
| `Check`       | `bind`, `label`                                             | boolean, like `Toggle`                                  | `false`                                  |
| `DateField`   | `bind`, `min`, `max`, `label`                               | `"YYYY-MM-DD"` in `min..max`, or `""` for no date yet   | `""`                                     |
| `TimeField`   | `bind`, `step` (5 minutes: 1, 5, 10, 15 or 30), `label`     | `"HH:MM"`, 24 hours, down to `step` from 00:00, or `""` | `""`                                     |
| `Rating`      | `bind`, `max` (5, whole, 3 to 10), `label`                  | whole number from 0 to `max`; 0 is no rating            | 0                                        |

- `options` is an array of strings, or of `{label, value}` with a string, number or boolean `value`. At most 50.
- `bind` is a string literal. It names a state of the fence. A missing `bind` draws the control disabled.
- A bound name with no `<State>` is declared by the control with the default above.
- `DateField`: a day outside `min..max` becomes that end. A `min` or `max` that is not a date is dropped, with error
  `prop`; one that is `""` (`min={start}` while no start is picked) is dropped with no error. A `max` before `min` is
  `min`.
- `TimeField`: any other `step` is the nearest of the five, the smaller of two that are as near. `step` is always sent.
- A `State` value that is no good value for its control gives the default of the table, and a client value that is not
  is refused (12.3). A date or time in another form (`2027-1-5`, `9:30`) is not good.

A `State` value that is not an option but reads the same (`30` and `"30"`) picks that option.

Changed in K1: a client value must have the control's type: a JSON number for `Slider` and `NumberField` (a
numeric string is refused), a boolean for `Toggle`, an option value (strict equality) for `Select` and `Segmented`, a
string for `Input`. Snapping counts from `min`. The 500 of `Input` counts UTF-16 units; a longer string is cut.

### 5.5 State (phase 3)

```
<State seats={2} plan="pro" prices={{basic: 10, pro: 20}}/>
```

- Each attribute declares one state name and its initial value. The value must be constant (4.3).
- A fence can have several `State` tags. The first declaration of a name wins; a second gives error `state`.
- `<State name="seats" value={2}/>` (also `initial`, `default`) means `<State seats={2}/>`. `bind={seats}` means
  `bind="seats"`, and `when="seats > 2"` means `when={seats > 2}`.
- `State` draws nothing. Its place in the body does not matter: names are known before evaluation.
- The scope is the fence. Fences do not share state.
- A whole state value is at most 16 KiB as JSON. A fence holds at most 64 names.

Changed in K1: a `State` declares its names wherever it sits, also inside a list tag, an inline tag, past the depth
limit or past the node limit. `key` and `when` on `State` are the common props, not names.

### 5.6 Example

````
```ui
<State nights={3}/>
<Card title="Tokyo, 3 days">
  <Columns>
    <Stat label="High" value={14} unit="°C"/>
    <Stat label="Rain" value="10%" tone="info"/>
  </Columns>
  <Table columns={["Day", "Sky", {label: "High", unit: "°C"}]}>
    <Row cells={["Mon", "Clear", 14]}/>
    <Row cells={["Tue", "Cloudy", 12]}/>
  </Table>
  <Slider bind="nights" min={1} max={7} label="Nights"/>
  <Text>About **{format(nights * 120, "currency", "USD")}** for the hotel.</Text>
  <Button tone="info" send={"Book " + nights + " nights"}>Book</Button>
</Card>
```
````

### 5.7 Travel: ways, maps and dates

`by` of a `Stop` or an `Event` is `walk`, `bike`, `car`, `taxi`, `bus`, `train`, `metro`, `tram`, `cablecar`, `ship` or
`flight`, or another word for one of them (`hike`, `ferry`, `subway`, `ropeway`, `缆车`, …). Any other word is left out, with no
error.

A `Route` gets its map from the engine (`src/route.rs`), so both clients draw the same one. All numbers are in units of the
map's width, y goes down.

| Prop     | Content                                                                                                                    |
| -------- | -------------------------------------------------------------------------------------------------------------------------- |
| `stops`  | `{id, place}` for each `Stop` that draws, in the order of the trip: its node, and an index into `places`                   |
| `places` | `{name, x, y}`: one for each name (compared without case), in the order of the first visit. No `x` and `y`: no map         |
| `height` | The height of the map, 0.42 to 0.72. Absent when fewer than 2 names have different positions: then there is no map to draw |
| `areas`  | `{kind, name, shape}`: `water` or `park`, and 3 to 40 points `[x, y]`. At most 4                                           |

- `areas` in a `Stop`, as an attribute or as `areas={…}` in its text, are areas of the `Route`: models write them there.
- A position is `[lat, lng]`, `{lat, lng}` or `"lat, lng"`. The two numbers may be changed over when only that is a place
  on the earth. `[0, 0]` is no position. A bad `at` gives one error `prop`.
- A place with no position stands on the line between its neighbors of the trip.
- Two places are at least about 0.085 apart: near ones are moved. So the map is a sketch, and the clients say so. No client
  uses these numbers to find a place: a map app gets the words of `find`.
- The model never writes the address of a map app, and no tag loads one. The client makes the address on a press.
- The positions come from the model. With Qwen4-35B-A3B, 16 known places were 41 m off in the middle and 1.1 km at worst.

## 6. Engine in Rust (B)

### 6.1 Crate layout

```
crates/mlx-genui/
  Cargo.toml        [lib] crate-type = ["cdylib", "rlib"]; deps all `{ workspace = true }`
  build.rs          napi_build::setup()   (as crates/mlx-core/build.rs:3-4)
  src/lib.rs        the NAPI surface only (section 7); no logic
  src/scan.rs       fence scanner (4.1), bidi strip, per-entry line state
  src/lex.rs        resumable body tokenizer (tags, attributes, text, entities, comments)
  src/parse.rs      tolerant tree builder: stack of open elements, implicit closes, limits
  src/expr.rs       expression parser and evaluator (4.3); values are serde_json::Value
  src/format.rs     the format() built-in
  src/code.rs       the raw text of a code step: where it ends, the code in it
  src/route.rs      the sketch map of a route: where its places stand
  src/date.rs       calendar days and times of day as text
  src/catalog.rs    the tag table: content model, props, defaults, enums, aliases (section 5)
  src/tree.rs       node table, node ids, resolve (props + text) per node
  src/reconcile.rs  resolved tree vs last sent tree → UiOp list
  src/diff.rs       word diff for Diff (6.6)
  src/state.rs      phase 3: values, inputs, sent marks, stored fences
  src/pass.rs       UI pass: marker body, pass text, repair prompt input
```

| Dependency            | Use                                   | In root `[workspace.dependencies]` today |
| --------------------- | ------------------------------------- | ---------------------------------------- |
| `napi`, `napi-derive` | NAPI surface                          | Yes (`Cargo.toml:81-83`)                 |
| `napi-build`          | build script                          | Yes (`Cargo.toml:81-83`)                 |
| `serde`, `serde_json` | wire values                           | Yes (`Cargo.toml:22-23`)                 |
| `sha2`                | fence hash                            | Yes                                      |
| `memchr`              | fast scans for `` ` ``, `~`, `<`, `{` | Yes                                      |

The crate adds no new third-party dependency. The workspace already takes every crate under `crates/*`
(`Cargo.toml:1-3`).

Changed in K1: the crate also has `src/docs.rs` (the entries of one conversation, settle, the calls of 7.2),
`src/wire.rs` (the serde types of S1), `src/tests/` (17.1), `benches/genui_bench.rs`, `fixtures/corpus/*.md` (answers
the tests stream) and `fixtures/ui-*.json` (11.5). `criterion` is a dev-dependency (in the workspace already).

### 6.2 Data model and node ids

```
UiDocs (one per conversation)
 └─ entries: map entry index → EntryDoc
      EntryDoc { scan: ScanState, fences: Vec<FenceDoc> }
      FenceDoc { ordinal, kind: inline|marker, open: bool, body: String, parser: ParserState,
                 syntax: Vec<SNode>, sent: map id → UiNode (what clients have), key: Option<String>,
                 state: Option<FenceState>, pass: Option<PassDoc> }
      SNode    { id, tag, attrs: Vec<(name, Expr)>, text: Vec<Seg>, kids: Vec<index>, names: u64 }
               Seg = Lit(String) | Expr(Expr);  names = bit set of the state names the node reads
```

- A node id is the path from the fence root: child indices joined by `/`, such as `0/2/1`.
- With `key="tokyo"`, the node's own segment is `=tokyo` (with `/` and `%` percent-escaped), such as `0/=tokyo`.
- Index counting counts every node: elements, `Group`, `State`, and implicit `Text` nodes. It skips comments and
  whitespace-only text.
- The id depends only on the body text. The same body gives the same ids. A small edit far from a node keeps its id.

### 6.3 Update paths

| Input                      | Path                                                                                                          | Cost           |
| -------------------------- | ------------------------------------------------------------------------------------------------------------- | -------------- |
| `append` for a known entry | Strip bidi from the delta. Feed the line scanner. Feed each open fence's tokenizer from its saved state       | O(delta)       |
| `text` (whole text)        | Rescan the entry. Re-parse every fence body. Reconcile each fence against its `sent` table                    | O(text)        |
| `done: true`               | Settle open fences (4.4). Compute the hash and the fence key. Load stored state (phase 3). Report marker asks | O(open fences) |

After each call the engine resolves the dirty nodes. A node is dirty when it is new, when its text or kids grew, or
when a state name it reads changed (`names & changed != 0`). Then the reconciler compares each dirty node with
`sent`:

```
 node not in sent                         ──► op node (whole)
 text grew (new starts with old)          ──► op text {append}
 kids grew (new starts with old)          ──► op kids {append}
 any other change                         ──► op node (whole)
 ids in sent, no longer in the tree       ──► op del {ids}     (whole-text path only)
 fence meta changed (status/head/roots/errors/key) ──► op fence
 fences past the new count                ──► op drop {from}
```

The engine never sends a node before its parent. It sends a node before the `kids` op that names it.

Changed in K1: the ops of one fence in one call go out in this order: a new fence's `fence`, then `node` ops
(parents first), `text`, `kids`, `del`, `live`, and last a changed `fence`. An entry's `drop` comes after its fence
ops (after a panic, `drop {from: 0}` comes first, then the broken fences, 6.8). A new fence's `fence` op can name
roots whose `node` ops follow in the same call.

### 6.4 Settle

1. Close open elements. Turn a non-blank tail into error `syntax`.
2. Compute `hash` = SHA-256 of the body (UTF-8, after bidi strip), first 16 hex digits. `key` = `<entry>:<ordinal>:<hash>`.
3. Set status: `broken` when no node draws and the body is not blank; else `settled`.
4. Phase 3: when the stored file has the key, take its values and sent marks. Else take the `State` initial values.
5. Evaluate every node that reads a state name. Send the changes and one `live` op.
6. A marker fence: report a pass ask, unless the store already holds a pass result for the key (section 14).

Changed in K1:

- Status `broken` when no node other than a `Group` draws (an empty `Group` draws nothing) and the body is not blank.
- Settle writes no store record. Records come only from `input` and `sent`.
- A `live` op also goes out while a fence streams, once it has a state name, and for a settled fence with a
  `Button` or `Option` (for sent marks).

### 6.5 Several fences

Each fence has its own tree, state and key. Ordinals follow the text order. A rescan that finds fewer fences sends
`drop {from}`. A fence that keeps its ordinal but gets another body is reconciled by id like any other change.

### 6.6 Diff segments

- Tokens: runs of letters and digits, runs of whitespace, and every other character alone. A CJK ideograph is one
  token.
- Myers O(ND) over the tokens. The edit distance is capped at 256. Past the cap the result is one `del` (all of
  `before`) and one `add` (all of `after`).
- Adjacent segments with the same op merge.
- The engine computes the segments once per node, when its start tag completes. Both clients draw the same segments.

### 6.7 Evaluation

- In-crate code. No JS engine, no host functions.
- Values are `serde_json::Value`. Numbers are `f64`. Object key order is kept (`preserve_order` is on in the workspace,
  `Cargo.toml:22`).
- Each prop and each text segment has the budgets of 4.3. A failed evaluation gives `null` for that prop and one error.
  The other props still resolve.
- Constant expressions fold at parse time. So phases 1 and 2 never call the evaluator after a fence settles.

### 6.8 Failure path

- Every NAPI method runs its work under `std::panic::catch_unwind`. The release profile does not set
  `panic = "abort"` (`Cargo.toml:95-97`), so the unwind is caught.
- On a panic the engine drops the entry's docs and returns `drop {e, from: 0}` plus a `fence` op per fence with status
  `broken`. The clients then show code panels. The host logs the panic once per conversation.
- The engine never throws to JS for bad model text. It throws only for a wrong call shape (a programming error).

Changed in K1: after a panic the entry stays broken: later calls for it change nothing until `cut` removes it.

## 7. NAPI API and threading (C)

### 7.1 Package

| Item              | Value                                                                                                                                                                                                                                          |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Crate             | `crates/mlx-genui`                                                                                                                                                                                                                             |
| npm package       | `packages/genui`, name `@mlx-node/genui`, `"private": true` (only the app loads it; nothing is published)                                                                                                                                      |
| napi `binaryName` | `mlx-genui`                                                                                                                                                                                                                                    |
| napi targets      | `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`, `aarch64-pc-windows-msvc` (as `packages/core/package.json:44-51`)                                                                                                                         |
| Files             | `build.ts` (a short copy of `packages/core/build.ts:63-71`: `cli.build` with `platform: true`, `jsBinding: 'index.cjs'`, `dts: 'index.d.cts'`), `index.cjs` and `index.d.cts` (generated, committed, as core), `package.json`, `tsconfig.json` |
| Loaded by         | `import('@mlx-node/genui')`, passed in by the three runtime entries (section 8.1). Never by `@mlx-node/core` users                                                                                                                             |

### 7.2 API (generated `index.d.cts`)

```ts
export declare class UiDocs {
  /** `stored`: the conversation's ui-state file body (section 12.2), or null. */
  constructor(stored: UiStoredFile | null);
  /** One call per host flush, with every assistant entry the flush touched. */
  update(changes: UiTextChange[]): UiResult;
  /** Entries at or after `from` are gone (rewind, reseed). */
  cut(from: number): UiResult;
  /** All trees, for a `sync`. */
  snapshot(): UiEntry[];
  /** Phase 3: a client moved a bound control. */
  input(input: UiInput): UiResult;
  /** Phase 3: a Button or Option sent; returns the hidden note text, or null when the fence has no values. */
  sent(event: UiEvent): UiSentResult;
  /** The parse errors of one fence, for Fix. */
  errors(entry: number, ordinal: number, key: string): UiError[] | null;
  /** UI pass: the pass text so far for a marker fence. */
  pass(entry: number, ordinal: number, key: string, text: string, done: boolean, last: boolean): UiResult;
  /** UI pass: the pass failed after its rounds. */
  passFailed(entry: number, ordinal: number, key: string, reason: string): UiResult;
}

export interface UiTextChange {
  entry: number;
  /** Text added at the end since the last call. */
  append?: string;
  /** The whole text. Wins over `append`. Required the first time an entry is seen. */
  text?: string;
  /** The entry left `Conversation.open`. */
  done: boolean;
}

export interface UiResult {
  ops: UiOp[];
  /** Fences whose stored record changed: the host writes them (section 12.2). */
  store?: UiStoredFence[];
  /** Marker fences that settled with no stored pass result (section 14). */
  asks?: UiPassAsk[];
}

export interface UiPassAsk {
  entry: number;
  ordinal: number;
  key: string;
  intent: string;
  data: unknown;
  context: string;
}
export interface UiSentResult {
  result: UiResult;
  note: string | null;
  stale: boolean;
}
```

`UiOp`, `UiEntry`, `UiError`, `UiInput`, `UiEvent`, `UiStoredFile` and `UiStoredFence` are the wire and store types
of sections 9 and 12. The addon returns plain objects (napi `serde-json`, on in the workspace, `Cargo.toml:81-83`).
`packages/genui/index.d.cts` re-exports the wire types from one hand-written file, `packages/genui/types.d.ts`. The
host and the page import the same types (section 18, seam S1).

Changed in K1:

- `UiResult.refused?: 'ui-stale' | 'ui-not-ready' | 'bad-input'`: `input`, `pass` and `passFailed` say why they
  changed nothing (the cases of 12.3; S2 needs them). `input` with a bad shape returns `refused: 'bad-input'`; it
  carries client data, so it never throws.
- New `ask(entry, ordinal, key): UiPassAsk | null`: the ask of a settled marker, so "Try again" works after a reload.
- `errors()` returns `null` for a stale key or a fence that is not settled.
- `passFailed`'s `reason` is for the host log; the engine does not keep it.
- `UiTextChange`, `UiResult`, `UiPassAsk`, `UiSentResult` live in `types.d.ts` with the others (plus `UiRefusal`,
  `UiStoredPass`, `UiErrorCode`, `UiFenceStatus`). `index.d.cts` imports them and re-exports them with
  `export type * from './types.js'` (the `dtsHeader` of `build.ts`). `UiPassAsk.data` is `UiValue`.
- `UiDocs.update` throws `InvalidArg` for a wrong call shape (an `append` to an unseen entry, not an array);
  `new UiDocs` throws for a stored file that is not `{v: 1, fences}`. A bad record inside it is skipped.

### 7.3 Threading

The calls are synchronous, on the Control Panel runtime's main thread (the transport thread that runs
`Conversation`).

| Call                                                     | Budget (p99, M-series) | Gate                                                                 |
| -------------------------------------------------------- | ---------------------- | -------------------------------------------------------------------- |
| `update` with appends, one 32 KB answer, per 33 ms flush | 1 ms                   | bench in `crates/mlx-genui/benches/` (criterion is in the workspace) |
| `update` with a whole text of 32 KB, 4 fences            | 3 ms                   | same bench                                                           |
| `snapshot` of 50 entries, 100 fences                     | 5 ms                   | same bench                                                           |
| `input` with 2,000 nodes, all reading the changed name   | 2 ms                   | same bench                                                           |
| one expression                                           | 10,000 steps           | unit test                                                            |

- The data each call copies is small: the deltas of one flush, or one entry's text on a replace.
- Fallback, only when a budget gate fails: move `UiDocs` into a `worker_threads` worker that owns all docs. The host
  then posts changes and gets ops back one flush later. Not built unless the gate fails.
- A failed load of the addon (missing file, old OS) turns UI off for the process: the host logs once and never sets
  `ui` fields. Clients then draw code panels, as today.

Measured in K1 (M5 Max, release, p99). "Rust" is `cargo bench -p mlx-genui --bench genui_bench`; "edge" is the same
kind of call timed from Node on the built addon, with the JS values built (its texts are built the same way, not
byte-equal):

| Call                                              | Rust     | Edge     | Budget |
| ------------------------------------------------- | -------- | -------- | ------ |
| `update`, appends of a 34 KB answer, 40 B flushes | 0.005 ms | 0.010 ms | 1 ms   |
| `update`, whole-text replace, 32 KB, 4 fences     | 0.16 ms  | 0.14 ms  | 3 ms   |
| `update`, whole text first seen, 32 KB            | 0.41 ms  | 0.63 ms  | 3 ms   |
| `snapshot`, 50 entries, 100 fences (190 KB)       | 0.40 ms  | 1.3 ms   | 5 ms   |
| `input`, 2,000 nodes read the name                | 0.80 ms  | 1.8 ms   | 2 ms   |

Changed in K1: every result crosses as serde_json text and one `JSON.parse` (`src/lib.rs`, `to_js`). napi's own
serde path sets each property with its own call; with it the `input` row was 5.5 ms and `snapshot` 4.0 ms. The
returned objects are the same plain objects. No worker is needed.

## 8. Host wiring (D)

All paths are under `packages/dashboard/src` unless they say otherwise.

### 8.1 Loading the addon

```
 control-panel/index.ts ─┐
 dev-dashboard.ts       ─┼─► createDashboardRuntime({ …, genui: () => import('@mlx-node/genui') })
 dev-remote-host.ts     ─┘          │
                                    ▼
                         ChatService opts.genui ──► chat/ui/feed.ts (one memoized load per process)
```

| Site                                              | Edit                                                                           |
| ------------------------------------------------- | ------------------------------------------------------------------------------ |
| `packages/desktop/src/control-panel/index.ts:548` | Pass `genui: () => import('@mlx-node/genui')`                                  |
| `packages/dashboard/scripts/dev-dashboard.ts:574` | The same                                                                       |
| `packages/desktop/scripts/dev-remote-host.ts:239` | The same                                                                       |
| `runtime.ts:270` `DashboardRuntimeOptions`        | Add `genui?: () => Promise<GenuiModule>` (`GenuiModule` is a type-only import) |
| `chat/service.ts:490` `ChatServiceOptions`        | Add the same field; `runtime.ts` passes it through                             |

Why the entries pass the loader: `runtime.ts` and `chat/service.ts` stay free of addon edges, so the 56 test files
that import `runtime` and the 20 that import `service` keep their lanes. The `import()` with a string literal would
otherwise count as an edge (`vite.config.ts:8-21`).

The Control Panel then maps one more native addon. `docs/dashboard.md:14-15` says "The dashboard still never links
the native addon (no Metal init, instant start)". That stays true for `@mlx-node/core`: genui has no Metal and loads in
milliseconds (unverified until the bench). The doc line gets one clause about genui, as the Control Panel already
loads `@napi-rs/keyring` lazily (`chat/providers/secrets.ts:29-37`).

### 8.2 New host files

| File                | Holds                                                                                                                                                            |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chat/ui/types.ts`  | Re-export of the wire types from `@mlx-node/genui/types` (type only)                                                                                             |
| `chat/ui/feed.ts`   | `UiFeed`: one per conversation with an opted sink. Holds the `UiDocs`, the set of known entries, the set of entries the engine thinks open, and the store writer |
| `chat/ui/store.ts`  | The ui-state file (section 12.2)                                                                                                                                 |
| `chat/ui/pass.ts`   | The UI pass runner and its SSE reader (section 14)                                                                                                               |
| `chat/ui/prompt.ts` | `UI_CATALOG`, `UI_CHAT_PROMPT`, `UI_PASS_PROMPT` (section 15)                                                                                                    |
| `chat/ui/note.ts`   | The hidden note text and its fallback                                                                                                                            |

### 8.3 `Conversation` (`chat/conversation.ts`)

| Line                                    | Today                                 | Change                                                                                                                                                                                                                                                                        |
| --------------------------------------- | ------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `:59-67` `ConversationDeps`             | needles, flushMs, noFolder, shotBytes | No change. The service hands the feed in with a new `setUiFeed(feed)` before the first opted `attach`                                                                                                                                                                         |
| `:158-159` `seq`, `sinks: Set`          | one counter                           | `sinks: Map<ConversationSink, { seq: number; ui: 0 \| 1 }>`; remove the shared `seq`                                                                                                                                                                                          |
| `:296-314` `attach(sink, host)`         | add, then `sync` with `this.seq`      | `attach(sink, host, opts?: { ui?: 1 })`. The sink starts at seq 0. An opted sink's `sync` carries `ui: feed.snapshot()`. The feed is closed (store writes flushed) and dropped when no opted sink is attached and no pass or input is in flight. A later need builds it again |
| `:316-324` `resync`                     | one numbered `sync`                   | One `sync` per sink, each with its own `seq + 1`                                                                                                                                                                                                                              |
| `:331-344` `cut`                        | reseed, resync                        | Call `feed.cut(from)` first; the store drops records with `entry >= from`                                                                                                                                                                                                     |
| `:522-529` `runsChanged`                | drains the queue into `runs.ops`      | Also `ui: feed.changes(ops, this.open)`                                                                                                                                                                                                                                       |
| `:667-675` `flush`                      | `ops` event                           | `{ type: 'ops', seq: 0, ops, ui? }` with `ui` from `feed.changes(ops, this.open)`                                                                                                                                                                                             |
| `:683-716` `syncEvent(host, seq)`       |                                       | `syncEvent(host, seq, opted)`: adds `ui` for an opted sink                                                                                                                                                                                                                    |
| `:849-856` `broadcast(event, numbered)` | one seq for all                       | Per sink: an opted sink gets the event; another sink gets it without `ui`. An `ops` or `runs` event whose `ops` is empty and whose only payload is `ui` goes to opted sinks only. Each sink's counter moves only when it gets a numbered event                                |
| new `uiOps(ui: UiOp[])`                 |                                       | A numbered `{ type: 'ops', seq: 0, ops: [], ui }` for opted sinks (inputs, pass results). It flushes the text queue first, like `event()` (`:841-847`)                                                                                                                        |

`feed.changes(ops, open)` builds the `UiTextChange[]` of section 7.2:

```
 for each op in ops:
   push of an assistant entry at index i  → touched[i] = whole text
   text op on index i                     → touched[i] = append (unless already whole)
   set on index i (assistant)             → touched[i] = whole text
 for each i in feed.open that is not in Conversation.open → touched[i].done = true
 an index the engine has not seen gets the whole text (view[i].text), never an append
 thinking entries are never sent: only kind 'assistant' counts
```

Push indices follow the rule of `emitOps` (`:730`): the view length plus the pushes before it.

No text goes to the engine before an opted sink attaches. On the first opted attach the feed sends every assistant
entry whose text contains ` ``` ` or `~~~` as a whole text (a plain substring test), then the snapshot.

### 8.4 `ChatService` (`chat/service.ts`)

| Line                                      | Change                                                                                                                                                                                                                                                                                                                         |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `:3765-3773` `watch(scope, send, origin)` | Pass `scope.ui` to `watchConversation`                                                                                                                                                                                                                                                                                         |
| `:3815-3837` `watchConversation`          | For `ui === 1`: before `attach` (`:3836`), `await this.uiReady(conversation)`: load the addon once, read the ui-state file, build the feed, `conversation.setUiFeed(feed)` (only when it has none). A failed load leaves `ui` off for this sink                                                                                |
| `:1706-1745` `prompt(…)`                  | New last arg `uiEvent?: UiEvent`. Before the busy checks: `const sent = feed.sent(uiEvent)` (records the sent mark, broadcasts its `live` op, returns the note). With no feed now, `uiReady` builds one first; the pass runner does the same. Pass `uiNote` to `enqueue` (`:1724`, `:1729`, `:1739`) and `startTurn` (`:1736`) |
| `:4149-4172` `enqueue`                    | The queue row keeps `uiNote` beside its text. The client view of the queue does not carry it                                                                                                                                                                                                                                   |
| `:4463` `startTurn`                       | Pass `uiNote` in the `host.startTurn` opts                                                                                                                                                                                                                                                                                     |
| `:2308` rewind                            | The store drops records with `entry >= from`                                                                                                                                                                                                                                                                                   |
| `:2382` fork                              | Copy the store records with `entry <` the fork point to the new conversation's file                                                                                                                                                                                                                                            |
| `:3583` delete                            | Delete the file                                                                                                                                                                                                                                                                                                                |
| turn end of `startTurn` (`done` promise)  | Start the pass runner for asks of that conversation (section 14)                                                                                                                                                                                                                                                               |

### 8.5 Routes and inputs

| Line                                              | Change                                                                                                                                                                                                                                                                        |
| ------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chat/route-input.ts:355-372` `promptInput`       | Allow `uiEvent`. Parse it with an exact parser `uiEventInput` (`entry` and `ordinal` integers, `key` string of at most 64, `node` string of at most 3,249 (the longest id of 6.2), `kind` `send` or `fix`). `FieldKind` (`:91`) has no object kind, so the parser is separate |
| `chat/route-input.ts:346-352` `PromptInput`       | Add `uiEvent?: UiEvent`                                                                                                                                                                                                                                                       |
| `api/handlers/chat.ts:133-144` `handleChatPrompt` | Pass `uiEvent` to both `chat.prompt` calls                                                                                                                                                                                                                                    |
| `api/routes.ts:372`                               | Add `mainRoute('POST', '/api/chat/conversations/:id/ui/input', handleChatUiInput, { successStatus: 202 })` and `mainRoute('POST', '/api/chat/conversations/:id/ui/pass', handleChatUiPass, { successStatus: 202 })` beside the prompt route                                   |

The Remote scope blocks only named endpoints (`remote/scope.ts:1-8`, `:38-40`), so peers reach the new routes like
`…/prompt`.

### 8.6 Agent host and the hidden note

| Line                                                  | Change                                                                                                                                                                                                     |
| ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `chat/agent/agent-host.ts:2383-2389` `startTurn` opts | Add `uiNote?: string`                                                                                                                                                                                      |
| `chat/agent/agent-host.ts:5028-5036` `runTurn`        | Read `uiNote` of its options (`TurnOptions`)                                                                                                                                                               |
| `chat/agent/agent-host.ts:5146-5155`                  | Send `uiNote` on the first prompt only (`turn.continues === 0`), as the model note. When `running.embeddedContext !== true` (`:1255`, checked as at `:5204`), append the fallback line to the text instead |
| `chat/agent/profiles.ts:835-860` `promptParams`       | New: `uiNote` in the last param, `PromptExtras`. Push `resource(UI_NOTE_NAME, uiNote)` before the model note (`:858`)                                                                                      |
| `chat/attachment-rule.ts:73`                          | Add `UI_NOTE_MARKER = 'Portato ui event 1'`                                                                                                                                                                |
| `chat/attachment-rule.ts:746-750`                     | Add `isUiNoteText`                                                                                                                                                                                         |
| `chat/route-input.ts:162`                             | Refuse a text file that starts with the ui marker too                                                                                                                                                      |
| `agent-sessions/transcript.ts:3040-3044`              | `isModelNoteBlock` becomes `isHiddenNoteBlock` (model note or ui note); the three readers at `:263`, `:2283`, `:3073` skip both                                                                            |

Earlier turns are never rewritten. A note is one more block of the new prompt.

Changed in K3:

- Each sink starts at the shared seq. A ui-only event raises only the seq of the opted sinks, so a plain sink's seq
  is exactly as before.
- A seed, a resync fix and `setUiFeed` send every entry to the engine again as a whole text. The engine changes
  nothing for the same text. A text that gets shorter makes the engine cut the entry; the host keeps its records.
- An empty flush asks the feed to close the entries that are no longer streaming, so an answer that ends with no last
  text still settles its fences (one ui-only event at turn end).
- An entry the engine has not seen goes to it only when it is an assistant entry that was just pushed or holds
  ` ``` ` or `~~~`.
- `sent` runs only when the message really goes. A view's message never steers a running answer: it queues. A stale
  key marks nothing and adds no note, and the text still goes. A queued row keeps its `uiNote` in the composer file.
- The note fallback (no embedded context) is the `- ` error lines of a Fix note, else the note's last two lines.
- Fork copies the view state of the entries before the next typed message after the fork point. Delete removes the
  file. A rewind with no live feed cuts the file. Changed in review 1: a late fork (past its soft deadline) copies
  the view state too: the records are read when the fork misses its deadline, before the source hold is released,
  and written before the copy lands. The store's `copy(from, to, before)` became `kept(from, before)`, which only
  reads; the service writes the copy.
- Changed in review 1: a queued row loses its `uiNote` when the person changes its words; the same words keep it.
- Changed in review 2: a queued row keeps the entry of its note's fence (`uiEntry`, stored with the row). A rewind
  that cuts that entry drops the note and keeps the words (also reached with no race: an Option queued, Stop,
  rewind, Send). The queue's room is checked before the sent mark goes out. The store has `settled()`, and the
  service close waits for every queued ui-state read and write, so Cmd+Q keeps the newest view state.
- Accepted in review 2: a rewind reply that lands inside the feed's first ui-state read (median 0.17-1.08 ms, p99
  5.1 ms at load 64), and a watcher that starts inside that read just before a delete ends.
- Open for the owner (review 2): a prompt that never reached the agent (Stop while the model loads, a failed load,
  a stopped engine, an agent crash) stays in the live thread. Fence keys after it then carry an entry number one
  higher than after a restart, a fork or a cold reload, so those views lose their saved values, sent marks and pass
  results. Options: A, the host maps engine entries to disk positions (about 100 lines in `feed.ts`); B, a durable
  entry id on the wire (S1, the engine key format, both clients); C, a product change: an unsent prompt leaves the
  thread at turn end and its text goes back to the box, as a hook block already does.
- Changed in review 3: a redaction key learned after an answer ended redacts that answer at once. Every ended
  answer that holds the new key gets a whole-text `set` op, so the engine rebuilds its views; the next page that
  opens and the open pages on their next event get redacted trees, as the transcript does. The feed's
  `rekey(redact)` redraws stored pass results from redacted text and saves that text; `buildUiFeed` redacts stored
  pass text before the engine reads it. After a failed write the feed stays dirty, so the next flush or the close
  writes again. The note fallback for agents without embedded resources is not used by the shipped agent
  (mlx-agent v0.5.2 sends `embedded_context(true)`, read in `acp/messages.ts:81`).
- Accepted in review 3: a key learned while a pass runs, whose model writes that same key (the running pass stores
  unredacted text until the next key change or the next time the views open); on the late fork path (an agent stall
  past the 60 s fork deadline), a list scan that opens the copy before its ui sidecar lands, and two late fork
  replies in reverse order that swap ui state.
- Changed in review 4: pass text goes through the transcript's `StreamRedactor` (the same needle list) at every tick
  and at the end, before the engine sees it and before it is stored; repair rounds send the redacted text. The pass
  model reads only the marker's intent and data and the end of the answer before the fence, all from the redacted
  answer text, never the person's prompt or tool output. Close waits for the ui state write in flight and writes
  again after a failure. Work's Send now refuses a queued row that carries a view note (409 `steer-view`, "A view
  action runs as its own turn."); the row stays and goes later as its own turn with its note. The queue view marks
  such a row `view: true`, and both clients show Send now off with those words.
- Accepted in review 4: on a normal fork the copy's view file is written 0.3-1.6 ms after the agent's reply and
  before the route answers, so a page sees the copy early only through an unrelated list refresh inside that window;
  a key learned while a pass round runs stays in that round's text until the next key change or reload; a rewound
  note can come back after a failed composer write and a restart.
- `ConversationUiFeed` takes one more option, `onClosed`. S2 is unchanged. `ChatService.uiAvailable()` is new.
- Personal draws no views ([personal-agent.md](personal-agent.md), "No views"). `uiReady` gives no feed for a
  conversation of the mode `personal`, so it has no trees, no pass, no ui-state file and no note, also when a client
  asks with `ui: 1`. Its profiles have no `UI_CHAT_PROMPT`. `ui/input`, `ui/pass` and a prompt with a `uiEvent` answer
  409 `personal-session`. The now block of Personal is the last block of a prompt, after every note;
  `isHiddenNoteBlock` (`agent-sessions/transcript.ts`) hides all three notes: model, ui and now.

## 9. Wire protocol (E)

### 9.1 Why optional fields and not a new op or event

The iPhone app reads the same stream. What an old phone does with each choice (verified in its reducer):

| Choice                                     | Old phone                                                                                                                                                                                                                                                                                      | Verdict                          |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------- |
| A new `TranscriptOp` kind inside `ops`     | `apply(ops:)` ignores it (`apps/ios/PortatoKit/Sources/PortatoKit/Model/Activity.swift:178-191`, `default: break`). But the text fast path needs every op to be `text` on the last entry (`Activity.swift:165-176`), so a streaming answer loses its fast path and the rows rebuild each flush | No                               |
| A new numbered event type                  | Ignored, seq moves (`Session/ThreadState.swift:93`). But `ThreadStore.follow` then sets `state = next` and rebuilds the rows (`Session/ThreadStore.swift:66-72`)                                                                                                                               | No                               |
| A new unnumbered event                     | `next == seq + 1` fails (`ThreadState.swift:52`), `follow` breaks and reopens the stream (`ThreadStore.swift:63`): a resync loop                                                                                                                                                               | No                               |
| An optional field on `sync`, `ops`, `runs` | Ignored by the JSON reader; `growth` still matches                                                                                                                                                                                                                                             | Yes, and only for sinks that ask |

An old host ignores the opt-in: `isRpcRequest` checks only the fields it needs (`packages/dashboard/src/rpc/protocol.ts:73-107`).

### 9.2 Opt-in

| Site                                                                     | Change                                                                                       |
| ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------- |
| `packages/dashboard/src/rpc/protocol.ts:27` `ChatScope`                  | `{ scope: 'conversation'; conversationId: string; ui?: 1 }`                                  |
| `packages/dashboard/src/rpc/host.ts:245-246`                             | Rebuild the scope with `ui: data.ui === 1 ? 1 : undefined`. Today it drops every other field |
| `packages/dashboard/ui/src/lib/api.ts:257`                               | `watchChat({ scope: 'conversation', conversationId: id, ui: 1 }, …)`                         |
| `apps/ios/PortatoKit/Sources/PortatoKit/Remote/ControlChannel.swift:149` | Add `"ui": 1` when the host ping says `ui: true` (phase 2)                                   |
| `packages/dashboard/src/remote/scope.ts:112-115`                         | No change: it passes the scope object on                                                     |

`1` is the wire version. A later version 2 goes only to sinks that ask for 2.

### 9.3 Types

These live in `packages/genui/types.d.ts`. The host types file `packages/dashboard/src/chat/types.ts` and the page
copy `packages/dashboard/ui/src/lib/chat-types.ts` import them.

```ts
export type UiValue = null | boolean | number | string | UiValue[] | { [key: string]: UiValue };
export type UiTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger';

export interface UiNode {
  id: string;
  /** A catalog tag (section 5), or 'Group' (draw the kids only), or 'Broken' (props.reason: string). */
  tag: string;
  props: { [name: string]: UiValue };
  /** Containers only. */
  kids?: string[];
  /** Inline tags only (section 5.1). */
  text?: string;
  /** Phase 3: `when` is falsy. The client skips the node and its kids. */
  hidden?: true;
}

export interface UiError {
  line: number;
  col: number;
  code: 'syntax' | 'limit' | 'expr' | 'name' | 'prop' | 'state' | 'required';
  message: string;
}

export interface UiFenceMeta {
  kind: 'inline' | 'pass';
  /** 'waiting' and 'failed': pass fences only. */
  status: 'streaming' | 'settled' | 'broken' | 'waiting' | 'failed';
  /** The first 32 UTF-16 units of the fence body (the marker body for a pass fence). */
  head: string;
  roots: string[];
  errors: UiError[];
  /** Once settled: the state names that an expression reads. A control of any other name changes nothing else. */
  reads?: string[];
  /** Present once settled. */
  key?: string;
  /** Pass fences with an error: the pass text, for "Show source". */
  source?: string;
}

export interface UiLive {
  values: { [name: string]: UiValue };
  /** Ids of the Button and Option nodes that sent. */
  sent: string[];
  /** Per client id, the `n` of the last input the host applied (at most 8 clients), so a client drops its echo. */
  echo?: { [client: string]: number };
}

export type UiOp =
  | { op: 'fence'; e: number; f: number; meta: UiFenceMeta }
  | { op: 'node'; e: number; f: number; node: UiNode }
  | { op: 'text'; e: number; f: number; id: string; append: string }
  | { op: 'kids'; e: number; f: number; id: string; append: string[] }
  | { op: 'del'; e: number; f: number; ids: string[] }
  | { op: 'live'; e: number; f: number; live: UiLive }
  /** Fences with ordinal >= from of entry e are gone (from 0: every fence of the entry). */
  | { op: 'drop'; e: number; from: number }
  /** Every entry >= from is gone. */
  | { op: 'cut'; from: number };

export interface UiFence {
  f: number;
  meta: UiFenceMeta;
  nodes: UiNode[];
  live?: UiLive;
}
export interface UiEntry {
  e: number;
  fences: UiFence[];
}
```

Event changes, in both `chat/types.ts:974-1063` and `ui/src/lib/chat-types.ts:972-…`:

```ts
| { type: 'sync'; …; ui?: UiEntry[] }
| { type: 'ops'; seq: number; ops: TranscriptOp[]; ui?: UiOp[] }
| { type: 'runs'; seq: number; runs: RunView[]; ops?: TranscriptOp[]; ui?: UiOp[] }
```

Changed in K1: `UiResult` has `refused?` (7.2). `UiError.code` is `UiErrorCode`.

### 9.4 Order and seq

```
 host flush ──► one event: transcript ops first, then ui ops (applied in that order)
 per sink:      seq 0 at attach (sync) → 1, 2, 3 … for each numbered event that sink gets
 opted sink:    every ops/runs/… event + ui-only ops events
 other sink:    the same events without ui; never a ui-only event; its seq has no gaps
```

- A client applies `ui` ops after the event's transcript ops. A `ui` op may name an entry that the same event pushed.
- `ui` ops of one event apply in order. A client that cannot apply an op (an unknown fence or node) drops the whole
  fence and waits for the next `sync`. It does not ask for a resync: the text still draws.
- An unknown `op` value is skipped. A client that gets `ui` with a higher version than it asked for ignores it.

Changed in K1: the `fence` op of a new fence comes before its nodes, and its `roots` may name nodes whose `node` ops
follow in the same event (6.3). A client checks that ids resolve after the whole event, not per op.

### 9.5 Size

- A streaming answer adds about one `text` op per flush per growing node (tens of bytes).
- A `sync` carries every tree. The worst case (16 fences of 2,000 nodes) is about 2 MB (estimate). The RPC frame
  limit was not checked (unverified); the host sends `ui` for at most the last 50 assistant entries in a `sync` and
  marks older fences as not drawn, so older answers show code panels.

## 10. Page contract (F)

All paths are under `packages/dashboard/ui/src`. The page draws; it never parses the UI source or evaluates an
expression.

### 10.1 Store

| Site                                             | Change                                                                                                                                                                                   |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lib/chat-types.ts:972-…`                        | The `ui` fields of 9.3                                                                                                                                                                   |
| `lib/chat-store.ts:39-98` `ConversationState`    | Add `ui: UiEntries` (`ReadonlyMap<number, UiEntryState>`; `UiEntryState = { fences: readonly UiFenceState[] }`; `UiFenceState = { f, meta, nodes: ReadonlyMap<string, UiNode>, live? }`) |
| `lib/chat-store.ts:236-285` (`sync` branch)      | `ui: uiFromSnapshot(event.ui)`; an absent field gives an empty map                                                                                                                       |
| `lib/chat-store.ts:289` (`ops`), `:351` (`runs`) | After `applyOps`: `next.ui = applyUiOps(state.ui, event.ui)`                                                                                                                             |
| new `lib/ui-store.ts`                            | `uiFromSnapshot`, `applyUiOps`: copy on write. An untouched entry, fence or node keeps its object, so memoized rows skip render                                                          |
| `pages/chat/use-conversation.ts:21` `TRANSCRIPT` | Add `'ui'`, so a ui change is batched per frame like a transcript change                                                                                                                 |
| new `lib/ui-echo.ts`                             | Local echo of bound controls: `{ value, n }` per fence key and name. Dropped when `live.echo[client]` is at or past its `n`, or after 5 s                                                |

### 10.2 Which code block is which fence

```
 MarkdownBody (components/arc-x/chat-markdown/chat-markdown.tsx:101: nodes = parser.parse(…))
   └─ alignFences(nodes, entry.fences):
        j = 0
        for node in root-level nodes, type code_block, fenceWord(language) in {ui, ui-request}:
          while j < fences.length and not match(fences[j], node): j += 1
          if j < fences.length: map node → fences[j]; j += 1
        match: kind fits the word (ui ↔ inline, ui-request ↔ pass), and of code.slice(0, 32) and meta.head
               one is a prefix of the other
```

- The map goes into a new context, `UiFencesContext`, next to `ChatMdContext`
  (`components/arc-x/chat-markdown/md-nodes.tsx:33-48`). Only `Code` reads it, so a tree change re-renders code
  blocks only.
- `usePacedText` can hold the shown text behind the host text (`chat-markdown.tsx:51-71`). The tree can then be
  ahead of the visible fence. That is accepted: a part draws when the host has it.

### 10.3 Drawing

`Code` (`components/arc-x/chat-markdown/md-nodes.tsx:67-91`) looks up its node first:

| Fence status             | Draws                                                                                                          |
| ------------------------ | -------------------------------------------------------------------------------------------------------------- |
| no fence for the node    | The code panel, as today                                                                                       |
| `streaming`, no root yet | Nothing (as `Code` does for an empty loading fence, `md-nodes.tsx:71`)                                         |
| `streaming`, `settled`   | `GenUiBlock`: the roots, by the catalog of the components doc. Inputs and buttons are disabled until `settled` |
| a `Broken` node          | The part notice of the components doc, with "Show source" (the fence source, from the code text)               |
| `broken`                 | The code panel and a "Fix" button                                                                              |
| `waiting` (pass)         | The placeholder: reserved height, shimmer "Building the view"                                                  |
| `streaming` (pass)       | The placeholder until the first root, then a crossfade to the tree                                             |
| `failed` (pass)          | A notice "The view could not be built", "Try again" (`POST …/ui/pass`), "Show source"                          |

New files: `components/arc-x/gen-ui/` (`gen-ui-block.tsx`, `parts.tsx`, `inputs.tsx`, `align.ts`) and
`components/arc/slider/` (the free Arc slider, components doc "Inputs").

### 10.4 Who gets the tree

| Site                                                                      | Change                                                                                                        |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `components/chat-thread.tsx:1278-1297` `AnswerRow`                        | New props `ui?: UiEntryState`, `uiAct?: UiAct`; pass them to `ChatMarkdown`                                   |
| `components/chat-thread.tsx:1584-1601` (assistant case)                   | `ui={props.ui?.get(at)}`, `uiAct={props.uiAct}`                                                               |
| `components/chat-thread.tsx:878-886` (memo compare)                       | Compare `ui` and `uiAct` by identity                                                                          |
| `components/chat-thread.tsx:189-193` `TurnAction`                         | Add `{ kind: 'ui'; text: string; event: UiEvent }`                                                            |
| `components/arc-x/chat-markdown/chat-markdown.tsx:155-164` `ChatMarkdown` | New optional props `ui`, `uiAct`. Without `ui`, nothing changes                                               |
| `pages/chat.tsx:3631-3679` `<ChatThread …>`                               | Pass `ui={state.ui}` and a stable `uiAct`                                                                     |
| `pages/chat.tsx:3533-3560` `onTurnAction`                                 | `kind: 'ui'`: idle → `send(text, [], 'resend', event)`; else `queueMessage(text, [], false, 'resend', event)` |
| `pages/chat.tsx:1351-1355`, `:1598-1603`                                  | New last param `uiEvent?`; add it to the bodies at `:1526-1530` and `:1643-1648`                              |

`UiAct = { send(text, event): void; input(ref, name, value): void; pass(ref): void }`. `input` and `pass` post to the
routes of 8.5 and show a notice on the fence on failure.

Only the Chat thread passes `ui`. The thread of Personal, Sessions (`components/transcript.tsx:533`, `:537`, `:588`), run blocks, reasoning,
permission cards, What's new and the font page keep the code panel. This differs from the components doc
("In Sessions … inputs and buttons draw disabled with their saved values"). See section 19.

## 11. Phase 2: the iPhone renderer

Rule: an old phone keeps drawing the fence as a code block and keeps its text fast path (9.1). A new phone draws the
tree only from a host that says it can.

### 11.1 Capability

| Site                                                                           | Change                                                                                                                      |
| ------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `packages/desktop/src/remote/gateway.ts:180-198` `RemotePingResponse`          | Add `ui?: boolean` ("Absent from a host that does not send UI trees")                                                       |
| `packages/desktop/src/remote/gateway.ts:1094-1107`                             | Add `ui: true` when the genui addon loaded in the Control Panel (the gateway asks the runtime; `false` after a failed load) |
| `apps/ios/PortatoKit/Sources/PortatoKit/Remote/HostAPI.swift:50-75` `HostPing` | `var ui: Bool?`, read as `json.ui.bool` (the `push` pattern at `:62`, `:75`)                                                |
| `apps/ios/PortatoKit/Sources/PortatoKit/Remote/ControlChannel.swift:149`       | Add `"ui": 1` to the conversation request when `ping.ui == true`                                                            |

The phone sends `uiEvent`, `…/ui/input` and `…/ui/pass` only to a host with `ui: true`.

Changed after K3: the gateway runs in the main process, and the runtime in the Control Panel. The runtime answers
`GET /api/chat/ui` with `{available}` (`ChatService.uiAvailable()`, which loads the addon once). The remote manager
reads it through the host control port when the gateway starts (the path is allowed in `hostControlTimeoutMs`,
5 s), keeps the answer, and reads again on a ping while it is unknown. Until the answer comes, a ping has no `ui`.
Every paired device gets the field, not only phones. An old host takes `ui: 1` in a watch scope without an error
(its parser reads only `scope` and `conversationId`), so a new page on an old remote Mac gets plain events.

### 11.2 Decode and store (PortatoKit)

| File                                                            | Holds                                                                                                                                                                                                                                                             |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| new `Sources/PortatoKit/Model/UiWire.swift`                     | `UiNode`, `UiFenceMeta`, `UiLive`, `UiOp` decoded from `JSON` (`Model/JSON.swift`). An unknown `op` decodes to `.unknown` and is skipped                                                                                                                          |
| new `Sources/PortatoKit/Session/UiStore.swift`                  | `@MainActor @Observable final class UiStore`: `entries: [Int: UiEntryState]`, `reset(_ snapshot: JSON)`, `apply(_ ops: [JSON])`, the echo table                                                                                                                   |
| `Sources/PortatoKit/Session/ThreadStore.swift:58-96` `follow()` | After `reduce` accepts an event (`:63`): `sync` → `ui.reset(event.ui)`; `ops`/`runs` → `ui.apply(event.ui.array)`. An `ops` event whose `ops` is empty does not touch `state` and rows (treated like `agent-entries`, `:65-66`): `newest` moves, nothing rebuilds |
| `Sources/PortatoKit/Session/ThreadStore.swift:163-172` `send`   | New param `uiEvent: UiEvent? = nil`, added to the body                                                                                                                                                                                                            |
| `ThreadStore`                                                   | New `uiInput(_:)` and `uiPass(_:)`: `POST …/ui/input`, `POST …/ui/pass`                                                                                                                                                                                           |

`ThreadState` and `growth` (`Model/Activity.swift:166-176`) do not change. The UI lives in `UiStore`, beside the rows.

### 11.3 Views

```
 AssistantRow (Portato/Thread/MessageRows.swift:169-170)
   └─ MarkdownView(blocks:, ui: context.ui.fences(index))     (Portato/Markdown/MarkdownView.swift:28)
        case .code(language, text):
          aligned fence (10.2 rule; language lowercased: ui ↔ inline, ui-request ↔ pass)?
             yes → UiBlockView(fence:, act:)        no → CodeBlock(language:, text:)
```

The phone parser takes the first word of the info string as written (`Portato/Markdown/MarkdownParser.swift:90`).
The alignment lowercases it. A `{.ui}` info string gives an empty word on the phone, so that fence stays code there.

New folder `apps/ios/Portato/GenUI/`:

| File                | Views (look and motion: components doc, "Phone view" column)                                                 |
| ------------------- | ------------------------------------------------------------------------------------------------------------ |
| `UiBlockView.swift` | The block: status (10.3 table), stagger, height with `Motion.smooth`, part notices, "Fix", pass placeholder  |
| `UiLayout.swift`    | `Card`, `Stack` (`ViewThatFits`), `Columns`, `Tabs`/`Tab` (custom strip, `matchedGeometryEffect`)            |
| `UiDisplay.swift`   | `Heading`, `Text` (`MarkdownInline`), `Stat`, `KeyValue`, `Badge`, `Progress` (`Meter`), `Callout`, `Steps`  |
| `UiData.swift`      | `Table` (`ScrollView(.horizontal)` + `Grid`), `Chart` (Swift Charts, `Theme.series`), `Diff` (host segments) |
| `UiActions.swift`   | `Button` (`PortatoButtonStyle`), `Choice` (`ChoiceRow`), sent marks with `DrawnCheck`                        |
| `UiInputs.swift`    | `Slider`, `Toggle`, `Select` (`Menu`), `Segmented`, `Input`, `NumberField`                                   |
| `UiTone.swift`      | `UiTone` → `Tone` (`Design/Theme.swift:84-85`); `violet` is never used                                       |

| Node → view contract                       | Rule                                                                                                                                                               |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Identity                                   | `ForEach(node.kids, id: \.self)`: the node id is the SwiftUI identity                                                                                              |
| `Group`                                    | Its kids, laid out by the parent                                                                                                                                   |
| Unknown tag (an older phone, a newer host) | As `Group`                                                                                                                                                         |
| `Broken`                                   | The part notice                                                                                                                                                    |
| `text`                                     | Inline tags only; `Text`, `Callout` and `Step` through `MarkdownInline` (only `https`, `http`, `mailto` links)                                                     |
| Motion                                     | Add `Motion.press` (0.26 s, bounce 0) and `Motion.morph` (0.42 s, bounce 0) to `Portato/Design/Motion.swift:4-18`; every use goes through `Motion.pick(_:reduce:)` |

### 11.4 Copy and Share

`Portato/Thread/MessageRows.swift:174-176` use `text` for Copy, Select text and Share. They use
`UiSource.strip(text)` instead: a PortatoKit function that removes top-level `ui` and `ui-request` fences (4.1
rules) and joins the blank lines around them. A row with no UI fence keeps its text as it is.

### 11.5 Demo, debug screen, harness scene

| Item          | Where                                                                                                         | What                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ------------- | ------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fixtures      | new `apps/ios/PortatoKit/Sources/PortatoKit/Demo/Fixtures/ui-*.json`                                          | Event lists (`sync` with `ui`, then `ops` with `ui`) made by the real engine: `oxnode packages/dashboard/scripts/dev/ui-fixtures.ts`. Committed. No engine on the phone                                                                                                                                                                                                                                                                                                                                                    |
| Demo channel  | `Demo/DemoChannel.swift:65-82` (`stream`), `:289-324` (`send`)                                                | A demo thread whose answer streams a UI fence with the fixture `ui` ops. `ping` says `ui: true`                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Debug screen  | `Demo/Debug/DebugThreads.swift:42-51` (the `chat-code` pattern), `Demo/Debug/DebugScene.swift:12-17` (titles) | `-demoScreen chat-ui` (settled), `chat-ui-live` (streaming), `chat-ui-broken`                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| Harness scene | `packages/dashboard/__test__/fixtures/chat-scenarios/chat-harness.json:165` (Chat `prompts`)                  | New prompts `"match": "genui"` (an answer with two fences and a marker) and `"match": "genui-broken"`. Text steps as the others (`{ "text": …, "chunk": 9, "delayMs": 10 }`). The fake agent takes the first prompt whose `match` the text includes (`__test__/helpers/fake-agent.mjs:2975`), so `genui-broken` goes before `genui`, and both before the catch-all `"match": ""`. List the words in the comments of `scripts/dev-dashboard.ts` and `scripts/dev/harness-plugin.ts:97-139` and in `docs/ios-app.md:440-441` |

The UI pass needs a sidecar. The harness has none, so the `genui` scene's marker draws `failed` there unless the
harness gets a fake `/v1/messages` (out of scope; the gallery and the fixtures show the pass states).

Changed in K1: the crate keeps the engine's copies in `crates/mlx-genui/fixtures/ui-<name>.json` (`tokyo`, `genui`,
`broken`, `budget`, `widgets`, `edits`, `parts`). Each is `{v: 1, name, about, entry, steps, snapshot}`; a step is one
`UiDocs` call as the addon takes it (`call`, `args`) and what it returned (`result`); `snapshot` is `snapshot()` after
the last step. The text streams in 9-character chunks. The clock is fixed (`at: 1766300000000`), so a live addon differs
only in `store[].at`. `MLX_GENUI_BLESS=1 cargo test -p mlx-genui fixtures` writes them; the test fails when they drift.
The host script turns them into the event lists above (a `sync` with `snapshot` as `ui`, then one event per step with
`result.ops`, or `result.result.ops` for `sent`, as `ui`).

Changed in K5:

- 11.5: each iOS fixture is a first `sync` with the prompts and `ui: []`, one event per engine call, then a closing
  `sync` with the snapshot. The settled screen uses the closing `sync`; the streaming screen replays the middle
  events. The fixture syncs leave out `conversation` and `live`. No engine recording has a `broken` or `failed`
  fence, so `chat-ui-broken` builds them by hand.
- 11.1: `HostClient.openControl` now waits for the ping (5 s limit) before the conversation readers open, because they
  ask for views by what the ping says. The ping starts before the WebSocket dial, so it is usually done first. The
  demo has no ping and always asks for views.
- 11.2: `UiStore` watches one box per entry, so one answer that redraws does not redraw the others. `entries` stays
  as S4 has it; `UiRow` and `row(_:)` are new.
- 11.3: the NoticeLine is the existing `ProblemLine`. A broken inline block says "This view could not be drawn."
  beside Fix. "Try again" on a failed pass shows only when the fence has a key.
- Changed in review 1, 11.4: More → Copy last answer strips the view source too, and `UiSource.strip` reads CRLF
  line ends (it splits on LF bytes and drops a trailing CR, as `MarkdownParser` does).
- Changed in review 1, 11.3: the phone fixes Slider and NumberField values with the engine's rule (`fix_value` in
  `catalog.rs`), in PortatoKit `UiRange`. Review 2 changed the rule (4.5 notes, 5.4).
- Changed in review 2, both clients:
  - 10.2 and 11.4: alignment counts only code blocks whose opener starts at column 0; a block with no matching fence
    takes none and skips only itself. The phone carries the opener's indent from `MarkdownParser` to `align`.
    Known limit on the page: markstream gives no opener position, so an indented top-level block with the same
    first 32 characters as a later fence takes that fence.
  - 12.3 and 12.4: Button, Option and Fix wait until every input of their fence has an answer, the one in flight
    included (page `UiEcho.action`, phone `ThreadStore.sendUi`). After a refused input nothing is sent and the
    rollback shows. Else the event goes with the fence's current key and the node's current `send` text.
  - 11.3: a NumberField with no `min` steps from 0 (the page passes `-Infinity` to Arc). On Arc's slider and number
    field a value at or past the max is the max. A phone Input that loses focus takes the store's value. Under
    Reduce Motion the phone's Tabs and Segmented indicator moves at once (no `matchedGeometryEffect`).
  - 11.1: after each refresh ping the phone re-reads `ui`; when it changed, each conversation re-subscribes and
    takes a fresh `sync`, queue edits kept. The gateway leaves `ui` out of pings until its first `/api/chat/ui`
    read answers, so a phone that connected just after the Mac app started got no views. Accepted: a change while a
    subscribe waits for its answer waits for the next reconnect.
  - Copy conversation as Markdown on the page strips the view source too; `/export-for-debug` keeps the raw text.
- Changed in review 3, both clients:
  - 12.3: a Button, Option or Fix press runs only when its fence has no input waiting, none being posted, and no echo
    the host has not confirmed; it then reads the key and `send` text from the confirming tree. An echo no tree
    confirms ends after the 5 s echo life; the press then goes with the tree at that moment, or is dropped when an
    input was refused or the fence is gone (the page now follows the phone's `settle` rule).
  - 12.3 (page): a press is sent, queued or refused as Enter would be (`pressRoute`): refused while an answer is
    stopping or this window is starting one, with the problem line "The answer is starting or stopping. Try again
    in a moment." (`genui.notNow`).
  - 4.1 and 10.2 (phone): the Markdown parser opens and closes fences by the host rules (0-3 spaces, the same mark,
    at least as many marks, then only spaces or tabs). A 4-space opener or closer is indented code.
  - 11.3 (phone): Columns turns a missing or infinite width proposal into a finite width before any Int math (a row
    Stack that held Columns crashed the app); with no width it takes one column, and when a row asks how far it can
    grow it takes all columns side by side. Select and Segmented pick nothing when the host value is not an option
    (no value picks the first option), as the page does. Chart points are keyed by position and series number;
    labels and names are for display only. Table sorting under Reduce Motion has no position animation.
  - Accepted (page): Arc's slider and number field count decimals from the number's string, so a step printed in
    exponent form (1e-7) rounds to whole numbers.
- Changed in review 4, both clients:
  - 12.3: at release, a held press is sent only if the tree that confirms its inputs still allows it. A Button or
    Option needs a settled fence, a node reached from the roots through no hidden node, no `disabled: true`, and a
    non-empty `send`. Fix needs an inline fence that is still `broken` or `failed`. Otherwise the press is dropped,
    as when the fence is gone. The words sent are the node's `send` in that tree, never the words it had at the
    press. A press that needs no hold goes through the same check. The engine sets `disabled` itself (a `send` that
    starts with `/`, a control with no `bind`, a Select or Segmented with no options). The page (`UiEcho`) and the
    phone (`UiFenceState.allows`) use the same rule.
  - 10.2 (phone): a code block is a `ui` or `ui-request` fence by the host's fence word on the whole info string, so
    `{.ui}`, `ui,x`, `ui:x` and `ui;x` are views, `uix` is not, and each takes its own fence.
  - Accepted (page): slider bounds such as -1e308 and 1e308 make the span infinite; two different buttons pressed
    inside one echo wait release at once.
- Accepted in review 1: a full resync draws pending phone echoes even when the snapshot already holds a newer value
  from another device. It needs a second device to change the same control within 5 s of the phone and a resync in
  that same window.
- 17.4: the PortatoKit tests run in the `PortatoKit-Package` scheme (the package has two library products), not
  `PortatoKit`. `docs/ios-app.md` says so.

## 12. Phase 3: state and events

### 12.1 Flow

```
 client                                   host                                   other clients
 ──────                                   ────                                   ─────────────
 drag Slider ─ local echo (at once)
     └─ POST …/ui/input {entry, ordinal, key, name, value, client, n}
                                          UiDocs.input → clamp, set, re-evaluate
                                          dirty nodes (names bit set) → ops
                                          ui-only ops event ───────────────────► values roll in
     ◄──── same event: live.echo[client] ≥ n → drop the echo
                                          store write (debounced 500 ms)
 press Button
     └─ POST …/prompt {text: send, whenBusy: 'queue', uiEvent}
                                          UiDocs.sent → sent mark + note
                                          live op ─────────────────────────────► sent mark
                                          turn with hidden note (or queued with it)
```

### 12.2 The ui-state store

`ui-state/<conversation id>.json`, mode 0600, beside `gmail-drafts/` (`packages/dashboard/src/chat/paths.ts:85`,
`:134`: add `uiState`). It copies the rules of `chat/gmail-account/drafts.ts:1-34` where they fit.

```ts
export interface UiStoredFile {
  v: 1;
  fences: { [key: string]: UiStoredFence };
}
export interface UiStoredFence {
  /** `<entry>:<ordinal>:<hash>` (section 2). */
  key: string;
  values?: { [name: string]: UiValue };
  /** Node ids of the Buttons and Options that sent. */
  sent?: string[];
  /** Pass fences: the pass result (section 14). */
  pass?: { text: string; status: 'settled' | 'failed'; rounds: number; model: string; at: number };
  /** Last change, ms since the epoch. */
  at: number;
}
```

| Rule      | Value                                                                                                                                                                                                                                               |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Write     | `writeFileAtomic` (`chat/paths.ts:237`), 500 ms after the last change, and at once when the feed closes                                                                                                                                             |
| Read      | Only a missing file reads as empty. A file that does not read whole (not a file, past 4 MiB, bad JSON, a bad record) turns stored state off for the conversation: fences use their `State` values, nothing writes over the file, the host logs once |
| Size      | At most 1,000 fences and 2 MiB of text. Past it, the record with the oldest `at` goes. View state is not a record of something sent, so dropping old state is safe (unlike drafts)                                                                  |
| Rewind    | Records with `entry >=` the rewind point go (`chat/service.ts:2308`)                                                                                                                                                                                |
| Fork      | The new conversation gets a copy of the records with `entry <` the fork point (`chat/service.ts:2382`). Forks do not share one file: their values differ after the fork                                                                             |
| Delete    | The file goes with the conversation (`chat/service.ts:3583`)                                                                                                                                                                                        |
| Stale key | A record whose key matches no fence is kept until the size rule removes it. The hash makes a new answer at the same index start clean                                                                                                               |

Changed in K1: an engine record carries only `key`, `values`, `sent` and `at`. The pass runner writes `pass`. The
host merges a record into the stored one field by field, so an engine record never clears `pass`. `cut(from)` also
forgets stored records with `entry >= from` in the engine.

### 12.3 `POST /api/chat/conversations/:id/ui/input`

```ts
interface UiInput {
  entry: number;
  ordinal: number;
  key: string;
  /** A state name that at least one control of the fence binds. */
  name: string;
  value: UiValue;
  /** A random id per page store or phone UiStore, at most 64 characters. */
  client: string;
  /** Rises by one per input of this client. */
  n: number;
}
```

| Case                                                     | Reply                                         |
| -------------------------------------------------------- | --------------------------------------------- |
| Applied                                                  | 202 `{}`; the ops go out as one ui-only event |
| The key is not the fence's key now                       | 409 `ui-stale`                                |
| The fence is not settled                                 | 409 `ui-not-ready`                            |
| No control binds `name`, or the value has the wrong type | 400                                           |

- The engine clamps and snaps the value by the first control that binds the name (5.4). It never trusts a client
  value beyond that.
- A client sends at most one input per animation frame while a control moves, and the last value on release.
- Two clients on one control: the host applies inputs in arrival order; the last one wins. Each client keeps its echo
  until `live.echo[client]` reaches its `n`.

Changed in K1:

- `echo` keeps the 8 clients that sent last. An input whose `n` is not above its client's last applied `n` is
  skipped: no ops, not refused.
- `refused: 'bad-input'` (the 400) also covers an empty `client` or one over 64 UTF-16 units, and an `n` that is
  negative or not a number. A marker fence takes inputs only once its pass is `settled` and no repair round runs;
  before that it is `ui-not-ready`. An unknown entry is `ui-stale`.

### 12.4 Events that start a turn

```ts
interface UiEvent {
  entry: number;
  ordinal: number;
  key: string;
  /** The Button or Option node id; "" for Fix. */
  node: string;
  kind: 'send' | 'fix';
}
```

| Step      | Rule                                                                                                                                                                                  |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Text      | The client sends the node's resolved `send` text (5.2) as the prompt `text`, with `whenBusy: 'queue'` when busy                                                                       |
| Check     | `UiDocs.sent(event)`: the key must match and the node must be a `Button` or `Option` of that fence. Else `stale: true`: no mark, no note, the text still goes                         |
| Sent mark | Added to `live.sent` and stored. Clients get it in a `live` op                                                                                                                        |
| Note      | Only when the fence has values. Text below                                                                                                                                            |
| Fallback  | When the agent takes no embedded resources (`running.embeddedContext !== true`, `chat/agent/agent-host.ts:5204`), the note's last two lines go at the end of the visible text instead |

The hidden note (one `resource` block, after the files, before a model note):

```
Portato ui event 1
The person pressed "Book" in block 1 of your answer.
The values of that block now: {"nights": 4}
```

### 12.5 Fix

Fix appears on a `broken` inline fence. It is a turn:

- Visible text: `Fix the broken view in your last answer.`
- Hidden note:

````
Portato ui event 1
Block 2 of your answer did not draw. Its errors:
- line 3, column 14, syntax: expected ">" to end the start tag
Write that block again, fixed, as one new ```ui fence. Say nothing about the error.
````

- Fallback: the error lines go in the visible text.
- A pass fence has no Fix turn. Its "Try again" re-runs the pass (`POST …/ui/pass`, no turn).

### 12.6 Sent marks on the clients

| Moment                                   | Look (components doc)                                              |
| ---------------------------------------- | ------------------------------------------------------------------ |
| The `live` op with a new sent id arrives | `DrawnCheck` beside the label for 1.2 s                            |
| A `Choice` with a sent `Option`          | That option keeps the selected look; the others are at 0.6 opacity |
| After a reload                           | The same selected look, no check animation                         |
| A sent `Button`                          | It stays live and can send again                                   |

### 12.7 Rules that keep it safe to re-run

- The tree is a pure function of the entry text and the stored values. A rebuild gives the same nodes.
- The host never rewrites an earlier turn. Values reach the model only in a new prompt's note, when the person sends.
- The engine evaluates only the closed grammar of 4.3. No value from a client is ever parsed as an expression.

## 13. Phase 4: out

Phase 4 (`<Logic>`, model-written JS) is not built. Phase 3 covers state, bindings and the closed expression grammar
of 4.3, evaluated in Rust. See "Later" in section 19.

## 14. The UI pass

### 14.1 Why both forms

| Form                               | Good for                                                                            | Cost                                                                              |
| ---------------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| Inline ` ```ui ` fence             | Small views: a stat row, a short table, two buttons. Draws while the answer streams | The main model must know the catalog (prompt section, 15.1)                       |
| ` ```ui-request ` marker + UI pass | Larger views: a dashboard of the answer's data, a form with state                   | A second model call after the turn. The view comes a few seconds after the answer |

Both ship. The main prompt says when to use which (15.1).

### 14.2 The marker

````
```ui-request
{intent: "compare the 3 cameras by price, weight and battery", data: {cameras: [
  {name: "A1", price: 499, weightG: 320, batteryShots: 410},
  {name: "B2", price: 649, weightG: 290, batteryShots: 520}]}}
```
````

- The body is one constant object of the 4.3 grammar (JSON is valid; unquoted keys are too). At most 16 KiB.
- `intent` (string, required): what the view should show. `data` (any, optional): the facts. The pass may use only
  `data` and the answer text.
- A body that does not parse: the fence is `failed` with error `syntax`, and no pass runs.

### 14.3 When the pass runs

```
 marker fence settles ──► UiResult.asks ──► host queues {conversation, entry, ordinal, key}
 turn of that conversation ends (startTurn `done`) ──► the runner starts the queued asks, one at a time
 a new turn starts in that conversation ──► the running pass is aborted (request closed) and goes back to the queue
 the app opens an old conversation ──► a settled marker with no stored result shows `failed` with "Try again"
                                       (only the newest assistant entry gets a pass on its own)
```

Why after the turn: the default chat model is `qwen4_exp` with a DFlash2 draft (`packages/lm/src/family-data.ts:233-240`,
`packages/lm/src/draft-companion.ts:40-44`; which file makes it the default was not opened (unverified)). `qwen4_exp`
sessions may overlap in general (`docs/concurrent-inference.md:17-20`), but MoE DFlash2 turns stay exclusive (`:31-34`). A pass sent during the turn would wait in the
same FIFO lane and then hold the next turn back. After the turn, the lane is free.

What the person sees:

| Time                                     | Marker slot                                                                |
| ---------------------------------------- | -------------------------------------------------------------------------- |
| The marker streams                       | The placeholder (reserved height, shimmer "Building the view")             |
| The turn runs on                         | The placeholder (`waiting`)                                                |
| The pass streams                         | The placeholder until the first root, then a crossfade to the growing tree |
| Done                                     | The tree (`settled`)                                                       |
| 2 repairs failed, or the sidecar refused | "The view could not be built", "Try again", "Show source" (`failed`)       |

### 14.4 The call

| Item         | Value                                                                                                                                                                                                                                                                                  |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Endpoint     | The sidecar `POST /v1/messages`, loopback only, token in `x-api-key`, URL from `engineUrl` (`chat/agent/select-model.ts:1-10`, `:55`)                                                                                                                                                  |
| Reader       | New, in `chat/ui/pass.ts`: `node:http` with `stream: true`. A line reader (no regex) for `event:` and `data:` lines. It keeps `text_delta` text of `content_block_delta` events. `createMessage` (`select-model.ts:199-229`) does not stream, so it is not reused                      |
| Body         | `{ model, max_tokens: 4096, stream: true, thinking: { type: 'disabled' }, system: UI_PASS_PROMPT, messages }`                                                                                                                                                                          |
| `model`      | The conversation's current model, so no other model loads                                                                                                                                                                                                                              |
| `messages`   | One user message: the `intent`, the `data` as JSON, and up to 4,000 characters of the answer text before the marker                                                                                                                                                                    |
| Thinking     | `disabled` maps to `reasoningEffort: 'none'` (`packages/server/src/mappers/anthropic-request.ts:766-770`)                                                                                                                                                                              |
| Prefix reuse | Paged models get a fresh session per request (`packages/server/src/endpoints/messages.ts:1869-1872`) and share the system blocks by refcount (`packages/server/src/session-registry.ts:1064-1070`). So the fixed `UI_PASS_PROMPT` prefill is paid once per model load. No `cache_salt` |
| Feed         | Every 33 ms: `UiDocs.pass(entry, ordinal, key, textSoFar, false)`; at the end, `done: true`, and `last: true` when no repair round is left. The ops go out as ui-only events                                                                                                           |
| Busy         | 409, 429 or 503 (the `busy` cases of `select-model.ts:199-229`): retry after 2 s, at most 3 times, then `failed`                                                                                                                                                                       |
| Time limit   | 120 s per round                                                                                                                                                                                                                                                                        |

### 14.5 Repair rounds

```
 round 0 done ──► status settled, no error of code syntax/required/name ──► store {text, status: settled}
              └─► else, rounds < 2 ──► messages += [assistant: <the text>, user: REPAIR(errors)] ──► round + 1
              └─► else, a part of it draws ──► settled with its errors: a view with one broken part is better than none
              └─► else ──► store {text, status: failed} ──► passFailed()
```

REPAIR text: `Your ui block had these errors:\n<one line per error>\nWrite the whole block again, fixed. Only the
fence.` While a repair runs, the clients keep the last tree (no flash back to the placeholder).

Changed in K1:

- A marker is `waiting` while it streams and until its pass starts.
- A pass round that ends (`done`) with an error of code `syntax`, `required` or `name`, or with no root, stays `streaming`:
  the host repairs (14.5) or calls `passFailed`. It is `settled` only with no such error and at least one root. The
  text of the last round (`last` of `UiDocs.pass`) is also `settled` when a part other than a `Group` or a `Broken`
  draws.
- A later round over a tree that has roots (a repair, "Try again") draws nothing until `done`: the clients keep the
  last tree and meta (status `streaming`). At `done` the new tree replaces it by id.
- Pass text with no ` ```ui ` fence: the engine reads the first fence of any word, else the whole text.
- A stored `failed` pass keeps its tree, if it has one, in the engine with status `failed`. The clients draw
  `failed` as the notice of 10.3 (Try again, Show source), not the tree.

### 14.6 Storage and merge

- The result is app-owned. It never enters the agent's history. The next turn of the model sees only its marker.
- `UiStoredFence.pass` holds `text`, `status`, `rounds`, `model` and `at` under the marker's fence key (12.2).
- `new UiDocs(stored)` reads pass texts. When a marker fence settles and its key has a stored pass, the engine parses
  the stored text as the fence's tree at once. So a reload, a new page and the phone all get the tree in the `sync`
  snapshot. No new pass runs.
- A pass fence's tree has its own state (phase 3), stored under the same key.
- Old phones draw the marker as a code block (rule 5).

### 14.7 Routes

`POST /api/chat/conversations/:id/ui/pass` with `{ entry, ordinal, key }`: queue a pass for a `failed` or never-run
marker. 202 when queued; 409 `ui-stale` for a wrong key; 409 `ui-busy` when that marker already runs.

Changed in K3:

- One pass runs at a time across the app, first in first out. A conversation that is busy or rewinding is skipped.
  A new turn stops the pass and puts it back at the front of the queue.
- Changed in review 1: a pass stores and marks a result, a failure included, only if its fence still has the same key
  now. A rewind that cut the fence while the pass ran leaves nothing on disk.
- Changed in review 2: on a failure the runner first gives the engine the stored text (`pass(ref, text, false)`),
  then `passFailed`, which finishes the open round with that text; the live failed view is the one a reload draws.
  `…/ui/pass` on a marker that already drew (`settled`) gives 409 `ui-stale`. Pass text with no column-0 `ui` fence
  reads the first fence of any language (indent 0-3, after any prose), else the whole text.
- Changed in review 3: a fork's end wakes the pass runner (a rewind's end already did), and Try again on a marker
  that is already queued wakes the runner.
- Every pass failure is stored as `failed`, so it does not run again by itself: no engine, busy 3 times, a timeout,
  a 200 that is not a stream (no repair round for it), and repairs used up. Try again (`…/ui/pass`) runs it again.
- When a marker settles: a stored result draws again; a marker of the newest answer is queued; an older one is
  marked `failed` ("not run") with no store write.
- Route answers: `…/ui/input` gives 202 `{}`, or 409 `ui-stale` (also when views are off), 409 `ui-not-ready`,
  400 `bad-input`. `…/ui/pass` gives 202 `{}`, or 409 `ui-stale`, 409 `ui-busy` (that marker runs now).
  `…/prompt` gives 400 for a bad `uiEvent` shape and no error for a stale key.
- An Option or Button in a fence with no `<State>` gets no note, only the sent mark. Fix always carries a note.

A pass is work for the user, and no list of turns shows it. So the runner says which conversation it works on
(`workingOn`) and calls `onWork` when a pass begins and when one ends and none follows. The background runs of Personal
wait for that, or give way as they do for a turn ([personal-agent.md](personal-agent.md), "Jobs").

## 15. Prompts (H)

### 15.1 Where the texts go

| Text                                                                 | Where                                                                                                                                                                                           | Size (estimate: characters / 3.5; no tokenizer run) |
| -------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `UI_CATALOG`                                                         | `chat/ui/prompt.ts`; shared by both prompts                                                                                                                                                     | about 1,550 tokens (5,424 characters)               |
| `UI_CHAT_PROMPT` = `UI_CATALOG` + "When to draw a view" + 3 examples | Pushed inline into the Chat system prompt: `chat/agent/profiles.ts:586`, after `chatPrompt(…)` and before the browser, Gmail and sign-in rules (`:587-589`); joined into `promptBody` at `:607` | about 2,300 tokens                                  |
| `UI_PASS_PROMPT` = `UI_CATALOG` + "Your job" + 3 examples            | The `system` of the UI pass (14.4)                                                                                                                                                              | about 2,500 tokens                                  |

- Inline, not a skill: the Chat guard needs exactly 2 tools and 1 skill (`chat/agent/profiles.ts:15`, `:39`;
  checked in `chat/agent/guard.ts:80-81`). A new skill would fail the guard.
- `CHAT_PROMPT_HEAD` says "Use Markdown." (`chat/agent/profiles.ts:73-78`). No change: a UI fence is Markdown.
- `select-model.ts:1-10` lists every app call to the engine. Add the UI pass to that list.
- The Chat system prompt grows by about 2,300 tokens, under the brief's 3K. The rest is room for what the eval (15.5)
  shows is missing. The prefix cache holds it, so a warm turn pays it once.

### 15.2 `UI_CATALOG`

````text
# Views in your answer

You can add a small view to your answer. The app draws it. Write the view in a fenced block with the word ui:

```ui
<Card title="Tokyo this week">
  <Stat label="High" value={14} unit="°C"/>
</Card>
```

The view language is a small part of JSX. Only the tags below exist.

## Rules
- Tags work only in the block. After it you write plain Markdown.
- A tag name starts with a capital letter. A tag ends with "/>" or has its closing tag.
- An attribute value is a "string" or an {expression}.
- Expressions use numbers, strings, true, false, null, [arrays], {objects} and the names of your State.
- Operators: + - * / % ** === !== < <= > >= && || ! and a ? b : c. Read parts with a.b and a[0].
- Functions: round(x, digits), floor(x), ceil(x), abs(x), sqrt(x), pow(x, y), min(a, b, ...), max(a, b, ...),
  format(x, kind, arg), days(a, b), addDays(a, n), minutes(a, b), addMinutes(a, n).
- format kinds: "number" (arg: digits), "percent" (0.25 shows 25%), "currency" (arg: "USD", "EUR", "GBP", "JPY",
  "CNY"), "bytes", "duration" (x in seconds), "date" ("Jan 5, 2027"), "weekday" ("Tue").
- A date is a string like "2027-01-05". days("2027-01-05", "2027-01-08") is 3. addDays("2027-01-05", 7) is
  "2027-01-12".
- A time is a string like "09:30". minutes("23:00", "07:00") is 480. addMinutes("07:00", -480) is "23:00".
- There are no other functions. No arrow functions, no map, no loops, no HTML tags, no style, no className.
- No tag loads a URL. There are no images.
- Text between tags is shown. Text, Callout, Step and Event text may use **bold**, *italic*, `code` and
  [links](https://…).
- Tones: neutral, info, success, warning, danger. Use a tone only for a state: good, bad, a note. Never name a color.
- Never write tool-call tags such as <tool_call> inside a view.

## Tags

Layout
- <Card title="…" subtitle="…" tone="…">parts</Card>  A titled group.
- <Stack direction="column" gap="m" align="start">parts</Stack>  direction: column or row. gap: s, m or l.
- <Columns>parts</Columns>  Each child is one column. Use 2 to 4 children.
- <Tabs><Tab label="…">parts</Tab> …</Tabs>  A Tab for one day can take date="2027-01-05": the view opens on today.
- <Details label="What is included">parts</Details>  Closed until the person opens it. For what few people need.

Text and numbers
- <Heading>A short title</Heading>
- <Text muted>A paragraph.</Text>  muted makes it quieter.
- <Stat label="High" value={14} unit="°C" delta="+2" tone="success" trend={[9, 12, 14]}/>  tone colors the delta.
  trend is optional: the last values, as a small line.
- <KeyValue><Item label="CPU">M5 Max</Item> …</KeyValue>
- <Badge tone="success">Open</Badge>
- <Progress value={40} max={100} label="Disk"/>
- <Rings title="Today"><Ring label="Steps" value={8200} max={10000} unit="steps"/> …</Rings>
  1 to 4 goals, each with its max.
- <Rating value={4.3} label="Reviews"/>  Stars out of 5.
- <Callout tone="warning" title="Before you start">Text.</Callout>
  A tip or a warning about the view goes in the block, as its last part. Never write a Callout after the block.

Data
- <Table columns={["City", {label: "High", unit: "°C"}]}>
    <Row cells={["Tokyo", 14]}/>
  </Table>
  One Row per line. Cells are strings, numbers or null. Numbers stay numbers: 14, not "14". A Row can take a tone.
- <Chart kind="bar" labels={["Mon", "Tue"]} series={[{name: "Rain", values: [3, 0]}]} unit="mm" title="…"/>
  kind: bar, line or area. At most 8 series. Add stacked for stacked bars. Three more kinds:
  share: parts of one whole, 1 series, 2 to 12 labels. funnel: stages that get smaller, 1 series, 2 to 8 labels.
  radar: 1 to 3 options (series) over 3 to 8 scores (labels).
- <Flow links={[["Salary", "Rent", 1500], ["Salary", "Food", 600]]} unit="$" title="…"/>
  Where an amount goes: from, to, amount. Links can follow each other, never in a circle.
- <Timeline><Event time="09:00" end="10:30" title="Land" by="flight" tone="info">Detail.</Event> …</Timeline>
  What happens when: a day, a trip, a history. time is any short text; end and by are optional. A Callout or a list
  can stand in an Event, after its detail.
- <Steps><Step title="Install" status="done">Detail.</Step> …</Steps>  Things to do in order.
  status: done, current or todo.
- <Diff before="old text" after="new text"/>
- <CodeSteps language="ts" file="cart.ts"><CodeStep title="Add the tax" note="Why.">code</CodeStep> …</CodeSteps>
  Code that changes in 2 to 6 steps; the words move from one step to the next. Each CodeStep holds the whole code of
  that step, not only the new lines. Write the code as it is: => and <, never &gt; or &lt;, and no quotes around it.

Travel
- <Cover title="Kyoto" subtitle="Jan 5 to 8, 2 people" tone="info"/>  The head of a trip page.
- <Route title="The walk"><Stop name="Nijo Castle" at={[35.0142, 135.7481]} time="09:00">Tip.</Stop>
    <Stop name="Nishiki Market" at={[35.0050, 135.7649]} by="walk" leg="20 min">Tip.</Stop></Route>
  A sketch map with 2 to 24 stops in the order of the trip. at is [latitude, longitude], as well as you know it. by and
  leg say how one comes to this stop from the last one. by: walk, bike, car, taxi, bus, train, metro, tram, cablecar,
  ship or flight. For a loop, end with the first name again. Each Stop holds its facts and has a button that opens a
  map app: write no map links. A lake or a park goes into the tag of the Route, never into a Stop:
  <Route areas={[{kind: "water", name: "Lake", shape: [[35.01, 135.76], [35.02, 135.77], [35.01, 135.78]]}]}><Stop name="Pier"/></Route>
  shape: 3 to 40 points around it. kind: water or park.
- <MapLink place="Nijo Castle, Kyoto"/>  The same button for one place.
- <Ticket kind="hotel" title="Hotel Gion" code="HK-20417" time="Jan 5"><Item label="Room">Twin</Item></Ticket>
  A booking. kind: flight, train, bus, ship, car, hotel, event, food or pass. Only codes that the person gave you. The
  code shows by itself: no Item for it.
- <Forecast title="Kyoto" unit="°C"><Day label="Mon" sky="rain" low={2} high={8} rain={60}/> …</Forecast>
  sky: sun, partly, cloud, fog, rain, storm, snow or wind.

Actions
- <Button send="Book 3 nights" tone="info">Book</Button>  It sends the send text as the person's message.
  tone: neutral, info (the main action) or danger.
- <Choice prompt="Which one?"><Option send="I pick the A1" detail="$499">A1</Option> …</Choice>
  The person picks one option, and it sends.
- A send text never starts with "/".

State and inputs
- <State nights={3} plan="pro"/>  Names and their first values. First values are constants.
- <Slider bind="nights" min={1} max={14} step={1} label="Nights" unit="nights"/>
- <Toggle bind="breakfast" label="Breakfast"/>
- <Check bind="milk" label="Milk"/>  For a list to check off: one Check for each thing.
- <Select bind="plan" options={["basic", "pro"]} label="Plan"/>
- <Segmented bind="range" options={[{label: "Day", value: "d"}, {label: "Week", value: "w"}]}/>
- <Input bind="name" label="Name" placeholder="Your name"/>
- <NumberField bind="seats" min={1} max={9} step={1} label="Seats" unit="seats"/>
- <DateField bind="start" label="First day" min="2027-01-05"/>  The value is a date, or "" until the person picks one.
- <TimeField bind="wake" label="Wake up" step={15}/>  The value is a time like "09:30", or "".
- <Rating bind="stars" label="Your rating"/>  With bind the person picks the stars.
- Only the names in State and in bind exist.
- Use a name in any expression: {nights * 120}. Use it in text: Total {format(nights * 120, "currency", "USD")}.
- when={expression} on any tag hides the tag while the expression is false.
- When the person presses a Button or picks an Option, the current values go to you with the message.
- key="…" on a repeated tag keeps it stable.
````

### 15.3 `UI_CHAT_PROMPT` (after `UI_CATALOG`)

````text
## When to draw a view
- Draw a view when it helps more than text: numbers to compare, a table, a trend, steps, a timeline, a choice for the
  person, or a value the person can change.
- Do not draw a view for a short answer, a story, an opinion or code. Code goes in a normal code block. Only when the
  person asks how short code changes step by step (a refactor, a lesson), write a ```ui block with CodeSteps in it.
- Keep an inline view small: one Card, at most about 40 lines. Write one or two sentences first, then the view.
- Put the facts in the view. Do not repeat every number of the view in the text.
- Two or more things with the same facts go in a Table view, not in a Markdown table or a list.
- To help the person choose, ask one question as a Choice, not a list of questions in text.
- For a large view (a dashboard, a form with many inputs, more than 20 rows), write a request instead. The app
  builds that view after your answer:

```ui-request
{intent: "what the view shows, in one line", data: {the facts the view needs}}
```

- Put every fact the view needs in data. Write the request once, at the end of the answer.
- Never write a ui block and a ui-request for the same facts.
- If the person writes "Fix the broken view in your last answer.", write only the fixed ui block.

## Examples

The person asks: "Compare the weather in Tokyo and Osaka tomorrow."

Tomorrow is mild in both cities. Osaka is a little warmer and has more rain.

```ui
<Card title="Tomorrow">
  <Columns>
    <Stat label="Tokyo" value={14} unit="°C"/>
    <Stat label="Osaka" value={16} unit="°C" delta="+2" tone="info"/>
  </Columns>
  <Table columns={["City", {label: "Low", unit: "°C"}, {label: "Rain", unit: "%"}]}>
    <Row cells={["Tokyo", 6, 10]}/>
    <Row cells={["Osaka", 8, 40]}/>
  </Table>
</Card>
```

The person asks: "I want a laptop for travel. Help me choose."

Here are three good kinds. Pick the one that fits you.

```ui
<Choice prompt="What matters most?">
  <Option send="Weight matters most. Show light laptops." detail="Under 1.2 kg">Light</Option>
  <Option send="Battery matters most. Show laptops with a long battery." detail="15 hours or more">Battery</Option>
  <Option send="Price matters most. Show laptops under $800." detail="Under $800">Price</Option>
</Choice>
```

The person asks: "How much is a hotel in Kyoto at $120 a night?"

The cost depends on the nights. Move the slider.

```ui
<State nights={3}/>
<Card title="Kyoto hotel">
  <Slider bind="nights" min={1} max={14} label="Nights"/>
  <Stat label="Total" value={format(nights * 120, "currency", "USD")}/>
  <Button tone="info" send={"Find a Kyoto hotel for " + nights + " nights."}>Find hotels</Button>
</Card>
```
````

### 15.4 `UI_PASS_PROMPT` (after `UI_CATALOG`)

````text
## Your job
You build one view for an answer that the person already read. You get the view's intent, its data and the end of
the answer.
- Write only one ```ui fenced block. No text before it or after it.
- Use only the facts in the data and the answer. Never invent a number or a name.
- The view cannot read the data by its names. Write each value, or put it in State.
- Start with one Card. Its title says what the view shows.
- Use Columns of 2 to 4 Stat for the most important numbers.
- Use a Table for rows of facts. Use a Chart for a trend of 4 or more points. Use Steps for an order and a Timeline
  for times.
- Use State and inputs only when the person can change a value and see a result: a budget, a count, a plan.
- Use a Choice when the answer ends with a question that has 2 to 6 clear answers.
- At most 120 lines.
- If you get a list of errors, write the whole block again, fixed.

## Examples

Request: {intent: "compare the cameras by price, weight and battery", data: {cameras: [{name: "A1", price: 499,
weightG: 320, shots: 410}, {name: "B2", price: 649, weightG: 290, shots: 520}, {name: "C3", price: 799, weightG: 350,
shots: 610}]}}

```ui
<Card title="Three small cameras">
  <Table columns={["Camera", {label: "Price", unit: "$"}, {label: "Weight", unit: "g"}, "Shots per charge"]}>
    <Row cells={["A1", 499, 320, 410]}/>
    <Row cells={["B2", 649, 290, 520]}/>
    <Row cells={["C3", 799, 350, 610]}/>
  </Table>
  <Chart kind="bar" title="Shots per charge" labels={["A1", "B2", "C3"]} series={[{name: "Shots", values: [410, 520, 610]}]}/>
  <Choice prompt="Which one do you want to know more about?">
    <Option send="Tell me more about the A1.">A1</Option>
    <Option send="Tell me more about the B2.">B2</Option>
    <Option send="Tell me more about the C3.">C3</Option>
  </Choice>
</Card>
```

Request: {intent: "a monthly budget the person can adjust", data: {income: 4200, rent: 1500, food: 600}}

```ui
<State income={4200} rent={1500} food={600} save={10}/>
<Card title="Monthly budget">
  <Columns>
    <Stat label="Left" value={format(income - rent - food - income * save / 100, "currency", "USD")}
          tone={income - rent - food - income * save / 100 < 0 ? "danger" : "success"}/>
    <Stat label="Saved" value={format(income * save / 100, "currency", "USD")}/>
  </Columns>
  <NumberField bind="rent" min={0} max={10000} step={50} label="Rent"/>
  <NumberField bind="food" min={0} max={5000} step={25} label="Food"/>
  <Slider bind="save" min={0} max={50} label="Save" unit="%"/>
  <Callout tone="warning" title="Over budget" when={income - rent - food - income * save / 100 < 0}>
    Lower the rent, the food or the savings.
  </Callout>
  <Button send={"Help me plan a budget with rent " + rent + ", food " + food + " and " + save + "% saved."}>Plan it with me</Button>
</Card>
```

Request: {intent: "the setup steps and where the person is", data: {steps: ["Install", "Sign in", "Pair the
phone", "Try a prompt"], done: 2, disk: {used: 41, total: 100}}}

```ui
<Card title="Setup">
  <Progress value={2} max={4} label="2 of 4 steps"/>
  <Steps>
    <Step title="Install" status="done"/>
    <Step title="Sign in" status="done"/>
    <Step title="Pair the phone" status="current">Open Settings, then Remote access.</Step>
    <Step title="Try a prompt" status="todo"/>
  </Steps>
  <KeyValue>
    <Item label="Disk used">41 of 100 GB</Item>
  </KeyValue>
</Card>
```
````

### 15.5 Eval before the prompts are final

The texts above are the first version. Before the PR is ready, run a short eval on the default model with thinking on
and off: 30 prompts from the harness corpus style (10 should draw, 10 should not, 10 should use a marker). Count
fences that settle with no error, fences that should not exist, and markers whose pass settles. No number gate is set
here; the owner reads the counts.

## 16. Build, CI and packaging (I)

### 16.1 What needs no edit

| Item                                     | Why                                                                                                                                                                                                                                                           |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Cargo.toml` members                     | `members = ["crates/*"]` (`Cargo.toml:1-3`)                                                                                                                                                                                                                   |
| `[workspace.dependencies]`               | The crate uses only existing entries (6.1). Phase 4 is out, so no JS engine and no C code                                                                                                                                                                     |
| Release profile, rust-cache `prefix-key` | No profile change (`Cargo.toml:95-107`; `ci.yml:66`)                                                                                                                                                                                                          |
| Clippy, unit tests, fmt                  | `cargo clippy --locked --all-targets --all-features` (`ci.yml:980`), `cargo test --workspace --exclude mlx-core --exclude mlx-sys --exclude mlx-core-tests --lib --bins` (`ci.yml:1299-1300`), `cargo fmt --all -- --check` (`ci.yml:221`) take the new crate |
| Three targets                            | Pure Rust plus napi, as core. The Linux and Windows jobs run `yarn build:native` (`ci.yml:553`, `:866`), so they build it after the `package.json` edit below                                                                                                 |
| npm publish                              | `@mlx-node/genui` is private; publish runs `yarn workspaces foreach -At --no-private npm publish` (`ci.yml:2067`, `:2070`)                                                                                                                                    |
| Root `workspaces`                        | `packages/*` takes `packages/genui` (`package.json:5-10`). It has no platform packages                                                                                                                                                                        |
| Remote scope                             | Deny list only (8.5)                                                                                                                                                                                                                                          |
| macOS signing and `LC_ID_DYLIB`          | Every staged addon under `node_modules` is rewritten and every Mach-O is signed (`packages/desktop/scripts/package.ts:152-170`, `:326-334`)                                                                                                                   |
| `isPrebuiltAddonPackage`                 | Matches `@mlx-node/core-` only (`packages/desktop/scripts/stage-app.ts:131-132`); genui has no platform packages to exclude                                                                                                                                   |

### 16.2 Repo edits outside the workflows

| #   | Site                                                                        | Edit                                                                                                                                                                                                                                                                                                                    |
| --- | --------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P1  | `package.json:14`                                                           | `"build:native": "yarn workspace @mlx-node/core build && yarn workspace @mlx-node/genui build"`                                                                                                                                                                                                                         |
| P2  | `tsconfig.json:4`                                                           | Add `{ "path": "./packages/genui" }` after core                                                                                                                                                                                                                                                                         |
| P3  | `packages/dashboard/package.json:30-39`                                     | `"@mlx-node/genui": "workspace:*"`                                                                                                                                                                                                                                                                                      |
| P4  | `packages/desktop/package.json:30-32`                                       | `"@mlx-node/genui": "workspace:*"`                                                                                                                                                                                                                                                                                      |
| P5  | `vite.config.ts:161-162` `resolveSpec`                                      | `@mlx-node/genui` counts as the addon. Without it, the lane rule sees no `@mlx-node/source` export (`vite.config.ts:69-76`) and puts genui tests in `pure-ts`, which runs on Linux with no addon                                                                                                                        |
| P6  | `packages/desktop/scripts/app-layout.ts:74-79`                              | `'@mlx-node/genui': { why: 'napi loader beside its .node, copied at staging', files: ['index.cjs', 'index.d.cts'] }`                                                                                                                                                                                                    |
| P7  | `packages/desktop/scripts/stage-app.ts:684-694`                             | After the kept workspace copy: copy `packages/genui/mlx-genui.<abi>.node` beside its `index.cjs` (`abi` from `opts.platform`: `darwin-arm64`, `linux-arm64-gnu`, `win32-arm64-msvc`). A missing file throws "Run: yarn build:native". `KeptPackage.files` is one list for all platforms, so the `.node` cannot go there |
| P8  | `packages/desktop/scripts/payload.ts:221-226`                               | Add `node_modules/@mlx-node/genui/mlx-genui.darwin-arm64.node`                                                                                                                                                                                                                                                          |
| P9  | `packages/desktop/scripts/windows-payload.ts:37-42`                         | Add `node_modules/@mlx-node/genui/mlx-genui.win32-arm64-msvc.node`                                                                                                                                                                                                                                                      |
| P10 | `packages/desktop/scripts/linux-payload.ts:18-23`                           | Add `node_modules/@mlx-node/genui/mlx-genui.linux-arm64-gnu.node`                                                                                                                                                                                                                                                       |
| P11 | `packages/desktop/scripts/verify-cli.ts:126-134`                            | A step after keyring: require `@mlx-node/genui` inside the app, `new UiDocs(null).update([{ entry: 0, text: '```ui\n<Badge>ok</Badge>\n```', done: true }])` must return ops                                                                                                                                            |
| P12 | `.claude/skills/release/SKILL.md:43-51`                                     | Version sites: add the `sed` for `packages/genui/index.cjs` (its napi loader names the version); expect 21 files: 18 `package.json`, 2 `index.cjs`, `changelog.ts`                                                                                                                                                      |
| P13 | `docs/dashboard.md:14-15`, `CLAUDE.md` topic guides, `docs/architecture.md` | The Control Panel loads `@mlx-node/genui`; link this file                                                                                                                                                                                                                                                               |

Changed in K2: the P6 kept entry is `files: ['index.cjs']` only, because staging prunes `.d.cts` files and refuses
`*.node` globs. `stage-app.ts` copies the target's `.node` from a new `GENUI_ADDON_FILES` list in `app-layout.ts`,
and `APP_RUNTIME_FILES` gains the genui `index.cjs`. The `package-windows.ts` log line names genui. The P12 count was
already wrong before this change ("17 files"; v0.0.38 had 19); it is now 21.

### 16.3 Workflow edits

| #   | Site                                                                    | Edit                                                                                                                                                                            |
| --- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C1  | `.github/workflows/ci.yml:122` (native inputs)                          | Add `packages/genui/*` to the native case: `crates/* \| packages/core/* \| packages/genui/* \| vite.config.ts \| …`                                                             |
| C2  | `ci.yml:257-258` (`reuse_native`)                                       | Also `gh run download … -n mlx-genui -D packages/genui/` inside the same `if`                                                                                                   |
| C3  | `ci.yml:346-347` (`reuse`)                                              | The same                                                                                                                                                                        |
| C4  | `ci.yml:366-369`                                                        | A second upload: `name: mlx-genui`, `path: packages/genui/*.node`                                                                                                               |
| C5  | `ci.yml:1377-1385` (`ts-test`)                                          | A download of `mlx-genui` to `packages/genui/`                                                                                                                                  |
| C6  | `ci.yml:555-…` (Linux addon check)                                      | `test -f packages/genui/mlx-genui.linux-arm64-gnu.node` and the AArch64 `readelf` check                                                                                         |
| C7  | `ci.yml:868-…` (Windows addon check)                                    | The ARM64 PE check for `packages/genui/mlx-genui.win32-arm64-msvc.node`                                                                                                         |
| C8  | `.github/workflows/desktop-release.yml:946-958` (Windows install smoke) | Add `resources\app\node_modules\@mlx-node\genui\mlx-genui.win32-arm64-msvc.node`                                                                                                |
| C9  | `desktop-release.yml:1909` (Linux `ldd` loop)                           | Add `/opt/Portato/resources/app/node_modules/@mlx-node/genui/mlx-genui.linux-arm64-gnu.node` (the Linux app folder name is (unverified); the Windows list uses `resources\app`) |

Count: 9 workflow edits (7 in `ci.yml`, 2 in `desktop-release.yml`) and 13 other repo edits.

Changed in K2: the C4 upload uses `if-no-files-found: error`. C6 is a separate step that runs only after a real
build, because the Linux reuse path downloads no genui. The audit found no other job that stages the app without
`yarn build` (each desktop-release packaging job runs it, and it builds both addons). The Linux folder of C9 is
`/opt/Portato/resources/app/…` (`LINUX_INSTALL_DIR = /opt/${APP_NAME}` in `linux-deb.ts`).

Not needed: e2e and model jobs (`ci.yml:1709-1723`, `:1831-1843`) do not open a conversation stream with `ui: 1`, and
a missing addon only turns UI off (7.3).

### 16.4 Desktop tests

`packages/desktop/__test__/payload.test.ts:212-223`, `stage-app.test.ts:206-209`, `:287-292` and
`child-entries.test.ts:30-33` use their own fixture lists. Run them after P6-P10. Change a fixture only where a test
checks the real kept-package list (which ones do was not checked (unverified)).

## 17. Tests (J)

No committed tests under `packages/dashboard/ui/` (owner rule). Fast tests only; fake timers for every wait.

### 17.1 Rust (`crates/mlx-genui/src/**`, `#[cfg(test)]`)

| Area        | Cases                                                                                                                                                                                                                                                                      |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fence scan  | 0-3 spaces; backticks and tildes; closer length; `fenceWord` parity (`ui`, `UI`, `{.ui}`, `.ui`, `ui-request`, a 17-character word); inside another fence; quote lines; no closer; the 16-fence cap; bidi controls removed                                                 |
| Streaming   | For each corpus answer: feed it whole, by every split point, and by seeded random chunks of 1-64 bytes. The final tree is the same. Ops replayed on an empty client model give the snapshot. No node appears before its `>`. Held-back `&am`, `{`, `<` and trailing spaces |
| Ids         | Same text, same ids. A one-character change inside a string prop gives one `node` op and nothing else. A whole-text call with the same text gives no op                                                                                                                    |
| Tolerance   | Unknown tag → `Group` with its kids; mismatched and missing end tags; `<tool_call>` stays text; a `send` starting with `/`; every limit of 4.5                                                                                                                             |
| Catalog     | Defaults, enums, aliases, tone fallback to `neutral`, required props → `Broken`, `Row` padding and cutting, column `align`                                                                                                                                                 |
| Expressions | Every grammar row of 4.3; concat; strict equality; truthiness; `null` on a miss; budgets; `round` half away from zero; every `format` kind                                                                                                                                 |
| Parts       | Every chart kind, its aliases and its fallback; the `max` of a `radar`; `Flow` sums, circles, columns and limits; `Rings` past 100%; the limits of lists; `Rating` with and without `bind`; every tag alias; the corpus answer `parts` holds each part                     |
| Dates       | Every day from 0001-01-01 to 9999-12-31 there and back; leap days; `days`, `addDays` and `format` at the ends of the calendar; times past midnight; no error for what nobody picked yet; limits, steps and refused values of `DateField` and `TimeField`                   |
| Diff        | Tokens, CJK, the 256 cap, merge                                                                                                                                                                                                                                            |
| State       | Clamp and snap per control; a name no control binds; dirty nodes by the names bit set; `when`; sent marks; stored values at settle; a stale key                                                                                                                            |
| Pass        | Marker body parse; a stored pass text draws at settle; the repair error list                                                                                                                                                                                               |
| Failure     | A test-only panic inside `update` gives `drop` and `broken` fences. Seeded byte soup (10,000 cases) never panics                                                                                                                                                           |
| Fixtures    | The fixture event lists of 11.5 match the current engine output                                                                                                                                                                                                            |

Bench (not in CI): `crates/mlx-genui/benches/` holds the budgets of 7.3.

Changed in K1: the Rust tests also stream every corpus answer as one whole text per flush, check that replayed
ops equal the snapshot after every case, and round-trip real engine records through a host-style store (12.2) into
a new `UiDocs`.

### 17.2 Host (`packages/dashboard/__test__/`)

| File                            | Lane       | Cases                                                                                                                                                                                                                                                                                                                               |
| ------------------------------- | ---------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `genui-conversation.test.ts`    | addon (P5) | An opted and a plain sink on one `Conversation`: the plain one gets no `ui` and no ui-only event, and its seq has no gap; the opted one gets a snapshot in `sync`; per-sink seq after `resync` and `cut`; `done` at turn end with no trailing text; a re-key `set` gives node ops, not a drop; the last opted detach drops the feed |
| `genui-store.test.ts`           | pure-ts    | Missing file, unreadable file never written over, the size rule drops the oldest, rewind, fork copy, delete                                                                                                                                                                                                                         |
| `genui-prompt.test.ts`          | pure-ts    | The exact `uiEvent` parser; `promptParams` puts the ui note before the model note; route-input refuses a file that starts with the ui marker; the transcript readers skip ui note blocks                                                                                                                                            |
| `genui-pass.test.ts`            | addon      | A fake loopback server that streams SSE: chunks feed the engine; a repair round on errors; abort on a new turn; busy retry; all with fake timers. Every tag line and example of the prompts draws with no error                                                                                                                     |
| `chat-harness-scenario.test.ts` | as today   | A `genui` case: the scene streams through the real `Conversation` with an opted sink; the end snapshot has 2 settled inline fences and 1 `failed` marker (no sidecar)                                                                                                                                                               |
| `genui-page-store.test.ts`      | pure-ts    | `applyUiOps` and `alignFences` (pure page logic; existing tests already import `ui/src/lib`, for example `__test__/reconnect-invalidation.test.ts`)                                                                                                                                                                                 |
| `genui-fixtures.test.ts`        | pure-ts    | The iOS fixture copies equal the crate copies, byte for byte                                                                                                                                                                                                                                                                        |

Changed in K3: the engine-backed harness case lives in a new addon-lane file, `genui-harness.test.ts`.
`chat-harness-scenario.test.ts` only checks that the words end as scripted, so it keeps its Linux lane.

### 17.3 iPhone (`apps/ios/PortatoKit/Tests/PortatoKitTests/`)

| File                           | Cases                                                                                                                                                           |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `UiStoreTests.swift`           | Decode the fixtures; apply ops; skip an unknown op; `reset`                                                                                                     |
| `ThreadEventTests.swift` (add) | A ui-only `ops` event leaves `state` and rows alone; `growth` still matches an `ops` event that carries `ui`; an old-style stream with no `ui` behaves as today |
| `UiSourceTests.swift`          | `UiSource.strip` keeps other fences and plain text                                                                                                              |

### 17.4 Before the PR

`vp check`, `vp test`, `cargo test -p mlx-genui`, `cargo clippy --all --fix --allow-dirty --allow-staged`,
`cargo fmt`, the PortatoKit tests (`docs/ios-app.md:350-360`), the bench, and the eval of 15.5. The owner compares
the gallery and the `chat-ui` screens side by side.

## 18. Build plan (K)

```
 K1 engine (Rust) ──► K2 CI + packaging ──► K3 host ──► K4 page ──► K5 iPhone
   │ freezes S1          │ freezes S1'          │ freezes S2    │ uses S3     │ uses S4
   └──────────────── S1 (types.d.ts) is fixed before K2-K5 start ────────────┘
```

| Step | Work                                                                                                                                                                                                                       | Done when                                                                                                      |
| ---- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| K1   | `crates/mlx-genui` (6.1, all modules, expressions included), `packages/genui` (`build.ts`, generated `index.cjs` and `index.d.cts`, hand-written `types.d.ts`), the Rust tests of 17.1, the bench                          | `cargo test -p mlx-genui` passes; the bench meets 7.3                                                          |
| K2   | P1-P13 and C1-C9 (section 16)                                                                                                                                                                                              | `yarn build:native` builds both addons; `verify-cli` loads genui in a staged app                               |
| K3   | `chat/ui/*` (8.2), `Conversation` (8.3), `ChatService` (8.4), routes and inputs (8.5), agent host and note (8.6), store (12.2), pass runner (14), prompts (15), fixtures script (11.5), harness scenes, host tests of 17.2 | Host tests pass; an opted test sink gets trees, a plain one gets today's events                                |
| K4   | Page store, alignment, `GenUiBlock` and parts, inputs, the Arc slider, `TurnAction`, `UiAct`, the gallery section (`packages/dashboard/scripts/dev/gallery/`)                                                              | The harness `genui` scene draws in the dev dashboard; the gallery shows each tag settled, streaming and broken |
| K5   | PortatoKit wire, `UiStore`, `follow` change, views, Copy and Share strip, demo, debug screens, PortatoKit tests                                                                                                            | `swift test` passes; `-demoScreen chat-ui` matches the gallery                                                 |

K3, K4 and K5 can run side by side once S1 and S2 are fixed, with one owner per file set.

### Seams

S1, the wire and store types (`packages/genui/types.d.ts`): 9.3 and 12.2, as written there. S1' is the API of 7.2.

S2, the host:

```ts
// packages/dashboard/src/chat/ui/feed.ts
export interface UiFeed {
  snapshot(): UiEntry[];
  /** `open` holds the indices of the entries still streaming (`Conversation.open`). */
  changes(ops: readonly TranscriptOp[], open: { has(index: number): boolean }): UiOp[] | undefined;
  cut(from: number): UiOp[];
  input(input: UiInput): { ops: UiOp[] } | { refused: 'ui-stale' | 'ui-not-ready' | 'bad-input' };
  sent(event: UiEvent): { ops: UiOp[]; note: string | null };
  pass(ref: UiFenceRef, text: string, done: boolean): UiOp[];
  close(): Promise<void>;
}
export interface UiFenceRef {
  entry: number;
  ordinal: number;
  key: string;
}

// packages/dashboard/src/chat/types.ts and ui/src/lib/chat-types.ts: the `ui` fields of 9.3
// routes: POST …/ui/input (UiInput), POST …/ui/pass (UiFenceRef), POST …/prompt { …, uiEvent?: UiEvent }
```

S3, the page:

```ts
// packages/dashboard/ui/src/lib/ui-store.ts
export interface UiFenceState {
  f: number;
  meta: UiFenceMeta;
  nodes: ReadonlyMap<string, UiNode>;
  live?: UiLive;
}
export interface UiEntryState {
  fences: readonly UiFenceState[];
}
export type UiEntries = ReadonlyMap<number, UiEntryState>;
export function uiFromSnapshot(snapshot: readonly UiEntry[] | undefined): UiEntries;
export function applyUiOps(state: UiEntries, ops: readonly UiOp[] | undefined): UiEntries;

// packages/dashboard/ui/src/components/arc-x/gen-ui/gen-ui-block.tsx
export interface UiAct {
  send(text: string, event: UiEvent): void;
  input(ref: UiFenceRef, name: string, value: UiValue): void;
  pass(ref: UiFenceRef): void;
}
```

S4, the iPhone (PortatoKit, `Model/UiWire.swift` and `Session/UiStore.swift`):

```swift
public struct UiNode: Sendable, Equatable, Identifiable {
  public let id: String
  public let tag: String
  public let props: [String: JSON]
  public let kids: [String]
  public let text: String?
  public let hidden: Bool
}
public struct UiError: Sendable, Equatable { public let line: Int; public let col: Int; public let code: String; public let message: String }
public struct UiFenceMeta: Sendable, Equatable {
  public enum Kind: String, Sendable { case inline, pass }
  public enum Status: String, Sendable { case streaming, settled, broken, waiting, failed }
  public let kind: Kind
  public let status: Status
  public let head: String
  public let roots: [String]
  public let errors: [UiError]
  public let key: String?
  public let source: String?
}
public struct UiLive: Sendable, Equatable {
  public let values: [String: JSON]
  public let sent: [String]
  public let echo: [String: Int]
}
public struct UiFenceState: Sendable, Equatable {
  public let f: Int
  public var meta: UiFenceMeta
  public var nodes: [String: UiNode]
  public var live: UiLive?
}
public struct UiEntryState: Sendable, Equatable { public var fences: [UiFenceState] }
public struct UiEvent: Sendable, Equatable {
  public enum Kind: String, Sendable { case send, fix }
  public let entry: Int
  public let ordinal: Int
  public let key: String
  public let node: String
  public let kind: Kind
}

@MainActor @Observable public final class UiStore {
  public private(set) var entries: [Int: UiEntryState]
  public func reset(_ snapshot: JSON)
  public func apply(_ ops: [JSON])
  public func fences(_ entry: Int) -> [UiFenceState]
}
```

## 19. Risks and open items

| #   | Item                                                                                                                                                                             | Status                                                                                                                                                     |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Sessions and other read-only views keep the code panel (10.4). The components doc says they draw disabled controls with saved values. A stateless render route could do it later | Decided: the code panel stays in read-only views for this build                                                                                            |
| 2   | The local model may write broken views often. Tolerant parsing, Fix, and 2 pass repairs reduce it. The eval of 15.5 measures it                                                  | Open until the eval runs                                                                                                                                   |
| 3   | The Chat system prompt grows by about 2,300 tokens. The prefix cache pays it once per load, but it uses context                                                                  | Accepted; the eval checks answers do not get worse                                                                                                         |
| 4   | The tree can be ahead of the paced text (10.2)                                                                                                                                   | Accepted                                                                                                                                                   |
| 5   | Alignment by `head` can miss a fence in a list, a quote, or `{.ui}` on the phone. The fence then stays code                                                                      | Accepted (it fails safe)                                                                                                                                   |
| 6   | A redaction key learned after a fence settled changes its text: since review 3 the views rebuild at once, and the fence gets a new key, so its stored values no longer match     | Accepted: rare, and only view state is lost                                                                                                                |
| 7   | A `sync` of a long conversation can be large (9.5). The RPC and WebSocket frame limits were not checked                                                                          | (unverified); the last-50-entries rule bounds it                                                                                                           |
| 8   | A UI pass on an exclusive model lane makes turns of other conversations on that model wait for it (FIFO), a few seconds                                                          | Accepted; a turn in the same conversation aborts the pass                                                                                                  |
| 9   | Which file makes Qwen4-35B-A3B the default model was not opened                                                                                                                  | Found in K3: `packages/agent/src/catalog.ts:221-227` (`MODEL_CATALOG[0]`, `isDefault: true`); the Chat start model is `defaultModelId` (`chat/service.ts`) |
| 10  | The Linux app folder in C9 and the desktop test fixtures of 16.4                                                                                                                 | Fixed in K2: `/opt/Portato/resources/app`; the fixtures changed in `stage-app`, `verify-cli` and `child-entries` tests                                     |
| 11  | `format` prints one fixed style (`,` groups, `.` decimals) in every locale                                                                                                       | Decided for this build: one fixed style                                                                                                                    |
| 12  | Values typed into `Input` reach the model in a note when the person sends, like typed text. They are not redacted                                                                | Accepted                                                                                                                                                   |
| 13  | Copy on the desktop keeps the UI source; only the phone strips it (11.4), as the brief asked                                                                                     | Decided: the desktop Copy also drops the UI source (K4)                                                                                                    |
| 14  | The components doc names a `ui` scene in `dev-dashboard.ts`. The scenes live in `chat-harness.json`; `dev-dashboard.ts` only lists their words (11.5)                            | Fixed in the components doc                                                                                                                                |
| 15  | Budgets of 7.3 are targets until the bench runs                                                                                                                                  | Open until K1                                                                                                                                              |

Later (not built):

- Phase 4. Model JS logic, if ever needed, would need an embedded engine such as rquickjs on the host; not built.
- Phase 5. Training is out: the owner does not want fine-tuning.
