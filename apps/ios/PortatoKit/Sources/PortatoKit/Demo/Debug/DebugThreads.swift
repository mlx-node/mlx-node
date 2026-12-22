#if DEBUG
  extension DemoData {
    static func debugThread(_ id: String) -> DemoThread {
      if let special = special(id) { return special }
      if id.hasPrefix("chat") { return chat(id) }
      var thread = DemoThread(id, .work, "Fix the watering reminder", ago: 20)
      thread.entries = id == "work-rows" || id == "work-diff" || id == "work-output" ? rows : shortWork
      thread.turn = turn(12)
      thread.marks = [
        ["kind": "allowed", "at": time(200), "mode": "auto", "toolCallId": "t2"],
        ["kind": "mode", "at": time(260), "mode": "ask", "from": "auto", "by": "user"],
      ]
      switch id {
      case "work-rows", "work-diff", "work-output": thread.title = "Move the settings to one file"
      case "work-reading": break
      case "work-mode", "work-model", "work-model-builds", "work-model-more": thread.turn = nil
      case "work-queue":
        thread.queue = [
          ["id": "q1", "text": "Then run the tests again", "files": [], "queuedAt": time(9)],
          ["id": "q2", "text": "And write a short note for the changelog", "files": [], "queuedAt": time(4)],
        ]
      default:
        thread.cards = ask(id)
        thread.steps = [.think(thought), .say(answer)]
      }
      return thread
    }

    private static func chat(_ id: String) -> DemoThread {
      if id.hasPrefix("chat-ui") { return views(id) }
      var thread = DemoThread(id, .chat, "How does a heat pump work?", ago: 20)
      thread.entries = [
        entry("user", 900, ["text": "Which small camera is best for a hiking trip?"]),
        entry("assistant", 890, end: 880, ["text": .string(markdown)]),
        entry("turn-end", 880, ["stopReason": "end_turn"]),
        entry("user", 60, ["text": "How does a heat pump work? Keep it simple."]),
      ]
      if id == "chat-stream" {
        thread.turn = turn()
        thread.steps = [.think(thought), .say(answer)]
        return thread
      }
      if id.hasPrefix("chat-code") {
        thread.title = "Save the watering times"
        thread.entries = [entry("user", 60, ["text": "How do I save the watering times? Show the code."])]
        if id == "chat-code" {
          thread.entries.append(entry("assistant", 50, end: 30, ["text": .string(code)]))
          thread.entries.append(entry("turn-end", 30, ["stopReason": "end_turn"]))
        } else {
          thread.turn = turn()
          thread.steps = [.say(code)]
        }
        return thread
      }
      thread.title = "Compare three small cameras"
      let text = id == "chat-photo" ? "What plant is this?" : "Compare three small cameras for a hiking trip."
      var user: [String: JSON] = ["text": .string(text)]
      if id == "chat-photo" {
        thread.title = "What plant is this?"
        user["attachments"] = [["kind": "image", "bytes": 240_000, "block": 0], ["kind": "pdf", "name": "garden.pdf", "pages": 4]]
        user["picturesRef"] = "r"
      }
      thread.entries = [
        entry("user", 90, user),
        entry("thinking", 88, end: 84, ["text": "Weight matters most on a hike. Then battery, then weather seals."]),
        entry("assistant", 84, end: 60, ["text": .string(markdown)]),
        entry("turn-end", 60, ["stopReason": "end_turn"]),
      ]
      return thread
    }

    /// Answers with views: settled, one that streams, and the views that did not draw.
    private static func views(_ id: String) -> DemoThread {
      switch id {
      case "chat-ui-live":
        var thread = DemoThread(id, .chat, "Plan a five day trip", ago: 20)
        let (entries, ui) = settled([.tokyo])
        thread.entries = entries + [entry("user", 2, ["text": "Plan a five day trip and help me pick a hotel."])]
        thread.ui = ui
        thread.turn = turn()
        thread.steps = [.replay(.genui, seconds: 0.25)]
        return thread
      case "chat-ui-broken":
        var thread = DemoThread(id, .chat, "Show the plan as a card", ago: 20)
        let (entries, ui) = settled([.broken])
        thread.entries = entries + [
          entry("user", 40, ["text": "Show the plans side by side."]),
          entry("assistant", 38, end: 30, ["text": .string(undrawn)]),
          entry("turn-end", 30, ["stopReason": "end_turn"]),
        ]
        thread.ui = ui
        thread.ui.apply(undrawnOps(entries.count + 1).map(UiOp.init))
        return thread
      default:
        var thread = DemoThread(id, .chat, "Compare three small cameras", ago: 20)
        (thread.entries, thread.ui) = settled([.tokyo, .genui, .budget, .widgets])
        return thread
      }
    }

    /// No part of the first view drew, and the view that the second one asked for could not be built.
    static let undrawn = """
      The first view did not draw.

      ```ui
      <Card title="Plans"
        <Stat label="Basic" value={10}
      ```

      Then I asked for a view of both plans.

      ```ui-request
      {intent: "compare the two plans by price"}
      ```
      """

    private static func undrawnOps(_ entry: Int) -> [JSON] {
      let e = JSON.number(Double(entry))
      return [
        [
          "op": "fence", "e": e, "f": 0,
          "meta": [
            "kind": "inline", "status": "broken", "head": "<Card title=\"Plans\"\n  <Stat labe", "roots": [],
            "errors": [["line": 2, "col": 3, "code": "syntax", "message": "unexpected character in a tag"]],
            "key": .string("\(entry):0:5f1c0a9e72d4b318"),
          ],
        ],
        [
          "op": "fence", "e": e, "f": 1,
          "meta": [
            "kind": "pass", "status": "failed", "head": "{intent: \"compare the two plans ", "roots": [],
            "errors": [["line": 3, "col": 5, "code": "syntax", "message": "expected \">\" to end the start tag"]],
            "key": .string("\(entry):1:a3e8b6d0c9174f25"),
            "source": "```ui\n<Card title=\"Plans\">\n  <Stat label=\"Basic\" value={10}\n</Card>\n```",
          ],
        ],
      ]
    }

    static let thought = """
      The person wants to know how a heat pump works. I explain the loop in plain words and give one number.

      First the idea. It does not make heat, it moves heat. Outside air holds heat even in winter, and a cold fluid can \
      pick it up. So the fluid must be colder than the air outside.

      What are the steps?
      1. The fluid boils in the outside unit and takes heat.
      2. The compressor squeezes it, so it gets hot.
      3. Inside it gives the heat away and turns into a liquid.
      4. A valve drops the pressure, and it is cold again.

      The number people ask for is the ratio of heat to power. Three to four on a mild day, about two in hard frost. I \
      should say that it falls with the temperature, because that is the usual worry.

      The answer should be short. The loop first, then the number, then when it is a good choice.
      """

    static let code = #"""
      Keep the times in one file. First the script:

      ```python
      from dataclasses import dataclass
      import json

      @dataclass
      class Plant:
          """One plant and its next watering."""
          name: str
          days: int = 3

      def save(plants: list[Plant], path="plants.json"):
          # One line for each plant.
          with open(path, "w") as file:
              for plant in plants:
                  file.write(f"{plant.name}: every {plant.days} days\n")
          return len(plants) > 0
      ```

      Then the page that shows them:

      ```tsx
      export function Plants({ items }: { items: Plant[] }) {
        const [open, setOpen] = useState<string | null>(null);
        return (
          <ul className="plants">
            {items.map((plant) => (
              <li key={plant.name} onClick={() => setOpen(plant.name)}>
                {plant.name} needs water every {plant.days} days
              </li>
            ))}
          </ul>
        );
      }
      ```

      Run it:

      ```bash
      # every morning at seven
      export PLANTS="$HOME/plants.json"
      python3 water.py --file "$PLANTS" | tee -a water.log
      ```

      ```json
      { "name": "Basil", "days": 2, "inside": true, "pot": null }
      ```

      ```diff
      @@ -8,1 +8,1 @@
      -    days: int = 3
      +    days: int = 2
      ```

      ```mermaid
      graph TD; Plant --> Water
      ```
      """#

    static let markdown = """
      ## Short answer

      Take the **Sony RX100** if weight counts most. It fits in a pocket and has a *real* zoom.

      | Camera | Weight | Zoom | Price |
      | :--- | ---: | ---: | ---: |
      | Sony RX100 VII | 302 g | 24 to 200 mm | $1,298 |
      | Ricoh GR III | 257 g | 28 mm | $1,069 |
      | Canon G7 X III | 304 g | 24 to 100 mm | $749 |

      ### What to check

      - Battery
        - The Sony lasts about 260 shots
        - Carry one spare
      - Weather
        1. None of the three is sealed
        2. A small dry bag helps
      - [x] Fits in a hip pocket
      - [ ] Works with gloves

      > A camera that stays at home takes no pictures.

      Rename the files with `exiftool` later:

      ```bash
      exiftool '-FileName<DateTimeOriginal' -d '%Y-%m-%d_%H%M%S%%-c.%%e' ~/Pictures/hike
      ```

      More at [DPReview](https://www.dpreview.com).
      """

    private static let shortWork: [JSON] = [
      entry(
        "user", 120, ["text": "The watering reminder fires twice on days with a time change. Find out why and fix it."]),
      entry("thinking", 118, end: 112, ["text": "The scheduler may add 24 hours instead of one calendar day."]),
      entry(
        "assistant", 112, end: 108,
        ["text": "I look at how the next reminder is computed, then I run the tests for it."]),
      tool("t1", "grep", ["pattern": "nextReminder"], 108, output: "src/reminders.ts:41\nsrc/reminders.ts:88"),
      tool("t2", "read_file", ["path": "/Users/mia/Code/garden-app/src/reminders.ts"], 106, output: "export …"),
    ]

    private static let rows: [JSON] = [
      entry("user", 300, ["text": "Move all settings to one file and keep the old names working."]),
      entry("thinking", 298, end: 290, ["text": "First find every place that reads a setting."]),
      entry("assistant", 290, end: 288, ["text": "I start with the places that read settings today."]),
      tool("t1", "grep", ["pattern": "process.env"], 287, output: "src/app.ts:12\nsrc/db.ts:4"),
      tool("t2", "read_file", ["path": "/Users/mia/Code/garden-app/src/app.ts"], 285, output: "import …"),
      tool(
        "t3", "search_replace", ["file_path": "/Users/mia/Code/garden-app/src/settings.ts"], 280, output: "",
        ["edits": [diff]]),
      tool(
        "t4", "run_terminal_command", ["command": "yarn test settings --run"], 270, output: output, status: "failed",
        ["exitCode": 1]),
      entry(
        "plan", 260,
        [
          "entries": [
            ["content": "Find every place that reads a setting", "status": "completed"],
            ["content": "Write src/settings.ts", "status": "completed"],
            ["content": "Keep the old names working", "status": "in_progress"],
            ["content": "Run the tests", "status": "pending"],
          ]
        ]),
      entry("compaction", 250, ["outcome": "done", "tokensBefore": 182_000, "tokensAfter": 24_000]),
      entry(
        "subagent", 240, end: 200,
        [
          "childId": "c", "type": "explore", "description": "Look for settings in the mobile app", "status": "completed",
          "durationMs": 41_000, "toolCalls": 12,
        ]),
      entry(
        "workflow", 190,
        [
          "runId": "r", "name": "Check every screen", "status": "active", "objective": "Open each screen and compare it",
          "elapsedMs": 84_000, "agentsUsed": 5,
          "phases": [
            ["title": "List the screens", "state": "done"], ["title": "Compare", "state": "active"],
            ["title": "Report", "state": "pending"],
          ],
        ]),
      entry("user", 150, ["text": "Use one default for both phones.", "interjection": true]),
      entry("model", 140, ["modelId": "Qwen3.8-27B-Q8"]),
      entry("notice", 130, end: 126, ["code": "retry", "cause": "busy", "attempts": 2, "max": 5]),
      tool("t5", "mlx_web__web_search", ["query": "dotenv expand variables"], 120, output: "3 results"),
      tool("t6", "mlx_web__web_fetch", ["url": "https://www.npmjs.com/package/dotenv"], 118, output: "# dotenv"),
      tool("t7", "create_issue", ["title": "Old names"], 116, output: "ok", ["title": "create_issue", "server": "github"]),
      tool("t8", "run_terminal_command", ["command": "yarn build && yarn test"], 20, status: "in_progress"),
    ]

    private static let diff = parse(
      #"""
      {"path":"src/settings.ts","added":4,"removed":2,"hunks":[
        {"start":[10,10],"body":" export const settings = {\n-  port: Number(process.env.PORT),\n-  db: process.env.DB,\n+  port: number('PORT', 3000),\n+  db: text('DB', 'garden.sqlite'),\n+  language: text('LANG', 'en'),\n };"},
        {"start":[30,31],"body":" function text(name: string, fallback: string) {\n+  const old = OLD_NAMES[name];\n   return process.env[name] ?? fallback;\n }"}]}
      """#)

    private static let output = """
       RUN  v3.2.0 /Users/mia/Code/garden-app

       FAIL  tests/settings.test.ts > keeps the old names
      AssertionError: expected undefined to be 'garden.sqlite'
        at tests/settings.test.ts:24:31

       Tests  1 failed | 11 passed (12)
      """

    // MARK: Requests

    static func ask(_ id: String) -> [JSON] {
      guard let text = asks[id] else { return [] }
      var found: [JSON] = []
      for (index, body) in text.enumerated() {
        guard case .object(var fields) = parse(body) else { continue }
        fields["id"] = .string("i\(index)")
        fields["toolCallId"] = "x"
        fields["openedAt"] = time(5)
        found.append(.object(fields))
      }
      return found
    }

    private static let options = #"""
      "options":[{"optionId":"allow-once","kind":"allow_once","name":"Yes, proceed"},{"optionId":"always-allow","kind":"allow_always","name":"Yes, and don't ask again for yarn test"},{"optionId":"allow-edits-session","kind":"allow_always","name":"Yes, allow all edits during this session"},{"optionId":"reject-once","kind":"reject_once","name":"No"}]
      """#

    private static let asks: [String: [String]] = [
      "work-approval": [
        #"{"kind":"permission","toolName":"run_terminal_command","access":"bash","title":"Execute `rm -rf dist && yarn test reminders`","input":"","command":"rm -rf dist && yarn install && yarn test reminders --run","flags":["deletes","installs"],"never":{"short":"rm","exact":"rm -rf dist"},\#(options)}"#
      ],
      "work-long": [
        #"{"kind":"permission","toolName":"run_terminal_command","access":"bash","title":"Write a migration","input":"","command":"cat > migrate.py <<'PY'\nimport sqlite3\ndb = sqlite3.connect('garden.sqlite')\nrows = db.execute('select id, at from reminders').fetchall()\nfor id, at in rows:\n    db.execute('update reminders set day = ? where id = ?', (at[:10], id))\ndb.commit()\nprint(len(rows), 'rows')\nPY\npython3 migrate.py\nsqlite3 garden.sqlite 'select count(*) from reminders'","flags":["outside-folder"],"from":{"label":"database helper","run":null},\#(options)}"#,
        #"{"kind":"permission","toolName":"search_replace","access":"edit","title":"Edit","input":"-  next.setHours(next.getHours() + 24)\n+  next.setDate(next.getDate() + 1)","path":"/Users/mia/Code/garden-app/src/reminders.ts","resolvedPath":"/Users/mia/Code/shared/reminders.ts","flags":["outside-folder"],\#(options)}"#,
      ],
      "work-plan": [
        ###"{"kind":"plan","plan":"## Plan\n\n1. Add an **import** button to the photo page\n2. Read the date from each picture\n3. Group the pictures by day\n\n### Files\n\n- `src/photos.ts`\n- `src/import.ts` (new)\n\nNothing is deleted. The old pictures stay where they are."}"###
      ],
      "work-question": [
        #"{"kind":"question","questions":[{"text":"How should the new names look?","multi":false,"options":[{"label":"2026-12-15_0930.jpg (Recommended)","description":"Sorts by time in every app","preview":"2026-12-15_0930.jpg\n2026-12-15_0931.jpg"},{"label":"IMG_0001.jpg","description":"Short, but the day is lost"}]},{"text":"Which folders?","multi":true,"options":[{"label":"Camera","description":""},{"label":"Screenshots","description":""}]}]}"#
      ],
      "work-web": [
        #"{"kind":"web","tool":"search","provider":"Exa","main":"invoice 2291 garden supplies refund address","other":[{"name":"numResults","value":"5"}]}"#
      ],
      "work-browser": [
        #"{"kind":"browser","ask":"act","origin":"https://shop.example.com","action":"Click “Add to basket”"}"#
      ],
      "work-login": [
        #"{"kind":"login","site":"github.com","title":"GitHub","username":"mia@example.com"}"#
      ],
      "work-mcp": [
        #"{"kind":"mcp-input","mode":"form","server":"github","message":"Tell me where to put the release notes.","form":{"fields":[{"type":"text","title":"Branch","required":true,"initial":"rel","description":"At least 4 characters"},{"type":"choice","title":"Kind","required":true,"options":[{"label":"Draft"},{"label":"Final"}]},{"type":"boolean","title":"Tell the team","initial":true},{"type":"text","format":"date","title":"Release day"}],"leftOut":1}}"#
      ],
      "work-link": [
        #"{"kind":"mcp-input","mode":"url","server":"calendar","message":"Sign in to continue.","link":{"url":"http://xn--clendar-8za.example.com/connect?session=8812","host":"xn--clendar-8za.example.com","secure":false,"lookalike":true}}"#
      ],
    ]
  }
#endif
