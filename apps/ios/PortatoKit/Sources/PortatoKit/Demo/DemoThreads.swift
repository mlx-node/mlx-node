extension DemoData {
  /// The conversations that the demo starts with.
  static var threads: [DemoThread] {
    [picture, heatPump, dinners, interest, reminder, photoImport, settings, names, notes]
  }

  // MARK: Chat

  private static func chat(_ id: String, _ title: String, ago: Double, _ question: String, _ answer: String)
    -> DemoThread
  {
    var thread = DemoThread(id, .chat, title, ago: ago)
    thread.entries = [
      entry("user", ago + 40, ["text": .string(question)]),
      entry("assistant", ago + 36, end: ago, ["text": .string(answer)]),
      entry("turn-end", ago, ["stopReason": "end_turn"]),
    ]
    return thread
  }

  /// The key of the picture that the app gives the demo.
  static let pictureRef = "demo"

  private static var picture: DemoThread {
    var thread = chat(
      "demo-picture", "Who is this?", ago: 1_900, "",
      """
      This is a drawing of a small **Tasmanian devil** with a laptop.

      - It has round ears and dark fur
      - It looks at the screen, so it seems to be at work

      Tasmanian devils live in the wild only in Tasmania, an island of Australia. They are active at night and they \
      are known for their loud calls.
      """)
    thread.entries[0] = entry(
      "user", 1_940,
      [
        "text": "Who is this?", "attachments": [["kind": "image", "bytes": 240_000, "block": 0]],
        "picturesRef": .string(pictureRef),
      ])
    return thread
  }

  private static var heatPump: DemoThread {
    chat("demo-heat-pump", "How does a heat pump work?", ago: 12_000, "How does a heat pump work? Keep it simple.", answer)
  }

  static let answer = """
    A heat pump **moves** heat. It does not make heat, so it uses much less power than a plain electric heater.

    1. A cold liquid takes heat from the outside air.
    2. A compressor makes it hot.
    3. The heat goes into your rooms, and the liquid is cold again.

    | Heater | Heat for 1 kWh |
    | --- | ---: |
    | Electric | 1 kWh |
    | Heat pump | 3 to 4 kWh |

    In code the idea is one line:

    ```python
    heat_out = power_in * cop  # cop is 3 to 4
    ```

    On very cold days it has to work harder, so the number goes down.
    """

  private static var dinners: DemoThread {
    chat(
      "demo-dinners", "A week of easy dinners", ago: 93_000,
      "Plan five easy dinners for this week. No fish, 30 minutes at most.",
      """
      | Day | Dinner | Time |
      | --- | --- | ---: |
      | Monday | Lentil soup with bread | 30 min |
      | Tuesday | Pasta with tomatoes and basil | 20 min |
      | Wednesday | Fried rice with egg and peas | 20 min |
      | Thursday | Chicken wraps with salad | 25 min |
      | Friday | Pizza on flatbread | 25 min |

      Cook twice as much rice on Tuesday. Cold rice fries better on Wednesday.
      """)
  }

  private static var interest: DemoThread {
    chat(
      "demo-interest", "Explain compound interest", ago: 260_000, "Explain compound interest with one example.",
      """
      With compound interest you also earn interest on the interest of the years before.

      Take 1,000 at 5% a year:

      - After 1 year: 1,050
      - After 10 years: about 1,629
      - After 30 years: about 4,322

      Without the interest on interest it would be 2,500 after 30 years. **Time** makes the difference.
      """)
  }

  // MARK: Work

  private static func work(_ id: String, _ title: String, in folder: String?, ago: Double) -> DemoThread {
    var thread = DemoThread(id, .work, title, ago: ago)
    thread.folder = folder
    return thread
  }

  /// The conversation waits with `card`, and `steps` follow.
  private static func wait(_ thread: inout DemoThread, _ card: JSON, _ steps: [DemoStep], ago: Double) {
    thread.cards = [open(card, ago: ago)]
    thread.steps = steps
    thread.turn = turn(ago + 60)
  }

  static func open(_ card: JSON, ago: Double = 0, id: String = "c1") -> JSON {
    var fields = card.object ?? [:]
    fields["id"] = .string(id)
    fields["toolCallId"] = .string(id)
    fields["openedAt"] = time(ago)
    return .object(fields)
  }

  static func command(_ command: String, flags: [JSON] = []) -> JSON {
    [
      "kind": "permission", "toolName": "run_terminal_command", "access": "bash", "title": "Execute", "input": "",
      "command": .string(command), "flags": .array(flags), "options": options("always-allow", "Yes, and don't ask again for this command"),
    ]
  }

  static func edit(_ path: String, _ change: String) -> JSON {
    [
      "kind": "permission", "toolName": "search_replace", "access": "edit", "title": "Edit", "input": .string(change),
      "path": .string(path), "flags": [], "options": options("allow-edits-session", "Yes, allow all edits during this session"),
    ]
  }

  private static func options(_ always: String, _ name: String) -> JSON {
    [
      ["optionId": "allow-once", "kind": "allow_once", "name": "Yes, proceed"],
      ["optionId": .string(always), "kind": "allow_always", "name": .string(name)],
      ["optionId": "reject-once", "kind": "reject_once", "name": "No"],
    ]
  }

  private static var reminder: DemoThread {
    var thread = work("demo-reminder", "Fix the watering reminder", in: garden, ago: 40)
    thread.entries = [
      entry(
        "user", 120,
        ["text": "The watering reminder fires twice on days with a time change. Find out why and fix it."]),
      entry("thinking", 118, end: 112, ["text": "The scheduler may add 24 hours instead of one calendar day."]),
      entry(
        "assistant", 112, end: 108, ["text": "I look at how the next reminder is computed, then I run its tests."]),
      tool("t1", "grep", ["pattern": "nextReminder"], 108, output: "src/reminders.ts:41\nsrc/reminders.ts:88"),
      tool("t2", "read_file", ["path": .string(garden + "/src/reminders.ts")], 106, output: "export function next(at: Date) {"),
      tool(
        "t3", "search_replace", ["file_path": .string(garden + "/src/reminders.ts")], 70, output: "",
        ["edits": [reminderDiff]]),
    ]
    let test = "rm -rf dist && yarn test reminders"
    wait(
      &thread, command(test, flags: ["deletes"]),
      [
        .run(
          DemoCall(
            name: "run_terminal_command", input: ["command": .string(test)],
            output: " RUN  \(garden)\n\n ✓ tests/reminders.test.ts (12 tests) 48ms\n\n Tests  12 passed (12)", seconds: 2.2,
            ifNot: [
              .say(
                """
                I did not run the tests. The change in `src/reminders.ts` stays, and nothing was deleted.

                *This is the demo: the answer to your note was written in advance.*
                """)
            ])),
        .say(
          """
          The reminder is fixed, and all 12 tests pass.

          The app added **24 hours** to get the next day. On a day with a time change that is one hour off, so the \
          reminder came twice. It now adds one calendar day:

          ```ts
          next.setDate(next.getDate() + 1);
          ```
          """),
      ], ago: 40)
    return thread
  }

  private static let reminderDiff: JSON = [
    "path": "src/reminders.ts", "added": 1, "removed": 1,
    "hunks": [
      [
        "start": [41, 41],
        "body":
          " export function next(at: Date) {\n   const next = new Date(at);\n-  next.setHours(next.getHours() + 24);\n+  next.setDate(next.getDate() + 1);\n   return next;\n }",
      ]
    ],
  ]

  private static var photoImport: DemoThread {
    var thread = work("demo-import", "Plan the photo import", in: garden, ago: 7_400)
    thread.entries = [
      entry("user", 7_470, ["text": "I want to import photos from the camera. Make a plan first."]),
      entry("plan-mode", 7_470, ["mode": "plan"]),
      entry("thinking", 7_468, end: 7_460, ["text": "The photo page exists. The date is in each picture."]),
      tool("t1", "list_dir", ["target_directory": .string(garden + "/src")], 7_458, output: "calendar.ts\nphotos.ts\nreminders.ts"),
      tool("t2", "read_file", ["path": .string(garden + "/src/photos.ts")], 7_455, output: "export const photos = [];"),
    ]
    let file = garden + "/src/import.ts"
    wait(
      &thread,
      [
        "kind": "plan",
        "plan": """
        ## Plan

        1. Add an **import** button to the photo page
        2. Read the date from each picture
        3. Group the pictures by day

        ### Files

        - `src/photos.ts`
        - `src/import.ts` (new)

        Nothing is deleted. The old pictures stay where they are.
        """,
      ],
      [
        .answered(ifNot: [
          .say(
            """
            The plan stays a plan, and no file changes.

            *This is the demo, so the agent does not write a second plan.*
            """)
        ]),
        .entry("plan-mode", ["mode": "default"]),
        .entry(
          "plan",
          [
            "entries": [
              ["content": "Read the date from each picture", "status": "in_progress"],
              ["content": "Group the pictures by day", "status": "pending"],
              ["content": "Add the import button", "status": "pending"],
            ]
          ]),
        .call(
          DemoCall(
            name: "search_replace", input: ["file_path": .string(file)],
            fields: ["edits": [importDiff]],
            card: edit(file, "+export function byDay(photos: Photo[]) {\n+  return Map.groupBy(photos, (photo) => photo.day);\n+}"),
            ifNot: [.say("I did not write the file. The plan is still here, and you can start it later.")])),
        .say(
          """
          The first part is there: `src/import.ts` groups the pictures by day.

          *The demo ends this task here. On your own computer the agent goes on with the next step of the plan.*
          """),
      ], ago: 7_400)
    return thread
  }

  private static let importDiff: JSON = [
    "path": "src/import.ts", "create": true, "added": 3, "removed": 0,
    "hunks": [
      [
        "start": [0, 1],
        "body":
          "+export function byDay(photos: Photo[]) {\n+  return Map.groupBy(photos, (photo) => photo.day);\n+}",
      ]
    ],
  ]

  private static var settings: DemoThread {
    var thread = work("demo-settings", "Move the settings to one file", in: garden, ago: 60_000)
    thread.entries = [
      entry("user", 60_300, ["text": "Move all settings to one file and keep the old names working."]),
      entry("thinking", 60_298, end: 60_290, ["text": "First find every place that reads a setting."]),
      entry("assistant", 60_290, end: 60_288, ["text": "I start with the places that read settings today."]),
      tool("t1", "grep", ["pattern": "process.env"], 60_287, output: "src/app.ts:12\nsrc/db.ts:4"),
      tool("t2", "read_file", ["path": .string(garden + "/src/app.ts")], 60_285, output: "import { db } from './db';"),
      tool(
        "t3", "search_replace", ["file_path": .string(garden + "/src/settings.ts")], 60_280, output: "",
        ["edits": [settingsDiff]]),
      tool(
        "t4", "run_terminal_command", ["command": "yarn test settings"], 60_200,
        output: """
           FAIL  tests/settings.test.ts > keeps the old names
          AssertionError: expected undefined to be 'garden.sqlite'

           Tests  1 failed | 11 passed (12)
          """, status: "failed", ["exitCode": 1]),
      entry("assistant", 60_190, end: 60_186, ["text": "One test fails: the old name of the database is not read. I add it."]),
      tool(
        "t5", "search_replace", ["file_path": .string(garden + "/src/settings.ts")], 60_180, output: "",
        ["edits": [oldNamesDiff]]),
      tool(
        "t6", "run_terminal_command", ["command": "yarn test settings"], 60_100,
        output: " ✓ tests/settings.test.ts (12 tests) 31ms\n\n Tests  12 passed (12)"),
      entry(
        "plan", 60_050,
        [
          "entries": [
            ["content": "Find every place that reads a setting", "status": "completed"],
            ["content": "Write src/settings.ts", "status": "completed"],
            ["content": "Keep the old names working", "status": "completed"],
            ["content": "Run the tests", "status": "completed"],
          ]
        ]),
      entry(
        "assistant", 60_020, end: 60_000,
        [
          "text": """
          All settings are now in `src/settings.ts`, and the old names still work.

          - `PORT`, `DB` and `LANG` each have a default
          - The old name `DATABASE` gives the same value as `DB`

          The 12 tests pass.
          """
        ]),
      entry("turn-end", 60_000, ["stopReason": "end_turn"]),
    ]
    return thread
  }

  private static let settingsDiff: JSON = [
    "path": "src/settings.ts", "added": 3, "removed": 2,
    "hunks": [
      [
        "start": [10, 10],
        "body":
          " export const settings = {\n-  port: Number(process.env.PORT),\n-  db: process.env.DB,\n+  port: number('PORT', 3000),\n+  db: text('DB', 'garden.sqlite'),\n+  language: text('LANG', 'en'),\n };",
      ]
    ],
  ]

  private static let oldNamesDiff: JSON = [
    "path": "src/settings.ts", "added": 2, "removed": 1,
    "hunks": [
      [
        "start": [31, 31],
        "body":
          " function text(name: string, fallback: string) {\n-  return process.env[name] ?? fallback;\n+  const old = OLD_NAMES[name];\n+  return process.env[name] ?? process.env[old] ?? fallback;\n }",
      ]
    ],
  ]

  private static var names: DemoThread {
    var thread = work("demo-names", "Rename photos by date", in: nil, ago: 90_000)
    thread.entries = [
      entry("user", 90_060, ["text": "Give my photos names with the date and the time."]),
      entry("assistant", 90_050, end: 90_046, ["text": "Two things are open before I start."]),
    ]
    wait(
      &thread,
      [
        "kind": "question",
        "questions": [
          [
            "text": "How should the new names look?", "multi": false,
            "options": [
              [
                "label": "2026-12-15_0930.jpg (Recommended)", "description": "Sorts by time in every app",
                "preview": "2026-12-15_0930.jpg\n2026-12-15_0931.jpg",
              ],
              ["label": "15 December, 9.30.jpg", "description": "Easy to read, but it does not sort by time"],
            ],
          ],
          [
            "text": "Which folders?", "multi": true,
            "options": [["label": "Camera", "description": ""], ["label": "Screenshots", "description": ""]],
          ],
        ],
      ],
      [
        .answered(ifNot: [.say("I wait with the new names until I know what you want.")]),
        .say(
          """
          Thank you, that is all I need.

          *The demo ends this task here, so no photo gets a new name. On your own computer the agent shows you each \
          command before it runs.*
          """),
      ], ago: 90_000)
    return thread
  }

  private static var notes: DemoThread {
    var thread = work("demo-notes", "Update the release notes", in: website, ago: 200_000)
    thread.entries = [
      entry("user", 200_090, ["text": "Add the new calendar to the release notes."]),
      tool("t1", "read_file", ["path": .string(website + "/pages/news.md")], 200_080, output: "# News"),
      tool(
        "t2", "search_replace", ["file_path": .string(website + "/pages/news.md")], 200_060, output: "",
        [
          "edits": [
            [
              "path": "pages/news.md", "added": 2, "removed": 0,
              "hunks": [
                ["start": [1, 1], "body": " # News\n \n+- The calendar shows a whole month\n+- Tap a day to see its plants"]
              ],
            ]
          ]
        ]),
      entry(
        "assistant", 200_010, end: 200_000,
        ["text": "The notes have two new lines: the calendar shows a whole month, and a tap on a day shows its plants."]),
      entry("turn-end", 200_000, ["stopReason": "end_turn"]),
    ]
    return thread
  }
}
