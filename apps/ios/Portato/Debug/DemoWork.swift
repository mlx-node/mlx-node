#if DEBUG
  import PortatoKit
  import UIKit

  /// Conversations with background work, emails and ends that need an action.
  nonisolated extension DemoData {
    static func special(_ id: String) -> DemoThread? {
      switch id {
      case "work-live", "work-activity", "work-agent", "work-goal": live(id)
      case "work-rewind", "work-context", "work-ended", "work-slash", "work-never": idle(id)
      case "chat-mail", "chat-sent": mail(id)
      case "chat-cut", "chat-gone", "chat-rewind", "chat-context", "chat-attach", "chat-recap": ended(id)
      default: nil
      }
    }

    private static func live(_ id: String) -> DemoThread {
      var thread = DemoThread(id: id, isWork: true, title: "Compare every screen")
      thread.isHot = true
      thread.isBusy = id != "work-goal"
      thread.neverRules = 2
      thread.entries = [
        entry("user", 900, ["text": "Open each screen on both phones, compare them, and fix what is different."]),
        entry(
          "goal", 890,
          [
            "goalId": "g", "objective": "Every screen looks the same on both phones",
            "status": id == "work-goal" ? "user_paused" : "active", "tokensUsed": 182_000, "tokenBudget": 400_000,
            "elapsedMs": 610_000, "asOf": time(40),
          ]),
        tool("w", "workflow", ["source": ["name": "Check every screen"]], 600, output: "started", ["run": ["id": "r", "kind": "launch"]]),
        entry("subagent", 590, end: 480, agent("a1", "List the screens", "completed", run: "r", ms: 110_000, tokens: 18_000)),
        entry("subagent", 470, end: 300, agent("a2", "Compare Settings", "completed", run: "r", ms: 170_000, tokens: 42_000)),
        entry("subagent", 468, end: 310, agent("a3", "Compare Chat", "failed", run: "r", ms: 158_000, tokens: 39_000)),
        entry("subagent", 300, agent("a4", "Compare Chat", nil, run: "r", retry: "a3")),
        entry("subagent", 290, agent("a5", "Compare Engine", nil, run: "r")),
        entry(
          "workflow", 600,
          [
            "runId": "r", "name": "Check every screen", "status": "active",
            "objective": "Open each screen and compare it", "elapsedMs": 540_000, "agentsUsed": 5, "agentBudget": 12,
            "currentPhase": "Compare", "updatedTs": time(60),
            "phases": [
              ["title": "List the screens", "state": "done"], ["title": "Compare", "state": "active"],
              ["title": "Report", "state": "pending"],
            ],
          ]),
        entry("subagent", 240, agent("c2", "Look for old color names", nil)),
        tool(
          "t1", "run_terminal_command", ["command": "yarn dev --port 5173"], 220, output: "ready",
          ["task": ["id": "b1", "kind": "command", "label": "yarn dev --port 5173"]]),
        tool(
          "t2", "monitor", ["command": "tail -f build.log"], 200, output: "started",
          ["task": ["id": "b2", "kind": "monitor", "label": "Errors in build.log"]]),
        tool(
          "t3", "schedule", ["prompt": "Check the build"], 190, output: "ok",
          ["schedule": ["id": "s1", "prompt": "Check whether the build is green", "repeat": "every 10 minutes", "nextTs": time(-420)]]),
        entry(
          "plan", 180,
          [
            "entries": [
              ["content": "List the screens", "status": "completed"],
              ["content": "Compare them on both phones", "status": "in_progress"],
              ["content": "Fix the differences", "status": "pending"],
            ]
          ]),
        tool("t4", "mlx_browser__browser_open", ["url": "http://localhost:5173/settings"], 90, output: "did: opened"),
        tool("t5", "mlx_browser__browser_screenshot", [:], 80, output: "ok", ["pictures": [["n": 0]]]),
        tool("t6", "run_terminal_command", ["command": "git diff --stat"], 70, output: " 3 files changed"),
      ]
      if id == "work-goal" { thread.entries.append(entry("turn-end", 60, ["stopReason": "end_turn"])) }
      thread.live = [
        "helpers": [
          helper("a4", "tool", "Compare the chat list", 12, 41), helper("a5", "thinking", "", 8, 22),
          helper("c2", "writing", "", 14, 37),
        ],
        "agents": [
          ["childId": "a4", "run": "r", "attempts": ["a3", "a4"], "stopping": false, "messages": "no-address"],
          ["childId": "a5", "run": "r", "attempts": ["a5"], "stopping": false, "messages": "no-address"],
          ["childId": "c2", "attempts": ["c2"], "stopping": false, "messages": "on"],
        ],
        "tasks": [
          ["id": "b1", "stopping": false],
          [
            "id": "b2", "stopping": false, "events": 7,
            "recent": [
              ["at": time(80), "text": "error TS2304: Cannot find name 'Theme'"],
              ["at": time(30), "text": "error TS2551: Property 'colour' does not exist"],
            ],
          ],
        ],
        "schedules": [["id": "s1", "nextTs": time(-420)]], "stoppedByYou": [],
      ]
      thread.runs = [["runId": "r", "name": "Check every screen", "status": "active", "live": true]]
      thread.commands = commands
      return thread
    }

    private static func agent(
      _ id: String, _ what: String, _ status: String?, run: String? = nil, ms: Double? = nil, tokens: Double? = nil,
      retry: String? = nil
    ) -> [String: JSON] {
      var fields: [String: JSON] = ["childId": .string(id), "type": "explore", "description": .string(what)]
      if let status { fields["status"] = .string(status) }
      if let run { fields["run"] = .string(run) }
      if let ms { fields["durationMs"] = .number(ms) }
      if let tokens { fields["tokensUsed"] = .number(tokens) }
      if let retry { fields["retryOf"] = .string(retry) }
      return fields
    }

    private static func helper(_ id: String, _ kind: String, _ title: String, _ calls: Double, _ percent: Double) -> JSON {
      [
        "childId": .string(id), "turns": 6, "toolCalls": .number(calls), "contextPct": .number(percent), "errors": 0,
        "failedCalls": 1, "at": time(2), "now": ["kind": .string(kind), "title": .string(title)],
      ]
    }

    private static let commands: JSON = [
      ["name": "compact", "kind": "builtin", "description": "Summarize older messages"],
      ["name": "goal", "kind": "builtin", "description": "Work until a goal is done", "hint": "<goal>"],
      ["name": "deep-research", "kind": "workflow", "description": "Search, read and check many pages", "hint": "<question>"],
      ["name": "release-notes", "kind": "skill", "description": "Write the release notes from the merged changes"],
      ["name": "code-review", "kind": "skill", "description": "Read the changes and look for defects"],
    ]

    private static func idle(_ id: String) -> DemoThread {
      var thread = DemoThread(id: id, isWork: true, title: "Fix the watering reminder")
      thread.isHot = true
      thread.neverRules = 2
      thread.commands = commands
      thread.entries = [
        entry("user", 300, ["text": "The watering reminder fires twice on days with a time change. Find out why and fix it."]),
        tool("t1", "grep", ["pattern": "nextReminder"], 290, output: "src/reminders.ts:41"),
        tool("t2", "run_terminal_command", ["command": "yarn test reminders"], 280, output: "Tests  12 passed"),
        entry("assistant", 270, end: 250, ["text": "The scheduler added 24 hours. It now adds one calendar day, and the tests pass."]),
        entry("turn-end", 250, ["stopReason": "end_turn"]),
      ]
      if id == "work-ended" {
        thread.entries += [
          entry("user", 60, ["text": "Now do the same for the fertilizer reminder."]),
          entry("assistant", 55, end: 50, ["text": "I look at"]),
          entry("turn-end", 50, ["stopReason": "cancelled"]),
        ]
      }
      return thread
    }

    private static func ended(_ id: String) -> DemoThread {
      var thread = DemoThread(id: id, isWork: false, title: "A long story about a lighthouse")
      thread.entries = [
        entry("user", 90, ["text": "Write a long story about a lighthouse keeper who collects clocks."]),
        entry("assistant", 84, end: 60, ["text": "The lamp turned once every nine seconds. Ansel had set all forty clocks by it, and no clock in the tower had ever agreed with another. On the first night of"]),
        entry("turn-end", 60, id == "chat-cut" ? ["stopReason": "max_tokens", "lengthLimit": true] : ["stopReason": "end_turn"]),
      ]
      if id == "chat-gone" {
        thread.entries.append(entry("user", 40, ["text": "Now a short version."]))
        thread.lastEnd = [
          "outcome": "refused",
          "failure": ["code": "model-unavailable", "message": "Qwen3.8-27B-Q8 is not on this computer any more."],
        ]
      }
      return thread
    }

    private static func mail(_ id: String) -> DemoThread {
      var thread = DemoThread(id: id, isWork: false, title: "Answer the landlord")
      let letter = "Hello Ms. Weber,\n\nTuesday at 10:00 works for me. Please ring the bell twice.\n\nKind regards,\nMia"
      thread.entries = [
        entry("user", 90, ["text": "Answer the landlord: Tuesday at 10 is fine."]),
        tool("m0", "mlx_gmail__gmail_search", ["query": "landlord"], 88, output: "1 thread"),
        tool("m1", "mlx_gmail__gmail_read", ["threadId": "th"], 85, output: "From: …"),
        tool(
          id == "chat-sent" ? "m3" : "m2", "mlx_gmail__gmail_draft",
          ["to": "weber@example.com", "subject": "Re: Heating check", "body": .string(letter), "threadId": "th"], 80,
          output: "GMAIL_DRAFT shown\nfrom: mia@example.com\nThe person decides."),
        entry("assistant", 79, end: 70, ["text": "The reply is ready. You can change it before you send it."]),
        entry("turn-end", 70, ["stopReason": "end_turn"]),
      ]
      return thread
    }

    static let feed: [JSON] = [
      entry("user", 240, ["text": "Search the project for color names from the old palette. List each file and line."]),
      entry("thinking", 238, end: 230, ["text": "The old palette has names like brandBlue and paper."]),
      tool("f1", "grep", ["pattern": "brandBlue|paper"], 228, output: "src/theme.ts:12\nsrc/card.ts:88"),
      tool("f2", "read_file", ["path": "/Users/mia/Code/garden-app/src/card.ts"], 220, output: "…"),
      entry("assistant", 210, ["text": "Two files still use the old names: `src/theme.ts` and `src/card.ts`. I look at the mobile app next."]),
    ]

    static let providers: JSON = [
      "search": "duckduckgo", "firecrawl": false,
      "providers": [
        ["id": "duckduckgo", "role": "search", "configured": true], ["id": "exa", "role": "search", "configured": true],
        ["id": "deepseek", "role": "search", "configured": false], ["id": "brave", "role": "search", "configured": false],
        ["id": "firecrawl", "role": "fetch", "configured": false],
      ],
    ]

    static let gmail: JSON = [
      "sendsEnded": 0,
      "accounts": [
        [
          "email": "mia@example.com", "status": "connected", "canRead": true, "canSend": true, "useInChat": true,
          "useInWork": false,
        ]
      ],
    ]

    static func git(current: String) -> JSON {
      let names = ["main", "claude/reminders", "photo-import", "release/1.4"]
      return [
        "kind": "repo", "head": ["branch": .string(current)], "total": 64, "busy": 0, "changes": 0,
        "branches": .array(
          names.map { name in
            var branch: [String: JSON] = ["name": .string(name), "current": .bool(name == current)]
            if name == "release/1.4" { branch["elsewhere"] = "/Users/mia/Code/garden-release" }
            return .object(branch)
          }),
      ]
    }

    static let contextUse: JSON = [
      "used": 96_400, "measured": true,
      "parts": [
        "systemTokens": 6_200, "toolTokens": 11_800, "summaryTokens": 8_300, "autoCompactPercent": 85,
        "files": ["rules": 3_100, "skills": 900, "mcp": 400],
        "kinds": [
          "user": 4_100, "attachments": 6_000, "replies": 12_400, "thinking": 9_200, "toolCalls": 5_100,
          "toolResults": 28_300, "background": 600,
        ],
      ],
    ]

    static func rewind(isWork: Bool) -> JSON {
      guard isWork else { return ["token": "k", "removes": ["steps": 1], "background": [:], "files": []] }
      return [
        "token": "k", "removes": ["steps": 4], "background": ["commands": 1, "schedules": 0, "runs": 2],
        "attachments": true, "filesMore": 0,
        "files": [
          ["path": "/Users/mia/Code/garden-app/src/reminders.ts", "state": "clean"],
          ["path": "/Users/mia/Code/garden-app/src/calendar.ts", "state": "modified"],
          ["path": "/Users/mia/Code/garden-app/tests/reminders.test.ts", "state": "clean"],
        ],
      ]
    }
  }
#endif
