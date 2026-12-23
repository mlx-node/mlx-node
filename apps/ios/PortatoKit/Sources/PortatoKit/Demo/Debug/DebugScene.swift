#if DEBUG
  import Foundation

  extension HostSession {
    /// A host that shows one debug screen: `-demoScreen <name>`.
    public static func debug(host: SavedHost, picture: Data, screen: String) -> HostSession {
      HostSession(host: host, channel: DemoChannel(DemoScene(screen: screen), picture: picture))
    }
  }

  extension DemoScene {
    private static let titles = [
      "work-approval": "Fix the watering reminder", "work-rows": "Move the settings to one file",
      "work-plan": "Plan the photo import", "work-question": "Rename photos by date",
      "work-mcp": "Update the release notes for the next version of the website",
      "work-web": "Why does the build fail on Linux?", "chat-table": "Compare three small cameras",
      "chat-photo": "What plant is this?", "chat-mail": "Answer the landlord",
    ]

    init(screen: String) {
      self.init()
      self.screen = screen
      isOffline = screen.hasSuffix("offline")
      isEngineOn = screen != "engine-stopped" && screen != "new-stopped" && screen != "images-stopped"
      if screen.hasPrefix("images-") { images = .init(rawValue: String(screen.dropFirst(7))) ?? .gallery }
      if screen.hasPrefix("personal-") { personal = .init(rawValue: String(screen.dropFirst(9))) ?? .ready }
      gmail = DemoData.gmail
      requests = [["session": "work-reading", "phase": "prefill", "prefillDone": 12_400, "prefillTotal": 48_000]]
      let isOne = (screen.hasPrefix("work-") || screen.hasPrefix("chat-")) && Self.titles[screen] == nil
      let ids = screen == "empty" ? [] : Self.titles.keys.sorted() + (isOne ? [screen] : [])
      threads = ids.map { id in
        var thread = DemoData.debugThread(id)
        thread.title = Self.titles[id] ?? thread.title
        if thread.mode == .work { thread.folder = DemoData.garden }
        return thread
      }
    }
  }

  extension DemoChannel {
    /// The answers that only a debug screen needs; nil for a call that the demo answers itself.
    func debug(_ method: String, _ route: [String], _ body: JSON) throws(RemoteError) -> JSON? {
      guard !scene.screen.isEmpty, route.count > 3 else { return nil }
      let id = route[3], rest = Array(route.dropFirst(4))
      if route[1] == "gmail", route[2] == "conversations" { return mail(id, rest, body) }
      if route[1] == "sessions" {
        let picture: JSON = ["data": pictures["\(DemoData.pictureRef).0"].map(JSON.string) ?? .null]
        return route.contains("pictures") ? picture : ["pictures": [picture]]
      }
      guard route[2] == "conversations" else { return nil }
      switch (method, rest.first) {
      case ("POST", "interactions"):
        guard scene.screen == "work-mcp", body.mcp.string == "accept", (body.values[0].string ?? "").count < 4
        else { return nil }
        return ["fields": [["code": "minLength", "n": 4]]]
      case ("GET", "never"):
        return [
          "rules": [
            ["id": "n1", "words": "git push --force", "at": DemoData.time(90_000)],
            ["id": "n2", "words": "rm -rf dist", "at": DemoData.time(400_000)],
          ]
        ]
      case ("GET", "context"): return DemoData.contextUse
      case ("POST", "rewind"): return rest.last == "plan" ? DemoData.rewind(isWork: threads[id]?.mode == .work) : nil
      case ("POST", "recap"), ("POST", "compact"):
        let isRecap = rest[0] == "recap", name = isRecap ? "recap" : "compaction"
        send(id, ["type": .string(name), name: ["startedAt": DemoData.time(0)]])
        Task {
          await wait(2)
          if !isRecap { push(id, "compaction", ["outcome": "done", "tokensBefore": 96_400, "tokensAfter": 14_000]) }
          send(id, ["type": .string(name), name: nil, "end": isRecap ? "none" : "compacted"])
        }
      case ("POST", "subagents"):
        return rest.last == "watch" ? ["entries": .array(DemoData.feed), "live": true] : ["result": "sent"]
      case ("DELETE", "subagents"): break
      case ("POST", "goal"):
        guard let index = threads[id]?.entries.firstIndex(where: { $0.kind.string == "goal" }) else { return nil }
        let status = body.action.string == "pause" ? "user_paused" : body.action.string == "clear" ? "cleared" : "active"
        set(id, index, ["status": .string(status)])
      default: return nil
      }
      return [:]
    }

    private func mail(_ id: String, _ rest: [String], _ body: JSON) -> JSON {
      var records = threads[id]?.more["mail"]?.object ?? [:]
      if rest.count > 2 {
        var record = body.object ?? [:]
        record["state"] = rest[2] == "send" ? "sent" : "discarded"
        record["at"] = DemoData.time(0)
        records[rest[1]] = .object(record)
        threads[id]?.more["mail"] = .object(records)
        return ["draft": .object(record)]
      }
      if id == "chat-sent" {
        records["m3"] = ["state": "unknown", "at": DemoData.time(20), "account": "mia@example.com"]
      }
      return ["drafts": .object(records)]
    }
  }
#endif
