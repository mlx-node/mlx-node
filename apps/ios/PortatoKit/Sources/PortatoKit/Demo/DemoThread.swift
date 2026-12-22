import Foundation

/// What the agent of the demo does next.
indirect enum DemoStep: Sendable {
  case think(String)
  case say(String)
  /// A row that is there at once.
  case entry(String, [String: JSON])
  /// Opens its card first when the permission mode asks.
  case call(DemoCall)
  case run(DemoCall)
  /// Waits for the person. `ifNot` takes the place of the steps that follow when the person says no.
  case ask(JSON, ifNot: [DemoStep])
  case answered(ifNot: [DemoStep])
  /// An answer with views that the engine recorded, one event every `seconds`.
  case replay(UiFixture.Name, seconds: Double = 0.12)
}

/// One tool call of a script.
struct DemoCall: Sendable {
  var name: String
  var input: JSON
  var output = ""
  var seconds = 0.6
  /// More fields of its row.
  var fields: [String: JSON] = [:]
  /// The permission card; null for a call that never asks.
  var card: JSON = nil
  /// What follows when the person denies the call with a note.
  var ifNot: [DemoStep] = []

  /// "Always allow" counts for all edits, or for the same command.
  var grant: String { input.command.string ?? "edit" }
}

/// One conversation of the demo, as a host keeps it.
struct DemoThread: Sendable {
  var id: String
  var mode: ChatMode
  var title: String
  /// The Work folder.
  var folder: String?
  var permission = PermissionMode.ask
  var model = DemoData.defaultModel
  var thinking = "medium"
  var updatedAt = Date.now
  var entries: [JSON] = []
  var cards: [JSON] = []
  var marks: [JSON] = []
  var queue: [JSON] = []
  /// Why the queue waits for the person.
  var held: String?
  /// The answer that runs now; null without one.
  var turn: JSON = nil
  /// What the person allowed for the whole conversation: ``DemoCall/grant``.
  var allowed: Set<String> = []
  var steps: [DemoStep] = []
  var lastEnd: JSON = nil
  var fork: JSON = nil
  var neverRules = 0
  var rewindEnd: JSON = .null
  var seq = 1
  /// Fields of `sync` that no conversation of the demo has.
  var more: [String: JSON] = [:]
  /// The views of the answers. The demo is a host that builds them, so every stream gets them. Personal has none.
  var ui = UiTrees()

  init(_ id: String, _ mode: ChatMode, _ title: String, ago: Double = 0) {
    self.id = id
    self.mode = mode
    self.title = title
    updatedAt = .now - ago
  }

  var isBusy: Bool { !turn.isNull }

  /// Auto runs edits by itself, as on a real host.
  func asks(for call: DemoCall) -> Bool {
    !allowed.contains(call.grant) && (permission == .ask || (permission == .auto && call.card.access != "edit"))
  }

  /// The places of the messages that started an answer.
  var prompts: [Int] {
    entries.indices.filter {
      entries[$0].kind.string == "user" && entries[$0].interjection.bool != true && entries[$0].note.bool != true
    }
  }

  var isPlanning: Bool { entries.last { $0.kind.string == "plan-mode" }?.mode.string == "plan" }

  var conversation: JSON {
    let at = DemoData.time(updatedAt)
    return [
      "id": .string(id), "mode": .string(mode.rawValue), "title": .string(title),
      "cwd": folder.map(JSON.string) ?? .null, "noFolder": .bool(mode == .work && folder == nil),
      "modelId": .string(model), "createdAt": at, "updatedAt": at, "permissionMode": .string(permission.rawValue),
      "thinking": .string(thinking), "userHooks": false, "turns": .number(Double(prompts.count)), "hot": true,
      "neverRules": .number(Double(neverRules)), "forkOf": fork,
    ]
  }

  var queueState: JSON {
    [
      "items": .array(queue), "count": .number(Double(queue.count)),
      "held": held.map { ["why": .string($0)] } ?? .null,
    ]
  }

  var sync: JSON {
    let fields: [String: JSON] = [
      "type": "sync", "seq": .number(Double(seq)), "conversation": conversation, "entries": .array(entries),
      "turns": [], "turn": turn, "interactions": .array(cards), "permissionMarks": .array(marks), "notices": [],
      "runs": [], "live": [:], "commands": [], "lastEnd": lastEnd, "queue": queueState, "rewindEnd": rewindEnd,
      "ui": ui.snapshot,
    ]
    return .object(fields.merging(more) { $1 })
  }

  /// How full the model's window is: the fixed parts of a real host, and the words of this conversation.
  var context: JSON {
    func tokens(_ kind: String, _ field: String = "text") -> Double {
      let words = entries.filter { $0.kind.string == kind }.map { $0[field].string?.count ?? 0 }
      return Double(words.reduce(0, +) / 4)
    }
    let kinds: [String: Double] = [
      "user": tokens("user"), "replies": tokens("assistant"), "thinking": tokens("thinking"),
      "toolCalls": tokens("tool", "input"), "toolResults": tokens("tool", "output"),
    ]
    let (system, tools) = mode == .work ? (6_200.0, 11_800.0) : (900.0, 1_400.0)
    return [
      "used": .number(system + tools + kinds.values.reduce(0, +)), "measured": true,
      "parts": [
        "systemTokens": .number(system), "toolTokens": .number(tools), "autoCompactPercent": 85,
        "kinds": .object(kinds.mapValues(JSON.number)),
      ],
    ]
  }
}
