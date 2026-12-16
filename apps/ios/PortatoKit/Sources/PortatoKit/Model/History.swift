import Foundation

public enum RewindMode: String, Sendable { case all, conversation, files }

/// What a rewind to one message would do.
public struct RewindPlan: Sendable, Equatable {
  public struct File: Sendable, Equatable {
    public enum State: String, Sendable { case clean, modified, deleted, created }
    public var path: String
    public var state: State
  }
  /// Names the conversation as the host read it. The host refuses a rewind with an old one.
  public var token: String
  public var steps: Int
  public var commands: Int
  public var schedules: Int
  public var runs: Int
  public var hasAttachments: Bool
  public var files: [File]
  public var filesMore: Int
  public var fileCount: Int { files.count + filesMore }
  public var conflicts: Int { files.count { $0.state != .clean } }

  init?(_ json: JSON) {
    guard let token = json.token.string else { return nil }
    self.token = token
    steps = json.removes.steps.int ?? 0
    commands = json.background.commands.int ?? 0
    schedules = json.background.schedules.int ?? 0
    runs = json.background.runs.int ?? 0
    hasAttachments = json.attachments.bool ?? false
    files = json.files.array.map {
      File(path: $0.path.string ?? "", state: $0.state.string.flatMap(File.State.init) ?? .modified)
    }
    filesMore = json.filesMore.int ?? 0
  }
}

/// How a rewind ended. `number` counts the rewinds of one run of the host, so the same end is read once.
public struct RewindEnd: Sendable, Equatable {
  /// `done`, `partial`, `changed`, `refused`, `tasks`, `stopped`, `failed`, `load-slow`.
  public var outcome: String
  public var number: Int
  public var mode: RewindMode
  public var restored: Int
  public var failed: [String]
  public var failedMore: Int
  public var isBrowserTabOpen: Bool

  init?(number: JSON, _ json: JSON) {
    guard let number = number.int, let outcome = json.outcome.string else { return nil }
    self.number = number
    self.outcome = outcome
    mode = json.mode.string.flatMap(RewindMode.init) ?? .conversation
    restored = json.restored.int ?? 0
    failed = json.failed.array.compactMap(\.string)
    failedMore = json.failedMore.int ?? 0
    isBrowserTabOpen = json.browserCloseFailed.bool ?? false
  }
}

/// The end of a Compact now or a Recap that a person asked for. A new value comes for each end.
public struct HistoryEnd: Sendable, Equatable {
  public enum Work: Sendable { case compact, recap }
  public var work: Work
  /// Compact: `compacted`, `stopped`, `failed`, `load-slow`. Recap: `shown`, `none`, `off`, `cancelled`, `failed`,
  /// `load-slow`.
  public var outcome: String
  public var seq: Int
}

/// How full the model's window is, and with what.
public struct ContextUse: Sendable, Equatable {
  public struct Part: Sendable, Equatable {
    public enum Kind: String, Sendable {
      case system, tools, files, summary, user, attachments, pictures, replies, thinking, toolCalls, toolResults
      case background
    }
    public var kind: Kind
    public var tokens: Int
  }
  public var used: Int?
  public var isMeasured: Bool
  /// Empty when the host has no parts: the conversation is not loaded in the agent.
  public var parts: [Part]
  /// Where the agent compacts by itself, 0 to 100 of the window.
  public var autoCompactPercent: Double?

  init(_ json: JSON) {
    used = json.used.int
    isMeasured = json.measured.bool ?? false
    let all = json.parts, kinds = all.kinds
    autoCompactPercent = all.autoCompactPercent.double
    var found: [Part] = []
    func add(_ kind: Part.Kind, _ tokens: Int?) { if let tokens, tokens > 0 { found.append(Part(kind: kind, tokens: tokens)) } }
    add(.system, all.systemTokens.int)
    add(.tools, all.toolTokens.int)
    add(.files, ["rules", "skills", "mcp"].compactMap { all.files[$0].int }.reduce(0, +))
    add(.summary, all.summaryTokens.int)
    let words: [Part.Kind] = [
      .user, .attachments, .pictures, .replies, .thinking, .toolCalls, .toolResults, .background,
    ]
    for kind in words { add(kind, kinds[kind.rawValue].int) }
    parts = found
  }
}

/// A command that the conversation may send as typed (Work).
public struct AgentCommand: Sendable, Equatable, Identifiable {
  public enum Kind: String, Sendable { case builtin, skill, workflow }
  public var name: String
  public var kind: Kind
  public var about: String
  /// The words it takes.
  public var hint: String?
  public var id: String { name }

  public init(name: String, kind: Kind, about: String, hint: String?) {
    self.name = name
    self.kind = kind
    self.about = about
    self.hint = hint
  }

  init?(_ json: JSON) {
    guard let name = json.name.string else { return nil }
    self.init(
      name: name, kind: json.kind.string.flatMap(Kind.init) ?? .skill, about: json.description.string ?? "",
      hint: json.hint.string)
  }
}

/// A rule that denies a command in one Work folder.
public struct NeverRule: Sendable, Equatable, Identifiable {
  public var id: String
  public var words: String
  public var at: Date

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    words = json.words.string ?? ""
    at = json.at.date ?? .now
  }
}
