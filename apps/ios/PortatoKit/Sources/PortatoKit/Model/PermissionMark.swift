import Foundation

/// One line of a conversation's permission record.
public struct PermissionMark: Sendable, Equatable {
  public enum Body: Sendable, Equatable {
    /// `by`: `user`, `restart`, `record-failed`, `default`.
    case mode(PermissionMode, from: PermissionMode, by: String)
    /// Auto or Bypass allowed a call without a card.
    case allowed(mode: PermissionMode, toolCallId: String)
    /// The person denied a call with a note, or a never-allow rule denied it. `words` is nil when the rule is gone.
    case denied(toolCallId: String, byRule: Bool, ruleId: String?, words: String?)
    /// Settings files of the agent changed while the mode was not Ask.
    case settings(changed: [String])
    case rewind(files: Int)
    /// `outcome`: `accept`, `decline`, `cancel`, `expired`, `completed`.
    case mcp(server: String, isLink: Bool, outcome: String)
  }
  public var at: Date
  public var body: Body

  public init?(_ json: JSON) {
    at = json.at.date ?? .distantPast
    switch json.kind.string {
    case "mode":
      guard let mode = json.mode.string.flatMap(PermissionMode.init) else { return nil }
      body = .mode(
        mode, from: json.from.string.flatMap(PermissionMode.init) ?? .ask, by: json.by.string ?? "user")
    case "allowed":
      guard let id = json.toolCallId.string else { return nil }
      body = .allowed(mode: json.mode.string == "bypass" ? .bypass : .auto, toolCallId: id)
    case "denied":
      guard let id = json.toolCallId.string else { return nil }
      body = .denied(
        toolCallId: id, byRule: json.by.string == "rule", ruleId: json.ruleId.string, words: json.words.string)
    case "settings": body = .settings(changed: json.changed.array.compactMap(\.string))
    case "rewind": body = .rewind(files: json.files.int ?? 0)
    case "mcp":
      body = .mcp(
        server: json.server.string ?? "", isLink: json.mode.string == "url", outcome: json.outcome.string ?? "")
    default: return nil
    }
  }

  /// The tool call that the line is about.
  public var toolCallId: String? {
    switch body {
    case .allowed(_, let id), .denied(let id, _, _, _): id
    default: nil
    }
  }
}
