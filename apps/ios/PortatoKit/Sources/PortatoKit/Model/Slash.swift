/// A message that starts with `/`, read by the rules of `packages/dashboard/src/chat/commands.ts`. The host refuses a
/// command that is not allowed.
public enum Slash {
  /// What the app does itself.
  public enum AppCommand: String, Sendable, CaseIterable { case compact, context, fork, plan, recap, rewind }

  private static let aliases: [String: AppCommand] = ["usage": .context, "cost": .context, "undo": .rewind]
  /// Only the desktop app has these.
  private static let desktopOnly: Set<String> = ["export-for-debug", "perf-metrics"]
  private static let blocked: Set<String> = [
    "always-approve", "yolo", "hooks-trust", "hooks-list", "hooks-add", "hooks-remove", "hooks-untrust", "plugins",
    "plugin", "reload-plugins", "memory", "mem", "flush", "dream", "feedback", "session-info", "status", "info",
  ]

  public enum Reading: Sendable, Equatable {
    /// Plain text.
    case text
    /// The app runs it. `rest` is what follows the command.
    case app(AppCommand, rest: String)
    /// The agent runs it.
    case agent(String)
    /// No one runs it here. The name is empty for a bare `/`.
    case refused(String)
  }

  private static func isSpace(_ scalar: Unicode.Scalar) -> Bool { scalar.properties.isWhitespace }

  /// What follows the `/` while the person types the name; nil once a space follows it, and for other text.
  public static func typed(_ draft: String) -> String? {
    let scalars = draft.unicodeScalars.drop(while: isSpace)
    guard scalars.first == "/" else { return nil }
    let name = scalars.dropFirst()
    return name.contains(where: isSpace) ? nil : String(name)
  }

  /// `names` are the commands that the conversation may send; nil when the host did not say yet.
  public static func read(_ text: String, mode: ChatMode, names: [String]?) -> Reading {
    let scalars = text.unicodeScalars.drop(while: isSpace)
    guard scalars.first == "/" else { return .text }
    let word = scalars.dropFirst().prefix { !isSpace($0) }
    let name = String(word).lowercased()
    let rest = String(scalars[word.endIndex...].drop(while: isSpace))
    if let command = AppCommand(rawValue: name) ?? aliases[name] {
      return command == .plan && mode == .chat ? .refused(name) : .app(command, rest: rest)
    }
    let isWrong = name.isEmpty || name.contains("/") || name.contains("\\")
    if isWrong || mode == .chat || blocked.contains(name) || desktopOnly.contains(name) { return .refused(name) }
    // The host takes `user:commit` for the skill `commit`, but lists the short name only.
    if let names, !name.contains(":"), !names.contains(where: { $0.lowercased() == name }) { return .refused(name) }
    return .agent(name)
  }
}
