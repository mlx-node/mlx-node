import PortatoKit
import SwiftUI

/// The icon and the words of one tool call. The rules are those of `workCallOf` in
/// `packages/dashboard/ui/src/lib/work-tools.ts`.
struct ToolLabel: Equatable {
  struct Words: Equatable {
    var running: String
    var done: String
    var failed: String
    init(_ running: String, _ done: String, _ failed: String) {
      self.running = running
      self.done = done
      self.failed = failed
    }
  }
  var icon: String
  var words: Words?
  /// What the verb is about; the whole label when there are no words.
  var object: String
  var isCode = false
  /// The whole command, path or query.
  var whole: String?
  var wholeTitle = "Input"

  init(_ tool: ToolCall, folder: String?) {
    let call = Self.unwrap(tool)
    self = Self.known(call.name, call.input, tool, folder) ?? Self.other(tool, call.name)
  }

  private init(_ icon: String, _ words: Words?, _ object: String) {
    self.icon = icon
    self.words = words
    self.object = object
  }

  func verb(_ tool: ToolCall) -> String? {
    words.map { tool.isRunning ? $0.running : tool.isFailed ? $0.failed : $0.done }
  }

  /// An MCP call comes by its own name, or inside `use_tool`.
  private static func unwrap(_ tool: ToolCall) -> (name: String, input: JSON) {
    let input = tool.input.flatMap { try? JSON(text: $0) } ?? .null
    if let inner = input.tool_name.string, tool.name == "use_tool" || inner == tool.name {
      let fields = input.tool_input
      return (inner, fields.string.flatMap { try? JSON(text: $0) } ?? fields)
    }
    return (tool.name, input)
  }

  private static func known(_ name: String, _ input: JSON, _ tool: ToolCall, _ folder: String?) -> ToolLabel? {
    if !tool.questions.isEmpty {
      let count = tool.questions.count
      return ToolLabel("questionmark.bubble", nil, count == 1 ? "Asked 1 question" : "Asked \(count) questions")
    }
    switch name {
    case "run_terminal_command":
      guard let command = input.command.string, !command.isEmpty else { return nil }
      var label = ToolLabel(
        "terminal", Words("Running", "Ran", "Command failed"),
        PlainText.cutMiddle(PlainText.firstLine(command), to: 80))
      label.isCode = true
      label.whole = PlainText.visible(command)
      label.wholeTitle = "Command"
      return label
    case "search_replace", "write":
      guard let path = input.file_path.string ?? input.path.string ?? tool.edits.first?.path else { return nil }
      return file("pencil", Words("Editing", "Edited", "Edit failed"), path, folder)
    case "read_file":
      guard let path = input.path.string ?? input.file_path.string ?? input.target_file.string else { return nil }
      return file("doc.text", Words("Reading", "Read", "Read failed"), path, folder)
    case "list_dir":
      guard let path = input.target_directory.string ?? input.path.string else { return nil }
      return file("folder", Words("Listing", "Listed", "List failed"), path, folder)
    case "grep":
      guard let pattern = input.pattern.string else { return nil }
      return quoted("magnifyingglass", Words("Searching files", "Searched files", "Search failed"), pattern, "Pattern")
    case "mlx_web__web_search":
      guard let query = input.query.string else { return nil }
      return quoted("globe", Words("Searching", "Searched", "Search failed"), query, "Query")
    case "mlx_web__web_fetch":
      guard let url = input.url.string else { return nil }
      var label = ToolLabel("globe", Words("Reading", "Read", "Could not read"), host(url))
      label.whole = PlainText.visible(url)
      label.wholeTitle = "Address"
      return label
    case "mlx_gmail__gmail_search":
      return ToolLabel("envelope", Words("Searching Gmail", "Searched Gmail", "Gmail search failed"), "")
    case "mlx_gmail__gmail_read":
      return ToolLabel("envelope", Words("Reading", "Read", "Could not read"), "Email thread")
    case "mlx_gmail__gmail_draft":
      return ToolLabel("envelope", Words("Drafting", "Draft email", "Could not draft"), "")
    case "mlx_logins__list_logins":
      let site = PlainText.oneLine(input.site.string ?? "")
      return ToolLabel("key", nil, "Looking for \(site) in the Password book")
    case "mlx_logins__fill_login": return ToolLabel("key", nil, "Asking to sign in")
    case "exit_plan_mode": return ToolLabel("list.bullet.clipboard", nil, "Plan review")
    default: return name.hasPrefix("mlx_browser__browser_") ? browser(name, input) : nil
    }
  }

  private static func browser(_ name: String, _ input: JSON) -> ToolLabel? {
    let page = "macwindow"
    switch name.dropFirst("mlx_browser__browser_".count) {
    case "open":
      var label = ToolLabel(page, Words("Opening", "Opened", "Could not open"), host(input.url.string ?? "a page"))
      label.whole = input.url.string.map(PlainText.visible)
      label.wholeTitle = "Address"
      return label
    case "snapshot", "read":
      return ToolLabel(page, Words("Reading the page", "Read the page", "Could not read the page"), "")
    case "click": return ToolLabel(page, Words("Clicking", "Clicked", "Could not click"), "on the page")
    case "type": return ToolLabel(page, Words("Typing in", "Typed in", "Could not type in"), "the page")
    case "press":
      return ToolLabel(
        page, Words("Pressing", "Pressed", "Could not press"), PlainText.oneLine(input.key.string ?? "a key"))
    case "scroll": return ToolLabel(page, Words("Scrolling", "Scrolled", "Could not scroll"), "")
    case "back": return ToolLabel(page, Words("Going back", "Went back", "Could not go back"), "")
    case "screenshot":
      return ToolLabel(page, Words("Taking a screenshot", "Took a screenshot", "Could not take a screenshot"), "")
    default: return nil
    }
  }

  private static func other(_ tool: ToolCall, _ name: String) -> ToolLabel {
    let title = PlainText.oneLine(tool.title)
    let label = title.isEmpty ? PlainText.oneLine(name) : title
    if let server = tool.server { return ToolLabel("powerplug", nil, "\(PlainText.oneLine(server)): \(label)") }
    return ToolLabel("hammer", nil, label)
  }

  private static func file(_ icon: String, _ words: Words, _ path: String, _ folder: String?) -> ToolLabel {
    var label = ToolLabel(icon, words, PlainText.oneLine(PlainText.relative(path, to: folder)))
    label.whole = PlainText.visible(path)
    label.wholeTitle = "File"
    return label
  }

  private static func quoted(_ icon: String, _ words: Words, _ text: String, _ title: String) -> ToolLabel {
    var label = ToolLabel(icon, words, "“\(PlainText.firstLine(text))”")
    label.whole = PlainText.visible(text)
    label.wholeTitle = title
    return label
  }

  static func host(_ url: String) -> String {
    let host = URL(string: url)?.host() ?? PlainText.oneLine(url)
    return host.hasPrefix("www.") ? String(host.dropFirst(4)) : host
  }
}

extension ToolCall {
  /// The short fact at the end of a row, and whether it is bad news.
  func fact(isOver: Bool) -> (text: String, tone: Tone)? {
    if blocked != nil { return ("Blocked by a hook", .warning) }
    if let exitCode, exitCode != 0 { return ("Exit \(exitCode)", .danger) }
    if let signal { return ("Stopped: \(PlainText.oneLine(signal))", .danger) }
    if timedOut { return ("Timed out", .danger) }
    if isRunning, isOver { return ("Not finished", .neutral) }
    if let task {
      if task.killed { return ("Stopped in the background", .neutral) }
      return (task.endAt == nil ? "In the background" : "Ended in the background", .neutral)
    }
    if !questions.isEmpty, !isRunning {
      return (questions.contains { $0.answer != nil } ? "answered" : "not answered", .neutral)
    }
    if pictureCount > 0 { return (Formats.counted(pictureCount, "picture", "pictures"), .neutral) }
    return nil
  }
}
