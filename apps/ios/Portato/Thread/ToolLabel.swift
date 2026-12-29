import PortatoKit
import SwiftUI

enum ToolIcon: Equatable {
  case symbol(String)
  /// A mark of `Assets.xcassets/Brands`.
  case brand(String)
}

struct ToolMark: View {
  let icon: ToolIcon
  @ScaledMetric(relativeTo: .subheadline) private var side: CGFloat = 15
  @ScaledMetric(relativeTo: .body) private var cap: CGFloat = 11

  var body: some View {
    Group {
      switch icon {
      case .symbol(let name): Image(systemName: name)
      case .brand(let name):
        Image("Brands/\(name)").resizable().scaledToFit().frame(width: side, height: side)
          .alignmentGuide(.firstTextBaseline) { [cap] in $0[VerticalAlignment.center] + cap / 2 }
      }
    }
    .iconColumn(20)
    .foregroundStyle(Theme.secondary)
    .accessibilityHidden(true)
  }
}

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
  var icon: ToolIcon
  var words: Words?
  /// What the verb is about; the whole label when there are no words.
  var object: String
  var isCode = false
  /// The end of the object says the most, as in a path.
  var keepsEnd = false
  /// Also a call of Personal that the computer refused.
  private(set) var isFailed = false
  /// Why a call of Personal did nothing although nothing failed: a rule of the app stopped it or kept its note out.
  private(set) var quiet: String?
  /// The whole command, path or query.
  var whole: String?
  var wholeTitle = "Input"

  init(_ tool: ToolCall, folder: String?, inPersonal: Bool) {
    let call = tool.inner, own = PersonalCall(tool)
    self = Self.known(call.name, call.input, tool, folder) ?? Self.other(tool, call.name)
    if tool.isRefusedByApp(inPersonal: inPersonal) {
      notRun(call.name, isOwn: own != nil)
    } else if let why = own?.noNote {
      quiet = PersonalWords.why(why)
    } else {
      isFailed = own?.isFailed ?? tool.isFailed
    }
  }

  private mutating func notRun(_ name: String, isOwn: Bool) {
    quiet = "The app did not run it"
    if isOwn {
      words?.failed = "Did not use a tool"
      object = ""
    } else {
      icon = .symbol("nosign")
    }
    switch name {
    case "mlx_web__web_search": words?.failed = "Search not sent"
    case "mlx_web__web_fetch": words?.failed = "Page not opened"
    default: break
    }
  }

  private init(_ icon: String, _ words: Words?, _ object: String) {
    self.icon = .symbol(icon)
    self.words = words
    self.object = object
  }

  func verb(_ tool: ToolCall) -> String? {
    words.map { tool.isRunning ? $0.running : isFailed || quiet != nil ? $0.failed : $0.done }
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
      if let brand = CommandProgram.name(command).flatMap(CommandProgram.brand) { label.icon = .brand(brand) }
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
      var label = quoted("magnifyingglass", Words("Searching", "Searched", "Search failed"), query, "Query")
      if let brand = provider(tool) { label.icon = .brand(brand) }
      return label
    case "mlx_web__web_fetch":
      guard let url = input.url.string else { return nil }
      var label = ToolLabel("doc.text", Words("Reading", "Read", "Could not read"), host(url))
      if let brand = provider(tool) { label.icon = .brand(brand) }
      label.whole = PlainText.visible(url)
      label.wholeTitle = "Address"
      return label
    case "mlx_gmail__gmail_search":
      return ToolLabel("magnifyingglass", Words("Searching Gmail", "Searched Gmail", "Gmail search failed"), "")
    case "mlx_gmail__gmail_read":
      return ToolLabel("envelope.open", Words("Reading", "Read", "Could not read"), "Email thread")
    case "mlx_gmail__gmail_draft":
      return ToolLabel("square.and.pencil", Words("Drafting", "Draft email", "Could not draft"), "")
    case "mlx_imessage__list_chats":
      return ToolLabel("message", Words("Listing chats", "Listed chats", "Could not list chats"), "")
    case "mlx_imessage__get_messages":
      return ToolLabel("message", Words("Reading a chat", "Read a chat", "Could not read a chat"), "")
    case "mlx_imessage__search_messages":
      return ToolLabel(
        "magnifyingglass", Words("Searching messages", "Searched messages", "Message search failed"), "")
    case "mlx_imessage__send_message":
      // Only the computer has the card that sends it.
      return ToolLabel(
        "square.and.pencil",
        Words("Drafting a message", "Message draft. Send it on the computer.", "Could not draft a message"), "")
    case "mlx_github__github_inbox":
      return github(Words("Checking GitHub", "Checked GitHub", "Could not check GitHub"), "")
    case "mlx_github__github_search":
      guard let query = input.query.string else { return nil }
      var label = quoted("magnifyingglass", Words("Searching GitHub", "Searched GitHub", "GitHub search failed"), query, "Query")
      label.icon = .brand("github")
      return label
    case "mlx_github__github_read":
      return github(Words("Reading", "Read", "Could not read"), input.ref.string ?? "on GitHub")
    case "mlx_github__github_checks":
      return github(
        Words("Looking at checks of", "Looked at checks of", "Could not look at checks of"), input.target.string ?? "GitHub")
    case "mlx_logins__list_logins":
      let site = PlainText.oneLine(input.site.string ?? "")
      return ToolLabel("book.closed", nil, "Looking for \(site) in the Password book")
    case "mlx_logins__fill_login": return ToolLabel("key", nil, "Asking to sign in")
    case "exit_plan_mode": return ToolLabel("list.bullet.clipboard", nil, "Plan review")
    case "workflow": return workflow(input, tool)
    case "monitor":
      var label = other(tool, name)
      label.icon = .symbol(ToolCall.monitorSymbol)
      return label
    default:
      if let call = PersonalCall(tool) { return personal(call) }
      return name.hasPrefix("mlx_browser__browser_") ? browser(name, input, tool) : nil
    }
  }

  private static func github(_ words: Words, _ object: String) -> ToolLabel {
    var label = ToolLabel("", words, PlainText.oneLine(object))
    label.icon = .brand("github")
    return label
  }

  /// A call of Personal that runs, failed or only read something. One that made a record is a ``RecordRow``.
  private static func personal(_ call: PersonalCall) -> ToolLabel {
    var label = plain(call)
    if call.refusal == "no-web" {
      label.words?.failed = "Web search is off"
      label.object = ""
    }
    return label
  }

  private static func plain(_ call: PersonalCall) -> ToolLabel {
    let title = PlainText.wordsLine(String(call.title.prefix { !$0.isNewline }))
    switch call.tool {
    case .searchMemory:
      let words = Words("Looking in memory", "Looked in memory", "Could not look in memory")
      return title.isEmpty ? ToolLabel("magnifyingglass", words, "") : quoted("magnifyingglass", words, call.title, "Words")
    case .saveNote: return ToolLabel("note.text", Words("Saving a note", "Saved a note", "No note was saved"), "")
    case .forgetNote:
      return ToolLabel("note.text", Words("Forgetting a note", "Forgot a note", "The note was not forgotten"), "")
    case .remind:
      return ToolLabel("bell", Words("Setting a reminder", "Set a reminder", "No reminder was set"), title)
    case .startTask: return ToolLabel("bolt", Words("Starting a task", "Started a task", "No task was started"), title)
    case .draftRoutine:
      return ToolLabel("repeat", Words("Writing a routine", "Wrote a routine", "No routine was written"), title)
    case .draftMonitor:
      return ToolLabel("eye", Words("Writing a monitor", "Wrote a monitor", "No monitor was written"), title)
    case .listJobs:
      return ToolLabel(
        "list.bullet", Words("Looking at your routines", "Looked at your routines", "Could not look at your routines"), "")
    case .setJob:
      return ToolLabel("switch.2", Words("Changing a routine", "Changed a routine", "The routine did not change"), "")
    case .readActivity:
      return ToolLabel(
        "clock", Words("Looking at the activity", "Looked at the activity", "Could not look at the activity"), "")
    case .openSkill:
      return ToolLabel(
        "book", Words("Reading how to do this", "Read how to do this", "Could not read how to do this"), "")
    case .readJobData: return ToolLabel("doc.text", Words("Reading its data", "Read its data", "Could not read its data"), "")
    }
  }

  /// The web provider that answered, from the first line of the result.
  private static func provider(_ tool: ToolCall) -> String? {
    guard !tool.isRunning, let line = tool.output?.prefix(while: { !$0.isNewline }) else { return nil }
    let words = line.split(separator: " ")
    guard words.count >= 2 else { return nil }
    let name: Substring
    switch words[0] {
    case "WEB_SEARCH", "WEB_PAGE":
      guard words[1].hasPrefix("provider=") else { return nil }
      name = words[1].dropFirst(9)
    case "WEB_ERROR":
      guard words.count > 2 else { return nil }
      name = words[2]
    default: return nil
    }
    return ["duckduckgo", "exa", "deepseek", "brave", "firecrawl"].first { $0 == name }
  }

  /// A `workflow` call that is no launch. A launch is the card of its run.
  private static func workflow(_ input: JSON, _ tool: ToolCall) -> ToolLabel? {
    let icon = "point.3.connected.trianglepath.dotted"
    let name = PlainText.oneLine(input.source.name.string ?? input.name.string ?? tool.run?.id ?? "a workflow")
    switch tool.run?.kind {
    case .check:
      return ToolLabel(icon, Words("Checking workflow", "Checked workflow", "Workflow check failed"), name)
    case .pause: return ToolLabel(icon, Words("Pausing", "The main agent paused", "Could not pause"), name)
    case .stop: return ToolLabel(icon, Words("Stopping", "The main agent stopped", "Could not stop"), name)
    case .resume: return ToolLabel(icon, Words("Resuming", "The main agent resumed", "Could not resume"), name)
    case .launch, nil:
      return ToolLabel(icon, Words("Starting workflow", "Started workflow", "Workflow could not start"), name)
    }
  }

  /// The quoted part of the line that says what a browser action did.
  private static func did(_ tool: ToolCall, _ verb: String) -> String? {
    guard let lines = tool.output?.split(separator: "\n", maxSplits: 4, omittingEmptySubsequences: false),
      let line = lines.first(where: { $0.hasPrefix("did: \(verb)") }),
      let from = line.firstIndex(of: "\""), let to = line[line.index(after: from)...].firstIndex(of: "\"")
    else { return nil }
    return "“\(PlainText.oneLine(String(line[line.index(after: from)..<to])))”"
  }

  private static func browser(_ name: String, _ input: JSON, _ tool: ToolCall) -> ToolLabel? {
    switch name.dropFirst("mlx_browser__browser_".count) {
    case "open":
      var label = ToolLabel("globe", Words("Opening", "Opened", "Could not open"), host(input.url.string ?? "a page"))
      label.whole = input.url.string.map(PlainText.visible)
      label.wholeTitle = "Address"
      return label
    case "snapshot", "read":
      return ToolLabel("doc.text", Words("Reading the page", "Read the page", "Could not read the page"), "")
    case "click":
      return ToolLabel(
        "cursorarrow.click", Words("Clicking", "Clicked", "Could not click"), did(tool, "clicked") ?? "on the page")
    case "type":
      if let option = did(tool, "picked") { return ToolLabel("checklist", Words("Picking", "Picked", "Could not pick"), option) }
      return ToolLabel(
        "character.cursor.ibeam", Words("Typing in", "Typed in", "Could not type in"), did(tool, "typed") ?? "the page")
    case "press":
      return ToolLabel(
        "keyboard", Words("Pressing", "Pressed", "Could not press"), PlainText.oneLine(input.key.string ?? "a key"))
    case "scroll": return ToolLabel("arrow.up.and.down", Words("Scrolling", "Scrolled", "Could not scroll"), "")
    case "back": return ToolLabel("arrow.left", Words("Going back", "Went back", "Could not go back"), "")
    case "screenshot":
      return ToolLabel("camera", Words("Taking a screenshot", "Took a screenshot", "Could not take a screenshot"), "")
    default: return nil
    }
  }

  private static func other(_ tool: ToolCall, _ name: String) -> ToolLabel {
    let title = PlainText.oneLine(tool.title)
    let label = title.isEmpty ? PlainText.oneLine(name) : title
    if let server = tool.server { return ToolLabel("powerplug", nil, "\(PlainText.oneLine(server)): \(label)") }
    return ToolLabel(ToolCall.fallbackSymbol(name: name, isMonitorTask: tool.task?.isMonitor == true), nil, label)
  }

  private static func file(_ icon: String, _ words: Words, _ path: String, _ folder: String?) -> ToolLabel {
    var label = ToolLabel(icon, words, PlainText.oneLine(PlainText.relative(path, to: folder)))
    label.whole = PlainText.visible(path)
    label.wholeTitle = "File"
    label.keepsEnd = true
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
    if !pictures.isEmpty { return (Formats.counted(pictures.count, "picture", "pictures"), .neutral) }
    return nil
  }
}
