import PortatoKit

// Every sentence here is the desktop's (`packages/dashboard/ui/src/lib/chat-strings.ts`, `permission-text.ts`).

extension PermissionAsk.Access {
  var title: String {
    switch self {
    case .bash: "Run this command?"
    case .edit: "Change this file?"
    case .mcp: "Use this tool?"
    case .other: "Allow this action?"
    }
  }
  var icon: String {
    switch self {
    case .bash: "terminal"
    case .edit: "pencil"
    case .mcp: "powerplug"
    case .other: "shield"
    }
  }
}

extension PermissionAsk {
  struct Choice { var option: Option, label: String }

  /// The options are matched by id and kind. Any other option of the agent is not drawn.
  private func choice(_ id: String, _ kinds: [Option.Kind], _ label: String) -> Choice? {
    options.first { $0.id == id && kinds.contains($0.kind) }.map { Choice(option: $0, label: label) }
  }
  var deny: Choice? { choice("reject-once", [.rejectOnce], "Deny") }
  var once: Choice? { choice("allow-once", [.allowOnce], "Allow once") }

  /// Only in Ask: in another mode this answer would make the agent stop asking.
  func always(_ mode: PermissionMode) -> Choice? {
    guard mode == .ask else { return nil }
    switch access {
    case .edit:
      return choice("allow-edits-session", [.allowAlways, .allowOnce], "Allow all edits in this conversation")
    case .bash: return choice("always-allow", [.allowAlways], "Always allow this command")
    case .mcp: return choice("always-allow", [.allowAlways], "Always allow this tool")
    case .other: return choice("always-allow", [.allowAlways], "Always allow")
    }
  }

  /// The risk lines in a fixed order.
  var warnings: [String] {
    var lines: [String] = []
    if landingUnknown {
      lines.append("The app cannot tell which file this changes. It can be a file outside the work folder.")
    }
    let words: [(String, String)] = [
      ("elevated", "This command runs as an administrator."),
      ("deletes", "This command deletes or overwrites files."),
      ("outside-folder", "This changes files outside the work folder."),
      ("installs", "This command downloads or installs software."),
      ("credentials", "This command may sign in or put a key on the command line."),
      ("prints-secrets", "This command may print your API key into this conversation."),
      ("provider-jobs", "This command starts recurring Firecrawl work or sends Firecrawl feedback."),
      ("unchecked", "This command is too long to check."),
    ]
    for (flag, line) in words where flags.contains(flag) && !(landingUnknown && flag == "outside-folder") {
      lines.append(line)
    }
    return lines
  }

  func notes(_ mode: PermissionMode, ofRun: Bool) -> [String] {
    let always = always(mode)
    var notes: [String] = []
    if let always { notes.append("Agent’s wording: “\(PlainText.oneLine(always.option.name))”") }
    if always != nil, access == .edit {
      notes.append(
        "Allowing all edits also allows edits outside the work folder, without asking, until the conversation ends.")
    }
    let deny =
      ofRun
      ? "Deny refuses this call of the agent only. With a note, the agent reads it and goes on."
      : "Deny stops this answer. With a note, the agent goes on."
    let grants = always != nil && (access == .bash || access == .mcp)
    notes.append(grants ? "\(deny) Saved grants also apply to mlx agent in a terminal." : deny)
    return notes
  }

  /// Why a card opens although the mode is not Ask.
  func reason(_ mode: PermissionMode, folder: String?, temp: String?) -> String? {
    if mode == .ask { return nil }
    if mode == .bypass, neverUnread {
      return
        "Bypass is on. This still asks: the app cannot read this command, and this folder has never-allow rules."
    }
    if once == nil {
      let line = "\(mode.name) is on. This still asks: the agent did not offer \"Allow once\"."
      return always(.ask) == nil ? line : "\(line) Switch to Ask for its other answers."
    }
    guard mode == .auto, let autoAsk else { return nil }
    return "Auto is on. This still asks: " + why(autoAsk, folder: folder, temp: temp)
  }

  private func why(_ code: String, folder: String?, temp: String?) -> String {
    let place = PermissionMode.place(folder: folder, temp: temp)
    let temp = temp ?? "the temp folder"
    if let detail = autoAskDetail {
      let isFolder = folder != nil && detail.part == folder
      let part = "\"\(isFolder ? PlainText.lastPart(detail.part) : PlainText.oneLine(detail.part))\""
      switch detail.cause {
      case nil where detail.more <= 0: return "\(part) is not on the app's list."
      case nil where detail.more == 1: return "\(part) and 1 more part are not on the app's list."
      case nil: return "\(part) and \(detail.more) more parts are not on the app's list."
      case "redirect": return "the app reads \(part) only as 2>/dev/null or 2>&1."
      case "place": return "the app cannot place \(part) inside \(place)."
      case "git": return "the app cannot check the Git repository in \(part)."
      case "git-global": return "your global Git config moves the hooks folder or includes another file."
      case "top": return "it uses the top of \(temp), which holds other programs' files."
      case "private": return "\(part) is in what looks like another program's private folder."
      case "owner": return "\(part) is not yours."
      case "shared": return "other users can write to a folder on the way to \(part)."
      case "special": return "\(part) is a socket, a pipe or a device."
      case "volume": return "\(part) is on another disk."
      case "app": return "\(part) holds app or agent data."
      case "tool": return "\(part) would run a project tool or a script from \(temp)."
      case "mode": return "it changes who can read, write or run \(part), in \(temp)."
      case "unreadable": return "the app cannot read \(part)."
      default: break
      }
    }
    switch code {
    case "risky": return "see the warning below."
    case "key": return "it names a variable that holds an API key."
    case "unread": return "it uses shell text that the app does not check, such as $ or a backquote."
    case "not-known": return "a command or an option in it is not on the app's list."
    case "protected": return "it names a settings file of the agent, of Git or of your shell."
    case "background": return "it keeps running in the background."
    case "unknown-target":
      return "the app cannot tell where it writes, or a write can change a file outside \(place)."
    case "unknown-landing": return "the app cannot tell where this file lands."
    case "not-covered": return "Auto covers commands and file edits only."
    case "hook": return "the app's command check did not send it, or another hook asked."
    case "helper-start":
      return "this starts agents that run on their own. Each of their calls is checked like yours."
    case "pdf-busy": return "a PDF of this conversation is still being read."
    case "helper": return "this agent works in another folder."
    case "many": return "100 calls ran without asking in this answer."
    case "no-window": return "the window was closed."
    case "temp": return "it uses a place in \(temp) that Auto does not cover."
    default: return "it is not a call that Auto covers."
    }
  }

  /// What the agent says about the call, when that is more than the command or file that the card shows.
  var about: String? {
    if let pdfRead {
      let pages = Formats.counted(pdfRead.pages, "page", "pages")
      let readers = Formats.counted(pdfRead.readers, "reader agent", "reader agents")
      return "Read \(PlainText.oneLine(pdfRead.name)) with the PDF tool · \(pages) · \(readers)"
    }
    let text = PlainText.oneLine(title)
    let target = access == .bash ? command : access == .edit ? path : nil
    guard !text.isEmpty else { return nil }
    guard let target else { return text }
    let want = PlainText.oneLine(target)
    if ["Execute", "Edit", "Write", "run_terminal_command", "search_replace", "write"].contains(text) { return nil }
    let named = text.split(separator: " ", maxSplits: 1).last.map(String.init) ?? text
    for start in [named, text] {
      let bare = start.filter { $0 != "`" }
      if bare == want || (titleCut && want.hasPrefix(bare)) { return nil }
    }
    return titleCut ? text + "…" : text
  }
}

extension PermissionMode {
  /// Where Auto lets writes land.
  static func place(folder: String?, temp: String?) -> String {
    let folder = folder.map { PlainText.oneLine(PlainText.lastPart($0)) } ?? "the work folder"
    return temp.map { "\(folder) or \($0)" } ?? folder
  }
}
