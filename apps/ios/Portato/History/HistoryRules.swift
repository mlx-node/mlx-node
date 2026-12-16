import PortatoKit
import SwiftUI

/// Why an action on the conversation is off now; nil when it may run. The rules are those of
/// `packages/dashboard/ui/src/pages/chat/history-actions.ts`.
struct HistoryRules {
  let state: ThreadState
  let session: HostSession

  private var blocked: String? {
    if !session.link.isOnline { return "\(session.host.name) is not connected." }
    if state.recapping != nil { return "Wait for the recap." }
    if state.isBusy || state.isCompacting { return "Wait for the answer to finish." }
    return nil
  }
  private var working: String? {
    if state.runs.contains(where: \.live) { return "A workflow run is live. Stop it or wait." }
    // Not the transcript: an agent whose computer stopped has no end there.
    let live = state.conversation.flatMap { session.state?.active[$0.id] }
    if live?.helpers == true { return "A subagent runs here. Wait for it to end." }
    return live?.background == true ? "Work runs in the background. Wait for it to end." : nil
  }
  private var hasAnswer: Bool { state.entries.contains { if case .assistant = $0.body { true } else { false } } }

  var fork: String? { blocked ?? working ?? (hasAnswer ? nil : "Nothing to fork yet.") }
  var compact: String? { blocked ?? working ?? (hasAnswer ? nil : "Nothing to compact yet.") }
  /// Why the model must stay. A command in the background does not keep it.
  var model: String? {
    if state.isBusy || state.isCompacting { return "Wait for the answer to finish." }
    if state.runs.contains(where: \.live) {
      return "A workflow runs here. Wait for it to end, or stop it."
    }
    let live = state.conversation.flatMap { session.state?.active[$0.id] }
    return live?.helpers == true ? "A subagent runs here. Wait for it to end." : nil
  }
  var recap: String? { blocked ?? (hasAnswer ? nil : "Nothing to recap yet.") }

  func rewind(to entry: Int) -> String? {
    if let off = blocked ?? working { return off }
    if let goal = state.openGoalEntry, entry < goal { return "A goal started after this message. Clear it first." }
    return nil
  }

  enum ForkPoint: Equatable {
    /// A copy up to the end of the answer to the message at this entry.
    case prompt(Int)
    case whole
  }

  /// Where a fork that ends with the answer at `entry` ends; nil when the host cannot cut there, because the agent
  /// started that answer itself.
  static func forkPoint(of entry: Int, in entries: [TranscriptEntry]) -> ForkPoint? {
    func starts(_ item: TranscriptEntry) -> Bool {
      if case .user(let message) = item.body, message.isContinue { return false }
      return item.startsTurn
    }
    guard entries.indices.contains(entry) else { return nil }
    if !entries[(entry + 1)...].contains(where: starts) { return .whole }
    guard let start = entries[...entry].lastIndex(where: starts), case .user = entries[start].body else { return nil }
    return .prompt(start)
  }

  /// The message that started the answer at `entry`. The host takes no row that it wrote itself to go on.
  static func prompt(of entry: Int, in entries: [TranscriptEntry]) -> Int? {
    guard entries.indices.contains(entry) else { return nil }
    return entries[...entry].lastIndex { item in
      if case .user(let message) = item.body { !message.isInterjection && !message.isNote && !message.isContinue } else { false }
    }
  }
}

extension HistoryEnd {
  /// What the page says; nil when the transcript shows it.
  var line: (text: String, tone: Tone)? {
    switch (work, outcome) {
    case (.compact, "stopped"): ("Compaction stopped.", .neutral)
    case (.compact, "failed"): ("Compaction failed.", .danger)
    case (.recap, "none"): ("No recap this time.", .neutral)
    case (.recap, "off"): ("Recaps are turned off in the agent settings.", .neutral)
    case (.recap, "failed"): ("Could not write a recap.", .danger)
    case (_, "load-slow"): ("The agent is slow to open this conversation. Try again.", .danger)
    default: nil
    }
  }
}

extension RewindEnd {
  private var files: String { Formats.counted(restored, "file", "files") }
  private var lost: String { Formats.counted(failed.count + failedMore, "file", "files") }
  var isDone: Bool { outcome == "done" || outcome == "partial" }

  var line: (text: String, tone: Tone) {
    let tab = isBrowserTabOpen ? " Its browser tab did not close. Close the tab in Peek before you go on." : ""
    switch outcome {
    case "done":
      let text = mode == .files ? "\(files) restored." : restored > 0 ? "Rewound. \(files) restored." : "Rewound."
      return (text + tab, isBrowserTabOpen ? .warning : .success)
    case "partial":
      let names = failed.prefix(3).map { PlainText.oneLine(PlainText.lastPart($0)) }.joined(separator: ", ")
      let lead = mode == .files ? "" : "Rewound, but "
      return ("\(lead)\(lost) could not be put back: \(names).\(tab)", .warning)
    case "changed": return ("The conversation changed. Open Rewind again.", .warning)
    case "refused": return ("The agent could not rewind to this message.", .danger)
    case "tasks":
      return ("A background command could not be stopped. Stop it in Activity, then rewind.", .danger)
    case "stopped": return ("The agent stopped while rewinding.", .danger)
    case "load-slow": return ("The agent is slow to open this conversation. Try again.", .warning)
    default: return ("The rewind could not start. Try again.", .danger)
    }
  }
}
