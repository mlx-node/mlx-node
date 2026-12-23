import PortatoKit
import SwiftUI

// The words come from `packages/dashboard/ui/src/lib/chat-strings.ts` and `sessions.ts`.

extension QuietText {
  init?(_ body: TranscriptEntry.Body) {
    switch body {
    case .wake(let wake): self.init(icon: "bell", text: Self.wake(wake))
    case .model(let id): self.init(icon: "cpu", text: "Model switched to \(PlainText.oneLine(PlainText.lastPart(id)))")
    case .planMode(let isOn):
      self.init(icon: "list.bullet.clipboard", text: "Plan mode \(isOn ? "on" : "off")", tone: .violet)
    case .compaction(let compaction):
      switch compaction.outcome {
      case .failed: self.init(icon: "rectangle.compress.vertical", text: "Compaction failed.", tone: .warning)
      case .stopped: self.init(icon: "rectangle.compress.vertical", text: "Compaction stopped.")
      case .done:
        var text = "Conversation compacted"
        if let before = compaction.tokensBefore, let after = compaction.tokensAfter {
          text += " · \(Formats.tokens(before)) → \(Formats.tokens(after)) tokens"
        }
        self.init(icon: "rectangle.compress.vertical", text: text)
      }
    case .recap(let text): self.init(icon: "text.redaction", text: "Recap", detail: PlainText.visible(text))
    case .goal(let goal):
      self.init(icon: "target", text: "Goal · \(PlainText.oneLine(goal.objective))" + (goal.status == "active" ? "" : " · \(goal.word)"))
    case .notice(.retry(let retry)):
      self.init(
        icon: "arrow.clockwise", text: "\(retry.isOpen ? "Retry not finished" : "Retried") · \(retry.causeWords)",
        detail: retry.attempts > 0 ? Formats.counted(retry.attempts, "try", "tries") : nil)
    case .notice(.pictures(let dropped, let count, let notes)):
      self.init(
        icon: "photo",
        text: dropped
          ? "Picture: Left out of the request"
          : count > 1 ? "\(count) pictures were made smaller" : "A picture was made smaller",
        detail: notes.isEmpty ? nil : PlainText.visible(notes.joined(separator: "\n")))
    case .notice(.hookFailed(let hook, let detail)):
      self.init(
        icon: "link", text: "Hook failed · \(PlainText.oneLine(hook))",
        detail: detail.isEmpty ? nil : PlainText.visible(detail), tone: .warning)
    case .notice(.hookNote(let text)): self.init(icon: "link", text: "Hook", detail: PlainText.visible(text))
    default: return nil
    }
  }

  init?(_ mark: PermissionMark.Body) {
    switch mark {
    case .mode(.bypass, _, let by):
      self.init(
        icon: "shield.slash", text: "Mode: Bypass", detail: Self.mode("No command, edit or tool asks.", .bypass, by),
        tone: .danger)
    case .mode(.auto, let from, let by):
      let down = from == .bypass ? " Everything else asks again. Running commands are not stopped." : ""
      self.init(
        icon: "checkmark.shield", text: "Mode: Auto",
        detail: Self.mode("Edits in the folder and known commands run without asking.\(down)", .auto, by), tone: .info)
    case .mode(.ask, let from, let by):
      let text =
        by == "restart"
        ? "\(from.name) ended: the Control Panel restarted."
        : by == "record-failed"
          ? "\(from.name) ended: the app could not write its record."
          : "Each command and edit asks again. Running commands are not stopped."
      self.init(icon: "shield", text: "Mode: Ask", detail: text)
    case .settings(let changed):
      let files = changed.isEmpty ? "" : " Changed: \(changed.map(PlainText.oneLine).joined(separator: ", "))."
      self.init(
        icon: "exclamationmark.triangle", text: "Agent settings changed",
        detail:
          """
          A settings file of the agent changed while this conversation ran without asking. It can make the agent \
          stop asking, also in Ask.\(files)
          """,
        tone: .warning)
    case .rewind(let files):
      self.init(
        icon: "arrow.uturn.backward",
        text: files > 0 ? "Rewound · \(Formats.counted(files, "file", "files")) put back" : "Rewound")
    case .mcp(let server, let isLink, let outcome):
      let name = PlainText.oneLine(server)
      let asked = isLink ? "\(name) asked you to open a page" : "\(name) asked for input"
      switch outcome {
      case "completed": self.init(icon: "powerplug", text: "\(name) · finished in the browser")
      case "accept": self.init(icon: "powerplug", text: "\(asked) · \(isLink ? "opened" : "sent")")
      case "decline": self.init(icon: "powerplug", text: "\(asked) · declined")
      default: self.init(icon: "powerplug", text: "\(asked) · closed with no answer")
      }
    case .allowed, .denied: return nil
    }
  }

  private static func mode(_ text: String, _ mode: PermissionMode, _ by: String) -> String {
    by == "default" ? "Moved to \(mode.name), your default in Settings. \(text)" : text
  }

  private static func wake(_ wake: WakeNote) -> String {
    let label = wake.label.map(PlainText.firstLine) ?? ""
    switch wake.cause {
    case "workflow": return label.isEmpty ? "Woken by a background workflow" : "Woken by workflow \(label)"
    case "subagent": return label.isEmpty ? "Woken by a background subagent" : "Woken by subagent: \(label)"
    case "task": return label.isEmpty ? "Woken by a background task" : "A background command ended: \(label)"
    case "notifications": return "Woken by background notifications"
    case "goal": return "Started by the goal loop"
    case "message": return "Your message ran as its own turn"
    default: return "Woken by a background event"
    }
  }
}

extension PermissionMode {
  var name: String {
    switch self {
    case .ask: "Ask"
    case .auto: "Auto"
    case .bypass: "Bypass"
    }
  }
}

extension Goal {
  var word: String {
    let reason = pauseMessage.map(PlainText.firstLine) ?? ""
    switch status {
    case "active": return "Working"
    case "complete": return "Done"
    case "cleared": return "Cleared"
    case "blocked": return reason.isEmpty ? "Blocked" : "Blocked: \(reason)"
    case "back_off_paused": return "Paused: too many checks"
    case "no_progress_paused": return "Paused: no progress"
    case "infra_paused": return "Paused: an answer failed"
    case "budget_limited": return "Budget used"
    default: return "Paused"
    }
  }
}

extension RetryState {
  var causeWords: String {
    switch cause {
    case "stalled": "The model stopped answering"
    case "connection": "The connection to the engine dropped"
    case "server": "The engine returned an error"
    case "busy": "The engine is busy"
    case "loop": "The model repeated itself"
    case "recovery": "The agent did not finish its task"
    default: "A request to the model failed"
    }
  }
  var liveWords: String {
    let text =
      switch cause {
      case "busy": "The engine is busy. Waiting to try again"
      case "loop": "The model repeated itself. Asking again"
      case "stalled", "connection", "server", "recovery": "\(causeWords). Trying again"
      default: "Trying again"
      }
    return attempts > 0 ? "\(text) · try \(attempts)\(max > 0 ? " of \(max)" : "")" : text
  }
}

extension Outcome.Action {
  var name: String {
    switch self {
    case .sendAgain(let losesFiles): losesFiles ? "Send again without files" : "Send again"
    case .goOn: "Continue"
    case .pickModel: "Pick another model"
    }
  }
  var icon: String {
    switch self {
    case .sendAgain: "arrow.clockwise"
    case .goOn: "arrow.right"
    case .pickModel: "cpu"
    }
  }
}

extension Outcome {
  /// What the person can do about it. Only the last turn has a button.
  static func action(_ end: TurnEnd) -> Action? {
    switch end.outcome {
    case "output-limit": .goOn
    case "cancelled", "tool-loop", "tool-refused", "arguments-unreadable", "turn-timeout", "inference-lost",
      "interrupted", "agent-crashed", "model-error", "no-model":
      .sendAgain(losesFiles: false)
    case "refused": end.failure?.code == "model-unavailable" ? .pickModel : nil
    default: nil
    }
  }

  static func action(_ mark: TurnEndMark, mode: ChatMode) -> Action? {
    if mark.lengthLimit || mark.stopReason == "max_tokens" { return .goOn }
    if stoppedLoop(mark, mode) { return .sendAgain(losesFiles: false) }
    return mark.stopReason == "cancelled" && !mark.hookStopped ? .sendAgain(losesFiles: false) : nil
  }

  /// Chat and Work show no line for a model that the agent stopped.
  private static func stoppedLoop(_ mark: TurnEndMark, _ mode: ChatMode) -> Bool {
    mode == .personal && mark.stopReason == "end_turn" && mark.agentStopped
  }

  /// How a stored turn ended; nil for a normal end.
  init?(_ mark: TurnEndMark, mode: ChatMode) {
    let detail = mark.error.flatMap { $0.isEmpty ? nil : PlainText.visible($0) }
    if mark.lengthLimit || mark.stopReason == "max_tokens" {
      self.init(text: "The answer hit the length limit.", detail: detail, tone: detail == nil ? .warning : .danger)
    } else if Self.stoppedLoop(mark, mode) {
      self.init(text: "Stopped: too many tool calls.", detail: detail, tone: .warning)
    } else if mark.stopReason == "cancelled" {
      self.init(
        text: mark.hookStopped ? "Stopped by a hook." : "This answer stopped before the end.", detail: detail,
        tone: detail == nil ? .neutral : .danger)
    } else if mark.stopReason != "end_turn" || detail != nil {
      self.init(
        text: "Ended: \(PlainText.oneLine(mark.stopReason))", detail: detail, tone: detail == nil ? .neutral : .danger)
    } else {
      return nil
    }
  }

  /// How the last turn ended, as the stream said it.
  init?(_ end: TurnEnd, mode: ChatMode) {
    let detail = end.failure.flatMap { $0.message.isEmpty ? nil : PlainText.visible($0.message) }
    let agent = mode == .personal ? "Personal" : "Chat"
    func line(_ text: String, _ tone: Tone) -> Outcome { Outcome(text: text, detail: detail, tone: tone) }
    switch end.outcome {
    case nil, "completed": return nil
    case "cancelled":
      self = line(end.unsent ? "You stopped. The message was not sent." : "You stopped the answer.", .neutral)
    case "output-limit": self = line("The answer hit the length limit.", .warning)
    case "tool-loop": self = line("Stopped: too many tool calls.", .warning)
    case "tool-refused": self = line("Stopped: the model asked for a tool that \(agent) does not have.", .warning)
    case "arguments-unreadable":
      self = line("Stopped: \(agent) could not read the tool input that the model wrote.", .warning)
    case "denied": self = line("You denied a request. The answer stopped.", .neutral)
    case "turn-timeout": self = line("Stopped after 10 minutes.", .warning)
    case "inference-lost": self = line("The engine stopped during the answer.", .danger)
    case "interrupted": self = line("The agent stopped the answer. You did not stop it.", .warning)
    case "agent-crashed": self = line("The agent stopped. Your conversation is saved.", .danger)
    case "model-error": self = line("The model call failed.", .danger)
    case "no-model": self = line("No model answered. Your message got no answer.", .warning)
    case "hook-stopped": self = line("Stopped by a hook.", .warning)
    case "never-loop":
      self = line("A never-allowed command was tried again and again. The answer stopped.", .neutral)
    case "refused":
      let text =
        end.failure?.code == "model-unavailable"
        ? "That model is not available." : "\(mode == .work ? "Work" : agent) could not be started safely."
      self = line(text, .danger)
    case .some(let other): self = line("Ended: \(PlainText.oneLine(other))", .neutral)
    }
  }
}

extension ConversationNotice {
  var text: String? {
    switch code {
    case "key-printed":
      """
      The \(provider ?? "provider") key was printed in this conversation. Replace the key and delete this \
      conversation.
      """
    case "no-plan-mode": "This agent version has no plan mode."
    case "question-too-long": "The agent’s question was too long to show. It goes on without an answer."
    case "thinking-not-set": "Thinking level not set. This answer runs at the agent’s level."
    default: nil
    }
  }
}
