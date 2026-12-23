import PortatoKit
import SwiftUI

/// One drawn row of a conversation. Its id is the index of its first entry, which never moves.
struct TranscriptRow: Identifiable, Equatable {
  struct Tool: Equatable, Identifiable {
    var id: Int
    var call: ToolCall
    /// Who allowed or denied the call when no card did.
    var mark: String?
  }
  enum Kind: Equatable {
    case user(UserMessage)
    case assistant(String)
    case thinking(String, seconds: Double?)
    case tools([Tool])
    case plan([PlanStep], isNewest: Bool)
    case subagent(AgentRow)
    case workflow(RunBlock)
    case mail(MailAsk)
    /// A tool of Personal that made or changed a record.
    case record(PersonalCall)
    case quiet(QuietText)
    case outcome(Outcome)
  }
  struct Key: Hashable {
    var index: Int
    /// 0 for the entry itself; a permission line before an entry counts up from 1.
    var part = 0
  }
  var id: Key
  var kind: Kind
  /// The turn runs and this is its newest entry. The host gives each part of a text an end time, so that says nothing.
  var isLive = false
  /// The conversation's turn ended, so an open call will not finish.
  var isOver = true
}

/// The thin centered lines: a model change, a compaction, what woke the agent.
struct QuietText: Equatable {
  var icon: String?
  var text: String
  var detail: String?
  var tone: Tone = .neutral
  var isRule = false
}

struct Outcome: Equatable {
  enum Action: Equatable {
    case sendAgain(losesFiles: Bool)
    case goOn, pickModel
  }
  var text: String
  var detail: String?
  var tone: Tone
  var action: Action?
}

extension TranscriptRow {
  /// `canAct` is false for a conversation that nobody can write to any more. `mode`: of a part of Personal, which has no
  /// record in a list.
  static func make(_ state: ThreadState, canAct: Bool = true, mode: ChatMode? = nil) -> [TranscriptRow] {
    let mode = mode ?? state.conversation?.mode ?? .chat
    var rows = make(
      state.entries, isBusy: state.isBusy, marks: state.permissionMarks, work: WorkBlocks(state),
      hasLiveEnd: state.lastEnd?.outcome != nil, canAct: canAct, mode: mode)
    if canAct, !state.isBusy, let outcome = lastOutcome(state, mode) {
      rows.append(TranscriptRow(id: Key(index: state.entries.count), kind: .outcome(outcome)))
    }
    return rows
  }

  /// The rows of one agent's own transcript.
  static func make(_ feed: AgentFeed) -> [TranscriptRow] {
    make(
      feed.entries, isBusy: feed.phase == .live, marks: [], work: WorkBlocks(), hasLiveEnd: false, canAct: false,
      mode: .work)
  }

  private static func make(
    _ entries: [TranscriptEntry], isBusy: Bool, marks: [PermissionMark], work: WorkBlocks, hasLiveEnd: Bool,
    canAct: Bool, mode: ChatMode
  ) -> [TranscriptRow] {
    var rows: [TranscriptRow] = []
    rows.reserveCapacity(entries.count)
    var marks = MarkLines(marks)
    let newestPlans = newestPlans(entries)
    let turnStart = entries.lastIndex { $0.startsTurn } ?? 0
    let idle = mode == .personal ? PersonalCall.idle(in: entries) : []

    for (index, entry) in entries.enumerated() {
      for (part, line) in marks.lines(before: entry.at).enumerated() {
        rows.append(TranscriptRow(id: Key(index: index, part: part + 1), kind: .quiet(line)))
      }
      let isLast = index == entries.count - 1
      var row = TranscriptRow(id: Key(index: index), kind: .assistant(""))
      row.isLive = isBusy && isLast
      row.isOver = !(isBusy && index >= turnStart)
      if let run = work.runs[index] {
        row.kind = .workflow(run)
        rows.append(row)
        continue
      }
      switch entry.body {
      case .user(let message):
        row.kind = message.isContinue ? .quiet(QuietText(text: "Continued", isRule: true)) : .user(message)
      case .assistant(let text):
        if text.allSatisfy(\.isWhitespace) { continue }
        row.kind = .assistant(text)
      case .thinking(let text):
        if text.allSatisfy(\.isWhitespace), !row.isLive { continue }
        row.kind = .thinking(text, seconds: entry.endAt.map { $0.timeIntervalSince(entry.at) })
      case .tool(let call):
        if idle.contains(index) { continue }
        if call.run?.kind == .launch, let id = call.run?.id, work.ids.contains(id) { continue }
        if let mail = MailAsk(call) {
          row.kind = .mail(mail)
          rows.append(row)
          continue
        }
        if let personal = PersonalCall(call), personal.hasRecord {
          row.kind = .record(personal)
          rows.append(row)
          continue
        }
        let tool = Tool(id: index, call: call, mark: marks.word(call.id))
        if case .tools(let before) = rows.last?.kind {
          rows[rows.count - 1].kind = .tools(before + [tool])
          rows[rows.count - 1].isOver = row.isOver
          continue
        }
        row.kind = .tools([tool])
      case .plan(let steps): row.kind = .plan(steps, isNewest: newestPlans.contains(index))
      case .subagent:
        guard let agent = work.agents[index] else { continue }
        row.kind = .subagent(agent)
      case .workflow: continue
      case .turnEnd(let mark):
        let isLastTurn = !entries[(index + 1)...].contains { $0.startsTurn }
        guard !(isLastTurn && !isBusy && hasLiveEnd), var outcome = Outcome(mark, mode: mode) else { continue }
        if isLastTurn, !isBusy, canAct { outcome.action = resend(Outcome.action(mark, mode: mode), entries) }
        row.kind = .outcome(outcome)
      case .notice(.retry(let retry)) where retry.isOpen && !row.isOver: continue
      default:
        guard let quiet = QuietText(entry.body) else { continue }
        row.kind = .quiet(quiet)
      }
      rows.append(row)
    }
    for (part, line) in marks.rest().enumerated() {
      rows.append(TranscriptRow(id: Key(index: entries.count, part: part + 1), kind: .quiet(line)))
    }
    return rows
  }

  private static func lastOutcome(_ state: ThreadState, _ mode: ChatMode) -> Outcome? {
    if let end = state.lastEnd, end.outcome != nil {
      var outcome = Outcome(end, mode: mode)
      outcome?.action = resend(Outcome.action(end), state.entries)
      return outcome
    }
    guard let start = state.entries.lastIndex(where: \.startsTurn) else { return nil }
    let isEnded = state.entries[start...].contains { if case .turnEnd = $0.body { true } else { false } }
    return isEnded
      ? nil
      : Outcome(
        text: "This answer did not finish.", tone: .neutral,
        action: resend(.sendAgain(losesFiles: false), state.entries))
  }

  /// Send again needs the message that started the last turn. Its files are not on the phone.
  private static func resend(_ action: Outcome.Action?, _ entries: [TranscriptEntry]) -> Outcome.Action? {
    guard case .sendAgain = action else { return action }
    guard let start = entries.last(where: \.startsTurn), case .user(let message) = start.body,
      !message.isContinue, !message.text.allSatisfy(\.isWhitespace)
    else { return nil }
    return .sendAgain(losesFiles: !message.attachments.isEmpty)
  }

  /// The last plan of every turn.
  private static func newestPlans(_ entries: [TranscriptEntry]) -> Set<Int> {
    var found: Set<Int> = []
    var last: Int?
    for (index, entry) in entries.enumerated() {
      if entry.startsTurn {
        if let last { found.insert(last) }
        last = nil
      } else if case .plan = entry.body {
        last = index
      }
    }
    if let last { found.insert(last) }
    return found
  }
}

extension ThreadState {
  /// The plan mode that the conversation has now.
  var isPlanning: Bool {
    for entry in entries.reversed() { if case .planMode(let isOn) = entry.body { return isOn } }
    return false
  }
}

extension TranscriptEntry {
  /// The agent got the message before it.
  var isFromAgent: Bool {
    switch body {
    case .assistant, .thinking, .tool, .plan, .planMode, .subagent, .workflow: true
    default: false
    }
  }
}

/// The lines of the permission record, in time order between the entries.
private struct MarkLines {
  private var lines: [(at: Date, text: QuietText)]
  private var next = 0
  private var words: [String: String] = [:]

  init(_ marks: [PermissionMark]) {
    lines = []
    for mark in marks {
      switch mark.body {
      case .allowed(let mode, let call): words[call] = "Allowed by \(mode == .bypass ? "bypass" : "auto")"
      case .denied(let call, let byRule, _, let rule):
        words[call] =
          !byRule
          ? "Denied · note sent"
          : rule.map { "Never allowed · \(PlainText.oneLine($0))" } ?? "Never allowed · rule removed"
      default: if let text = QuietText(mark.body) { lines.append((mark.at, text)) }
      }
    }
  }

  func word(_ call: String) -> String? { words[call] }

  mutating func lines(before date: Date) -> [QuietText] {
    var found: [QuietText] = []
    while next < lines.count, lines[next].at <= date {
      found.append(lines[next].text)
      next += 1
    }
    return found
  }

  mutating func rest() -> [QuietText] { lines(before: .distantFuture) }
}
