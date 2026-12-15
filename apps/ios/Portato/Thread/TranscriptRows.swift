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
    case subagent(Subagent)
    case workflow(Workflow)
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
  /// The entry still grows.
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
  var text: String
  var detail: String?
  var tone: Tone
}

extension TranscriptRow {
  static func make(_ state: ThreadState) -> [TranscriptRow] {
    let entries = state.entries
    let isBusy = state.isBusy
    var rows: [TranscriptRow] = []
    rows.reserveCapacity(entries.count)
    var marks = MarkLines(state.permissionMarks)
    let newestPlans = newestPlans(entries)
    let turnStart = entries.lastIndex { $0.startsTurn } ?? 0

    for (index, entry) in entries.enumerated() {
      for (part, line) in marks.lines(before: entry.at).enumerated() {
        rows.append(TranscriptRow(id: Key(index: index, part: part + 1), kind: .quiet(line)))
      }
      let isLast = index == entries.count - 1
      var row = TranscriptRow(id: Key(index: index), kind: .assistant(""))
      row.isLive = isBusy && isLast && entry.endAt == nil
      row.isOver = !(isBusy && index >= turnStart)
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
        let tool = Tool(id: index, call: call, mark: marks.word(call.id))
        if case .tools(let before) = rows.last?.kind {
          rows[rows.count - 1].kind = .tools(before + [tool])
          rows[rows.count - 1].isOver = row.isOver
          continue
        }
        row.kind = .tools([tool])
      case .plan(let steps): row.kind = .plan(steps, isNewest: newestPlans.contains(index))
      case .subagent(let agent): row.kind = .subagent(agent)
      case .workflow(let run): row.kind = .workflow(run)
      case .turnEnd(let mark):
        let isLastTurn = !entries[(index + 1)...].contains { $0.startsTurn }
        guard !(isLastTurn && !isBusy && state.lastEnd?.outcome != nil), let outcome = Outcome(mark) else { continue }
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
    if !isBusy, let outcome = lastOutcome(state) {
      rows.append(TranscriptRow(id: Key(index: entries.count), kind: .outcome(outcome)))
    }
    return rows
  }

  private static func lastOutcome(_ state: ThreadState) -> Outcome? {
    if let end = state.lastEnd, end.outcome != nil { return Outcome(end, mode: state.conversation?.mode ?? .chat) }
    guard let start = state.entries.lastIndex(where: \.startsTurn) else { return nil }
    let isEnded = state.entries[start...].contains { if case .turnEnd = $0.body { true } else { false } }
    return isEnded ? nil : Outcome(text: "This answer did not finish.", tone: .neutral)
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

extension TranscriptEntry {
  var startsTurn: Bool {
    switch body {
    case .user(let message): !message.isInterjection && !message.isNote
    case .wake: true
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
