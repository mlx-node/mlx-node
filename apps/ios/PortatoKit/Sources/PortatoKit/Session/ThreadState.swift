import Foundation

/// One conversation as its stream builds it. `apply` is the same reducer as `applyConversationEvent` in
/// `packages/dashboard/ui/src/lib/chat-store.ts`.
public struct ThreadState: Sendable, Equatable {
  public enum Gone: String, Sendable { case deleted, unknown }

  private var seq: Int?
  public private(set) var conversation: Conversation?
  public private(set) var entries: [TranscriptEntry] = []
  public private(set) var metrics: [TurnMetric] = []
  public private(set) var turn: TurnState?
  public private(set) var interactions: [Interaction] = []
  public private(set) var notices: [ConversationNotice] = []
  /// Oldest first.
  public private(set) var permissionMarks: [PermissionMark] = []
  public private(set) var transcriptError: String?
  public private(set) var lastEnd: TurnEnd?
  public private(set) var contextUsed: Int?
  public private(set) var isCompacting = false
  public private(set) var retry: RetryState?
  public private(set) var runs: [WorkflowRun] = []
  public private(set) var queue = QueueState()
  public private(set) var gone: Gone?

  public init() {}

  public var isLoaded: Bool { conversation != nil }
  public var isBusy: Bool { turn != nil }

  /// False when the event does not follow the last one. The reader must then open a new stream.
  public mutating func apply(_ event: JSON) -> Bool {
    let type = event.type.string
    if type == "sync" {
      sync(event)
      return true
    }
    if type == "gone", seq == nil {
      gone = event.reason.string.flatMap(Gone.init) ?? .unknown
      return true
    }
    guard let seq, let next = event.seq.int, next == seq + 1 else { return false }
    self.seq = next
    switch type {
    case "ops": apply(ops: event.ops.array)
    case "notice":
      if let notice = ConversationNotice(event.notice) { notices.append(notice) }
    case "notice-cleared": notices.removeAll { $0.code == event.code.string }
    case "turn":
      turn = TurnState(event.turn)
      if turn == nil { lastEnd = TurnEnd(event) }
    case "interaction":
      if let interaction = Interaction(event.interaction) {
        interactions.removeAll { $0.id == interaction.id }
        interactions.append(interaction)
      }
    case "interaction-closed": interactions.removeAll { $0.id == event.id.string }
    case "conversation":
      if let conversation = Conversation(event.conversation) { self.conversation = conversation }
    case "permission-mark":
      if let mark = PermissionMark(event.mark) { permissionMarks.append(mark) }
    case "rule-gone":
      for index in permissionMarks.indices {
        guard case .denied(let call, let byRule, let rule?, _) = permissionMarks[index].body,
          rule == event.ruleId.string
        else { continue }
        permissionMarks[index].body = .denied(toolCallId: call, byRule: byRule, ruleId: rule, words: nil)
      }
    case "compaction": isCompacting = !event.compaction.isNull
    case "retry": retry = RetryState(event.retry)
    case "runs":
      apply(ops: event.ops.array)
      runs = event.runs.array.compactMap(WorkflowRun.init)
    case "queue": queue = QueueState(event.queue)
    case "gone": gone = event.reason.string.flatMap(Gone.init) ?? .unknown
    default: break
    }
    return true
  }

  private mutating func sync(_ event: JSON) {
    seq = event.seq.int
    conversation = Conversation(event.conversation)
    entries = event.entries.array.map(TranscriptEntry.init)
    metrics = event.turns.array.map(TurnMetric.init)
    turn = TurnState(event.turn)
    interactions = event.interactions.array.compactMap(Interaction.init)
    notices = event.notices.array.compactMap(ConversationNotice.init)
    permissionMarks = event.permissionMarks.array.compactMap(PermissionMark.init)
    transcriptError = event.transcriptError.string
    lastEnd = event.lastEnd.isNull ? nil : TurnEnd(event.lastEnd)
    contextUsed = event.contextUsed.int
    isCompacting = !event.compaction.isNull
    retry = RetryState(event.retry)
    runs = event.runs.array.compactMap(WorkflowRun.init)
    queue = event.queue.isNull ? QueueState() : QueueState(event.queue)
    gone = nil
  }

  private mutating func apply(ops: [JSON]) {
    for op in ops {
      switch op.op.string {
      case "push": entries.append(TranscriptEntry(op.entry))
      case "text":
        if let index = op.index.int, entries.indices.contains(index) {
          entries[index].append(op.append.string ?? "", endAt: op.endTs.date)
        }
      case "set":
        if let index = op.index.int, entries.indices.contains(index) { entries[index] = TranscriptEntry(op.entry) }
      case "metric": metrics.append(TurnMetric(op.metric))
      case "context": contextUsed = op.used.int
      default: break
      }
    }
  }
}
