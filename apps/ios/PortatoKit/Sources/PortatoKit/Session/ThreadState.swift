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
  /// Since when the agent makes the conversation shorter; nil when it does not.
  public private(set) var compacting: Date?
  /// Since when the agent writes a recap that a person asked for.
  public private(set) var recapping: Date?
  public private(set) var historyEnd: HistoryEnd?
  public private(set) var rewindEnd: RewindEnd?
  public private(set) var live = LiveActivity()
  /// What the conversation may send as typed. Nil while the agent does not have it loaded.
  public private(set) var commands: [AgentCommand]?
  public private(set) var retry: RetryState?
  public private(set) var runs: [WorkflowRun] = []
  public private(set) var queue = QueueState()
  public private(set) var gone: Gone?

  public init() {}

  /// What a file holds of a conversation. A stream's first event takes its place.
  init(entries: [TranscriptEntry], metrics: [TurnMetric], transcriptError: String?) {
    self.entries = entries
    self.metrics = metrics
    self.transcriptError = transcriptError
  }

  public var isLoaded: Bool { conversation != nil }
  public var isBusy: Bool { turn != nil }
  public var isCompacting: Bool { compacting != nil }

  /// False when the event does not follow the last one. The reader must then open a new stream.
  public mutating func apply(_ event: JSON) -> Bool {
    let type = event.type.string
    if type == "sync" {
      sync(event)
      return true
    }
    // Nothing comes after this one. A new stream of a deleted conversation starts with it, at any number.
    if type == "gone" {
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
    case "compaction":
      compacting = Self.start(event.compaction)
      if let end = event.end.string { historyEnd = HistoryEnd(work: .compact, outcome: end, seq: next) }
    case "recap":
      recapping = Self.start(event.recap)
      if let end = event.end.string { historyEnd = HistoryEnd(work: .recap, outcome: end, seq: next) }
    case "rewind": rewindEnd = RewindEnd(number: event.n, event.end)
    case "activity": live = LiveActivity(event.live)
    case "commands": commands = event.commands.isNull ? nil : event.commands.array.compactMap(AgentCommand.init)
    case "retry": retry = RetryState(event.retry)
    case "runs":
      apply(ops: event.ops.array)
      runs = event.runs.array.compactMap(WorkflowRun.init)
    case "queue": queue = QueueState(event.queue)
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
    compacting = Self.start(event.compaction)
    recapping = Self.start(event.recap)
    historyEnd = nil
    rewindEnd = RewindEnd(number: event.rewindEnd.n, event.rewindEnd.end)
    live = LiveActivity(event.live)
    commands = event.commands.isNull ? nil : event.commands.array.compactMap(AgentCommand.init)
    retry = RetryState(event.retry)
    runs = event.runs.array.compactMap(WorkflowRun.init)
    queue = event.queue.isNull ? QueueState() : QueueState(event.queue)
    gone = nil
  }

  private static func start(_ work: JSON) -> Date? { work.isNull ? nil : work.startedAt.date ?? .now }

  private mutating func apply(ops: [JSON]) {
    entries.apply(ops)
    for op in ops {
      switch op.op.string {
      case "metric": metrics.append(TurnMetric(op.metric))
      case "context": contextUsed = op.used.int
      default: break
      }
    }
  }
}
