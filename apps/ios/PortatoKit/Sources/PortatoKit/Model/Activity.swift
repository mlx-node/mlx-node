import Foundation

/// What the host knows live of a Work conversation's background work, beside the stored entries.
public struct LiveActivity: Sendable, Equatable {
  /// The last tick of each helper, by its child session id.
  public var helpers: [String: HelperProgress] = [:]
  /// The agents that run now, in start order.
  public var agents: [LiveAgent] = []
  public var tasks: [LiveTask] = []
  public var schedules: [LiveSchedule] = []
  /// Child session ids of the agents that a person's Stop ended.
  public var stoppedByPerson: Set<String> = []

  public init() {}
  public init(_ json: JSON) {
    for helper in json.helpers.array.compactMap(HelperProgress.init) { helpers[helper.childId] = helper }
    agents = json.agents.array.compactMap(LiveAgent.init)
    tasks = json.tasks.array.compactMap(LiveTask.init)
    schedules = json.schedules.array.compactMap(LiveSchedule.init)
    stoppedByPerson = Set(json.stoppedByYou.array.compactMap(\.string))
  }

  /// The live agent that has `childId` as one of its attempts.
  public func agent(_ childId: String) -> LiveAgent? { agents.first { $0.attempts.contains(childId) } }
}

public struct HelperProgress: Sendable, Equatable {
  public enum Doing: Sendable, Equatable {
    case thinking, writing, compacting
    case tool(String)
  }
  public var childId: String
  public var turns: Int
  public var toolCalls: Int
  /// 0 to 100.
  public var contextPercent: Double
  public var errors: Int
  public var failedCalls: Int
  public var at: Date
  /// Nil before its first line.
  public var doing: Doing?

  init?(_ json: JSON) {
    guard let childId = json.childId.string else { return nil }
    self.childId = childId
    turns = json.turns.int ?? 0
    toolCalls = json.toolCalls.int ?? 0
    contextPercent = json.contextPct.double ?? 0
    errors = json.errors.int ?? 0
    failedCalls = json.failedCalls.int ?? 0
    at = json.at.date ?? .now
    switch json.now.kind.string {
    case "thinking": doing = .thinking
    case "writing": doing = .writing
    case "compacting": doing = .compacting
    case "tool": doing = .tool(json.now.title.string ?? "")
    default: doing = nil
    }
  }
}

public struct LiveAgent: Sendable, Equatable {
  public enum Messages: String, Sendable {
    case on
    /// This agent version takes no messages.
    case off
    case noAddress = "no-address"
  }
  /// The child session of its newest attempt: the id that Stop and Message use.
  public var childId: String
  /// The workflow run it works for.
  public var run: String?
  public var attempts: [String]
  public var isStopping: Bool
  public var messages: Messages

  init?(_ json: JSON) {
    guard let childId = json.childId.string else { return nil }
    self.childId = childId
    run = json.run.string
    let attempts = json.attempts.array.compactMap(\.string)
    self.attempts = attempts.contains(childId) ? attempts : attempts + [childId]
    isStopping = json.stopping.bool ?? false
    messages = json.messages.string.flatMap(Messages.init) ?? .noAddress
  }
}

/// A background command or a monitor.
public struct LiveTask: Sendable, Equatable, Identifiable {
  public struct Event: Sendable, Equatable {
    public var at: Date
    public var text: String
  }
  public var id: String
  public var isStopping: Bool
  /// All events of a monitor in this agent process.
  public var eventCount: Int
  /// The last five, oldest first.
  public var recent: [Event]

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    isStopping = json.stopping.bool ?? false
    eventCount = json.events.int ?? 0
    recent = json.recent.array.map { Event(at: $0.at.date ?? .now, text: $0.text.string ?? "") }
  }
}

public struct LiveSchedule: Sendable, Equatable, Identifiable {
  public enum Deleting: String, Sendable { case opening, removing }
  public var id: String
  public var deleting: Deleting?
  public var isFiring: Bool
  public var nextAt: Date?

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    deleting = json.deleting.string.flatMap(Deleting.init)
    isFiring = json.firing.string != nil
    nextAt = json.nextTs.date
  }
}

/// How a message to a subagent ended.
public enum AgentMessageResult: String, Sendable {
  case sent, unsure, busy, late, off, error
  case notReady = "not-ready"
  case tooLong = "too-long"

  /// The longest message, in UTF-8 bytes.
  public static let maxBytes = 32 * 1024
}

/// The transcript of one agent while its view is open.
public struct AgentFeed: Sendable, Equatable {
  public enum Phase: Sendable, Equatable { case loading, live, ended, failed }
  public let childId: String
  public internal(set) var entries: [TranscriptEntry] = []
  public internal(set) var phase = Phase.loading
  /// Operations that came before the answer with the list they change.
  var early: [JSON] = []

  init(childId: String) { self.childId = childId }

  mutating func begin(_ entries: [TranscriptEntry], isLive: Bool) {
    self.entries = entries
    phase = isLive ? .live : .ended
    let waiting = early
    early = []
    for event in waiting { receive(event) }
  }

  mutating func receive(_ event: JSON) {
    guard phase != .loading else { return early.append(event) }
    entries.apply(event.ops.array)
    if !event.stored.isNull {
      entries = event.stored.array.map(TranscriptEntry.init)
      phase = .ended
    }
  }
}

extension [TranscriptEntry] {
  /// What `event` added to the last entry, when it did nothing else and that entry already shows words.
  func growth(to next: [TranscriptEntry], by event: JSON) -> ThreadStore.Growth? {
    let ops = event.ops.array
    let last = count - 1
    guard event.stored.isNull, event.type.string == "ops" || event.type.string == "agent-entries",
      !ops.isEmpty,
      next.count == count, ops.allSatisfy({ $0.op.string == "text" && $0.index.int == last }),
      let old = self[last].words, !old.allSatisfy(\.isWhitespace), let text = next[last].words
    else { return nil }
    return ThreadStore.Growth(entry: last, text: text)
  }

  /// The operations that change entries; the others stay for the caller.
  mutating func apply(_ ops: [JSON]) {
    for op in ops {
      switch op.op.string {
      case "push": append(TranscriptEntry(op.entry))
      case "text":
        if let index = op.index.int, indices.contains(index) {
          self[index].append(op.append.string ?? "", endAt: op.endTs.date)
        }
      case "set": if let index = op.index.int, indices.contains(index) { self[index] = TranscriptEntry(op.entry) }
      default: break
      }
    }
  }
}
