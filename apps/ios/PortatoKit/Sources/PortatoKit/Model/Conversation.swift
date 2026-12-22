import Foundation

public enum ChatMode: String, Sendable, CaseIterable {
  case chat, work
  /// One endless conversation with its own page. No list has it.
  case personal

  /// The modes with a list of conversations.
  public static let listed: [ChatMode] = [.chat, .work]
}

/// How a Work conversation answers the agent's requests: every one is a card, the Auto gate decides, or all are allowed.
public enum PermissionMode: String, Sendable, CaseIterable, Comparable {
  case ask, auto, bypass

  private var rank: Int { self == .ask ? 0 : self == .auto ? 1 : 2 }
  public static func < (a: PermissionMode, b: PermissionMode) -> Bool { a.rank < b.rank }
}

/// `none` is Off.
public enum ThinkingLevel: String, Sendable, CaseIterable { case none, low, medium, high, max }

public struct Conversation: Sendable, Equatable, Identifiable {
  public var id: String
  public var mode: ChatMode
  public var title: String
  public var cwd: String?
  public var noFolder: Bool
  public var modelId: String
  public var createdAt: Date
  public var updatedAt: Date
  public var cwdProblem: String?
  public var permissionMode: PermissionMode
  public var userHooks: Bool
  public var thinking: ThinkingLevel?
  public var turns: Int
  /// The agent has the conversation loaded.
  public var isHot: Bool
  public var forkOf: Fork?
  /// Never-allow rules of its Work folder.
  public var neverRules: Int

  public struct Fork: Sendable, Equatable {
    public var id: String
    /// Nil when that conversation is gone.
    public var title: String?
  }

  public init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    mode = json.mode.string.flatMap(ChatMode.init) ?? .chat
    title = json.title.string ?? ""
    cwd = json.cwd.string
    noFolder = json.noFolder.bool ?? false
    modelId = json.modelId.string ?? ""
    createdAt = json.createdAt.date ?? .distantPast
    updatedAt = json.updatedAt.date ?? .distantPast
    cwdProblem = json.cwdProblem.string
    permissionMode = json.permissionMode.string.flatMap(PermissionMode.init) ?? .ask
    userHooks = json.userHooks.bool ?? false
    thinking = json.thinking.string.flatMap(ThinkingLevel.init)
    turns = json.turns.int ?? 0
    isHot = json.hot.bool ?? false
    forkOf = json.forkOf.id.string.map { Fork(id: $0, title: json.forkOf.title.string) }
    neverRules = json.neverRules.int ?? 0
  }

  /// The last part of the Work folder's path; nil without a folder.
  public var folderName: String? {
    guard !noFolder, let cwd, let last = cwd.split(separator: "/").last else { return nil }
    return String(last)
  }
}

public struct ChatFailure: Sendable, Equatable {
  public var code: String
  public var message: String

  public init?(_ json: JSON) {
    guard let code = json.code.string else { return nil }
    self.code = code
    message = json.message.string ?? ""
  }
}

public struct TurnState: Sendable, Equatable {
  public enum Phase: String, Sendable { case starting, running, cancelling }
  public var turnId: String
  public var phase: Phase
  public var startedAt: Date
  /// The app waits for the engine to put the model in memory.
  public var waitsForModel: Bool
  /// The agent started this turn itself.
  public var isWake: Bool

  public init?(_ json: JSON) {
    guard let turnId = json.turnId.string else { return nil }
    self.turnId = turnId
    phase = json.phase.string.flatMap(Phase.init) ?? .running
    startedAt = json.startedAt.date ?? .now
    waitsForModel = json.wait.string == "model"
    isWake = json.origin.string == "wake"
  }
}

public struct TurnEnd: Sendable, Equatable {
  public var turnId: String?
  /// `completed`, `cancelled`, `output-limit`, `tool-loop`, `turn-timeout`, `inference-lost`, `agent-crashed`,
  /// `model-error`, `refused`, `tool-refused`, `arguments-unreadable`, `denied`, `interrupted`, `no-model`,
  /// `hook-stopped`, `never-loop`.
  public var outcome: String?
  public var failure: ChatFailure?
  /// The message never reached the agent.
  public var unsent: Bool
  /// The text of a prompt that a hook blocked.
  public var blocked: String?
  /// The agent moved to another model during the turn.
  public var model: ModelSwitch?

  public struct ModelSwitch: Sendable, Equatable {
    public var previous: String?
    public var next: String?
    public var reason: String
  }

  public init(_ json: JSON) {
    turnId = json.turnId.string
    outcome = json.outcome.string
    failure = ChatFailure(json.failure)
    unsent = json.unsent.bool ?? false
    blocked = json.blocked.string
    if !json.model.isNull {
      model = ModelSwitch(
        previous: json.model.previous.string, next: json.model.next.string, reason: json.model.reason.string ?? "")
    }
  }
}

public struct QueuedMessage: Sendable, Equatable, Identifiable {
  public var id: String
  public var text: String
  public var files: [UserAttachment]
  public var queuedAt: Date
  /// Work: the message asks for plan mode.
  public var plan: Bool
  /// A person edits the row: the queue sends nothing meanwhile.
  public var isEditing: Bool
  /// A view's action with its note: it runs as its own turn, so Send now is off.
  public var isView: Bool

  public init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    text = json.text.string ?? ""
    files = json.files.array.compactMap(UserAttachment.init)
    queuedAt = json.queuedAt.date ?? .now
    plan = json.plan.bool ?? false
    isEditing = json.editing.bool ?? false
    isView = json.view.bool ?? false
  }
}

public struct QueueState: Sendable, Equatable {
  /// Messages one queue holds at most.
  public static let max = 5

  public enum Hold: Sendable, Equatable {
    case stopped, failed, restart
    case blocked(String)
  }
  public var items: [QueuedMessage] = []
  /// Why the queue waits for the person; nil sends the next message when the conversation is free.
  public var held: Hold?
  public var count = 0

  public init() {}
  public init(_ json: JSON) {
    items = json.items.array.compactMap(QueuedMessage.init)
    count = json.count.int ?? items.count
    switch json.held.why.string {
    case "stopped": held = .stopped
    case "failed": held = .failed
    case "restart": held = .restart
    case "blocked": held = .blocked(json.held.reason.string ?? "")
    default: held = nil
    }
  }
}

public struct ConversationNotice: Sendable, Equatable, Identifiable {
  public var code: String
  public var isDanger: Bool
  public var provider: String?
  public var id: String { code + (provider ?? "") }

  public init?(_ json: JSON) {
    guard let code = json.code.string else { return nil }
    self.code = code
    isDanger = json.tone.string == "danger"
    provider = json.provider.string
  }
}

public struct WorkflowRun: Sendable, Equatable, Identifiable {
  public var id: String
  public var name: String
  public var status: String
  public var live: Bool
  /// It waits for the person or for the main agent.
  public var waiting: Bool
  public var isStopping: Bool
  /// Its end starts an answer of the main agent soon.
  public var isWakeDue: Bool
  public var canStop: Bool { !isStopping && (live || (waiting && status != "budget_limited")) }

  public init?(_ json: JSON) {
    guard let id = json.runId.string else { return nil }
    self.id = id
    name = json.name.string ?? ""
    status = json.status.string ?? ""
    live = json.live.bool ?? false
    waiting = json.waiting.bool ?? false
    isStopping = json.stopping.bool ?? false
    isWakeDue = json.wakeDue.bool ?? false
  }
}

/// A model request the agent sends again now.
public struct RetryState: Sendable, Equatable {
  public var cause: String
  public var attempts: Int
  public var max: Int
  public var isOpen: Bool

  public init?(_ json: JSON) {
    guard let cause = json.cause.string else { return nil }
    self.cause = cause
    attempts = json.attempts.int ?? 0
    max = json.max.int ?? 0
    isOpen = json.endTs.isNull
  }
}
