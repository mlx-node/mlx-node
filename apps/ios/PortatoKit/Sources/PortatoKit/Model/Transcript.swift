import Foundation

public enum UserAttachment: Sendable, Equatable {
  case file(name: String, bytes: Int)
  case image(bytes: Int, block: Int?)
  case pdf(name: String, pages: Int)
  case folder(name: String, path: String)

  public init?(_ json: JSON) {
    switch json.kind.string {
    case "file": self = .file(name: json.name.string ?? "", bytes: json.bytes.int ?? 0)
    case "image": self = .image(bytes: json.bytes.int ?? 0, block: json.block.int)
    case "pdf": self = .pdf(name: json.name.string ?? "", pages: json.pages.int ?? 0)
    case "folder": self = .folder(name: json.name.string ?? "", path: json.path.string ?? "")
    default: return nil
    }
  }
}

/// One row of a conversation.
public struct TranscriptEntry: Sendable, Equatable {
  public enum Body: Sendable, Equatable {
    case user(UserMessage)
    case wake(WakeNote)
    case assistant(text: String)
    case thinking(text: String)
    case tool(ToolCall)
    case plan([PlanStep])
    case subagent(Subagent)
    case model(String)
    case planMode(on: Bool)
    case compaction(Compaction)
    case recap(String)
    case goal(Goal)
    case workflow(Workflow)
    case turnEnd(TurnEndMark)
    case notice(EntryNotice)
    /// A kind this app does not know. It is not drawn.
    case unknown(String)
  }
  public var at: Date
  public var endAt: Date?
  public var body: Body
  /// The host's own number for `at`: with the index it names the entry for Rewind and Fork.
  public var ts: Double

  public init(_ json: JSON) {
    ts = json.ts.double ?? 0
    at = json.ts.date ?? .distantPast
    endAt = json.endTs.date
    switch json.kind.string {
    case "user": body = .user(UserMessage(json))
    case "wake": body = .wake(WakeNote(json))
    case "assistant": body = .assistant(text: json.text.string ?? "")
    case "thinking": body = .thinking(text: json.text.string ?? "")
    case "tool": body = .tool(ToolCall(json))
    case "plan": body = .plan(json.entries.array.map(PlanStep.init))
    case "subagent": body = .subagent(Subagent(json))
    case "model": body = .model(json.modelId.string ?? "")
    case "plan-mode": body = .planMode(on: json.mode.string == "plan")
    case "compaction": body = .compaction(Compaction(json))
    case "recap": body = .recap(json.text.string ?? "")
    case "goal": body = .goal(Goal(json))
    case "workflow": body = .workflow(Workflow(json))
    case "turn-end": body = .turnEnd(TurnEndMark(json))
    case "notice": body = .notice(EntryNotice(json))
    default: body = .unknown(json.kind.string ?? "")
    }
  }

  /// A typed message or a wake begins a turn. A message into a running answer and the note on a denied call do not.
  public var startsTurn: Bool {
    switch body {
    case .user(let message): !message.isInterjection && !message.isNote
    case .wake: true
    default: false
    }
  }

  /// The text of an answer or a thought.
  public var words: String? {
    switch body {
    case .assistant(let text), .thinking(let text): text
    default: nil
    }
  }

  /// Adds text to an answer or a thought; any other entry stays as it is.
  mutating func append(_ text: String, endAt: Date?) {
    switch body {
    case .assistant(let old): body = .assistant(text: old + text)
    case .thinking(let old): body = .thinking(text: old + text)
    default: return
    }
    if let endAt { self.endAt = endAt }
  }
}

public struct UserMessage: Sendable, Equatable {
  public var text: String
  public var attachments: [UserAttachment]
  /// The message went into an answer that ran.
  public var isInterjection: Bool
  /// The `continue` prompt after a length stop. It is a divider, not a message.
  public var isContinue: Bool
  /// The note on a denied call.
  public var isNote: Bool
  /// The key of the prompt-pictures route, with each picture's `block`.
  public var picturesRef: String?
  /// A typed `/workflow pause`, `resume` or `stop`: the run it names.
  public var runControl: RunControl?

  public struct RunControl: Sendable, Equatable {
    public var verb: String
    public var runId: String
  }

  init(_ json: JSON) {
    text = json.text.string ?? ""
    attachments = json.attachments.array.compactMap(UserAttachment.init)
    isInterjection = json.interjection.bool ?? false
    isContinue = json.continued.bool ?? false
    isNote = json.note.bool ?? false
    picturesRef = json.picturesRef.string
    runControl = json.runControl.runId.string.map {
      RunControl(verb: json.runControl.verb.string ?? "", runId: $0)
    }
  }
}

/// A background event woke the agent. It is never a message of the person.
public struct WakeNote: Sendable, Equatable {
  /// `workflow`, `subagent`, `task`, `notifications`, `goal`, `message`, `unknown`.
  public var cause: String
  public var label: String?

  init(_ json: JSON) {
    cause = json.cause.string ?? "unknown"
    label = json.workflow.name.string ?? json.subagent.description.string ?? json.task.label.string
  }
}

public struct ToolCall: Sendable, Equatable {
  public struct Edit: Sendable, Equatable, Identifiable {
    public struct Hunk: Sendable, Equatable {
      public var oldStart: Int?
      public var newStart: Int?
      /// One line per row. The first character is a space, `-` or `+`.
      public var body: String
    }
    public var path: String
    public var isNew: Bool
    public var added: Int
    public var removed: Int
    public var hunks: [Hunk]
    public var cut: Int
    public var id: String { path }
  }
  public struct Question: Sendable, Equatable {
    public var text: String
    /// The picked labels and the person's own text; nil without an answer.
    public var answer: String?
  }
  public struct BackgroundTask: Sendable, Equatable {
    public var id: String
    public var isMonitor: Bool
    public var label: String
    public var endAt: Date?
    public var killed: Bool
  }
  public struct Schedule: Sendable, Equatable {
    public var id: String
    public var prompt: String
    /// How it repeats, such as `every 5 minutes`.
    public var every: String?
    public var nextAt: Date?
    public var endAt: Date?
  }
  /// What a `workflow` call did, and the run it names.
  public struct Run: Sendable, Equatable {
    public enum Kind: String, Sendable { case launch, check, pause, stop, resume }
    public var id: String?
    public var kind: Kind
  }
  public struct Picture: Sendable, Equatable, Identifiable {
    /// Its place among the pictures of the call.
    public var id: Int
    public var bytes: Int
    /// The PDF page it shows, from 1.
    public var page: Int?
    /// In pixels. Nil when the host cannot tell.
    public var size: CGSize?
  }

  public var id: String
  public var name: String
  public var title: String
  /// The agent's word: `pending`, `in_progress`, `completed`, `failed`.
  public var status: String
  public var input: String?
  public var output: String?
  public var server: String?
  public var truncated: Bool
  public var exitCode: Int?
  public var signal: String?
  public var timedOut: Bool
  public var task: BackgroundTask?
  public var edits: [Edit]
  public var questions: [Question]
  /// A hook denied the call: its words.
  public var blocked: String?
  public var pictures: [Picture]
  /// How many pages the PDF has that the call read.
  public var pdfPages: Int?
  public var schedule: Schedule?
  public var run: Run?

  public var isRunning: Bool { status == "pending" || status == "in_progress" }
  /// The tool and its fields. A call of a server comes by its own name, or inside `use_tool`.
  public var inner: (name: String, input: JSON) {
    let input = input.flatMap { try? JSON(text: $0) } ?? .null
    guard let inner = input.tool_name.string, name == "use_tool" || inner == name else { return (name, input) }
    let fields = input.tool_input
    return (inner, fields.string.flatMap { try? JSON(text: $0) } ?? fields)
  }
  public var isFailed: Bool {
    status == "failed" || (exitCode ?? 0) != 0 || signal != nil || timedOut || isAccountError
  }
  /// The tools of an account answer what went wrong as text, and the agent counts the call as done.
  private var isAccountError: Bool {
    guard let output else { return false }
    let servers = [("GITHUB_ERROR ", "mlx_github__"), ("GMAIL_ERROR ", "mlx_gmail__"), ("IMESSAGE_ERROR ", "mlx_imessage__")]
    return servers.contains { output.hasPrefix($0.0) && inner.name.hasPrefix($0.1) }
  }

  init(_ json: JSON) {
    id = json.id.string ?? ""
    name = json.name.string ?? ""
    title = json.title.string ?? ""
    status = json.status.string ?? ""
    input = json.input.string
    output = json.output.string
    server = json.server.string
    truncated = json.truncated.bool ?? false
    exitCode = json.exitCode.int
    signal = json.signal.string
    timedOut = json.timedOut.bool ?? false
    blocked = json.blocked.string
    pictures = json.pictures.array.compactMap { picture in
      picture.n.int.map { number in
        var shown = Picture(id: number, bytes: picture.bytes.int ?? 0, page: picture.page.int)
        if let width = picture.width.int, let height = picture.height.int, width > 0, height > 0 {
          shown.size = CGSize(width: width, height: height)
        }
        return shown
      }
    }
    pdfPages = json.pdfPages.int
    if let id = json.schedule.id.string {
      schedule = Schedule(
        id: id, prompt: json.schedule.prompt.string ?? "", every: json.schedule["repeat"].string,
        nextAt: json.schedule.nextTs.date, endAt: json.schedule.endTs.date)
    }
    run = json.run.kind.string.flatMap(Run.Kind.init).map { Run(id: json.run.id.string, kind: $0) }
    if let id = json.task.id.string {
      task = BackgroundTask(
        id: id, isMonitor: json.task.kind.string == "monitor", label: json.task.label.string ?? "",
        endAt: json.task.endTs.date, killed: json.task.killed.bool ?? false)
    }
    edits = json.edits.array.map { edit in
      Edit(
        path: edit.path.string ?? "", isNew: edit.create.bool ?? false, added: edit.added.int ?? 0,
        removed: edit.removed.int ?? 0,
        hunks: edit.hunks.array.map {
          Edit.Hunk(oldStart: $0.start[0].int, newStart: $0.start[1].int, body: $0.body.string ?? "")
        }, cut: edit.cut.int ?? 0)
    }
    let answers = json.ask.result.answers.array
    questions = json.ask.questions.array.enumerated().map { index, question in
      let answer = answers.indices.contains(index) ? answers[index] : .null
      let parts = answer.picks.array.compactMap(\.string) + [answer.other.string, answer.raw.string].compactMap { $0 }
      return Question(text: question.text.string ?? "", answer: parts.isEmpty ? nil : parts.joined(separator: ", "))
    }
  }

  /// SF Symbol of a monitor tool row. Matches Desktop Lucide `Radar` and Activity `radar`.
  public static let monitorSymbol = "radar"
  /// SF Symbol of a tool the thread has no mark for.
  public static let genericSymbol = "wrench.adjustable"

  /// The generic/monitor row mark. Named Work, web, mail and browser calls pick their own.
  public static func fallbackSymbol(name: String, isMonitorTask: Bool) -> String {
    name == "monitor" || isMonitorTask ? monitorSymbol : genericSymbol
  }
}

public struct PlanStep: Sendable, Equatable {
  public enum Status: Sendable { case pending, running, done }
  public var content: String
  public var status: Status

  init(_ json: JSON) {
    content = json.content.string ?? ""
    switch json.status.string {
    case "completed": status = .done
    case "in_progress": status = .running
    default: status = .pending
    }
  }
}

public struct Subagent: Sendable, Equatable {
  public var childId: String
  public var type: String
  public var description: String
  /// Nil while it runs.
  public var status: String?
  public var durationMs: Double?
  public var toolCalls: Int?
  public var error: String?
  /// The workflow run that started it.
  public var run: String?
  /// Its context at its end.
  public var tokens: Int?
  /// What it used: input plus output.
  public var tokensUsed: Int?
  public var turns: Int?
  public var model: String?
  /// The attempt that this one follows.
  public var retryOf: String?
  /// The helper that this one continues.
  public var resumedFrom: String?
  /// Only its end is in the conversation.
  public var hasNoStart: Bool

  init(_ json: JSON) {
    childId = json.childId.string ?? ""
    type = json.type.string ?? ""
    description = json.description.string ?? ""
    status = json.status.string
    durationMs = json.durationMs.double
    toolCalls = json.toolCalls.int
    error = json.error.string
    run = json.run.string
    tokens = json.tokens.int
    tokensUsed = json.tokensUsed.int
    turns = json.turns.int
    model = json.model.string
    retryOf = json.retryOf.string
    resumedFrom = json.resumedFrom.string
    hasNoStart = json.noSpawn.bool ?? false
  }
}

public struct Compaction: Sendable, Equatable {
  public enum Outcome: String, Sendable { case done, failed, stopped }
  public var outcome: Outcome
  public var tokensBefore: Int?
  public var tokensAfter: Int?
  /// It ran because the conversation moved to another model.
  public var isModelSwitch: Bool

  init(_ json: JSON) {
    isModelSwitch = json.reason.string == "model-switch"
    outcome = json.outcome.string.flatMap(Outcome.init) ?? .done
    tokensBefore = json.tokensBefore.int
    tokensAfter = json.tokensAfter.int
  }
}

public struct Goal: Sendable, Equatable {
  public var id: String
  public var objective: String
  /// `active`, `user_paused`, `back_off_paused`, `no_progress_paused`, `infra_paused`, `blocked`, `budget_limited`,
  /// `complete`, `cleared`.
  public var status: String
  public var pauseMessage: String?
  public var tokensUsed: Int
  public var tokenBudget: Int?
  public var elapsedMs: Double
  /// The time of the line that gave `elapsedMs` and `tokensUsed`.
  public var asOf: Date
  public var isVerifying: Bool
  public var isPlanning: Bool

  init(_ json: JSON) {
    id = json.goalId.string ?? ""
    objective = json.objective.string ?? ""
    status = json.status.string ?? ""
    pauseMessage = json.pauseMessage.string
    tokensUsed = json.tokensUsed.int ?? 0
    tokenBudget = json.tokenBudget.int
    elapsedMs = json.elapsedMs.double ?? 0
    asOf = json.asOf.date ?? json.ts.date ?? .distantPast
    isVerifying = json.verifying.bool ?? false
    isPlanning = json.planning.bool ?? false
  }
}

public struct Workflow: Sendable, Equatable {
  public struct Phase: Sendable, Equatable {
    public var title: String
    public var state: String
  }
  public struct Agent: Sendable, Equatable {
    public var id: String
    public var label: String
    public var phase: String?
    /// The agent's word: `done`, `failed`, `cancelled`, or that it runs.
    public var state: String
    public var tokens: Int
    public var durationMs: Double
  }
  public var runId: String
  public var name: String
  public var status: String
  public var objective: String?
  public var elapsedMs: Double
  public var phases: [Phase]
  public var currentPhase: String?
  public var agentsUsed: Int
  public var agentBudget: Int?
  public var agents: [Agent]
  public var updatedAt: Date
  public var report: String?
  public var pauseMessage: String?

  init(_ json: JSON) {
    runId = json.runId.string ?? ""
    name = json.name.string ?? ""
    status = json.status.string ?? ""
    objective = json.objective.string
    elapsedMs = json.elapsedMs.double ?? 0
    phases = json.phases.array.map { Phase(title: $0.title.string ?? "", state: $0.state.string ?? "") }
    currentPhase = json.currentPhase.string
    agentsUsed = json.agentsUsed.int ?? 0
    agentBudget = json.agentBudget.int
    agents = json.agents.array.compactMap { agent in
      agent.agentId.string.map {
        Agent(
          id: $0, label: agent.label.string ?? "", phase: agent.phase.string, state: agent.state.string ?? "",
          tokens: agent.tokens.int ?? 0, durationMs: agent.durationMs.double ?? 0)
      }
    }
    updatedAt = json.updatedTs.date ?? json.ts.date ?? .distantPast
    report = json.report.string
    pauseMessage = json.pauseMessage.string
  }
}

public struct TurnEndMark: Sendable, Equatable {
  public var stopReason: String
  public var elapsedMs: Double?
  public var error: String?
  public var lengthLimit: Bool
  public var hookStopped: Bool
  /// The agent ended the turn itself: the model made one call again and again.
  public var agentStopped: Bool

  init(_ json: JSON) {
    stopReason = json.stopReason.string ?? ""
    elapsedMs = json.elapsedMs.double
    error = json.error.string
    lengthLimit = json.lengthLimit.bool ?? false
    hookStopped = json.hookStopped.bool ?? false
    agentStopped = json.agentStopped.bool ?? false
  }
}

public enum EntryNotice: Sendable, Equatable {
  case retry(RetryState)
  case pictures(dropped: Bool, count: Int, notes: [String])
  case hookFailed(hook: String, detail: String)
  case hookNote(String)
  case unknown

  init(_ json: JSON) {
    switch json.code.string {
    case "retry": self = RetryState(json).map(EntryNotice.retry) ?? .unknown
    case "picture":
      self = .pictures(
        dropped: json.what.string == "dropped", count: json.count.int ?? 0, notes: json.notes.array.compactMap(\.string))
    case "hook": self = .hookFailed(hook: json.hook.string ?? "", detail: json.detail.string ?? "")
    case "hook-note": self = .hookNote(json.text.string ?? "")
    default: self = .unknown
    }
  }
}

public struct TurnMetric: Sendable, Equatable {
  public var at: Date
  public var inputTokens: Int
  public var outputTokens: Int
  public var elapsedMs: Double?
  public var decodeTps: Double?
  public var model: String?

  init(_ json: JSON) {
    at = json.ts.date ?? .distantPast
    inputTokens = json.inputTokens.int ?? 0
    outputTokens = json.outputTokens.int ?? 0
    elapsedMs = json.elapsedMs.double
    decodeTps = json.decodeTps.double
    model = json.model.string
  }
}
