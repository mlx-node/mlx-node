import Foundation

/// One agent of a conversation with all its attempts: a subagent, or an agent of a workflow run.
public struct AgentRow: Sendable, Equatable, Identifiable {
  public enum State: Sendable, Equatable {
    case running, done, failed, stopped
    /// It has no end, and nothing runs it any more.
    case unfinished
  }
  /// The child session of the newest attempt.
  public var id: String
  public var label: String
  public var run: String?
  /// The step of the run that it works on.
  public var phase: String?
  public var state: State
  public var attempts: [String]
  /// The label of the agent that it continues.
  public var continues: String?
  public var startedAt: Date?
  public var durationMs: Double
  /// What it used: input plus output.
  public var tokensUsed: Int?
  /// The index of its newest entry.
  public var entry: Int?
  public var error: String?
  /// The host's live facts; nil when the host does not hold it.
  public var live: LiveAgent?
  public var progress: HelperProgress?
  public var wasStoppedByPerson: Bool

  public var canStop: Bool { state == .running && live?.isStopping == false }
  /// Messages go to subagents only. The agents of a run take none.
  public var canMessage: Bool { canStop && run == nil && live?.messages == .on }
}

/// A command or a monitor that runs in the background.
public struct TaskRow: Sendable, Equatable, Identifiable {
  public var id: String
  public var isMonitor: Bool
  public var title: String
  public var startedAt: Date
  public var entry: Int
  /// Nil when the host does not hold it: it cannot stop it.
  public var live: LiveTask?
  public var canStop: Bool { live?.isStopping == false }
}

public struct RunRow: Sendable, Equatable, Identifiable {
  public var id: String
  public var run: WorkflowRun
  public var workflow: Workflow
  public var startedAt: Date
  public var entry: Int
  public var agents: [AgentRow]
  public var canStop: Bool { run.canStop }
}

public struct ScheduleRow: Sendable, Equatable, Identifiable {
  public enum State: Sendable, Equatable {
    case waiting, firing, opening, removing
    /// The agent is not running. The schedule goes on after the next message.
    case paused
  }
  public var id: String
  public var title: String
  public var every: String?
  public var nextAt: Date?
  public var state: State
  public var entry: Int
  public var canDelete: Bool { state != .opening && state != .removing }
}

public enum RunningWork: Sendable, Equatable, Identifiable {
  case agent(AgentRow)
  case run(RunRow)
  case task(TaskRow)

  public var id: String {
    switch self {
    case .agent(let row): "agent:" + row.id
    case .run(let row): "run:" + row.id
    case .task(let row): "task:" + row.id
    }
  }
  var startedAt: Date {
    switch self {
    case .agent(let row): row.startedAt ?? .distantPast
    case .run(let row): row.startedAt
    case .task(let row): row.startedAt
    }
  }
}

/// The goal of a conversation as the strip above the message box shows it.
public struct GoalStatus: Sendable, Equatable {
  public enum State: Sendable, Equatable {
    case planning, working, checking, waiting, paused, blocked, budget, done
    /// The agent is not running.
    case cold
  }
  public var goal: Goal
  public var entry: Int
  public var state: State
  public var actions: [ThreadStore.GoalAction]

  public var isRunning: Bool {
    switch state {
    case .planning, .working, .checking, .waiting: true
    case .paused, .blocked, .budget, .done, .cold: false
    }
  }
  public func elapsedMs(at now: Date) -> Double {
    isRunning ? goal.elapsedMs + max(0, now.timeIntervalSince(goal.asOf) * 1000) : goal.elapsedMs
  }
}

extension ThreadState {
  private var isHot: Bool { conversation?.isHot ?? false }

  /// The agents of one workflow run, or the subagents when `run` is nil, in start order.
  public func agents(of run: String?) -> [AgentRow] {
    var attempts: [[String]] = []
    var owner: [String: Int] = [:]
    var newest: [String: (index: Int, agent: Subagent)] = [:]
    for (index, entry) in entries.enumerated() {
      guard case .subagent(let agent) = entry.body, agent.run == run else { continue }
      defer { newest[agent.childId] = (index, agent) }
      if owner[agent.childId] != nil { continue }
      if let before = agent.retryOf, let row = owner[before], attempts[row].last == before {
        attempts[row].append(agent.childId)
        owner[agent.childId] = row
      } else {
        owner[agent.childId] = attempts.count
        attempts.append([agent.childId])
      }
    }
    let workflow = run.flatMap { workflow($0) }
    var roster = workflow?.agents ?? []
    let isOpen = run.map { id in runs.contains { $0.id == id && $0.live } } ?? isHot
    var rows = attempts.map { ids -> AgentRow in
      let last = newest[ids.last!]!
      let listed = roster.first { ids.contains($0.id) }
      roster.removeAll { ids.contains($0.id) }
      let live = live.agents.first { ids.contains($0.childId) || !Set(ids).isDisjoint(with: $0.attempts) }
      let used = ids.map { newest[$0]?.agent.tokensUsed }
      let from = newest[ids[0]]?.agent.resumedFrom
      return AgentRow(
        id: ids.last!, label: listed?.label ?? newest[ids[0]]!.agent.description, run: run,
        phase: listed?.phase,
        state: Self.state(last.agent, listed, isOpen: isOpen || live != nil, endAt: entries[last.index].endAt,
          rosterAt: workflow?.updatedAt),
        attempts: ids, continues: from.flatMap { newest[$0]?.agent.description }, startedAt: entries[last.index].at,
        durationMs: ids.compactMap { newest[$0]?.agent.durationMs }.reduce(0, +),
        tokensUsed: listed.flatMap { Self.end($0.state) == nil ? nil : $0.tokens }
          ?? (used.contains(nil) ? nil : used.compactMap { $0 }.reduce(0, +)),
        entry: last.index, error: last.agent.error, live: live, progress: self.live.helpers[ids.last!],
        wasStoppedByPerson: !self.live.stoppedByPerson.isDisjoint(with: ids))
    }
    for agent in roster {
      rows.append(
        AgentRow(
          id: agent.id, label: agent.label, run: run, phase: agent.phase,
          state: Self.end(agent.state) ?? (isOpen ? .running : .unfinished), attempts: [agent.id], continues: nil,
          startedAt: nil, durationMs: agent.durationMs, tokensUsed: agent.tokens, entry: nil, error: nil,
          live: live.agent(agent.id), progress: live.helpers[agent.id],
          wasStoppedByPerson: live.stoppedByPerson.contains(agent.id)))
    }
    return rows
  }

  /// The agent that has `childId` as one of its attempts, of a run or of the conversation itself.
  public func agent(_ childId: String) -> AgentRow? {
    var runs: [String?] = []
    for entry in entries.reversed() {
      switch entry.body {
      case .subagent(let agent) where agent.childId == childId:
        return agents(of: agent.run).first { $0.attempts.contains(childId) }
      case .workflow(let flow) where !runs.contains(flow.runId): runs.append(flow.runId)
      default: break
      }
    }
    for run in runs { if let row = agents(of: run).first(where: { $0.attempts.contains(childId) }) { return row } }
    return nil
  }

  private static func end(_ word: String) -> AgentRow.State? {
    switch word {
    case "done": .done
    case "failed": .failed
    case "cancelled": .stopped
    default: nil
    }
  }

  /// A roster as new as the finish line gives the end: an answer in a wrong format ends `completed` on the line and
  /// `failed` on the roster.
  private static func state(
    _ agent: Subagent, _ listed: Workflow.Agent?, isOpen: Bool, endAt: Date?, rosterAt: Date?
  ) -> AgentRow.State {
    let listedEnd = listed.flatMap { end($0.state) }
    guard let endAt else { return listedEnd ?? (isOpen ? .running : .unfinished) }
    if agent.status == "cancelled" { return .stopped }
    if let listedEnd, let rosterAt, rosterAt >= endAt { return listedEnd }
    return agent.status == "failed" ? .failed : .done
  }

  /// The last stored update of a run.
  public func workflow(_ runId: String) -> Workflow? {
    for entry in entries.reversed() { if case .workflow(let flow) = entry.body, flow.runId == runId { return flow } }
    return nil
  }

  /// What runs in the background now, oldest first.
  public var running: [RunningWork] {
    guard isHot else { return [] }
    var work: [RunningWork] = []
    let draining = Set(live.agents.compactMap(\.run))
    var shown: Set<String> = []
    for run in runs where run.live || run.waiting || run.isStopping || draining.contains(run.id) {
      let place = entries.firstIndex { if case .workflow(let flow) = $0.body { flow.runId == run.id } else { false } }
      guard let place, let flow = workflow(run.id) else { continue }
      shown.insert(run.id)
      work.append(
        .run(
          RunRow(
            id: run.id, run: run, workflow: flow, startedAt: entries[place].at, entry: place,
            agents: agents(of: run.id))))
    }
    for row in agents(of: nil) where row.state == .running { work.append(.agent(row)) }
    for (index, entry) in entries.enumerated() {
      guard case .tool(let call) = entry.body, let task = call.task, task.endAt == nil else { continue }
      work.append(
        .task(
          TaskRow(
            id: task.id, isMonitor: task.isMonitor, title: task.label.isEmpty ? call.title : task.label,
            startedAt: entry.at, entry: index, live: live.tasks.first { $0.id == task.id })))
    }
    return work.enumerated().sorted { ($0.element.startedAt, $0.offset) < ($1.element.startedAt, $1.offset) }
      .map(\.element)
  }

  public var schedules: [ScheduleRow] {
    entries.enumerated().compactMap { index, entry in
      guard case .tool(let call) = entry.body, let schedule = call.schedule, schedule.endAt == nil else { return nil }
      let facts = live.schedules.first { $0.id == schedule.id }
      let state: ScheduleRow.State =
        switch facts?.deleting {
        case .opening: .opening
        case .removing: .removing
        case nil: !isHot ? .paused : facts?.isFiring == true ? .firing : .waiting
        }
      return ScheduleRow(
        id: schedule.id, title: schedule.prompt.isEmpty ? call.title : schedule.prompt, every: schedule.every,
        nextAt: facts?.nextAt ?? schedule.nextAt, state: state, entry: index)
    }
  }

  /// The plan while it has an open step.
  public var openPlan: [PlanStep]? {
    for entry in entries.reversed() {
      if case .plan(let steps) = entry.body { return steps.contains { $0.status != .done } ? steps : nil }
    }
    return nil
  }

  /// The index of a goal that is not done. A rewind cannot remove it.
  public var openGoalEntry: Int? {
    lastGoal.flatMap { $0.goal.status == "complete" || $0.goal.status == "cleared" ? nil : $0.index }
  }

  private var lastGoal: (index: Int, goal: Goal)? {
    for index in entries.indices.reversed() { if case .goal(let goal) = entries[index].body { return (index, goal) } }
    return nil
  }

  /// Nil without a goal, after a Clear, and once a message comes after a done goal.
  public var goal: GoalStatus? {
    guard let (index, goal) = lastGoal else { return nil }
    let state: GoalStatus.State
    let actions: [ThreadStore.GoalAction]
    switch goal.status {
    case "cleared": return nil
    case "active" where !isHot: (state, actions) = (.cold, [.resume, .clear])
    case "active":
      state = !interactions.isEmpty ? .waiting : goal.isPlanning ? .planning : goal.isVerifying ? .checking : .working
      actions = [.pause]
    case "blocked": (state, actions) = (.blocked, [.resume, .clear])
    case "budget_limited": (state, actions) = (.budget, [.clear])
    case "complete":
      let isOld = entries[index...].contains {
        if case .user(let message) = $0.body { !message.isInterjection && !message.isNote && $0.at > goal.asOf } else {
          false
        }
      }
      if isOld { return nil }
      (state, actions) = (.done, [.clear])
    default: (state, actions) = (.paused, [.resume, .clear])
    }
    return GoalStatus(goal: goal, entry: index, state: state, actions: actions)
  }
}
