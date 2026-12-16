import PortatoKit
import SwiftUI

/// One workflow run with its agents, as its card shows it. The rules come from
/// `packages/dashboard/ui/src/lib/run-view.ts`.
struct RunBlock: Equatable, Identifiable {
  enum Owner { case you, mainAgent }
  var id: String
  var flow: Workflow?
  var view: WorkflowRun?
  var agents: [AgentRow]
  /// Who stopped or paused it.
  var by: Owner?
  /// The label of its agent that waits for the person.
  var asking: String?

  init(_ id: String, _ state: ThreadState) {
    self.id = id
    flow = state.workflow(id)
    view = state.runs.first { $0.id == id }
    agents = state.agents(of: id)
    asking = state.interactions.first { $0.fromRun == id }?.from
    by = Self.owner(id, state.entries)
  }

  private static func owner(_ id: String, _ entries: [TranscriptEntry]) -> Owner? {
    for entry in entries.reversed() {
      switch entry.body {
      case .tool(let call) where call.run?.id == id:
        switch call.run?.kind {
        case .resume, .launch: return nil
        case .stop, .pause: if call.status == "completed" { return .mainAgent }
        case .check, nil: break
        }
      case .user(let message) where message.runControl?.runId == id:
        return message.runControl?.verb == "resume" ? nil : .you
      default: break
      }
    }
    return nil
  }

  var name: String { flow.map { PlainText.oneLine($0.name) } ?? view.map { PlainText.oneLine($0.name) } ?? "Workflow" }
  var canStop: Bool { view?.canStop ?? false }
  var isWorking: Bool { status.isLive }
  var running: Int { agents.count { $0.state == .running } }

  struct Status {
    var text: String
    var tone: Tone
    var isLive = false
    var note: String?
  }

  var status: Status {
    let word = flow?.status ?? view?.status ?? "active"
    let failed = agents.count { $0.state == .failed }
    if view?.isStopping == true, word == "active" || word == "cancelled" {
      return Status(text: "Stopping…", tone: .neutral, isLive: true, note: "Its agents are winding down")
    }
    let message = flow?.pauseMessage.map(PlainText.visible) ?? ""
    switch word {
    case "active":
      guard view != nil else {
        return Status(
          text: "Ended early", tone: .neutral,
          note: "The main agent's process stopped before the run finished. It cannot resume.")
      }
      if let asking {
        return Status(
          text: "Waiting for you", tone: .warning, isLive: true, note: "\(PlainText.oneLine(asking)) asks for permission.")
      }
      let again = agents.first { $0.state == .running && $0.attempts.count > 1 }
      return Status(
        text: "Running", tone: .info, isLive: true,
        note: again.map { "\(PlainText.oneLine($0.label)) answered in the wrong format. It tries once more." })
    case "complete":
      return failed > 0
        ? Status(text: "Done, \(failed) of \(agents.count) agents failed", tone: .warning)
        : Status(text: "Done", tone: .success)
    case "failed": return Status(text: "Failed", tone: .danger, note: message.isEmpty ? nil : message)
    case "cancelled":
      let text = by == .you ? "Stopped by you" : by == .mainAgent ? "Stopped by the main agent" : "Stopped"
      return Status(text: text, tone: .neutral, note: by == .you ? "The main agent has not been told." : nil)
    case "interrupted":
      return by == nil
        ? Status(
          text: "Ended early", tone: .neutral,
          note: "The main agent's process stopped before the run finished. It cannot resume.")
        : Status(
          text: "Stopped", tone: .neutral, note: "Its agents took too long to stop, so it cannot resume.")
    case "budget_limited":
      return Status(text: "Out of agents", tone: .warning, note: "To go on, ask the main agent to resume it.")
    default:
      let text = by == .you ? "Paused by you" : by == .mainAgent ? "Paused by the main agent" : "Paused"
      let why = by != nil ? "Its running agents were stopped. " : message.isEmpty ? "" : "Paused: \(message) "
      return Status(text: text, tone: .warning, note: "\(why)To go on, ask the main agent to resume it.")
    }
  }

  /// `Step 2 of 3: Verify`, while it runs.
  var step: String? {
    guard let flow, flow.status == "active", let phase = flow.currentPhase else { return nil }
    let title = PlainText.oneLine(phase)
    guard let index = flow.phases.firstIndex(where: { $0.title == phase }) else { return title }
    return "Step \(index + 1) of \(flow.phases.count): \(title)"
  }
}

/// The place of each run and each subagent in a transcript.
struct WorkBlocks {
  var runs: [Int: RunBlock] = [:]
  var ids: Set<String> = []
  var agents: [Int: AgentRow] = [:]

  init() {}

  /// A run stands at the call that started it, else at its own first line, else at its first agent.
  init(_ state: ThreadState) {
    var places: [String: (index: Int, rank: Int)] = [:]
    for (index, entry) in state.entries.enumerated() {
      let found: (String, Int)? =
        switch entry.body {
        case .tool(let call) where call.run?.kind == .launch: call.run?.id.map { ($0, 0) }
        case .workflow(let flow): (flow.runId, 1)
        case .subagent(let agent): agent.run.map { ($0, 2) }
        default: nil
        }
      guard let (id, rank) = found else { continue }
      if let place = places[id], place.rank <= rank { continue }
      places[id] = (index, rank)
    }
    for (id, place) in places {
      runs[place.index] = RunBlock(id, state)
      ids.insert(id)
    }
    for row in state.agents(of: nil) { if let entry = row.entry { agents[entry] = row } }
  }
}
