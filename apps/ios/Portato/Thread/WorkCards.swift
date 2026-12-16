import PortatoKit
import SwiftUI

/// The agent's steps. Only the newest list of a turn is open.
struct PlanStepsCard: View {
  let steps: [PlanStep]
  let isNewest: Bool
  let isOver: Bool
  @State private var isToggled = false

  private var isOpen: Bool { isNewest != isToggled }
  private var done: Int { steps.count { $0.status == .done } }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      Button {
        isToggled.toggle()
      } label: {
        HStack(spacing: 10) {
          Image(systemName: "checklist").iconColumn(20).foregroundStyle(Theme.secondary)
          Text("\(done) of \(steps.count) done").font(.ui(.subheadline, .medium)).monospacedDigit()
            .contentTransition(.numericText())
          Spacer()
          Image(systemName: "chevron.down").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
            .rotationEffect(.degrees(isOpen ? 180 : 0))
        }
        .padding(.horizontal, 12)
        .frame(minHeight: 44)
        .contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityValue(isOpen ? "Open" : "Closed")
      if isOpen {
        VStack(alignment: .leading, spacing: 10) {
          ForEach(Array(steps.enumerated()), id: \.offset) { _, step in
            HStack(alignment: .firstTextBaseline, spacing: 10) {
              icon(step.status).iconColumn(20)
              Text(PlainText.visible(step.content))
                .foregroundStyle(step.status == .running ? Theme.foreground : Theme.secondary)
            }
            .accessibilityElement(children: .combine)
          }
        }
        .padding([.horizontal, .bottom], 12)
        .transition(.opacity)
      }
    }
    .font(.ui(.subheadline))
    .card(radius: Theme.panelRadius)
    .motion(Motion.smooth, value: isOpen)
    .motion(Motion.snappy, value: done)
  }

  @ViewBuilder private func icon(_ status: PlanStep.Status) -> some View {
    switch status {
    case .done: Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.success).accessibilityLabel("Done")
    case .running:
      Image(systemName: "circle.dotted").foregroundStyle(isOver ? Theme.tertiary : Theme.accent)
        .accessibilityLabel(isOver ? "Not finished" : "Running")
    case .pending: Image(systemName: "circle").foregroundStyle(Theme.tertiary).accessibilityLabel("Waiting")
    }
  }
}

/// A subagent. It opens the agent's own view.
struct SubagentCard: View {
  let agent: AgentRow
  let isOver: Bool
  let open: () -> Void

  var body: some View {
    Button(action: open) {
      VStack(alignment: .leading, spacing: 6) {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
          Image(systemName: "person.crop.circle").iconColumn(20).foregroundStyle(Theme.secondary)
            .accessibilityHidden(true)
          Text(PlainText.oneLine(agent.label)).font(.ui(.subheadline, .medium)).multilineTextAlignment(.leading)
          Spacer(minLength: 8)
          StateBadge(text: agent.word.text, tone: agent.word.tone, isLive: agent.state == .running)
        }
        AgentLine(agent: agent, kind: "Subagent").padding(.leading, 30)
        if let error = agent.error { ProblemLine(text: PlainText.visible(error)).padding(.leading, 30) }
      }
      .font(.ui(.subheadline))
      .padding(12)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .card(radius: Theme.panelRadius)
    .accessibilityElement(children: .combine)
    .accessibilityHint("Shows what the subagent did")
  }
}

/// A workflow run: its steps, its agents and its report.
struct WorkflowCard: View {
  let run: RunBlock
  let context: ThreadContext
  let index: Int
  @State private var isReportOpen = false
  @State private var showsAll = false

  var body: some View {
    let status = run.status
    VStack(alignment: .leading, spacing: 10) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: "point.3.connected.trianglepath.dotted").iconColumn(20).foregroundStyle(Theme.secondary)
          .accessibilityHidden(true)
        Text(run.name).font(.ui(.subheadline, .medium))
        Spacer(minLength: 8)
        StateBadge(text: status.text, tone: status.tone, isLive: status.isLive)
      }
      if let objective = run.flow?.objective, !objective.isEmpty {
        Text(PlainText.visible(objective)).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lineLimit(3)
      }
      if let phases = run.flow?.phases, !phases.isEmpty { steps(phases, isLive: status.isLive) }
      if let note = status.note {
        Text(note).font(.ui(.footnote)).foregroundStyle(status.tone == .neutral ? Theme.secondary : status.tone.color)
      }
      if !run.agents.isEmpty { agents }
      Text(facts).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).monospacedDigit()
      if run.canStop { StopRunButton(run: run, store: context.store, notice: context.notice) }
      if let report = run.flow?.report, !report.isEmpty { reportFold(report) }
    }
    .font(.ui(.subheadline))
    .padding(12)
    .card(radius: Theme.panelRadius)
    .motion(Motion.smooth, value: isReportOpen)
    .motion(Motion.smooth, value: showsAll)
  }

  private func steps(_ phases: [Workflow.Phase], isLive: Bool) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      ForEach(Array(phases.enumerated()), id: \.offset) { _, phase in
        let isActive = phase.state == "active" && isLive
        HStack(alignment: .firstTextBaseline, spacing: 10) {
          Image(systemName: phase.state == "done" ? "checkmark.circle.fill" : isActive ? "circle.dotted" : "circle")
            .iconColumn(20)
            .foregroundStyle(phase.state == "done" ? Theme.success : isActive ? Theme.accent : Theme.tertiary)
            .accessibilityHidden(true)
          Text(PlainText.oneLine(phase.title)).foregroundStyle(isActive ? Theme.foreground : Theme.secondary)
          Spacer(minLength: 8)
          if let count = count(phase) { Text(count).foregroundStyle(Theme.tertiary).monospacedDigit() }
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(phase.state == "done" ? "Done" : isActive ? "Running" : "Waiting")
      }
    }
    .font(.ui(.footnote))
  }

  private func count(_ phase: Workflow.Phase) -> String? {
    let own = run.agents.filter { $0.phase == phase.title }
    return own.isEmpty ? nil : "\(own.count { $0.state == .done }) of \(own.count)"
  }

  /// What runs or failed first; the rest in start order.
  private var shown: [AgentRow] {
    let first = run.agents.filter { $0.state == .running || $0.state == .failed }
    let rest = run.agents.filter { $0.state != .running && $0.state != .failed }
    return showsAll ? first + rest : Array((first + rest).prefix(5))
  }

  private var agents: some View {
    VStack(spacing: 0) {
      ForEach(shown) { agent in
        if agent.id != shown.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 40) }
        AgentButton(agent: agent) { context.openAgent(agent.id) }
      }
      if run.agents.count > 5 {
        Theme.borderSubtle.frame(height: 1)
        Button(showsAll ? "Show less" : "Show \(run.agents.count - 5) more agents") { showsAll.toggle() }
          .buttonStyle(.plain)
          .font(.ui(.footnote, .medium))
          .foregroundStyle(Theme.secondary)
          .frame(maxWidth: .infinity, minHeight: 44)
          .contentShape(.rect)
      }
    }
    .well()
    .accessibilityElement(children: .contain)
    .accessibilityLabel("Agents of \(run.name)")
  }

  @ViewBuilder private func reportFold(_ report: String) -> some View {
    Divider().overlay(Theme.border)
    Button {
      isReportOpen.toggle()
    } label: {
      HStack {
        Text("Report")
        Spacer()
        Image(systemName: "chevron.down").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          .rotationEffect(.degrees(isReportOpen ? 180 : 0))
      }
      .frame(minHeight: 32)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityValue(isReportOpen ? "Open" : "Closed")
    if isReportOpen {
      MarkdownView(blocks: context.markdown.blocks(index, report), font: .ui(.subheadline)).transition(.opacity)
    }
  }

  private var facts: String {
    guard let flow = run.flow else { return Formats.counted(run.agents.count, "agent", "agents") }
    let used =
      flow.agentBudget.map { "\(Formats.count(flow.agentsUsed)) of \(Formats.count($0)) agents used" }
      ?? Formats.counted(flow.agentsUsed, "agent used", "agents used")
    return "\(used) · \(Formats.duration(ms: flow.elapsedMs))"
  }
}
