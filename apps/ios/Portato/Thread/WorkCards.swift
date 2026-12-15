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

struct SubagentCard: View {
  let agent: Subagent
  let isOver: Bool

  private var state: (text: String, tone: Tone) {
    switch agent.status {
    case nil: isOver ? ("Not finished", .neutral) : ("Running", .info)
    case "failed": ("Failed", .danger)
    case "cancelled": ("Stopped", .neutral)
    default: ("Done", .success)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: "person.crop.circle").iconColumn(20).foregroundStyle(Theme.secondary)
        Text(PlainText.oneLine(agent.description)).font(.ui(.subheadline, .medium))
        Spacer(minLength: 8)
        StateBadge(text: state.text, tone: state.tone, isLive: agent.status == nil && !isOver)
      }
      Text(facts).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).padding(.leading, 30)
      if let error = agent.error { ProblemLine(text: PlainText.visible(error)).padding(.leading, 30) }
    }
    .font(.ui(.subheadline))
    .padding(12)
    .card(radius: Theme.panelRadius)
    .accessibilityElement(children: .combine)
  }

  private var facts: String {
    ["Subagent" + (agent.type.isEmpty ? "" : " · \(PlainText.oneLine(agent.type))"),
      agent.toolCalls.map { Formats.counted($0, "tool call", "tool calls") },
      agent.durationMs.map { Formats.duration(ms: $0) },
    ].compactMap { $0 }.joined(separator: " · ")
  }
}

struct WorkflowCard: View {
  let run: Workflow
  let context: ThreadContext
  let index: Int
  @State private var isReportOpen = false

  private var state: (text: String, tone: Tone) {
    switch run.status {
    case "active": ("Running", .info)
    case "complete": ("Done", .success)
    case "failed": ("Failed", .danger)
    case "cancelled": ("Stopped", .neutral)
    case "interrupted": ("Ended early", .neutral)
    case "budget_limited": ("Out of agents", .warning)
    default: ("Paused", .warning)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: "point.3.connected.trianglepath.dotted").iconColumn(20).foregroundStyle(Theme.secondary)
        Text(PlainText.oneLine(run.name)).font(.ui(.subheadline, .medium))
        Spacer(minLength: 8)
        StateBadge(text: state.text, tone: state.tone, isLive: run.status == "active")
      }
      if let objective = run.objective, !objective.isEmpty {
        Text(PlainText.visible(objective)).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lineLimit(3)
      }
      if !run.phases.isEmpty {
        VStack(alignment: .leading, spacing: 6) {
          ForEach(Array(run.phases.enumerated()), id: \.offset) { _, phase in
            HStack(alignment: .firstTextBaseline, spacing: 10) {
              Image(systemName: icon(phase.state)).iconColumn(20).foregroundStyle(color(phase.state))
                .accessibilityHidden(true)
              Text(PlainText.oneLine(phase.title))
                .foregroundStyle(phase.state == "active" ? Theme.foreground : Theme.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityValue(phase.state)
          }
        }
        .font(.ui(.footnote))
      }
      if let message = run.pauseMessage, !message.isEmpty {
        Text(PlainText.visible(message)).font(.ui(.footnote)).foregroundStyle(state.tone.color)
      }
      Text(facts).font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
      if let report = run.report, !report.isEmpty { reportFold(report) }
    }
    .font(.ui(.subheadline))
    .padding(12)
    .card(radius: Theme.panelRadius)
    .motion(Motion.smooth, value: isReportOpen)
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
    "\(Formats.counted(run.agentsUsed, "agent", "agents")) · \(Formats.duration(ms: run.elapsedMs))"
  }

  private func icon(_ state: String) -> String {
    state == "done" ? "checkmark.circle.fill" : state == "active" ? "circle.dotted" : "circle"
  }
  private func color(_ state: String) -> Color {
    state == "done" ? Theme.success : state == "active" ? Theme.accent : Theme.tertiary
  }
}
