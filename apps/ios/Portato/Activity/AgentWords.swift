import PortatoKit
import SwiftUI

// The words come from `packages/dashboard/ui/src/lib/chat-strings.ts` (`agent`, `activity`, `goal`).

extension AgentRow {
  var word: (text: String, tone: Tone) {
    if live?.isStopping == true { return ("Stopping…", .neutral) }
    return switch state {
    case .running: ("Running", .info)
    case .done: ("Done", .success)
    case .failed: ("Failed", .danger)
    case .stopped: (wasStoppedByPerson ? "Stopped by you" : "Stopped", .neutral)
    case .unfinished: ("Not finished", .neutral)
    }
  }

  /// What is said of it after its end, or before its first live line.
  func facts(_ kind: String?) -> String {
    [
      kind, attempts.count > 1 ? "attempt \(attempts.count)" : nil,
      continues.map { "continues \(PlainText.oneLine($0))" },
      state != .running && durationMs > 0 ? Formats.duration(ms: durationMs) : nil,
      state != .running ? tokensUsed.map { "\(Formats.short($0)) tokens used" } : nil,
    ].compactMap { $0 }.joined(separator: " · ")
  }

  var stopTitle: String { run == nil ? "Stop this subagent?" : "Stop this agent?" }
  var stopText: String {
    run == nil
      ? "It stops now. If the main agent waits for it, it goes on without the result."
      : """
      It stops now. The workflow gets a cancelled result for it, and its script decides what happens next. \
      It may skip it, or fail.
      """
  }
}

extension HelperProgress {
  var doingWords: String {
    switch doing {
    case .thinking: "Thinking"
    case .writing: "Writing"
    case .compacting: "Compacting"
    case .tool(let title): "Running: \(PlainText.oneLine(title))"
    case nil: "Starting…"
    }
  }
}

/// The second line of an agent: what it does now, or how it ended.
struct AgentLine: View {
  let agent: AgentRow
  var kind: String?

  var body: some View {
    VStack(alignment: .leading, spacing: 2) {
      let facts = agent.facts(kind)
      if !facts.isEmpty { Text(facts) }
      if agent.state == .running {
        TimelineView(.periodic(from: .now, by: 1)) { time in
          VStack(alignment: .leading, spacing: 2) { live(at: time.date) }
        }
      }
    }
    .font(.ui(.footnote))
    .foregroundStyle(Theme.tertiary)
    .monospacedDigit()
    .multilineTextAlignment(.leading)
  }

  @ViewBuilder private func live(at now: Date) -> some View {
    if let progress = agent.progress {
      let quiet = now.timeIntervalSince(progress.at)
      if quiet >= 20 {
        Text("Quiet for \(Formats.duration(ms: quiet * 1_000))").foregroundStyle(Theme.warning)
      } else {
        Text(progress.doingWords).lineLimit(1).foregroundStyle(Theme.secondary)
      }
      FlowLayout(spacing: 6, lineSpacing: 2) {
        if progress.turns > 0 { Text("turn \(progress.turns)") }
        if progress.toolCalls > 0 { Text(Formats.counted(progress.toolCalls, "call", "calls")) }
        if progress.contextPercent >= 1 {
          Text("\(Int(progress.contextPercent.rounded()))% full")
            .foregroundStyle(progress.contextPercent >= 80 ? Theme.warning : Theme.tertiary)
        }
        if progress.errors > 0 {
          Text(Formats.counted(progress.errors, "error", "errors")).foregroundStyle(Theme.danger)
        }
        if progress.failedCalls > 0 {
          Text(Formats.counted(progress.failedCalls, "failed call", "failed calls")).foregroundStyle(Theme.warning)
        }
        if let start = agent.startedAt { Text(Formats.duration(ms: max(0, now.timeIntervalSince(start)) * 1_000)) }
      }
    } else {
      Text("Starting…").foregroundStyle(Theme.secondary)
    }
  }
}

/// One agent in a list. It opens the agent's own view.
struct AgentButton: View {
  let agent: AgentRow
  let open: () -> Void

  var body: some View {
    Button(action: open) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        AgentStateMark(agent: agent).iconColumn(18)
        VStack(alignment: .leading, spacing: 2) {
          Text(PlainText.oneLine(agent.label)).lineLimit(2).foregroundStyle(Theme.foreground)
            .multilineTextAlignment(.leading)
          AgentLine(agent: agent)
        }
        Spacer(minLength: 8)
        Image(systemName: "chevron.right").font(.ui(.caption2, .medium)).foregroundStyle(Theme.tertiary)
          .accessibilityHidden(true)
      }
      .font(.ui(.footnote, .medium))
      .padding(.horizontal, 12)
      .padding(.vertical, 10)
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityElement(children: .combine)
    .accessibilityValue(agent.word.text)
  }
}

struct AgentStateMark: View {
  let agent: AgentRow
  var body: some View {
    switch agent.state {
    case .running: Spinner()
    case .done: Image(systemName: "checkmark").foregroundStyle(Theme.success)
    case .failed: Image(systemName: "xmark").foregroundStyle(Theme.danger)
    case .stopped, .unfinished: Image(systemName: "minus").foregroundStyle(Theme.tertiary)
    }
  }
}

struct StopRunButton: View {
  let run: RunBlock
  let store: ThreadStore
  let notice: Notice

  private var text: String {
    switch run.running {
    case 0: "It stops now. Finished work is kept."
    case 1: "Its 1 running agent stops now. If you resume later, the group it ran in starts again whole."
    default:
      "Its \(run.running) running agents stop now. If you resume later, the group they ran in starts again whole."
    }
  }

  var body: some View {
    ConfirmButton(title: "Stop this workflow?", text: text, confirm: "Stop workflow", keep: "Keep running") {
      await notice.run("Could not stop the run.") { () throws(RemoteError) in try await store.stopRun(run.id) }
    } label: {
      Label("Stop workflow", systemImage: "stop.fill")
    }
    .buttonStyle(.portato(.secondary))
  }
}

extension GoalStatus {
  func word(at now: Date = .now) -> String {
    switch state {
    case .planning: "Planning"
    case .working: "Working"
    case .checking: "Checking"
    case .waiting: "Waiting for you"
    case .paused, .blocked: goal.word
    case .budget: "Budget used · \(Formats.short(goal.tokensUsed))"
    case .done: "Done · \(Formats.duration(ms: elapsedMs(at: now))) · \(Formats.short(goal.tokensUsed)) tokens"
    case .cold: "Paused: the agent is not running"
    }
  }

  var tone: Tone {
    switch state {
    case .planning, .working, .checking: .info
    case .waiting, .paused, .blocked, .budget: .warning
    case .done: .success
    case .cold: .neutral
    }
  }

  /// `4m 12s · 31K of 200K tokens`, while it goes on.
  func use(at now: Date) -> String? {
    guard state != .done, state != .budget else { return nil }
    let tokens =
      goal.tokenBudget.map { "\(Formats.short(goal.tokensUsed)) of \(Formats.short($0)) tokens" }
      ?? "\(Formats.short(goal.tokensUsed)) tokens"
    return "\(Formats.duration(ms: elapsedMs(at: now))) · \(tokens)"
  }
}

extension ThreadStore.GoalAction {
  var name: String { rawValue.capitalized }
  var icon: String { self == .pause ? "pause.fill" : self == .resume ? "play.fill" : "xmark" }
  var failure: String { "Could not \(rawValue) the goal." }
}

/// The goal above the message box, with its buttons.
struct GoalStrip: View {
  let goal: GoalStatus
  let store: ThreadStore
  let notice: Notice
  let open: () -> Void

  var body: some View {
    HStack(spacing: 0) {
      Button(action: open) {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
          Image(systemName: "target").foregroundStyle(goal.tone.color).accessibilityHidden(true)
          VStack(alignment: .leading, spacing: 1) {
            Text(PlainText.oneLine(goal.goal.objective)).font(.ui(.footnote, .medium)).lineLimit(1)
            TimelineView(.periodic(from: .now, by: 1)) { time in
              Text([goal.word(at: time.date), goal.use(at: time.date)].compactMap { $0 }.joined(separator: " · "))
                .font(.ui(.caption)).foregroundStyle(Theme.secondary).monospacedDigit().lineLimit(1)
            }
          }
          Spacer(minLength: 0)
        }
        .padding(.leading, 14)
        .padding(.vertical, 8)
        .contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityElement(children: .combine)
      .accessibilityLabel("Goal: \(PlainText.oneLine(goal.goal.objective)), \(goal.word())")
      ForEach(goal.actions, id: \.self) { action in
        AsyncButton {
          await notice.run(action.failure) { () throws(RemoteError) in try await store.goal(action) }
        } label: {
          Image(systemName: action.icon).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .frame(width: 44, height: 44).contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(action.name) the goal")
      }
    }
    .card(radius: Theme.panelRadius)
  }
}
