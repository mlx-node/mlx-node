import PortatoKit
import SwiftUI

/// Everything that runs, waits or is planned in a Work conversation, with its Stop, Message and Delete.
struct ActivitySheet: View {
  let context: ThreadContext
  let folder: String?
  @Environment(\.dismiss) private var dismiss
  @State private var path: [String] = []
  @State private var openTool: OpenTool?
  @State private var notice = Notice()

  private struct OpenTool: Identifiable { let id: Int }
  private var store: ThreadStore { context.store }

  var body: some View {
    let state = store.state
    let running = state.running
    let schedules = state.schedules
    let plan = state.openPlan
    let goal = state.goal
    let isEmpty = running.isEmpty && schedules.isEmpty && plan == nil && goal == nil && state.interactions.isEmpty
    NavigationStack(path: $path) {
      ScrollView {
        VStack(alignment: .leading, spacing: 24) {
          if !state.interactions.isEmpty { needs(state.interactions) }
          if let goal { section("Goal") { goalCard(goal) } }
          if let plan {
            section("Plan") { PlanStepsCard(steps: plan, isNewest: true, isOver: !state.isBusy) }
          }
          if !running.isEmpty {
            section("Running") { ForEach(running) { row($0) } }
          }
          if !schedules.isEmpty {
            section("Scheduled") { ForEach(schedules) { schedule($0) } }
          }
          if isEmpty {
            Text("Nothing runs in this conversation now.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
              .frame(maxWidth: .infinity).padding(.vertical, 40)
          }
        }
        .padding(20)
        .readableWidth()
      }
      .background(Theme.background)
      .safeAreaInset(edge: .bottom) {
        if notice.line != nil {
          NoticeRow(notice: notice).padding(.vertical, 10).padding(.horizontal, 8).background(Theme.background)
        }
      }
      .motion(Motion.smooth, value: notice.line)
      .motion(Motion.smooth, value: running.map(\.id))
      .motion(Motion.smooth, value: schedules.map(\.id))
      .navigationTitle("Activity")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
      .navigationDestination(for: String.self) { AgentView(store: store, childId: $0) }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sheet(item: $openTool) { ToolSheet(context: context, index: $0.id, folder: folder) }
  }

  private func section(_ title: String, @ViewBuilder _ content: () -> some View) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      content()
    }
  }

  private func needs(_ open: [Interaction]) -> some View {
    section("Needs you") {
      VStack(spacing: 0) {
        ForEach(open) { item in
          if item.id != open.first?.id { Divider().overlay(Theme.border) }
          Button {
            dismiss()
          } label: {
            HStack(spacing: 10) {
              StatusDot(color: Theme.warning, isPulsing: true)
              Text(item.spoken).lineLimit(2).multilineTextAlignment(.leading)
              Spacer(minLength: 8)
              Text("Review").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
            }
            .font(.ui(.subheadline))
            .padding(.horizontal, 12)
            .frame(minHeight: 48)
            .contentShape(.rect)
          }
          .buttonStyle(.plain)
        }
      }
      .card(radius: Theme.panelRadius)
    }
  }

  private func goalCard(_ goal: GoalStatus) -> some View {
    VStack(alignment: .leading, spacing: 10) {
      Text(PlainText.visible(goal.goal.objective)).font(.ui(.subheadline, .medium))
      TimelineView(.periodic(from: .now, by: 1)) { time in
        VStack(alignment: .leading, spacing: 4) {
          StateBadge(text: goal.word(at: time.date), tone: goal.tone, isLive: goal.isRunning)
          if let use = goal.use(at: time.date) {
            Text(use).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).monospacedDigit()
          }
        }
      }
      if let budget = goal.goal.tokenBudget, budget > 0 {
        Meter(value: Double(goal.goal.tokensUsed) / Double(budget))
      }
      HStack(spacing: 8) {
        ForEach(goal.actions, id: \.self) { action in
          AsyncButton {
            await notice.run(action.failure) { () throws(RemoteError) in try await store.goal(action) }
          } label: {
            Label(action.name, systemImage: action.icon)
          }
          .buttonStyle(.portato(.secondary))
        }
      }
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card(radius: Theme.panelRadius)
  }

  // MARK: Running

  @ViewBuilder private func row(_ work: RunningWork) -> some View {
    switch work {
    case .agent(let agent):
      HStack(spacing: 0) {
        AgentButton(agent: agent) { path.append(agent.id) }
        if agent.canStop {
          stop(agent.label, title: agent.stopTitle, text: agent.stopText) { () throws(RemoteError) in
            try await store.stopAgent(agent.live?.childId ?? agent.id)
          }
        }
      }
      .card(radius: Theme.panelRadius)
    case .run(let run): runCard(RunBlock(run.id, store.state))
    case .task(let task): taskCard(task)
    }
  }

  private func runCard(_ run: RunBlock) -> some View {
    let active = run.agents.filter { $0.state == .running }
    return VStack(alignment: .leading, spacing: 10) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: "point.3.connected.trianglepath.dotted").iconColumn(20).foregroundStyle(Theme.secondary)
          .accessibilityHidden(true)
        VStack(alignment: .leading, spacing: 2) {
          Text(run.name).font(.ui(.subheadline, .medium))
          Text(run.step ?? run.status.note ?? "Workflow").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
        }
        Spacer(minLength: 8)
        StateBadge(text: run.status.text, tone: run.status.tone, isLive: run.status.isLive)
      }
      if !active.isEmpty {
        VStack(spacing: 0) {
          ForEach(active) { agent in
            if agent.id != active.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 40) }
            AgentButton(agent: agent) { path.append(agent.id) }
          }
        }
        .well()
      }
      if run.canStop { StopRunButton(run: run, store: store, notice: notice) }
    }
    .padding(12)
    .card(radius: Theme.panelRadius)
  }

  private func taskCard(_ task: TaskRow) -> some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack(spacing: 0) {
        Button {
          openTool = OpenTool(id: task.entry)
        } label: {
          HStack(alignment: .firstTextBaseline, spacing: 10) {
            Image(systemName: task.isMonitor ? "dot.radiowaves.left.and.right" : "terminal").iconColumn(20)
              .foregroundStyle(Theme.secondary).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
              Text(PlainText.oneLine(task.title)).font(.ui(.subheadline, .medium)).lineLimit(2)
                .multilineTextAlignment(.leading)
              TimelineView(.periodic(from: .now, by: 1)) { time in
                Text(facts(task, at: time.date)).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).monospacedDigit()
              }
            }
            Spacer(minLength: 8)
          }
          .padding(12)
          .contentShape(.rect)
        }
        .buttonStyle(.plain)
        if task.canStop {
          stop(
            task.title, title: task.isMonitor ? "Stop this monitor?" : "Stop this command?",
            text: "It stops now. The agent is told and may answer."
          ) { () throws(RemoteError) in try await store.stopTask(task.id) }
        }
      }
      if let live = task.live, !live.recent.isEmpty { TaskEvents(task: live).padding([.horizontal, .bottom], 12) }
    }
    .card(radius: Theme.panelRadius)
  }

  private func facts(_ task: TaskRow, at now: Date) -> String {
    if task.live?.isStopping == true { return "Stopping…" }
    return [
      task.isMonitor ? "Monitor" : "Command",
      Formats.duration(ms: max(0, now.timeIntervalSince(task.startedAt)) * 1_000),
      task.live.flatMap { $0.eventCount > 0 ? Formats.counted($0.eventCount, "event", "events") : nil },
    ].compactMap { $0 }.joined(separator: " · ")
  }

  private func stop(
    _ name: String, title: String, text: String, _ action: @escaping () async throws(RemoteError) -> Void
  ) -> some View {
    ConfirmButton(title: title, text: text, confirm: "Stop", keep: "Keep running") {
      await end("Could not stop \(PlainText.oneLine(name)).", gone: "It already ended.", action)
    } label: {
      Image(systemName: "stop.fill").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        .frame(width: 48, height: 48).contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityLabel("Stop \(PlainText.oneLine(name))")
  }

  /// A Stop or a Delete that finds its work gone did what the person wanted.
  private func end(_ lead: String, gone: String, _ action: () async throws(RemoteError) -> Void) async {
    do throws(RemoteError) {
      try await action()
    } catch {
      if case .refused(_, _, _, 404) = error { notice.say(gone) } else { notice.say("\(lead) \(error.message)", .danger) }
    }
  }

  // MARK: Schedules

  private func schedule(_ row: ScheduleRow) -> some View {
    HStack(spacing: 0) {
      Button {
        openTool = OpenTool(id: row.entry)
      } label: {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
          Image(systemName: "clock").iconColumn(20).foregroundStyle(Theme.secondary).accessibilityHidden(true)
          VStack(alignment: .leading, spacing: 2) {
            Text(PlainText.oneLine(row.title)).font(.ui(.subheadline, .medium)).lineLimit(2)
              .multilineTextAlignment(.leading)
            TimelineView(.periodic(from: .now, by: 20)) { time in
              Text(words(row, at: time.date)).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).monospacedDigit()
                .multilineTextAlignment(.leading)
            }
          }
          Spacer(minLength: 8)
        }
        .padding(12)
        .contentShape(.rect)
      }
      .buttonStyle(.plain)
      if row.canDelete {
        let isOverdue = row.state == .paused && (row.nextAt ?? .distantFuture) < .now
        ConfirmButton(
          title: "Delete this schedule?",
          text: "It will not run again.\(isOverdue ? " Its time has passed: it may run once while it opens." : "")",
          confirm: "Delete", keep: "Keep"
        ) {
          await end("Could not delete the schedule.", gone: "It was already removed.") { () throws(RemoteError) in
            try await store.deleteSchedule(row.id)
          }
        } label: {
          Image(systemName: "trash").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
            .frame(width: 48, height: 48).contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Delete schedule \(PlainText.oneLine(row.title))")
      }
    }
    .card(radius: Theme.panelRadius)
  }

  private func words(_ row: ScheduleRow, at now: Date) -> String {
    let when: String =
      switch row.state {
      case .opening: "Opening…"
      case .removing: "Removing…"
      case .firing: "Running now"
      case .paused: "Paused. Runs again after your next message."
      case .waiting: row.nextAt.map { $0 <= now ? "Due" : "Next \(Self.time($0, now))" } ?? "Schedule"
      }
    return [row.every.map(PlainText.oneLine), when].compactMap { $0 }.joined(separator: " · ")
  }

  private static func time(_ date: Date, _ now: Date) -> String {
    Calendar.current.isDate(date, inSameDayAs: now)
      ? date.formatted(date: .omitted, time: .shortened)
      : date.formatted(.dateTime.month(.abbreviated).day().hour().minute())
  }
}

/// The last events of a monitor. The host keeps five.
struct TaskEvents: View {
  let task: LiveTask

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      ForEach(Array(task.recent.enumerated()), id: \.offset) { _, event in
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          Text(event.at.formatted(date: .omitted, time: .standard)).foregroundStyle(Theme.tertiary)
          Text(PlainText.oneLine(event.text)).foregroundStyle(Theme.secondary).lineLimit(3)
        }
      }
      if task.eventCount > task.recent.count {
        Text("Only the last 5 are kept.").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      }
    }
    .font(.code(.caption))
    .padding(10)
    .frame(maxWidth: .infinity, alignment: .leading)
    .well()
  }
}
