import PortatoKit
import SwiftUI

/// What a rewind to one message removes and puts back. The person picks the parts and confirms.
struct RewindSheet: View {
  let store: ThreadStore
  let entry: Int
  let mode: ChatMode
  /// The text of the message whose rewind starts; nil when the host refused it.
  let starts: (String?) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var plan: RewindPlan?
  @State private var message = ""
  @State private var sentAt = 0.0
  @State private var picked = RewindMode.conversation
  @State private var problem: String?
  @State private var isWorking = false
  /// The host has the request, or can have it.
  @State private var isSent = false

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 16) {
          if !message.isEmpty {
            Text(message).font(.ui(.subheadline)).lineLimit(4).padding(12)
              .frame(maxWidth: .infinity, alignment: .leading).well()
          }
          if let plan {
            if mode == .work, plan.fileCount > 0 { modes(plan) }
            notes(plan)
            if picked != .conversation, plan.fileCount > 0 { files(plan) }
          } else if problem == nil {
            HStack(spacing: 10) {
              Spinner()
              Text(mode == .work ? "Checking files…" : "Opening the conversation…").foregroundStyle(Theme.secondary)
            }
            .font(.ui(.subheadline))
          }
          if let problem {
            ProblemLine(text: problem)
            if plan == nil { Button("Try again") { Task { await read() } }.buttonStyle(.portato(.secondary)) }
          }
        }
        .padding(20)
      }
      .background(Theme.surface)
      .safeAreaInset(edge: .bottom) { if let plan { confirm(plan) } }
      .navigationTitle("Rewind to this message?")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) {
          Button("Close", systemImage: "xmark") { dismiss() }
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents(mode == .work ? [.large] : [.medium, .large])
    .presentationDragIndicator(.visible)
    .interactiveDismissDisabled(isWorking)
    .motion(Motion.smooth, value: picked)
    .motion(Motion.smooth, value: plan)
    .task {
      if case .user(let user) = store.state.entries.indices.contains(entry) ? store.state.entries[entry].body : nil {
        message = user.text
        sentAt = store.state.entries[entry].ts
      }
      await read()
    }
    .onChange(of: store.state.rewindEnd) { _, end in if let end, isSent { finish(end) } }
    .sensoryFeedback(.selection, trigger: picked)
    .sensoryFeedback(.error, trigger: problem) { _, problem in problem != nil }
  }

  private func modes(_ plan: RewindPlan) -> some View {
    let files = Formats.counted(plan.fileCount, "file", "files")
    return VStack(spacing: 0) {
      ChoiceRow(
        title: "Conversation and files",
        detail: plan.conflicts > 0
          ? "Puts \(files) back · \(plan.conflicts) changed outside" : "Puts \(files) back as \(plan.fileCount == 1 ? "it was" : "they were")",
        isPicked: picked == .all
      ) { picked = .all }
      Divider().overlay(Theme.border)
      ChoiceRow(
        title: "Conversation only", detail: "Files stay as they are now", isPicked: picked == .conversation
      ) { picked = .conversation }
      Divider().overlay(Theme.border)
      ChoiceRow(title: "Files only", detail: "The conversation stays as it is", isPicked: picked == .files) {
        picked = .files
      }
    }
    .card(radius: Theme.panelRadius)
    .disabled(isWorking)
  }

  private func notes(_ plan: RewindPlan) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      ForEach(lines(plan), id: \.self) { line in
        HStack(alignment: .firstTextBaseline, spacing: 10) {
          Circle().fill(Theme.tertiary).frame(width: 4, height: 4).alignmentGuide(.firstTextBaseline) { $0[.bottom] + 3 }
          Text(line).fixedSize(horizontal: false, vertical: true)
        }
      }
    }
    .font(.ui(.subheadline))
    .foregroundStyle(Theme.secondary)
  }

  private func lines(_ plan: RewindPlan) -> [String] {
    func count(_ value: Int, _ one: String, _ many: String) -> String? {
      value == 0 ? nil : value == 1 ? one : "\(value) \(many)"
    }
    let conflict = plan.conflicts == 0
      ? nil : "\(Formats.counted(plan.conflicts, "file", "files")) changed outside the agent. Restoring overwrites that."
    let limits =
      """
      Only files the agent edited are restored. Changes from shell commands and from the agents it started stay. \
      Files the agent made are deleted.
      """
    if picked == .files {
      let files = Formats.counted(plan.fileCount, "file", "files")
      return [
        "Puts \(files) back as \(plan.fileCount == 1 ? "it was" : "they were") before this message. The conversation stays.",
        conflict, limits,
      ].compactMap { $0 }
    }
    let steps = plan.steps
    var lines: [String?] = [
      steps == 0
        ? "Removes this message."
        : "Removes this message and \(steps) later \(steps == 1 ? "step" : "steps").",
      "The message text goes back to the message box.",
      plan.hasAttachments ? "The files and folders this message attached are not attached again." : nil,
      count(
        plan.commands, "1 background command started after this message is stopped.",
        "background commands started after this message are stopped."),
      count(
        plan.schedules, "1 schedule made after this message is deleted.",
        "schedules made after this message are deleted."),
      count(plan.runs, "1 workflow started after this message stops.", "workflows started after this message stop."),
    ]
    if picked == .all {
      lines += [conflict, limits]
    } else if mode == .work {
      lines.append("Files stay as they are now. The agent will not remember changing them.")
    }
    lines.append("This cannot be undone. Fork first to keep a copy.")
    return lines.compactMap { $0 }
  }

  private func files(_ plan: RewindPlan) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "Files to restore (\(plan.fileCount))")
      VStack(alignment: .leading, spacing: 8) {
        ForEach(plan.files, id: \.path) { file in
          VStack(alignment: .leading, spacing: 2) {
            Text(PlainText.oneLine(PlainText.relative(file.path, to: store.state.conversation?.cwd)))
              .font(.code(.footnote)).lineLimit(1).truncationMode(.head)
            if let state = words(file.state) { Text(state).font(.ui(.caption)).foregroundStyle(Theme.warning) }
          }
        }
        if plan.filesMore > 0 {
          Text("\(plan.filesMore) more").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
        }
      }
      .padding(12)
      .frame(maxWidth: .infinity, alignment: .leading)
      .well()
    }
    .transition(.opacity)
  }

  private func words(_ state: RewindPlan.File.State) -> String? {
    switch state {
    case .clean: nil
    case .modified: "changed since the agent wrote it"
    case .deleted: "deleted since the agent wrote it"
    case .created: "made again since the agent removed it"
    }
  }

  private func confirm(_ plan: RewindPlan) -> some View {
    let isOver = picked != .conversation && plan.conflicts > 0
    return HStack(spacing: 12) {
      Button("Cancel") { dismiss() }.buttonStyle(.portato(.secondary)).disabled(isWorking)
      Button {
        Task { await start(plan) }
      } label: {
        Text(isOver ? "Restore and overwrite" : picked == .files ? "Restore files" : "Rewind")
          .opacity(isWorking ? 0 : 1)
          .overlay { if isWorking { ProgressView().controlSize(.small) } }
      }
      .buttonStyle(.portato(.dangerFill))
      .disabled(isWorking)
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 12)
    .background(Theme.surface)
    .overlay(alignment: .top) { Theme.border.frame(height: 1) }
  }

  private func read() async {
    isWorking = false
    problem = nil
    do throws(RemoteError) {
      let plan = try await store.planRewind(to: entry, ts: sentAt)
      // A file that the person changed is never overwritten without a pick.
      picked = mode == .work && plan.fileCount > 0 && plan.conflicts == 0 ? .all : .conversation
      self.plan = plan
    } catch {
      plan = nil
      problem = error.message
    }
  }

  private func start(_ plan: RewindPlan) async {
    (isWorking, isSent) = (true, true)
    problem = nil
    starts(message)
    do throws(RemoteError) {
      try await store.rewind(plan, picked)
    } catch {
      problem = error.message
      switch error {
      // The host can still do it. Its end comes with the next connection.
      case .unknownOutcome, .timeout: self.plan = nil
      case .disconnected, .refused:
        (isWorking, isSent) = (false, false)
        starts(nil)
        if error.reason == "rewind-changed" { self.plan = nil }
      }
    }
  }

  private func finish(_ end: RewindEnd) {
    (isWorking, isSent) = (false, false)
    guard !end.isDone else { return dismiss() }
    problem = end.line.text
    if end.outcome == "changed" { plan = nil }
  }
}
