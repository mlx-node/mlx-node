import PortatoKit
import SwiftUI

/// One agent on its own: what it does, its whole transcript, and Stop and Message while it runs.
struct AgentView: View {
  let store: ThreadStore
  let childId: String
  @State private var attempt: String?
  @State private var openTool: OpenTool?
  @State private var selected: SelectedText?
  @State private var notice = Notice()
  @State private var text = ""
  @State private var contexts: [String: ThreadContext] = [:]
  @State private var isPromptOpen = false
  @FocusState private var isFocused: Bool

  private struct OpenTool: Identifiable { let id: Int }
  private struct SelectedText: Identifiable {
    let id = UUID()
    let text: String
  }

  private var agent: AgentRow? { store.state.agent(childId) }
  private var shown: String { attempt ?? agent?.id ?? childId }
  private var feed: AgentFeed? { store.feeds[shown] }

  var body: some View {
    VStack(spacing: 0) {
      if let agent { header(agent) }
      transcript
    }
    .background(Theme.surface)
    .environment(\.threadGround, Theme.surface)
    .safeAreaInset(edge: .bottom, spacing: 0) { footer }
    .navigationTitle(agent.map { PlainText.oneLine($0.label) } ?? "Agent")
    .navigationBarTitleDisplayMode(.inline)
    .sheet(item: $openTool) { tool in
      if let context = contexts[shown] {
        ToolSheet(context: context, index: tool.id, folder: store.state.conversation?.cwd)
      }
    }
    .sheet(item: $selected) { SelectTextSheet(text: $0.text) }
    .task(id: shown) {
      let context = ThreadContext(store: store, agent: shown)
      // Only the bindings: the view holds this context, so a closure that holds the view keeps both in memory.
      context.openTool = { [$openTool] in $openTool.wrappedValue = OpenTool(id: $0) }
      context.selectText = { [$selected] in $selected.wrappedValue = SelectedText(text: $0) }
      contexts[shown] = context
      await store.watch(shown)
    }
  }

  private func header(_ agent: AgentRow) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack(spacing: 8) {
        StateBadge(text: agent.word.text, tone: agent.word.tone, isLive: agent.state == .running)
        Text(place(agent)).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lineLimit(1)
        Spacer(minLength: 0)
        if agent.attempts.count > 1 {
          Menu {
            Picker("Attempts", selection: Binding(get: { shown }, set: { attempt = $0 })) {
              ForEach(Array(agent.attempts.enumerated()), id: \.element) { index, id in
                Text("Attempt \(index + 1)").tag(id)
              }
            }
          } label: {
            HStack(spacing: 4) {
              Text("Attempt \((agent.attempts.firstIndex(of: shown) ?? 0) + 1)")
              Image(systemName: "chevron.down").font(.ui(.caption2))
            }
            .font(.ui(.footnote, .medium)).foregroundStyle(Theme.foreground).frame(minHeight: 44)
          }
        }
      }
      AgentLine(agent: agent)
      if let error = agent.error { ProblemLine(text: PlainText.visible(error)) }
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .overlay(alignment: .bottom) { Theme.border.frame(height: 1) }
  }

  private func place(_ agent: AgentRow) -> String {
    guard let run = agent.run else { return "Subagent" }
    return store.state.workflow(run).map { PlainText.oneLine($0.name) } ?? "Workflow"
  }

  @ViewBuilder private var transcript: some View {
    switch feed?.phase {
    case .failed:
      VStack(spacing: 12) {
        Text("Could not read this agent's lines.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        Button("Try again") { store.watch(again: shown) }.buttonStyle(.portato(.secondary, wide: false))
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity)
    case nil, .loading:
      ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity).accessibilityLabel("Reading the agent's lines")
    case .live, .ended:
      if let feed, let context = contexts[shown], !feed.entries.isEmpty {
        EndScroll(
          rows: feed.entries.count, isRunning: feed.phase == .live,
          isGrowing: feed.phase == .live && feed.entries.last?.words != nil
        ) {
          prompt(feed)
          ForEach(TranscriptRow.make(feed).filter { $0.id.index > 0 || !isPrompt(feed) }) { row in
            TranscriptRowView(row: row, folder: store.state.conversation?.cwd, context: context).equatable()
          }
        }
        .id(shown)
      } else {
        Text("No lines yet.").font(.ui(.subheadline)).foregroundStyle(Theme.tertiary)
          .frame(maxWidth: .infinity, maxHeight: .infinity)
      }
    }
  }

  private func isPrompt(_ feed: AgentFeed) -> Bool {
    if case .user = feed.entries.first?.body { true } else { false }
  }

  @ViewBuilder private func prompt(_ feed: AgentFeed) -> some View {
    if case .user(let message) = feed.entries.first?.body {
      Button {
        isPromptOpen.toggle()
      } label: {
        VStack(alignment: .leading, spacing: 6) {
          HStack {
            GroupLabel(title: "Prompt")
            Spacer()
            Image(systemName: "chevron.down").font(.ui(.caption2)).foregroundStyle(Theme.tertiary)
              .rotationEffect(.degrees(isPromptOpen ? 180 : 0))
          }
          Text(PlainText.visible(message.text)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .lineLimit(isPromptOpen ? nil : 3).multilineTextAlignment(.leading)
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(.rect)
      }
      .buttonStyle(.plain)
      .well()
      .padding(.top, 14)
      .accessibilityValue(isPromptOpen ? "Open" : "Closed")
    }
  }

  // MARK: Stop and Message

  @ViewBuilder private var footer: some View {
    if let agent, agent.state == .running, shown == agent.id {
      VStack(alignment: .leading, spacing: 8) {
        NoticeRow(notice: notice).padding(.horizontal, -12)
        if agent.canMessage {
          field(agent)
        } else if agent.run == nil, let why = whyNoMessage(agent) {
          Text(why).font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
        }
        if agent.canStop {
          ConfirmButton(title: agent.stopTitle, text: agent.stopText, confirm: "Stop", keep: "Keep running") {
            await notice.run("Could not stop it.") { () throws(RemoteError) in
              try await store.stopAgent(agent.live?.childId ?? agent.id)
            }
          } label: {
            Label("Stop", systemImage: "stop.fill")
          }
          .buttonStyle(.portato(.secondary))
        }
      }
      .padding(.horizontal, 20)
      .padding(.vertical, 12)
      .background(Theme.surface)
      .overlay(alignment: .top) { Theme.border.frame(height: 1) }
      .motion(Motion.smooth, value: notice.line)
    }
  }

  private func whyNoMessage(_ agent: AgentRow) -> String? {
    switch agent.live?.messages {
    case .off: "This agent version cannot take messages."
    case .noAddress: "Messages need this subagent's live start. Not available after a restart."
    case .on, nil: nil
    }
  }

  private var bytes: Int { text.utf8.count }
  private var kilobytes: String { String(format: "%.1f", Double(bytes) / 1_024) }
  private var canSend: Bool { !text.allSatisfy(\.isWhitespace) && bytes <= AgentMessageResult.maxBytes }

  private func field(_ agent: AgentRow) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(alignment: .bottom, spacing: 8) {
        TextField("", text: $text, prompt: Text("Message this agent").foregroundStyle(Theme.tertiary), axis: .vertical)
          .font(.ui(.subheadline))
          .lineLimit(1...5)
          .focused($isFocused)
          .emptiesField(with: $text, when: isFocused)
          .padding(.horizontal, 14)
          .padding(.vertical, 11)
          .frame(minHeight: 44)
          .overlay {
            RoundedRectangle(cornerRadius: 22, style: .continuous)
              .strokeBorder(isFocused ? Theme.foreground : Theme.borderStrong, lineWidth: 1)
          }
          .accessibilityLabel("Message \(PlainText.oneLine(agent.label))")
        AsyncButton {
          await send(agent)
        } label: {
          Image(systemName: "arrow.up").font(.ui(.body, .medium))
            .foregroundStyle(canSend ? Theme.background : Theme.tertiary)
            .frame(width: 36, height: 36)
            .background(canSend ? Theme.accentStrong : Theme.border, in: .circle)
            .frame(width: 44, height: 44)
        }
        .buttonStyle(.plain)
        .disabled(!canSend)
        .accessibilityLabel("Send")
      }
      if bytes > AgentMessageResult.maxBytes {
        ProblemLine(text: "Too long: \(kilobytes) of 32 KB.")
      } else {
        Text(bytes >= 28 * 1_024 ? "\(kilobytes) of 32 KB" : "It reads this at its next step.")
          .font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      }
    }
  }

  private func send(_ agent: AgentRow) async {
    let sent = text
    let name = PlainText.oneLine(agent.label)
    var result = AgentMessageResult.error
    let isAnswered = await notice.run { () throws(RemoteError) in
      result = try await store.message(agent.live?.childId ?? agent.id, sent)
    }
    guard isAnswered else { return }
    switch result {
    case .sent, .unsure:
      if text == sent { text = "" }
      isFocused = false
      if result == .sent { return notice.say("Sent to \(name).", .success) }
      notice.say("Not sure \(name) got it. Check its transcript before you send again.", .warning)
    case .notReady: notice.say("It is not ready for a message. Try again in a moment.", .warning)
    case .busy: notice.say("It has messages it has not read yet. Try again in a moment.", .warning)
    case .late: notice.say("It did not take the message in time. Try again.", .warning)
    case .off: notice.say("This agent version cannot take messages.", .warning)
    case .tooLong: notice.say("Too long: \(kilobytes) of 32 KB.", .danger)
    case .error: notice.say("Could not send. Try again.", .danger)
    }
  }
}

/// ``AgentView`` as a sheet over the conversation.
struct AgentSheet: View {
  let store: ThreadStore
  let childId: String
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    NavigationStack {
      AgentView(store: store, childId: childId).toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDragIndicator(.visible)
  }
}
