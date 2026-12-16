import PortatoKit
import SwiftUI

/// The rows of a conversation.
struct TranscriptView: View {
  let session: HostSession
  let context: ThreadContext
  let openOriginal: (String) -> Void

  var body: some View {
    let state = context.store.state
    let rows = TranscriptRow.make(state)
    EndScroll(rows: state.entries.count, last: state.entries.last?.endAt) {
      if let fork = state.conversation?.forkOf { ForkLine(fork: fork, open: openOriginal) }
      if state.transcriptError != nil {
        ProblemLine(text: "Some messages could not be read", tone: .warning).padding(.top, 12)
      }
      ForEach(rows) {
        TranscriptRowView(row: $0, folder: state.conversation?.cwd, context: context).equatable()
      }
      if let pending = PendingText(state, host: session.state) { PendingRow(pending: pending) }
      ForEach(state.notices) { notice in
        if let text = notice.text {
          ProblemLine(text: text, tone: notice.isDanger ? .danger : .warning).padding(.top, 14)
        }
      }
    }
    .onAppear { context.loaded(rows.last.map { $0.id.index + 1 } ?? 0) }
  }
}

/// The first line of a copy: the conversation that it came from.
private struct ForkLine: View {
  let fork: Conversation.Fork
  let open: (String) -> Void

  var body: some View {
    Group {
      if let title = fork.title {
        Button {
          open(fork.id)
        } label: {
          Label("Fork of \(PlainText.oneLine(title))", systemImage: "arrow.triangle.branch").lineLimit(1)
            .frame(minHeight: 44).contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityHint("Opens the original conversation")
      } else {
        Label("Fork of a deleted conversation", systemImage: "arrow.triangle.branch").padding(.vertical, 12)
      }
    }
    .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
    .frame(maxWidth: .infinity)
  }
}
