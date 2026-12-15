import PortatoKit
import SwiftUI

/// The rows of a conversation. It stays at the end until the person scrolls up.
struct TranscriptView: View {
  let session: HostSession
  let context: ThreadContext
  @State private var position = ScrollPosition(edge: .bottom)
  @State private var isAtEnd = true
  @State private var isTouched = false
  @State private var hasNews = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let state = context.store.state
    let rows = TranscriptRow.make(state)
    ScrollView {
      LazyVStack(spacing: 0) {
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
      .padding(.horizontal, 16)
      .padding(.bottom, 16)
      .readableWidth()
    }
    .defaultScrollAnchor(.bottom, for: .initialOffset)
    .defaultScrollAnchor(isAtEnd ? .bottom : nil, for: .sizeChanges)
    .scrollPosition($position)
    .scrollDismissesKeyboard(.interactively)
    .onScrollPhaseChange { _, phase in isTouched = phase == .interacting || phase == .decelerating }
    .onScrollGeometryChange(for: Place.self) { Place($0) } action: { old, new in
      if new.isEnd {
        isAtEnd = true
        hasNews = false
      } else if isTouched || old.hasSameSize(as: new) {
        isAtEnd = false
      } else if isAtEnd {
        // Rows, the keyboard or a card changed the size, not the person: stay at the end.
        position.scrollTo(edge: .bottom)
      }
    }
    .onChange(of: Progress(state)) { if !isAtEnd { hasNews = true } }
    .overlay(alignment: .bottom) { if !isAtEnd { jump } }
    .motion(Motion.snappy, value: isAtEnd)
    .onAppear { context.loaded(rows.last.map { $0.id.index + 1 } ?? 0) }
  }

  private struct Place: Equatable {
    var isEnd: Bool
    var content: CGFloat
    var room: CGFloat
    init(_ geometry: ScrollGeometry) {
      content = geometry.contentSize.height
      room = geometry.containerSize.height - geometry.contentInsets.bottom
      isEnd = geometry.contentOffset.y + room >= content - 40
    }
    func hasSameSize(as other: Place) -> Bool { content == other.content && room == other.room }
  }

  private struct Progress: Equatable {
    var count: Int
    var last: Date?
    init(_ state: ThreadState) {
      count = state.entries.count
      last = state.entries.last?.endAt
    }
  }

  private var jump: some View {
    Button {
      isAtEnd = true
      withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { position.scrollTo(edge: .bottom) }
    } label: {
      Image(systemName: "arrow.down").font(.ui(.body, .medium)).frame(width: 44, height: 44)
        .overlay(alignment: .topTrailing) {
          if hasNews { Circle().fill(Theme.accentStrong).frame(width: 9, height: 9).offset(x: -4, y: 4) }
        }
        .contentShape(.circle)
    }
    .buttonStyle(.plain)
    .glassEffect(.regular.interactive(), in: .circle)
    .padding(.bottom, 12)
    .transition(.opacity)
    .accessibilityLabel(hasNews ? "Jump to latest, new messages" : "Jump to latest")
  }
}
