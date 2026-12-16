import SwiftUI

/// Rows that stay at the end until the person scrolls up.
struct EndScroll<Content: View>: View {
  /// They change when there is something new.
  let rows: Int
  let last: Date?
  @ViewBuilder let content: Content
  @State private var position = ScrollPosition(edge: .bottom)
  @State private var isAtEnd = true
  @State private var isTouched = false
  @State private var hasNews = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    ScrollView {
      LazyVStack(spacing: 0) { content }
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
    .onChange(of: rows) { if !isAtEnd { hasNews = true } }
    .onChange(of: last) { if !isAtEnd { hasNews = true } }
    .overlay(alignment: .bottom) { if !isAtEnd { jump } }
    .motion(Motion.snappy, value: isAtEnd)
  }

  private struct Place: Equatable {
    var isEnd: Bool
    var content: CGFloat
    var room: CGFloat
    init(_ geometry: ScrollGeometry) {
      content = geometry.contentSize.height
      // `containerSize` can leave out the bars; the visible rect never does.
      room = geometry.visibleRect.height - geometry.contentInsets.bottom
      isEnd = geometry.visibleRect.minY + room >= content - 40
    }
    func hasSameSize(as other: Place) -> Bool { content == other.content && room == other.room }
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
