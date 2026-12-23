import SwiftUI

/// The person opens something in a row: it stays where it is, and what is new shows under it.
@Observable
final class PlaceHold {
  private(set) var count = 0
  func hold() { count += 1 }
}

extension EnvironmentValues {
  @Entry var placeHold: PlaceHold?
}

/// Rows that stay at the end until the person scrolls up.
struct EndScroll<Content: View>: View {
  let rows: Int
  let isRunning: Bool
  /// The last row gets more words.
  let isGrowing: Bool
  /// Older rows come in above the others now: what the person sees stays in its place.
  var growsUp = false
  /// Hears whether the end is on the screen.
  var atEnd: (Bool) -> Void = { _ in }
  /// Each new number is a wish to see the end.
  var toEnd = 0
  @ViewBuilder let content: Content
  @State private var position = ScrollPosition(edge: .bottom)
  @State private var isAtEnd = true
  @State private var isTouched = false
  @State private var hold = PlaceHold()
  @State private var isHeld = false
  /// The height changed since the last look at it.
  @State private var isMoving = false
  /// The person writes in a row, for example in an email: the page stays at that field.
  @FocusState private var isWriting: Bool
  /// How far down the page was during this touch. A slow drag moves less than a point in each frame.
  @State private var lowest: CGFloat = 0
  @State private var hasNews = false
  /// The first layout is done: from here on the page glides to what is new.
  @State private var isSettled = false
  @State private var place: Place?
  /// The page is at least this tall. A row that gets shorter during a turn thus leaves room for the next one, and the
  /// page does not move back.
  @State private var floor: CGFloat = 0
  @State private var height: CGFloat = 0
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    ScrollView {
      LazyVStack(spacing: 0) { content }
        .environment(\.placeHold, hold)
        .focused($isWriting)
        .padding(.horizontal, 16)
        .padding(.bottom, 16)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { new in
          height = new
          // The stack starts with a guess for each new row and corrects it in the same frame.
          Task { keepHeight() }
        }
        .frame(minHeight: floor, alignment: .top)
        .readableWidth()
    }
    .defaultScrollAnchor(.bottom, for: .initialOffset)
    .defaultScrollAnchor(isSettled && !growsUp ? nil : .bottom, for: .sizeChanges)
    .scrollPosition($position)
    .scrollDismissesKeyboard(.interactively)
    .onScrollPhaseChange { _, phase in
      let wasTouched = isTouched
      isTouched = phase == .tracking || phase == .interacting || phase == .decelerating
      if isTouched, !wasTouched {
        lowest = place?.top ?? 0
        if isHeld { (isHeld, isAtEnd) = (false, place?.isEnd ?? true) }
      }
      // What came under the finger waits for its end.
      if wasTouched, !isTouched, isAtEnd, !isWriting, !isHeld { goToEnd(animated: true) }
    }
    .onScrollGeometryChange(for: Place.self) { Place($0) } action: { old, new in
      place = new
      let isResized = !old.hasSameSize(as: new)
      if isTouched { lowest = max(lowest, new.top) }
      if isHeld {
        isMoving = isMoving || isResized
        return
      }
      // A glide only goes down, so a move up is a person: a finger, VoiceOver or a tap on the status bar.
      let isLeft =
        isTouched ? new.top < lowest - 1 : new.top < old.top - 1 && new.content >= old.content && new.room <= old.room
      if new.isEnd {
        isAtEnd = true
      } else if isLeft {
        isAtEnd = false
      }
      guard isAtEnd else { return }
      hasNews = false
      guard isResized, isSettled, abs(new.way) > 1 else { return }
      Task {
        // A finger that came down in the same moment is known only now.
        if isAtEnd, !isTouched, !isWriting, !isHeld { goToEnd(animated: new.gap < new.room) }
      }
    }
    .task {
      try? await Task.sleep(for: .milliseconds(600))
      isSettled = true
      if isAtEnd, !isTouched { goToEnd(animated: false) }
    }
    .task(id: hold.count) {
      guard hold.count > 0 else { return }
      isHeld = true
      // An answer that streams never has one height for long.
      for _ in 0..<4 {
        isMoving = false
        try? await Task.sleep(for: .milliseconds(400))
        guard !Task.isCancelled, isHeld else { return }
        if !isMoving { break }
      }
      isHeld = false
      isAtEnd = place?.isEnd ?? isAtEnd
    }
    .onChange(of: rows) { if !isAtEnd { hasNews = true } }
    .onChange(of: isAtEnd, initial: true) { atEnd(isAtEnd) }
    .onChange(of: toEnd) {
      (isAtEnd, isHeld) = (true, false)
      goToEnd(animated: true)
    }
    .onChange(of: isRunning) {
      if !isRunning { withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { floor = 0 } }
    }
    .overlay(alignment: .bottom) { if !isAtEnd { jump } }
    .motion(Motion.snappy, value: isAtEnd)
  }

  private var isNews: Bool { hasNews || isGrowing }

  private func keepHeight() {
    guard isRunning else { return }
    // A larger loss is a part that the person closed, or a guess of the stack that was too tall. It also counts while
    // the page is not at the end: the title of a long thought is far above it.
    if floor - height > 160 {
      floor = height
    } else if isAtEnd {
      floor = max(floor, height)
    }
  }

  private func goToEnd(animated: Bool) {
    guard let place else { return }
    // Not the edge: a position at an edge jumps along with each new row.
    withAnimation(animated ? Motion.pick(Motion.smooth, reduce: reduce) : nil) {
      position.scrollTo(y: place.end)
    }
  }

  private nonisolated struct Place: Equatable {
    var bar: CGFloat
    var top: CGFloat
    var content: CGFloat
    var room: CGFloat
    /// How much is below the visible part.
    var gap: CGFloat { content - top - room }
    var isEnd: Bool { gap <= 40 }
    /// The position of the end, as `scrollTo(y:)` counts it: from below the title bar.
    var end: CGFloat { max(0, top + gap + bar) }
    /// How far the page is from the end. It is negative when the keyboard went away and the page is still high.
    var way: CGFloat { end - top - bar }

    init(_ geometry: ScrollGeometry) {
      bar = geometry.contentInsets.top
      top = geometry.visibleRect.minY
      content = geometry.contentSize.height
      // `containerSize` can leave out the bars; the visible rect never does.
      room = geometry.visibleRect.height - geometry.contentInsets.bottom
    }
    func hasSameSize(as other: Place) -> Bool { content == other.content && room == other.room }
  }

  private var jump: some View {
    Button {
      isAtEnd = true
      goToEnd(animated: true)
    } label: {
      Image(systemName: "arrow.down").font(.ui(.body, .medium)).frame(width: 44, height: 44)
        .overlay(alignment: .topTrailing) {
          if isNews { Circle().fill(Theme.accentStrong).frame(width: 9, height: 9).offset(x: -4, y: 4) }
        }
        .contentShape(.circle)
    }
    .buttonStyle(.plain)
    .glassEffect(.regular.interactive(), in: .circle)
    .padding(.bottom, 12)
    .transition(.opacity)
    .accessibilityLabel(isNews ? "Jump to latest, new messages" : "Jump to latest")
  }
}
