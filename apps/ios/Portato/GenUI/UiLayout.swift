import PortatoKit
import SwiftUI

extension EnvironmentValues {
  /// The title of the card a part is in, empty for a card without one. Nil outside every card.
  @Entry var uiCardTitle: String?
  /// The parts stand side by side, in the middle or at the end: a row of a control is only as wide as its words.
  @Entry var uiHugs = false
  /// Another part stands beside this one, with no edge of a card between them: what scrolls sideways stays in its place.
  @Entry var uiBeside = false
  /// Scrolls the page of a view. Nil in the chat, and in a tab.
  @Entry var uiPage: ScrollViewProxy?
}

/// A titled surface: the panel of the desktop. A card inside a card has no surface of its own.
struct UiCard: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiCardTitle) private var outer
  @Environment(\.uiBeside) private var isBeside

  var body: some View {
    let title = part.node.string("title") ?? "", subtitle = part.node.string("subtitle") ?? ""
    let words = VStack(alignment: .leading, spacing: 16) {
      if !title.isEmpty || !subtitle.isEmpty {
        VStack(alignment: .leading, spacing: 2) {
          if !title.isEmpty { CardHeading(title: title) }
          if !subtitle.isEmpty { Text(subtitle).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
        }
        .fixedSize(horizontal: false, vertical: true)
      }
      UiRows(parts: part.kids, scope: scope, gap: 16).environment(\.uiCardTitle, title).environment(\.uiHugs, false)
        .environment(\.uiBeside, outer != nil && isBeside)
    }
    if outer == nil {
      // Cards side by side end on one line.
      words.padding(16).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .card(radius: Theme.cardRadius)
    } else {
      words.frame(maxWidth: .infinity, alignment: .leading)
    }
  }
}

/// The parts of a column that has `gap` between its views. `Check` after `Check`, and `Details` after `Details`, read
/// as one list: they have no gap.
struct UiRows: View {
  let parts: [UiPart]
  let scope: UiScope
  let gap: CGFloat

  var body: some View {
    let parts = UiPart.flat(parts)
    ForEach(parts.enumerated(), id: \.element.id) { index, part in
      UiPartView(part: part, scope: scope)
        .padding(.top, index > 0 ? part.lift(after: parts[index - 1], gap: gap) : 0)
    }
  }
}

extension UiPart {
  /// The parts with those of a `Group` in its place: the neighbors on the screen.
  static func flat(_ parts: [UiPart]) -> [UiPart] {
    parts.flatMap { $0.node.tag == "Group" ? flat($0.kids) : [$0] }
  }

  /// Takes back the gap over a row of the same list. Two `Details` share the rule between them, and tickets stand 8
  /// points apart.
  func lift(after other: UiPart, gap: CGFloat) -> CGFloat {
    guard node.tag == other.node.tag else { return 0 }
    switch node.tag {
    case "Check": return -gap
    case "Details": return -gap - 1
    case "Ticket": return 8 - gap
    default: return 0
    }
  }

  /// Only numbers: they stay side by side on a phone, in narrower columns.
  var isStats: Bool { kids.count > 1 && kids.allSatisfy { $0.node.tag == "Stat" } }
  /// It flows with others like a word.
  var isSmall: Bool { ["Badge", "Button", "MapLink"].contains(node.tag) }
  /// Only small parts, which flow like words.
  var isFlow: Bool { !kids.isEmpty && kids.allSatisfy(\.isSmall) }
}

/// A column, or a row that becomes a column when its parts do not fit side by side.
struct UiStack: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiHugs) private var hugs

  private var gap: CGFloat {
    switch part.node.string("gap") {
    case "s": 8
    case "l": 20
    default: 12
    }
  }

  var body: some View {
    let align = part.node.string("align")
    let side: HorizontalAlignment = align == "center" ? .center : align == "end" ? .trailing : .leading
    let column = VStack(alignment: side, spacing: gap) {
      UiRows(parts: part.kids, scope: scope, gap: gap)
    }
    .environment(\.uiHugs, align == "center" || align == "end")
    .frame(maxWidth: hugs ? nil : .infinity, alignment: Alignment(horizontal: side, vertical: .top))
    if part.node.string("direction") == "row", part.isStats {
      ColumnsLayout(minimum: 140, spacing: 16) { UiKids(parts: part.kids, scope: scope) }
    } else if part.node.string("direction") == "row", part.isFlow {
      FlowLayout(spacing: gap) { UiKids(parts: part.kids, scope: scope) }
    } else if part.node.string("direction") == "row" {
      ViewThatFits(in: .horizontal) {
        HStack(alignment: align == "center" ? .center : align == "end" ? .bottom : .top, spacing: gap) {
          UiKids(parts: part.kids, scope: scope).environment(\.uiHugs, true).environment(\.uiBeside, true)
        }
        column
      }
    } else {
      column
    }
  }
}

/// Equal columns side by side, each at least as wide as on the desktop. On a phone in portrait they stand under each
/// other.
struct UiColumns: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    ColumnsLayout(minimum: part.isStats ? 140 : 220, spacing: part.isStats ? 16 : 12) {
      UiKids(parts: part.kids, scope: scope).environment(\.uiHugs, false).environment(\.uiBeside, true)
    }
  }
}

/// The desktop's `repeat(auto-fit, minmax(220px, 1fr))`.
private struct ColumnsLayout: Layout {
  let minimum: CGFloat
  let spacing: CGFloat

  nonisolated private func columns(_ count: Int, _ width: CGFloat) -> Int {
    max(1, min(count, Int((width + spacing) / (minimum + spacing))))
  }

  nonisolated private func frames(_ subviews: Subviews, _ width: CGFloat) -> (frames: [CGRect], height: CGFloat) {
    let count = columns(subviews.count, width)
    let column = (width - spacing * CGFloat(count - 1)) / CGFloat(count)
    var frames: [CGRect] = []
    var y: CGFloat = 0
    for start in stride(from: 0, to: subviews.count, by: count) {
      let row = start..<min(start + count, subviews.count)
      let line = row.map { subviews[$0].sizeThatFits(ProposedViewSize(width: column, height: nil)).height }.max() ?? 0
      for index in row {
        frames.append(CGRect(x: CGFloat(index - start) * (column + spacing), y: y, width: column, height: line))
      }
      y += line + spacing
    }
    return (frames, max(0, y - spacing))
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    // A row asks with an infinite width how far its parts grow: here as far as all columns side by side.
    let widest = max(minimum, CGFloat(subviews.count) * (minimum + spacing) - spacing)
    let width = proposal.width.map { $0.isFinite ? $0 : widest } ?? minimum
    return CGSize(width: width, height: frames(subviews, width).height)
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for (view, frame) in zip(subviews, frames(subviews, bounds.width).frames) {
      view.place(
        at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
        proposal: ProposedViewSize(width: frame.width, height: frame.height))
    }
  }
}

/// Views to switch between. The picked one stays on this phone.
struct UiTabs: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Environment(\.uiCardTitle) private var card
  @Environment(\.uiPage) private var page
  @Environment(\.placeHold) private var thread
  @State private var today = UiFirstTab.day(.now)
  /// The row is off its place, under the bar of the page.
  @State private var isOff = false

  private var tabs: [UiPart] { part.kids.filter { $0.node.tag == "Tab" } }
  private var place: String { "place of \(part.id)" }

  var body: some View {
    let tabs = tabs
    let first = UiFirstTab.pick(tabs.map(\.node), today: today)
    let shown = tabs.first { $0.id == scope.opened.steps[part.id] } ?? tabs.first { $0.id == first }
    let page = card == nil ? page : nil
    VStack(alignment: .leading, spacing: 12) {
      UiStrip(
        items: tabs.map { ($0.id, $0.node.words("label")) }, picked: shown?.id, isEnabled: true,
        name: "Views"
      ) { id in
        // A press on the tab that shows holds it: no later tab takes its place.
        scope.opened.steps[part.id] = id
        if id != shown?.id { thread?.hold() }
        guard isOff, id != shown?.id, let page else { return }
        // In a page that is scrolled down the next tab shows from its start.
        var still = Transaction()
        still.disablesAnimations = true
        withTransaction(still) { page.scrollTo(place, anchor: .top) }
      }
      .modifier(StaysInPage(isOn: page != nil, place: place, isOff: $isOff))
      .zIndex(1)
      if let shown {
        VStack(alignment: .leading, spacing: 16) { UiRows(parts: shown.kids, scope: scope, gap: 16) }
          .environment(\.uiHugs, false)
          .environment(\.uiPage, nil)
          .id(shown.id)
          .transition(.opacity.animation(Motion.pick(Motion.smooth, reduce: reduce)))
      }
    }
    .coordinateSpace(.named(place))
  }
}

/// The days of a trip stay under the bar of the page while one of them scrolls.
private struct StaysInPage: ViewModifier {
  let isOn: Bool
  /// The coordinate space around the tabs, and the id of the place of the row.
  let place: String
  @Binding var isOff: Bool

  private static let gap: CGFloat = 8

  func body(content: Content) -> some View {
    if isOn {
      content
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
          Theme.background
            .overlay(alignment: .bottom) {
              Theme.border.frame(height: 1).opacity(isOff ? 1 : 0).motion(Motion.fast, value: isOff)
            }
            .padding(.horizontal, -16)
            .padding(.vertical, -Self.gap)
        }
        .visualEffect { [place] view, row in
          let end = row.bounds(of: .named(place))?.maxY ?? row.size.height
          return view.offset(
            y: max(0, min(Self.gap - row.frame(in: .scrollView).minY, end - row.size.height - Self.gap)))
        }
        .background { Color.clear.padding(.top, -Self.gap).id(place) }
        .onGeometryChange(for: Bool.self) { $0.frame(in: .scrollView).minY < Self.gap - 0.5 } action: { isOff = $0 }
    } else {
      content
    }
  }
}

/// A row that scrolls sideways, with one picked item. It fades over 24 points at an end that has more, and the picked
/// item comes to its middle.
struct PickScroll<Content: View>: View {
  let picked: String?
  /// It is in sight with no scroll.
  let first: String?
  /// How far the row goes on past its part on both sides.
  var edge: CGFloat = 0
  @ViewBuilder let content: Content
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var ends = Ends()
  /// The person scrolled the row since the last pick.
  @State private var isMoved = false

  private struct Ends: Equatable {
    var isBefore = false
    var isAfter = false
  }

  var body: some View {
    ScrollViewReader { reader in
      ScrollView(.horizontal) { content }
        .contentMargins(.horizontal, edge, for: .scrollContent)
        .scrollIndicators(.hidden)
        .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
        .onScrollGeometryChange(for: Ends.self) { at in
          Ends(
            isBefore: at.contentOffset.x + at.contentInsets.leading > 1,
            isAfter: at.contentOffset.x + at.containerSize.width < at.contentSize.width + at.contentInsets.trailing - 1)
        } action: { ends = $1 }
        .mask {
          HStack(spacing: 0) {
            Self.fade(ends.isBefore, from: .leading, to: .trailing)
            Color.black
            Self.fade(ends.isAfter, from: .trailing, to: .leading)
          }
        }
        .padding(.horizontal, -edge)
        // The row has its width after the first layout, and more of it while an answer streams.
        .onScrollGeometryChange(for: CGFloat.self) { $0.contentSize.width } action: { _, _ in
          if let picked, picked != first, !isMoved { reader.scrollTo(picked, anchor: .center) }
        }
        .onScrollPhaseChange { _, phase in if phase == .interacting { isMoved = true } }
        .onChange(of: picked) {
          isMoved = false
          // The ids of the items are not optional, and an optional one would find nothing.
          guard let picked else { return }
          withAnimation(reduce ? nil : Motion.smooth) { reader.scrollTo(picked, anchor: .center) }
        }
    }
  }

  private static func fade(_ isOn: Bool, from start: UnitPoint, to end: UnitPoint) -> some View {
    LinearGradient(colors: [.black.opacity(isOn ? 0 : 1), .black], startPoint: start, endPoint: end).frame(width: 24)
  }
}

/// Labels in a row on a well. The picked one sits on a raised piece that slides from label to label.
struct UiStrip: View {
  let items: [(id: String, label: String)]
  let picked: String?
  let isEnabled: Bool
  let name: String
  let pick: (String) -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Namespace private var space

  var body: some View {
    PickScroll(picked: picked, first: items.first?.id) {
      HStack(spacing: 2) {
        ForEach(items, id: \.id) { item in
          let isPicked = item.id == picked
          Button {
            withAnimation(Motion.pick(Motion.morph, reduce: reduce)) { pick(item.id) }
          } label: {
            Text(item.label)
              .font(.ui(.footnote, .medium))
              .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
              .lineLimit(1)
              .fixedSize()
              .padding(.horizontal, 12)
              .frame(minHeight: 32)
              .background {
                if isPicked {
                  let piece = RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(Theme.surface)
                    .overlay {
                      RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
                    }
                  if reduce { piece } else { piece.matchedGeometryEffect(id: "picked", in: space) }
                }
              }
              .contentShape(.rect)
          }
          .buttonStyle(.press)
          .accessibilityAddTraits(isPicked ? .isSelected : [])
        }
      }
      .padding(3)
      .background(Theme.muted, in: .rect(cornerRadius: Theme.wellRadius, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: Theme.wellRadius, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
      }
    }
    .disabled(!isEnabled)
    .opacity(isEnabled ? 1 : 0.6)
    .accessibilityElement(children: .contain)
    .accessibilityLabel(name)
    .sensoryFeedback(.selection, trigger: picked)
  }
}
