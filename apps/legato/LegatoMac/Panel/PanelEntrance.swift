import SwiftUI

/// How far the panel is on its way out of the pill. Without a pill it is at the end from the start.
@Observable
final class PanelEntrance {
  /// From 0 to 1: the way of the window, and of the icon and the name that go from the pill to the head.
  private(set) var moved: CGFloat = 1
  /// From 0 to 1: all other parts.
  private(set) var shown: CGFloat = 1
  private(set) var pill: PillPick?

  func begin(from pill: PillPick) {
    self.pill = pill
    (moved, shown) = (0, 0)
  }

  /// Its place in the pill. Nil: it was not there.
  func label(of choice: ActionChoice) -> CGRect? { pill.flatMap { $0.choice.id == choice.id ? $0.label : nil } }

  func go(to moved: CGFloat, shown: CGFloat) { (self.moved, self.shown) = (moved, shown) }
}

/// The icon and the name of an action in the head. They come from their place in the pill.
struct HeadLabel: View {
  static let icon: CGFloat = 17

  let choice: ActionChoice
  let entrance: PanelEntrance
  @Environment(DeskModel.self) private var app

  var body: some View {
    let isFromPill = entrance.label(of: choice) != nil
    let left = isFromPill ? 1 - entrance.moved : 0
    let mac = app.settings.mac
    let tone = choice.tone.color
    HStack(spacing: 8) {
      LegatoIcon(choice.symbol, size: Self.icon, draws: .onChange)
        .foregroundStyle(mac.pillStyle == .color ? tone : Theme.secondary.mix(with: tone, by: 1 - left))
      SwapText(choice.name).font(.ui(.body, .medium)).opacity(mac.pillShowsNames || left == 0 ? 1 : entrance.shown)
    }
    .opacity(isFromPill ? 1 : entrance.shown)
  }
}

/// The way of a ``HeadLabel`` from the pill to the head.
struct PillWay: ViewModifier {
  /// The middle of its start in the head, from the top of the panel.
  private static let start = CGPoint(x: 18, y: 24)

  let choice: ActionChoice
  let entrance: PanelEntrance
  @Environment(\.layoutDirection) private var direction

  func body(content: Content) -> some View {
    let old = entrance.label(of: choice)
    let left = old == nil ? 0 : 1 - entrance.moved
    content
      // In the pill the icon has 16 points and the name 13.
      .scaleEffect(1 - 0.06 * left, anchor: .leading)
      .offset(old.map { way(from: $0, left) } ?? .zero)
  }

  private func way(from old: CGRect, _ left: CGFloat) -> CGSize {
    let isMirrored = direction == .rightToLeft
    let x = isMirrored ? old.maxX - (PanelView.width - Self.start.x) : old.minX - Self.start.x
    return CGSize(width: (isMirrored ? -x : x) * left, height: (old.midY - Self.start.y) * left)
  }
}

/// The pill in the first moment of the panel, without the label that goes to the head.
struct PillRest: View {
  let entrance: PanelEntrance

  var body: some View {
    if let pill = entrance.pill, entrance.moved < 0.25 {
      PillView(choices: pill.choices, gone: pill.choice.id) { _ in }
        .opacity(1 - entrance.moved / 0.25)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .environment(\.layoutDirection, .leftToRight)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
  }
}
