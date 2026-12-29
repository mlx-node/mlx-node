import SwiftUI

extension View {
  /// The ground of the pill, the panel and a menu where they are drawn inside another window. In their own windows
  /// ``DeskGround`` has the same colors.
  func raised(radius: CGFloat) -> some View {
    let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
    return background(Theme.raised, in: shape).clipShape(shape)
      .overlay { shape.strokeBorder(Theme.raisedBorder).allowsHitTesting(false) }
  }
}

/// A line between two parts of a raised ground.
struct Hairline: View {
  var body: some View { Theme.raisedLine.frame(height: 1).accessibilityHidden(true) }
}

/// The keys of a button or a row, as a quiet word at its end.
struct QuietKeys: View {
  let keys: String

  init(_ keys: String) { self.keys = keys }

  var body: some View { Text(keys).font(.ui(.caption, .medium)).monospacedDigit().accessibilityHidden(true) }
}

/// A name that changes in place: the old one is gone before the new one rises a little.
struct SwapText: View {
  let text: String

  init(_ text: String) { self.text = text }

  var body: some View {
    ZStack(alignment: .leading) {
      Text(text)
        .id(text)
        .transition(
          .asymmetric(
            insertion: AnyTransition(Travel(enter: CGSize(width: 0, height: 2), leave: .zero))
              .animation(Motion.instant.delay(0.09)),
            removal: .opacity.animation(.easeOut(duration: 0.08))))
    }
  }
}
