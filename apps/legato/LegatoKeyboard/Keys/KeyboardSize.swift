import LegatoKeys
import UIKit

/// How large the keyboard is on this screen. The numbers are those of the system keyboard of iOS 27.
struct KeyboardSize: Equatable {
  var shape = KeyLayout.Shape.phone
  var keys: CGFloat = 216
  var bar: CGFloat = 46
  var metrics = KeyMetrics.phone
  var letter: CGFloat = 25
  var corner: CGFloat = 8.5

  var height: CGFloat { keys + bar }

  init() {}

  /// `width`: of the keyboard. It is narrow on an iPad when the keyboard floats, and then it is a phone's.
  init(width: CGFloat, screen: CGSize, traits: UITraitCollection) {
    if traits.userInterfaceIdiom == .pad, width >= 600 {
      let isWide = screen.width > screen.height
      shape = .pad
      keys = isWide ? 340 : 264
      bar = 50
      metrics = .pad
      letter = isWide ? 28 : 25
      corner = 9
    } else if traits.verticalSizeClass == .compact {
      keys = 160
      bar = 38
      metrics = .phoneLandscape
      letter = 23
      corner = 8
    }
    // The letters of the system keyboard do not grow, so this is a help and no rule.
    if traits.preferredContentSizeCategory.isAccessibilityCategory { letter += 3 }
  }
}
