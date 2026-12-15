import SwiftUI

/// The desktop app's type: Inter for text, Geist for titles and big numbers, Geist Mono for code.
/// Each size follows Dynamic Type.
nonisolated extension Font {
  enum Face: String { case regular = "Regular", medium = "Medium", bold = "Bold" }

  static func ui(_ style: TextStyle, _ face: Face = .regular) -> Font {
    .custom("Inter-\(face.rawValue)", size: size(style), relativeTo: style)
  }

  static func display(_ style: TextStyle, _ face: Face = .medium) -> Font {
    .custom("Geist-\(face.rawValue)", size: size(style), relativeTo: style)
  }

  static func code(_ style: TextStyle, _ face: Face = .regular) -> Font {
    .custom("GeistMono-\(face.rawValue)", size: size(style), relativeTo: style)
  }

  /// Inter is wider than the system font, so the reading sizes are one point smaller.
  private static func size(_ style: TextStyle) -> CGFloat {
    switch style {
    case .largeTitle: 32
    case .title: 28
    case .title2: 22
    case .title3: 19
    case .headline, .body: 16
    case .callout, .subheadline: 15
    case .footnote: 13
    case .caption: 12
    default: 11
    }
  }
}

extension View {
  /// The tight letters of a title or a big number.
  func displayTracking(_ size: CGFloat) -> some View { tracking(size * -0.03) }
}

/// The bars of UIKit take their fonts from here. Call it once, before the first window.
@MainActor enum BarFonts {
  static func set() {
    let bar = UINavigationBar.appearance()
    bar.largeTitleTextAttributes = [.font: font("Geist-Medium", 32, .largeTitle), .kern: -0.96]
    bar.titleTextAttributes = [.font: font("Inter-Medium", 16, .headline), .kern: -0.16]
    let tabs = UITabBarAppearance()
    for item in [tabs.stackedLayoutAppearance, tabs.inlineLayoutAppearance, tabs.compactInlineLayoutAppearance] {
      for state in [item.normal, item.selected] {
        state.titleTextAttributes = [.font: UIFont(name: "Inter-Medium", size: 10) as Any]
        state.badgeBackgroundColor = UIColor(Theme.warning)
        state.badgeTextAttributes = [.foregroundColor: UIColor(Theme.background)]
      }
    }
    UITabBar.appearance().standardAppearance = tabs
    UISegmentedControl.appearance().setTitleTextAttributes([.font: font("Inter-Medium", 13, .footnote)], for: .normal)
  }

  static func font(_ name: String, _ size: CGFloat, _ style: UIFont.TextStyle) -> UIFont {
    UIFontMetrics(forTextStyle: style).scaledFont(
      for: UIFont(name: name, size: size) ?? .systemFont(ofSize: size), maximumPointSize: size * 1.6)
  }
}
