import CoreText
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

  #if os(macOS)
    /// For a text whose size the person sets. The styles have fixed sizes on a Mac.
    static func ui(size: CGFloat, _ face: Face = .regular) -> Font {
      .custom("Inter-\(face.rawValue)", fixedSize: size)
    }

    /// Text that is read at a desk.
    static func size(_ style: TextStyle) -> CGFloat {
      switch style {
      case .largeTitle: 26
      case .title: 22
      case .title2: 18
      case .title3: 16
      case .headline, .body: 14
      case .callout, .subheadline: 13
      case .footnote: 12
      case .caption: 11
      default: 10
      }
    }
  #else
    /// Inter is wider than the system font, so the reading sizes are one point smaller.
    fileprivate static func size(_ style: TextStyle) -> CGFloat {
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
  #endif
}

#if canImport(UIKit)
  /// The sizes of texts in the app's type before they are drawn, for a plot that makes room for its labels.
  nonisolated struct TextRuler: Equatable {
    let typeSize: DynamicTypeSize

    /// `isTabular`: all digits are equally wide, as `monospacedDigit` draws them. `width`: where the text wraps.
    /// SwiftUI also wraps a text that gets exactly the width it needs, so the size of a text that can wrap has 1 point
    /// more.
    func size(
      _ text: String, _ style: Font.TextStyle, _ face: Font.Face = .regular, width: CGFloat? = nil,
      isTabular: Bool = true
    ) -> CGSize {
      let spare: CGFloat = width == nil ? 0 : 1
      let box = (text as NSString).boundingRect(
        with: CGSize(width: width.map { $0 - spare } ?? .greatestFiniteMagnitude, height: .greatestFiniteMagnitude),
        options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: [.font: font(style, face, isTabular)],
        context: nil)
      return CGSize(width: box.width.rounded(.up) + spare, height: box.height.rounded(.up))
    }

    private func font(_ style: Font.TextStyle, _ face: Font.Face, _ isTabular: Bool) -> UIFont {
      let size = Font.size(style)
      let digits = isTabular ? kMonospacedNumbersSelector : kProportionalNumbersSelector
      let descriptor = UIFontDescriptor(name: "Inter-\(face.rawValue)", size: size).addingAttributes([
        .featureSettings: [[UIFontDescriptor.FeatureKey.type: kNumberSpacingType, .selector: digits]]
      ])
      let traits = UITraitCollection(preferredContentSizeCategory: UIContentSizeCategory(typeSize))
      return UIFontMetrics(forTextStyle: Self.style(style)).scaledFont(
        for: UIFont(descriptor: descriptor, size: size), compatibleWith: traits)
    }

    private static func style(_ style: Font.TextStyle) -> UIFont.TextStyle {
      switch style {
      case .caption: .caption1
      case .footnote: .footnote
      case .subheadline: .subheadline
      default: .body
      }
    }
  }
#endif

extension View {
  /// The tight letters of a title or a big number.
  func displayTracking(_ size: CGFloat) -> some View { tracking(size * -0.03) }
}

#if canImport(UIKit)
  /// The bars of UIKit take their fonts from here. Call it once, before the first window.
  @MainActor enum BarFonts {
    static func set() {
      let bar = UINavigationBar.appearance()
      bar.largeTitleTextAttributes = [.font: font("Geist-Medium", 32, .largeTitle), .kern: -0.96]
      bar.titleTextAttributes = [.font: font("Inter-Medium", 16, .headline), .kern: -0.16]
      UISegmentedControl.appearance().setTitleTextAttributes([.font: font("Inter-Medium", 13, .footnote)], for: .normal)
    }

    static func font(_ name: String, _ size: CGFloat, _ style: UIFont.TextStyle) -> UIFont {
      UIFontMetrics(forTextStyle: style).scaledFont(
        for: UIFont(name: name, size: size) ?? .systemFont(ofSize: size), maximumPointSize: size * 1.6)
    }
  }
#endif
