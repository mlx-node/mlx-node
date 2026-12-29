import PortatoKit
import SwiftUI

/// The desktop app's colors and corners (`components/arc/foundation.css`, `styles/tokens.css` and, for code,
/// `lib/code-theme.ts` in the dashboard).
/// Change both together. Views take every color from here.
nonisolated enum Theme {
  static let background = dynamic(0xFFFFFF, 0x141414)
  static let surface = dynamic(0xFFFFFF, 0x191919)
  static let muted = dynamic(0xF8F8F8, 0x242424)
  static let border = dynamic(0xE9E9E9, 0x2B2B2B)
  static let borderSubtle = dynamic(0xF3F3F3, 0x222222)
  static let borderStrong = dynamic(0xC4C4C4, 0x484848)
  static let foreground = dynamic(0x0B0B0B, 0xF2F2F2)
  static let secondary = dynamic(0x585858, 0xB4B4B4)
  /// Darker than the desktop's `--text-muted` in light: 4.5:1 on ``muted``.
  static let tertiary = dynamic(0x717171, 0x8C8C8C)
  /// Chart lines, meters and the send button. A hue is for a state or a series only.
  static let accent = dynamic(0x353535, 0xBDBEBE)
  static let accentStrong = dynamic(0x1F1F1F, 0xE1E1E1)
  /// Arc's `--control-*`: a switch that is on, the track, the thumb, and the fill of a slider.
  static let controlOn = dynamic(0x1D1D1D, 0xE8E8E8)
  static let controlTrack = dynamic(0xDCDCDC, 0x353535)
  static let controlThumb = dynamic(0xFFFFFF, 0xF5F5F5)
  static let controlThumbOn = dynamic(0xFFFFFF, 0x141414)
  static let controlFill = dynamic(0x1D1D1D, 0x868686)
  /// The row of the place that is open.
  static let picked = foreground.opacity(0.08)
  static let success = dynamic(0x00774E, 0x55D69F)
  static let warning = dynamic(0x9F6202, 0xF2BD68)
  static let danger = dynamic(0xBB2C54, 0xF0738F)
  static let info = dynamic(0x136D9E, 0x7CC4F0)
  static let violet = dynamic(0x6850B9, 0xAA9DF4)

  /// The color of a piece of code on ``muted``, or nil for the color of the text around it.
  static func code(_ role: CodeRole) -> Color? {
    switch role {
    case .plain: nil
    case .comment: codeComment
    case .keyword: violet
    case .string: codeString
    case .number: codeNumber
    case .function: info
    case .type: codeType
    case .regexp: codeRegexp
    case .mark: secondary
    case .added: success
    case .removed: danger
    }
  }
  private static let codeComment = dynamic(0x6C6C6C, 0x929292)
  private static let codeString = dynamic(0x027650, 0x55D69F)
  private static let codeNumber = dynamic(0x985602, 0xF2BD68)
  private static let codeType = dynamic(0x007176, 0x52D0D4)
  private static let codeRegexp = dynamic(0x943FA2, 0xDD8FE9)

  /// The categorical colors, in their fixed order.
  static let series = [
    dynamic(0x2A78D6, 0x3987E5), dynamic(0xEB6834, 0xD95926), dynamic(0x1BAF7A, 0x199E70),
    dynamic(0xEDA100, 0xC98500), dynamic(0xE87BA4, 0xD55181), dynamic(0x008300, 0x008300),
    dynamic(0x6250D6, 0x9085E9), dynamic(0xE34948, 0xE66767),
  ]
  static let seriesOther = dynamic(0x868686, 0x7A7A7A)

  /// The phases of an answer, on every chart and badge.
  static let decode = series[2]
  static let prefill = series[0]
  static let otherWork = series[3]
  static let waiting = borderStrong

  #if os(macOS)
    /// The desktop's `--surface-raised`: the ground of a window that floats over other apps, and its lines. The dark
    /// ``border`` and ``borderSubtle`` belong to ``surface`` and cannot be seen here.
    static let raised = dynamic(0xFFFFFF, 0x1F1F1F)
    static let raisedBorder = dynamic(0xE9E9E9, 0x2F2F2F)
    static let raisedLine = dynamic(0xF3F3F3, 0x292929)
    static let raisedWell = dynamic(0xF8F8F8, 0x262626)
    /// Under the pointer, and under a button that is down.
    static let hover = Color(nsColor: paint(0x0B0B0B, 0xF2F2F2, alpha: (0.055, 0.075)))
    static let pressed = Color(nsColor: paint(0x0B0B0B, 0xF2F2F2, alpha: (0.1, 0.13)))
    static let focus = accentStrong.opacity(0.72)

    static let cardRadius: CGFloat = 20
    static let panelRadius: CGFloat = 14
    static let controlRadius: CGFloat = 10
    static let wellRadius: CGFloat = 10
    /// The least height of a thing to click.
    static let reach: CGFloat = 28
    /// The height of a capital letter of the body text.
    static let bodyCap: CGFloat = 10
  #else
    static let cardRadius: CGFloat = 20
    static let panelRadius: CGFloat = 14
    static let controlRadius: CGFloat = 12
    static let wellRadius: CGFloat = 10
    /// The least height of a thing to touch.
    static let reach: CGFloat = 44
    /// The height of a capital letter of the body text.
    static let bodyCap: CGFloat = 12
  #endif
  static let readableWidth: CGFloat = 720

  #if os(macOS)
    static func dynamic(_ light: UInt32, _ dark: UInt32) -> Color { Color(nsColor: paint(light, dark)) }

    /// For the layers and the windows of AppKit.
    static func paint(_ light: UInt32, _ dark: UInt32, alpha: (light: CGFloat, dark: CGFloat) = (1, 1)) -> NSColor {
      NSColor(name: nil) {
        $0.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? color(dark, alpha.dark) : color(light, alpha.light)
      }
    }

    private static func color(_ rgb: UInt32, _ alpha: CGFloat) -> NSColor {
      NSColor(
        srgbRed: CGFloat((rgb >> 16) & 0xFF) / 255, green: CGFloat((rgb >> 8) & 0xFF) / 255,
        blue: CGFloat(rgb & 0xFF) / 255, alpha: alpha)
    }
  #else
    // UIKit reads a dynamic color on any thread, so nothing here may be on the main actor.
    static func dynamic(_ light: UInt32, _ dark: UInt32) -> Color {
      Color(uiColor: UIColor { $0.userInterfaceStyle == .dark ? color(dark) : color(light) })
    }

    private static func color(_ rgb: UInt32) -> UIColor {
      UIColor(
        red: CGFloat((rgb >> 16) & 0xFF) / 255, green: CGFloat((rgb >> 8) & 0xFF) / 255,
        blue: CGFloat(rgb & 0xFF) / 255, alpha: 1)
    }
  #endif
}

/// A state color. On its ``fill``, text takes ``ink`` and a mark takes ``color``.
nonisolated enum Tone: Equatable {
  case neutral, success, warning, danger, info, violet

  var color: Color {
    switch self {
    case .neutral: Theme.secondary
    case .success: Theme.success
    case .warning: Theme.warning
    case .danger: Theme.danger
    case .info: Theme.info
    case .violet: Theme.violet
    }
  }

  var fill: Color { Self.fills[self] ?? Theme.muted }
  var ink: Color { Self.inks[self] ?? Theme.foreground }

  private static let fills: [Tone: Color] = [
    .neutral: Theme.dynamic(0xEDEDED, 0x292929), .success: Theme.dynamic(0xE8F1EC, 0x232D27),
    .warning: Theme.dynamic(0xF6EFE8, 0x2F2A23), .danger: Theme.dynamic(0xFBEBED, 0x302426),
    .info: Theme.dynamic(0xE8F0F6, 0x252B2F), .violet: Theme.dynamic(0xEEEDF9, 0x28272F),
  ]
  private static let inks: [Tone: Color] = [
    .neutral: Theme.dynamic(0x4A4A4A, 0xB8B8B8), .success: Theme.dynamic(0x006442, 0x62D8A4),
    .warning: Theme.dynamic(0x774B11, 0xF2C171), .danger: Theme.dynamic(0x9C2947, 0xF17C95),
    .info: Theme.dynamic(0x175C84, 0x84C7F0), .violet: Theme.dynamic(0x57449A, 0xAEA2F4),
  ]
}

extension View {
  /// A hairline card: the surface color, a 1 px edge and no shadow.
  func card(radius: CGFloat = Theme.cardRadius, border: Color = Theme.border) -> some View {
    background(Theme.surface, in: .rect(cornerRadius: radius, style: .continuous))
      .clipShape(.rect(cornerRadius: radius, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: radius, style: .continuous).strokeBorder(border, lineWidth: 1)
      }
  }

  /// The dashed card of something that the agent proposes: nothing has run yet.
  func proposal() -> some View {
    let shape = RoundedRectangle(cornerRadius: Theme.panelRadius, style: .continuous)
    return background(Theme.surface, in: shape).clipShape(shape)
      .overlay { shape.strokeBorder(Theme.borderStrong, style: StrokeStyle(lineWidth: 1, dash: [4, 3])) }
  }

  func well(radius: CGFloat = Theme.wellRadius) -> some View {
    background(Theme.muted, in: .rect(cornerRadius: radius, style: .continuous))
      .clipShape(.rect(cornerRadius: radius, style: .continuous))
  }

  func readableWidth() -> some View {
    frame(maxWidth: Theme.readableWidth).frame(maxWidth: .infinity)
  }
}
