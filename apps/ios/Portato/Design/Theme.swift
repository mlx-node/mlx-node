import SwiftUI

/// The app's colors, radii and spacing. Views take every color from here.
nonisolated enum Theme {
  static let background = dynamic(0xFFFFFF, 0x141414)
  static let surface = dynamic(0xFFFFFF, 0x191919)
  static let muted = dynamic(0xF8F8F8, 0x242424)
  static let border = dynamic(0xE9E9E9, 0x2B2B2B)
  static let foreground = dynamic(0x0B0B0B, 0xF2F2F2)
  static let secondary = dynamic(0x555555, 0xA4A4A4)
  static let tertiary = dynamic(0x717171, 0x8B8B8B)
  static let success = dynamic(0x00774D, 0x55D69F)
  static let warning = dynamic(0x9F6202, 0xF2BD68)
  static let danger = dynamic(0xBB2C54, 0xF0738F)
  static let info = dynamic(0x136D9E, 0x7CC4F0)
  static let violet = dynamic(0x6850B9, 0xAA9DF4)

  static let cardRadius: CGFloat = 16
  static let wellRadius: CGFloat = 12
  static let readableWidth: CGFloat = 720

  // UIKit reads a dynamic color on any thread, so nothing here may be on the main actor.
  private static func dynamic(_ light: UInt32, _ dark: UInt32) -> Color {
    Color(uiColor: UIColor { $0.userInterfaceStyle == .dark ? color(dark, 1) : color(light, 1) })
  }

  private static func color(_ rgb: UInt32, _ alpha: CGFloat) -> UIColor {
    UIColor(
      red: CGFloat((rgb >> 16) & 0xFF) / 255, green: CGFloat((rgb >> 8) & 0xFF) / 255,
      blue: CGFloat(rgb & 0xFF) / 255, alpha: alpha)
  }
}

/// A state color. Text stands on ``fill`` only where it keeps 4.5:1, so warning text uses the foreground color there.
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
}

private nonisolated struct ToneFill: ShapeStyle {
  let tone: Tone
  func resolve(in environment: EnvironmentValues) -> Color {
    tone == .neutral ? Theme.muted : tone.color.opacity(environment.colorScheme == .dark ? 0.14 : 0.10)
  }
}

nonisolated extension Tone {
  var fill: some ShapeStyle { ToneFill(tone: self) }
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

  func well(radius: CGFloat = Theme.wellRadius) -> some View {
    background(Theme.muted, in: .rect(cornerRadius: radius, style: .continuous))
      .clipShape(.rect(cornerRadius: radius, style: .continuous))
  }

  func readableWidth() -> some View {
    frame(maxWidth: Theme.readableWidth).frame(maxWidth: .infinity)
  }
}
