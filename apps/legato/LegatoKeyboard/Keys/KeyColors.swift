import SwiftUI
import UIKit

/// The keys lie on the glass that iOS draws, so they have the grays of the system keyboard and not those of a card.
enum KeyColors {
  static let face = color(0xFFFFFF, 0x575757)
  static let pressed = color(0xC3C3C6, 0x7C7C7C)
  /// A key with its letter in a popup over it. That one shows the press.
  static let pressedLetter = color(0xE1E1E1, 0x7C7C7C)
  static let popup = color(0xFFFFFF, 0x6A6A6A)
  static let picked = color(0xDFE0E4, 0x929292)
  static let text = UIColor(Theme.foreground)
  /// The return key that sends, searches or ends.
  static let main = UIColor(Theme.foreground)
  static let mainText = UIColor(Theme.background)
  static let edge = UIColor(Theme.secondary)

  private static func color(_ light: UInt32, _ dark: UInt32) -> UIColor { UIColor(Theme.dynamic(light, dark)) }
}
