import LegatoKeys
import UIKit

/// The letter or the symbol on a key, as a picture. One picture for each, because a keyboard has little memory.
enum KeyGlyph: Hashable {
  case text(String, CGFloat)
  /// In a popup all letters stand on one line, small ones and capitals.
  case popup(String, CGFloat)
  case symbol(String, CGFloat)

  /// What stands on a key. Nil: nothing, as on the space bar.
  static func of(_ key: Key, _ state: KeysState) -> KeyGlyph? {
    let letter = state.size.letter
    switch key.action {
    case .text(let text):
      if text.count > 1 { return .text(text, letter * 0.68) }
      // A capital is taller than a small letter of the same size.
      return state.isUpper && key.isLetter ? .text(text.uppercased(), letter * 0.92) : .text(text, letter)
    case .shift:
      return .symbol(
        state.shift == .locked ? "capslock.fill" : state.shift == .on ? "shift.fill" : "shift", letter * 0.72)
    case .delete: return .symbol("delete.left", letter * 0.72)
    case .globe: return .symbol("globe", letter * 0.76)
    case .dismiss: return .symbol("keyboard.chevron.compact.down", letter * 0.72)
    case .space: return nil
    case .page(let page):
      let name = page == .letters ? "ABC" : page == .numbers ? "123" : "#+="
      return .text(name, letter * (page == .symbols ? 0.6 : 0.72))
    case .enter:
      return switch state.returnKey {
      case .enter: .symbol("return.left", letter * 0.72)
      case .go: .symbol("arrow.right", letter * 0.72)
      case .search: .symbol("magnifyingglass", letter * 0.72)
      case .send: .symbol("arrow.up", letter * 0.72)
      case .done: .symbol("checkmark", letter * 0.72)
      case .next: .text("Next", letter * 0.64)
      case .join: .text("Join", letter * 0.64)
      case .route: .text("Route", letter * 0.64)
      case .continue: .text("Continue", letter * 0.64)
      case .call: .text("SOS", letter * 0.64)
      }
    }
  }

  private var isPopup: Bool { if case .popup = self { true } else { false } }

  func image(_ color: UIColor, scale: CGFloat) -> CGImage? {
    let format = UIGraphicsImageRendererFormat()
    format.scale = scale
    switch self {
    case .symbol(let name, let size):
      let configuration = UIImage.SymbolConfiguration(pointSize: size, weight: .regular)
      guard let image = UIImage(systemName: name, withConfiguration: configuration)?
        .withTintColor(color, renderingMode: .alwaysOriginal)
      else { return nil }
      return UIGraphicsImageRenderer(size: image.size, format: format).image { _ in image.draw(at: .zero) }.cgImage
    case .text(let text, let size), .popup(let text, let size):
      let font = UIFont.systemFont(ofSize: size, weight: .regular)
      let string = NSAttributedString(string: text, attributes: [.font: font, .foregroundColor: color])
      // As on the system keyboard: the body of a small letter stands on the middle of the key, and so does a capital.
      let isSmall = !isPopup && text.count == 1 && text.first?.isLowercase == true
      let body = isSmall ? font.xHeight : font.capHeight
      let half = ceil(max(body / 2 - font.descender, font.ascender - body / 2))
      let bounds = CGSize(width: ceil(string.size().width) + 2, height: half * 2)
      return UIGraphicsImageRenderer(size: bounds, format: format).image { _ in
        string.draw(at: CGPoint(x: 1, y: half + body / 2 - font.ascender))
      }.cgImage
    }
  }
}

/// All that changes how the keys look.
struct KeysState: Equatable {
  var layout = KeyLayout()
  var letters = Letters.qwerty
  var shift = ShiftState.Mode.off
  var returnKey = Field.Return.enter
  var size = KeyboardSize()
  var showsPreview = true

  var isUpper: Bool { shift != .off }
}
