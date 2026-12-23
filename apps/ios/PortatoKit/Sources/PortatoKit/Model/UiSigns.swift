import Foundation

/// iOS draws a sign such as "↔" as an emoji when the font of a text does not have it. The desktop draws it as text, and
/// so does this phone when the sign is followed by U+FE0E.
public enum UiSigns {
  private static let asText = Unicode.Scalar(0xFE0E as UInt32)

  public static func text(_ string: String) -> String {
    // The signs start at U+2000, which is this byte.
    guard string.utf8.contains(where: { $0 == 0xE2 || $0 == 0xE3 }) else { return string }
    let scalars = Array(string.unicodeScalars)
    guard scalars.contains(where: isSign) else { return string }
    var out = String.UnicodeScalarView(), isInAddress = false
    for (index, scalar) in scalars.enumerated() {
      out.append(scalar)
      if scalar == "(", index > 0, scalars[index - 1] == "]" { isInAddress = true }
      if scalar == ")" { isInAddress = false }
      guard !isInAddress, isSign(scalar), let asText else { continue }
      let next = index + 1 < scalars.count ? scalars[index + 1] : nil
      if !(next.map(changes) ?? false), index == 0 || scalars[index - 1].value != 0x200D { out.append(asText) }
    }
    return String(out)
  }

  /// It can be a text or an emoji, and is a text without a mark that says which. The signs past U+FFFF have no other
  /// form.
  private static func isSign(_ scalar: Unicode.Scalar) -> Bool {
    0x2000...0xFFFF ~= scalar.value && scalar.properties.isEmoji && !scalar.properties.isEmojiPresentation
  }

  /// The one after a sign says already how it is drawn: a variation selector, a key cap, a joiner or a color of skin.
  private static func changes(_ next: Unicode.Scalar) -> Bool {
    switch next.value {
    case 0xFE00...0xFE0F, 0x20E3, 0x200D, 0x1F3FB...0x1F3FF: true
    default: false
    }
  }
}

extension UiNode {
  /// What a person copies, what goes to the host or to another app, and what is compared with a value stays as it is.
  private static let exact: Set = ["bind", "code", "find", "options", "send"]

  /// The node with its words as they are drawn.
  public var drawn: UiNode {
    let props = props.map { key, value in (key, Self.exact.contains(key) ? value : Self.drawn(value)) }
    return UiNode(
      id: id, tag: tag, props: Dictionary(uniqueKeysWithValues: props), kids: kids, text: text.map(UiSigns.text),
      hidden: hidden)
  }

  private static func drawn(_ json: JSON) -> JSON {
    switch json {
    case .string(let text): .string(UiSigns.text(text))
    case .array(let list): .array(list.map(drawn))
    case .object(let fields): .object(fields.mapValues(drawn))
    default: json
    }
  }
}
