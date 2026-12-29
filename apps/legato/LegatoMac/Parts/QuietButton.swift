import SwiftUI

/// A button with a ground only under the pointer, and while it is on. A press changes the color and never the size: a
/// trigger that gets smaller would move away from its menu.
struct QuietButtonStyle: ButtonStyle {
  var isOn = false

  func makeBody(configuration: Configuration) -> some View {
    configuration.label.modifier(QuietGround(isOn: isOn, isPressed: configuration.isPressed))
  }
}

private struct QuietGround: ViewModifier {
  let isOn: Bool
  let isPressed: Bool
  @State private var isOver = false
  @Environment(\.isEnabled) private var isEnabled
  @Environment(\.controlRadius) private var radius

  func body(content: Content) -> some View {
    let tint = isPressed ? Theme.pressed : isOn || isOver && isEnabled ? Theme.hover : .clear
    content
      .background {
        RoundedRectangle(cornerRadius: radius, style: .continuous).fill(tint).motion(Motion.instant, value: tint)
      }
      .contentShape(.rect(cornerRadius: radius, style: .continuous))
      .onHover { isOver = $0 }
  }
}

extension PrimitiveButtonStyle where Self == RingedButtonStyle<QuietButtonStyle> {
  static func quiet(isOn: Bool = false) -> Self { Self(base: QuietButtonStyle(isOn: isOn)) }
}
