#if os(macOS)
  import AppKit
  import SwiftUI

  /// Whether the person moves with the keyboard now. The system rings also the first control of a window that opens and
  /// each one that a click reaches, so Legato draws the ring itself, and only after Tab or an arrow key.
  @MainActor @Observable
  final class KeyboardFocus {
    static let shared = KeyboardFocus()

    private(set) var isUsed = false

    private init() {
      NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .leftMouseDown, .rightMouseDown]) { [weak self] event in
        self?.see(event)
        return event
      }
    }

    func see(_ event: NSEvent) {
      let moves = event.type == .keyDown && Self.keys.contains(event.keyCode)
      if moves != isUsed, moves || event.type != .keyDown { isUsed = moves }
    }

    /// Tab and the arrows.
    private static let keys: Set<UInt16> = [48, 123, 124, 125, 126]
  }

  private struct FocusRing: ViewModifier {
    let radius: CGFloat
    @FocusState private var isFocused: Bool
    @State private var keyboard = KeyboardFocus.shared

    func body(content: Content) -> some View {
      content
        .focused($isFocused)
        .focusEffectDisabled()
        .ring(isFocused && keyboard.isUsed, radius: radius)
    }
  }

  extension View {
    /// 2 points wide and 2 points outside.
    func ring(_ isShown: Bool = true, radius: CGFloat) -> some View {
      overlay {
        if isShown {
          RoundedRectangle(cornerRadius: radius + 3, style: .continuous).stroke(Theme.focus, lineWidth: 2)
            .padding(-3)
            .allowsHitTesting(false)
        }
      }
    }

    /// The ring around a control that has the focus of the keyboard. `radius` is the corner of the control.
    func focusRing(radius: CGFloat = Theme.controlRadius) -> some View { modifier(FocusRing(radius: radius)) }
  }

  /// A style with the ring around its button. Only the button itself knows its focus, and not the label in the style.
  struct RingedButtonStyle<Base: ButtonStyle>: PrimitiveButtonStyle {
    let base: Base
    var radius: CGFloat?
    @Environment(\.controlRadius) private var controlRadius

    func makeBody(configuration: Configuration) -> some View {
      Button(configuration).buttonStyle(base).focusRing(radius: radius ?? controlRadius)
    }
  }
#endif
