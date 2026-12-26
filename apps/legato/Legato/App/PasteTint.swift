import SwiftUI

extension View {
  /// The color of a system paste button.
  func pasteTint() -> some View { modifier(PasteTint()) }
}

/// iOS writes the label in white on every tint, so the light foreground of dark mode is no ground for it.
private struct PasteTint: ViewModifier {
  @Environment(\.colorScheme) private var scheme
  func body(content: Content) -> some View { content.tint(scheme == .dark ? Theme.borderStrong : Theme.foreground) }
}
