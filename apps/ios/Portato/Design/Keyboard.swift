import SwiftUI

enum Keyboard {
  static func hide() {
    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
  }
}

extension View {
  /// A tap beside the buttons and the fields of a page hides the keyboard.
  func tapHidesKeyboard() -> some View {
    contentShape(.rect).onTapGesture { Keyboard.hide() }
  }
}
