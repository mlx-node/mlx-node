import SwiftUI

enum Keyboard {
  /// The field that has the keyboard.
  static var field: (any UITextInput)? {
    let windows = UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow }
    return windows.lazy.compactMap { field(in: $0) as? any UITextInput }.first
  }

  static func field(in view: UIView) -> UIView? {
    if view.isFirstResponder { return view is any UITextInput ? view : nil }
    return view.subviews.lazy.compactMap { field(in: $0) }.first
  }

  static func hide() {
    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
  }
}

extension View {
  /// After Pinyin confirms a word as it was typed, for example "slow", SwiftUI (seen on iOS 27.2) leaves it in the field
  /// when `text` becomes empty. This empties the field, and gives a tall one its height of one line again.
  func emptiesField(with text: Binding<String>, when isFocused: Bool) -> some View {
    onChange(of: text.wrappedValue) {
      guard text.wrappedValue.isEmpty, isFocused else { return }
      Task {
        guard text.wrappedValue.isEmpty, let field = Keyboard.field, field.markedTextRange == nil,
          let all = field.textRange(from: field.beginningOfDocument, to: field.endOfDocument), !all.isEmpty
        else { return }
        field.replace(all, withText: "")
        (field as? UIView)?.invalidateIntrinsicContentSize()
      }
    }
  }
}
