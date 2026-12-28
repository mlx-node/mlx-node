import LegatoKit
import SwiftUI

/// ``MarkedTextView`` in SwiftUI. It tells `model` of every change of the text, also those of Undo and autocorrect.
struct WritingTextView: UIViewRepresentable {
  let model: EditorModel
  /// The height at the end of the view that the bar and the keyboard cover.
  let covered: CGFloat
  let startsWriting: Bool

  func makeCoordinator() -> Coordinator { Coordinator(model: model) }

  func makeUIView(context: Context) -> MarkedTextView {
    let view = MarkedTextView()
    view.placeholder.text = "Write or paste a text"
    view.accessibilityLabel = "Text"
    view.insert(model.text)
    view.delegate = context.coordinator
    view.textStorage.delegate = context.coordinator
    view.tappedMark = { [weak model] in model?.pick($0) }
    model.attach(view)
    if startsWriting { Task { view.becomeFirstResponder() } }
    return view
  }

  func updateUIView(_ view: MarkedTextView, context: Context) { view.covered = covered }

  static func dismantleUIView(_ view: MarkedTextView, coordinator: Coordinator) { view.textStorage.delegate = nil }

  final class Coordinator: NSObject, UITextViewDelegate, NSTextStorageDelegate {
    private let model: EditorModel
    init(model: EditorModel) { self.model = model }

    /// The text view tells its delegate nothing about a change by Undo or by the app, and the storage knows each one.
    nonisolated func textStorage(
      _ storage: NSTextStorage, didProcessEditing mask: NSTextStorage.EditActions, range: NSRange,
      changeInLength delta: Int
    ) {
      guard mask.contains(.editedCharacters) else { return }
      let text = storage.string
      MainActor.assumeIsolated {
        model.follow(NSRange(location: range.location, length: range.length - delta), length: range.length, text: text)
      }
    }

    func textViewDidChangeSelection(_ view: UITextView) { tell(view) }
    func textViewDidChange(_ view: UITextView) { tell(view) }
    func textViewDidBeginEditing(_ view: UITextView) { tell(view) }
    func textViewDidEndEditing(_ view: UITextView) { tell(view) }

    private func tell(_ view: UITextView) { model.select(view.selectedRange, isFocused: view.isFirstResponder) }
  }
}
