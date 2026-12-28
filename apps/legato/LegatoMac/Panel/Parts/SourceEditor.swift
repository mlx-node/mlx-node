import AppKit
import SwiftUI

/// The field for the text. Return starts, and Shift Return makes a new line.
struct SourceEditor: NSViewRepresentable {
  @Binding var text: String
  let prompt: String
  let size: CGFloat
  /// Then it scrolls.
  let most: CGFloat
  let start: () -> Void
  /// Takes a paste that is no text. False: it is one.
  let take: (NSPasteboard) -> Bool

  func makeNSView(context: Context) -> NSScrollView {
    let field = EditingTextView.make(prompt: prompt)
    let scroll = NSScrollView()
    scroll.documentView = field
    scroll.drawsBackground = false
    scroll.hasVerticalScroller = true
    scroll.scrollerStyle = .overlay
    scroll.autohidesScrollers = true
    scroll.verticalScrollElasticity = .none
    field.delegate = context.coordinator
    return scroll
  }

  func updateNSView(_ scroll: NSScrollView, context: Context) {
    guard let field = scroll.documentView as? EditingTextView else { return }
    context.coordinator.text = $text
    (field.start, field.take) = (start, take)
    let attributes = PanelText.attributes(size: size)
    if field.string != text {
      // As if the person did it: the older steps of Undo have places in the older text.
      field.breakUndoCoalescing()
      if field.shouldChangeText(in: NSRange(location: 0, length: field.string.utf16.count), replacementString: text) {
        field.textStorage?.setAttributedString(NSAttributedString(string: text, attributes: attributes))
        field.didChangeText()
      }
      field.setSelectedRange(NSRange(location: text.utf16.count, length: 0))
    } else if field.font?.pointSize != size, let storage = field.textStorage {
      storage.setAttributes(attributes, range: NSRange(location: 0, length: storage.length))
    }
    field.typingAttributes = attributes
  }

  func sizeThatFits(_ proposal: ProposedViewSize, nsView scroll: NSScrollView, context: Context) -> CGSize? {
    guard let width = proposal.width, width > 0, width < 10_000, let field = scroll.documentView as? EditingTextView
    else { return nil }
    let font = PanelText.font(size)
    let line = (font.ascender - font.descender + font.leading).rounded(.up)
    let text = field.string.isEmpty ? field.height(ofPrompt: width) : field.height(for: width)
    return CGSize(width: width, height: min(most, max(line, text)))
  }

  func makeCoordinator() -> Coordinator { Coordinator(text: $text) }

  final class Coordinator: NSObject, NSTextViewDelegate {
    var text: Binding<String>
    init(text: Binding<String>) { self.text = text }

    func textDidChange(_ notification: Notification) {
      // Half of a Chinese or Japanese word is no text yet.
      guard let field = notification.object as? NSTextView, !field.hasMarkedText() else { return }
      if text.wrappedValue != field.string { text.wrappedValue = field.string }
    }
  }
}

final class EditingTextView: NSTextView {
  var start: () -> Void = {}
  var take: (NSPasteboard) -> Bool = { _ in false }

  private var prompt = ""

  static func make(prompt: String) -> EditingTextView {
    let view = EditingTextView(usingTextLayoutManager: false)
    view.fitPanel()
    view.prompt = prompt
    view.isRichText = false
    view.allowsUndo = true
    view.isVerticallyResizable = true
    view.autoresizingMask = [.width]
    view.maxSize = CGSize(width: CGFloat.greatestFiniteMagnitude, height: .greatestFiniteMagnitude)
    view.insertionPointColor = NSColor(Theme.foreground)
    // The person types a text for another place. Nothing here may change it.
    view.isAutomaticQuoteSubstitutionEnabled = false
    view.isAutomaticDashSubstitutionEnabled = false
    view.isAutomaticTextReplacementEnabled = false
    view.isAutomaticSpellingCorrectionEnabled = false
    view.setAccessibilityLabel("Text")
    view.setAccessibilityPlaceholderValue(prompt)
    return view
  }

  func height(ofPrompt width: CGFloat) -> CGFloat {
    let room = CGSize(width: width, height: .greatestFiniteMagnitude)
    return prompt.boundingRect(with: room, options: .usesLineFragmentOrigin, attributes: typingAttributes).height
      .rounded(.up)
  }

  /// Here and not in SwiftUI: only this view knows about a word that is half typed with an input method.
  override func draw(_ area: NSRect) {
    super.draw(area)
    guard string.isEmpty else { return }
    var values = typingAttributes
    values[.foregroundColor] = NSColor(Theme.tertiary)
    prompt.draw(in: bounds, withAttributes: values)
  }

  override func didChangeText() {
    super.didChangeText()
    needsDisplay = true
  }

  override func viewDidMoveToWindow() {
    super.viewDidMoveToWindow()
    guard let window else { return }
    window.makeFirstResponder(self)
    // In a window that opens later, for this first view.
    if window.firstResponder !== self { window.initialFirstResponder = self }
  }

  override func insertNewline(_ sender: Any?) {
    let isHeld = NSApp.currentEvent?.modifierFlags.contains(.shift) == true
    if isHeld { insertNewlineIgnoringFieldEditor(sender) } else { start() }
  }

  override func insertTab(_ sender: Any?) { window?.selectNextKeyView(sender) }
  override func insertBacktab(_ sender: Any?) { window?.selectPreviousKeyView(sender) }

  override func paste(_ sender: Any?) {
    if !take(.general) { super.paste(sender) }
  }

  /// The panel takes what is dropped on it, also a picture.
  override var acceptableDragTypes: [NSPasteboard.PasteboardType] { [] }
}
