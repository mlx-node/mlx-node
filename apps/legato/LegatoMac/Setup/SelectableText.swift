import AppKit
import LegatoDesk
import SwiftUI

/// A text of Legato that says what is selected in it, and where. The system tells an app nothing about its own windows.
struct SelectableText: NSViewRepresentable {
  let text: String
  let label: String
  /// Nil: the selection ended.
  let select: (DeskText?) -> Void

  func makeNSView(context: Context) -> SelectableTextView {
    let view = SelectableTextView(usingTextLayoutManager: false)
    view.fitPanel()
    view.isEditable = false
    view.isSelectable = true
    view.isVerticallyResizable = false
    view.delegate = view
    view.textStorage?.setAttributedString(PanelText.attributed(text, size: Font.size(.body)))
    view.setAccessibilityLabel(label)
    return view
  }

  func updateNSView(_ view: SelectableTextView, context: Context) { view.select = select }

  static func dismantleNSView(_ view: SelectableTextView, coordinator: ()) { view.select = nil }

  func sizeThatFits(_ proposal: ProposedViewSize, nsView: SelectableTextView, context: Context) -> CGSize? {
    guard let width = proposal.width, width > 0, width < 10_000 else { return nil }
    return CGSize(width: width, height: nsView.height(for: width))
  }
}

final class SelectableTextView: NSTextView, NSTextViewDelegate {
  var select: ((DeskText?) -> Void)?
  private var isDragging = false
  private var clicks: Any?

  override func mouseDown(with event: NSEvent) {
    select?(nil)
    isDragging = true
    // Comes back when the button is up.
    super.mouseDown(with: event)
    isDragging = false
    report()
  }

  func textViewDidChangeSelection(_ notification: Notification) { if !isDragging { report() } }

  private func report() { select?(selection) }

  private var selection: DeskText? {
    let range = selectedRange()
    guard range.length > 0, let layoutManager, let textContainer, let window else { return nil }
    let glyphs = layoutManager.glyphRange(forCharacterRange: range, actualCharacterRange: nil)
    let place = layoutManager.boundingRect(forGlyphRange: glyphs, in: textContainer)
    return DeskText(
      text: (string as NSString).substring(with: range), way: .selection,
      frame: window.convertToScreen(convert(place, to: nil)))
  }

  /// A click beside the text ends the selection, as in other apps. So does another app in front.
  override func viewDidMoveToWindow() {
    super.viewDidMoveToWindow()
    if let clicks { NSEvent.removeMonitor(clicks) }
    clicks = nil
    NotificationCenter.default.removeObserver(self, name: NSApplication.didResignActiveNotification, object: nil)
    guard window != nil else { return }
    clicks = NSEvent.addLocalMonitorForEvents(matching: .leftMouseDown) { [weak self] event in
      if let self, event.window === window, !bounds.contains(convert(event.locationInWindow, from: nil)) { end() }
      return event
    }
    NotificationCenter.default.addObserver(
      self, selector: #selector(end), name: NSApplication.didResignActiveNotification, object: nil)
  }

  @objc private func end() {
    if selectedRange().length > 0 { setSelectedRange(NSRange(location: 0, length: 0)) }
  }
}
