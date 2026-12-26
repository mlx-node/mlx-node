import AppKit
import LegatoKit
import SwiftUI

/// A text that the person can mark, as high as it is. Not a `Text`: it does not say what is marked, and ⌘C asks that.
struct ReadingText: NSViewRepresentable {
  var text = ""
  /// The old and the new words, in the place of ``text``.
  var pieces: [Correction.Piece] = []
  let size: CGFloat
  /// Chinese and Japanese share characters that they draw in different ways.
  var language: String?
  /// The word that the voice says now, in UTF-16 places.
  var word: NSRange?
  let label: String

  func makeNSView(context: Context) -> ReadingTextView { .make() }

  func updateNSView(_ view: ReadingTextView, context: Context) {
    view.changes = pieces.isEmpty ? nil : ShownChanges(pieces)
    view.show(PanelText.attributed(text, changes: view.changes, size: size, language: language))
    view.mark(word)
    view.setAccessibilityLabel(label)
    // VoiceOver does not say what is struck.
    view.spoken = pieces.isEmpty ? nil : DiffText.spoken(pieces)
  }

  func sizeThatFits(_ proposal: ProposedViewSize, nsView: ReadingTextView, context: Context) -> CGSize? {
    guard let width = proposal.width, width > 0, width < 10_000 else { return nil }
    return CGSize(width: width, height: nsView.height(for: width))
  }
}

final class ReadingTextView: NSTextView {
  var spoken: String?
  /// What it shows in the place of a plain text.
  var changes: ShownChanges?
  private var marked: NSRange?

  static func make() -> ReadingTextView {
    let view = ReadingTextView(usingTextLayoutManager: false)
    view.fitPanel()
    view.isEditable = false
    view.isSelectable = true
    view.isVerticallyResizable = false
    return view
  }

  func show(_ new: NSAttributedString) {
    guard let textStorage, !textStorage.isEqual(to: new) else { return }
    marked = nil
    let old = textStorage.string
    // An answer that grows keeps what the person marked in it.
    if new.length > textStorage.length, new.string.hasPrefix(old), textStorage.length > 0,
      textStorage.isEqual(to: new.attributedSubstring(from: NSRange(location: 0, length: textStorage.length)))
    {
      let rest = NSRange(location: textStorage.length, length: new.length - textStorage.length)
      textStorage.append(new.attributedSubstring(from: rest))
    } else {
      textStorage.setAttributedString(new)
    }
  }

  func mark(_ word: NSRange?) {
    guard word != marked, let layoutManager, let textStorage else { return }
    if let marked { layoutManager.removeTemporaryAttribute(.backgroundColor, forCharacterRange: marked) }
    marked = word.flatMap { NSMaxRange($0) <= textStorage.length ? $0 : nil }
    guard let marked else { return }
    layoutManager.addTemporaryAttribute(.backgroundColor, value: PanelText.wordGround, forCharacterRange: marked)
  }

  override func accessibilityValue() -> String? { spoken ?? super.accessibilityValue() }

  /// Only the new text: a plain text has no strike, so the old words would stand between the new ones.
  override func writeSelection(to board: NSPasteboard, types: [NSPasteboard.PasteboardType]) -> Bool {
    let new = changes?.newText(in: selectedRanges.map(\.rangeValue)) ?? ""
    guard !new.isEmpty else { return super.writeSelection(to: board, types: types) }
    board.declareTypes([.string], owner: nil)
    return board.setString(new, forType: .string)
  }
}

/// The type of the texts in the panel.
enum PanelText {
  static let lineSpacing: CGFloat = 4
  static let wordGround = NSColor(Theme.foreground.opacity(0.14))

  static func font(_ size: CGFloat) -> NSFont { NSFont(name: "Inter-Regular", size: size) ?? .systemFont(ofSize: size) }

  static func attributes(size: CGFloat, language: String? = nil) -> [NSAttributedString.Key: Any] {
    let style = NSMutableParagraphStyle()
    style.lineSpacing = lineSpacing
    // Each paragraph has the direction of its own language.
    style.baseWritingDirection = .natural
    style.alignment = .natural
    var values: [NSAttributedString.Key: Any] = [
      .font: font(size), .foregroundColor: NSColor(Theme.foreground), .paragraphStyle: style,
    ]
    if let language { values[NSAttributedString.Key(kCTLanguageAttributeName as String)] = language }
    return values
  }

  static func attributed(
    _ text: String, changes: ShownChanges? = nil, size: CGFloat, language: String? = nil
  ) -> NSAttributedString {
    let base = attributes(size: size, language: language)
    guard let changes else { return NSAttributedString(string: text, attributes: base) }
    let all = NSMutableAttributedString()
    for part in changes.parts {
      var values = base
      switch part.change {
      case .same, nil: break
      case .removed:
        values[.foregroundColor] = NSColor(Theme.danger)
        values[.strikethroughStyle] = NSUnderlineStyle.single.rawValue
        values[.strikethroughColor] = NSColor(Theme.danger.opacity(0.7))
      case .added:
        values[.foregroundColor] = NSColor(Theme.success)
        values[.backgroundColor] = NSColor(Tone.success.fill)
      }
      all.append(NSAttributedString(string: part.text, attributes: values))
    }
    return all
  }
}

// The older text system: it says the height of a text at once, also for one of many pages.
extension NSTextView {
  func fitPanel() {
    drawsBackground = false
    textContainerInset = .zero
    textContainer?.lineFragmentPadding = 0
    textContainer?.widthTracksTextView = true
  }

  func height(for width: CGFloat) -> CGFloat {
    guard let layoutManager, let textContainer else { return 0 }
    let own = textContainer.size
    // The view gives its container a width only when its own one changes, so this width must not stay.
    defer { if own.width != width { textContainer.size = own } }
    if own.width != width { textContainer.size = CGSize(width: width, height: .greatestFiniteMagnitude) }
    layoutManager.ensureLayout(for: textContainer)
    return layoutManager.usedRect(for: textContainer).height.rounded(.up)
  }
}
