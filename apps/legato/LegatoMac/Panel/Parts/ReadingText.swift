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
  /// The model writes it now, so what is new fades in.
  var isLive = false
  /// It only holds the place of a new text: nobody can mark or copy it.
  var isOld = false
  let label: String

  func makeNSView(context: Context) -> ReadingTextView { .make() }

  func updateNSView(_ view: ReadingTextView, context: Context) {
    view.changes = pieces.isEmpty ? nil : ShownChanges(pieces)
    view.show(PanelText.attributed(text, changes: view.changes, size: size, language: language), isLive: isLive)
    view.mark(word)
    view.isOld = isOld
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
  /// The storage changes the font of characters that are not in it, so only this tells whether a text grew.
  private var shown = NSAttributedString()
  private var marked: NSRange?
  var isOld = false {
    didSet {
      guard isOld != oldValue else { return }
      isSelectable = !isOld
      guard isOld else { return }
      // What the person marked before stays marked, and ⌘C asks the view that has the focus.
      setSelectedRange(NSRange(location: 0, length: 0))
      if window?.firstResponder === self { window?.makeFirstResponder(nil) }
    }
  }
  /// The parts that fade in, and when each of them began.
  private var fresh: [(range: NSRange, start: CFTimeInterval)] = []
  private var isFading = false

  static func make() -> ReadingTextView {
    let view = ReadingTextView(usingTextLayoutManager: false)
    view.fitPanel()
    view.isEditable = false
    view.isSelectable = true
    view.isVerticallyResizable = false
    return view
  }

  func show(_ new: NSAttributedString, isLive: Bool = false) {
    guard let textStorage, !new.isEqual(to: shown) else { return }
    marked = nil
    let old = NSRange(location: 0, length: shown.length)
    var added = NSRange(location: 0, length: new.length)
    // An answer that grows keeps what the person marked in it.
    if new.length > old.length, old.length > 0, new.attributedSubstring(from: old).isEqual(to: shown) {
      added = NSRange(location: old.length, length: new.length - old.length)
      textStorage.append(new.attributedSubstring(from: added))
    } else {
      fresh = []
      textStorage.setAttributedString(new)
    }
    // The first text of the view comes with the whole view.
    if isLive, old.length > 0 { fade(in: added) }
    shown = new
  }

  // MARK: New words

  static let fadeTime = 0.14

  private func fade(in range: NSRange) {
    fresh.append((range, CACurrentMediaTime()))
    fade(at: CACurrentMediaTime())
    guard !isFading else { return }
    isFading = true
    Task { [weak self] in
      while self?.fresh.isEmpty == false {
        try? await Task.sleep(for: .milliseconds(16))
        self?.fade(at: CACurrentMediaTime())
      }
      self?.isFading = false
    }
  }

  /// Only the color of the new words changes, for the eye and not in the text, so nothing is laid out again.
  private func fade(at time: CFTimeInterval) {
    guard let layoutManager, let length = textStorage?.length else { return }
    for (range, start) in fresh where NSMaxRange(range) <= length {
      let part = (time - start) / Self.fadeTime
      if part >= 1 {
        layoutManager.removeTemporaryAttribute(.foregroundColor, forCharacterRange: range)
      } else {
        layoutManager.addTemporaryAttribute(
          .foregroundColor, value: PanelText.color.withAlphaComponent(part), forCharacterRange: range)
      }
    }
    fresh.removeAll { time - $0.start >= Self.fadeTime }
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
  static let lineSpacing: CGFloat = 5
  static let color = NSColor(Theme.foreground)
  static let wordGround = NSColor(Theme.foreground.opacity(0.14))

  static func font(_ size: CGFloat) -> NSFont { NSFont(name: "Inter-Regular", size: size) ?? .systemFont(ofSize: size) }

  /// The height of one line, with the space to the next one.
  static func line(_ size: CGFloat) -> CGFloat {
    let font = font(size)
    return (font.ascender - font.descender + font.leading).rounded(.up) + lineSpacing
  }

  static func attributes(size: CGFloat, language: String? = nil) -> [NSAttributedString.Key: Any] {
    let style = NSMutableParagraphStyle()
    style.lineSpacing = lineSpacing
    // Each paragraph has the direction of its own language.
    style.baseWritingDirection = .natural
    style.alignment = .natural
    var values: [NSAttributedString.Key: Any] = [
      .font: font(size), .foregroundColor: color, .paragraphStyle: style,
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
