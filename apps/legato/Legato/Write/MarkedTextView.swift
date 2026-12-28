import LegatoKit
import SwiftUI

/// A text view that draws a line under each place with a suggestion. The lines lie in one layer behind the text and
/// move with it: the text layout gives their places after each pass.
final class MarkedTextView: UITextView {
  struct Mark: Equatable {
    var id: String
    var correction: OpenCorrection.ID
    var kind: Correction.Kind
    var range: NSRange
  }

  var marks: [Mark] = [] { didSet { if marks != oldValue { setNeedsLayout() } } }
  /// The correction whose card is open.
  var picked: OpenCorrection.ID? { didSet { if picked != oldValue { setNeedsLayout() } } }
  var tappedMark: ((OpenCorrection.ID) -> Void)?
  /// What covers the end of the view: the bar, and the keyboard under it.
  var covered: CGFloat = 0 {
    didSet {
      if covered != oldValue { setNeedsLayout() }
      if covered > oldValue { staysInView() }
    }
  }
  let placeholder = UILabel()

  private let ground = UIView()
  private var lines: [String: MarkLine] = [:]
  private let tap = UITapGestureRecognizer()
  private var isApplying = false
  private var isReduced: Bool { UIAccessibility.isReduceMotionEnabled }
  /// So that the bar of a wide window does not make the lines too long to read.
  private static let margin: CGFloat = 20

  init() {
    super.init(frame: .zero, textContainer: nil)
    backgroundColor = .clear
    alwaysBounceVertical = true
    keyboardDismissMode = .interactive
    // The lines of the app stand there already.
    spellCheckingType = .no
    contentInsetAdjustmentBehavior = .always
    textContainer.lineFragmentPadding = 0
    ground.isUserInteractionEnabled = false
    insertSubview(ground, at: 0)
    placeholder.numberOfLines = 0
    placeholder.textColor = UIColor(Theme.tertiary)
    placeholder.isAccessibilityElement = false
    addSubview(placeholder)
    tap.addTarget(self, action: #selector(tapped))
    tap.delegate = self
    addGestureRecognizer(tap)
    setType()
    registerForTraitChanges([UITraitPreferredContentSizeCategory.self]) { (view: Self, _) in view.setType() }
  }

  required init?(coder: NSCoder) { nil }

  /// The type of the text, in the size that the person picked in Settings.
  private func setType() {
    let font = UIFontMetrics(forTextStyle: .body).scaledFont(
      for: UIFont(name: "Inter-Regular", size: 17) ?? .systemFont(ofSize: 17), compatibleWith: traitCollection)
    let lines = NSMutableParagraphStyle()
    lines.lineSpacing = (font.pointSize * 0.36).rounded()
    let type: [NSAttributedString.Key: Any] = [
      .font: font, .paragraphStyle: lines, .foregroundColor: UIColor(Theme.foreground),
    ]
    typingAttributes = type
    if textStorage.length > 0 {
      textStorage.setAttributes(type, range: NSRange(location: 0, length: textStorage.length))
    }
    placeholder.font = font
    setNeedsLayout()
  }

  /// The first text. It is no step of Undo.
  func insert(_ text: String) {
    textStorage.setAttributedString(NSAttributedString(string: text, attributes: typingAttributes))
  }

  // MARK: Layout

  override func layoutSubviews() {
    let side = max(Self.margin, ((bounds.width - Theme.readableWidth) / 2).rounded())
    let inset = UIEdgeInsets(top: 12, left: side, bottom: 24, right: side)
    if textContainerInset != inset { textContainerInset = inset }
    let bottom = max(0, covered - safeAreaInsets.bottom)
    if contentInset.bottom != bottom {
      contentInset.bottom = bottom
      verticalScrollIndicatorInsets.bottom = bottom
    }
    super.layoutSubviews()
    placeholder.isHidden = textStorage.length > 0
    placeholder.frame = CGRect(
      origin: CGPoint(x: side, y: inset.top),
      size: placeholder.sizeThatFits(CGSize(width: bounds.width - side * 2, height: .greatestFiniteMagnitude)))
    drawLines()
  }

  private func drawLines() {
    ground.frame = CGRect(origin: .zero, size: contentSize)
    var old = lines
    var new: [MarkLine] = []
    for mark in marks {
      guard isNearScreen(mark.range) else { continue }
      let places = places(of: mark.range)
      guard !places.isEmpty else { continue }
      let line = old.removeValue(forKey: mark.id) ?? MarkLine()
      if line.superview == nil {
        ground.addSubview(line)
        lines[mark.id] = line
        new.append(line)
      }
      line.show(places, kind: mark.kind, isPicked: mark.correction == picked)
    }
    for (id, line) in old {
      lines[id] = nil
      // The words moved already, and a line that fades out would stand under other ones.
      if isApplying { line.removeFromSuperview() } else { line.leave() }
    }
    for (index, line) in new.enumerated() { line.enter(after: Double(index) * Motion.stagger, isReduced: isReduced) }
  }

  private func isNearScreen(_ range: NSRange) -> Bool {
    guard let view = textLayoutManager?.textViewportLayoutController.viewportRange, let range = textRange(range) else {
      return false
    }
    return view.intersects(range) || view.contains(range.location)
  }

  private func textRange(_ range: NSRange) -> NSTextRange? {
    guard let content = textLayoutManager?.textContentManager,
      let start = content.location(content.documentRange.location, offsetBy: range.location),
      let end = content.location(start, offsetBy: range.length)
    else { return nil }
    return NSTextRange(location: start, end: end)
  }

  /// Where `range` stands, one place for each line of the text.
  private func places(of range: NSRange) -> [MarkLine.Place] {
    guard range.length > 0, NSMaxRange(range) <= textStorage.length, let manager = textLayoutManager,
      let range = textRange(range)
    else { return [] }
    var places: [MarkLine.Place] = []
    manager.enumerateTextSegments(in: range, type: .standard, options: .rangeNotRequired) { _, frame, baseline, _ in
      if frame.width > 0 {
        places.append(
          MarkLine.Place(
            frame: frame.offsetBy(dx: textContainerInset.left, dy: textContainerInset.top), baseline: baseline))
      }
      return true
    }
    return places
  }

  // MARK: Changes from the app

  /// Puts `edits` in as one step of Undo, and lights up the new words.
  func apply(_ edits: [TextEdit]) {
    let text = textStorage.string as NSString
    let edits = edits.sorted { $0.range.location < $1.range.location }.filter { TextFixes.fits($0, in: text) }
    guard !edits.isEmpty else { return }
    var cursor = selectedRange
    // With these on, iOS also changes the straight quotes of the whole paragraph around a new word.
    let (quotes, dashes) = (smartQuotesType, smartDashesType)
    (smartQuotesType, smartDashesType) = (.no, .no)
    defer { (smartQuotesType, smartDashesType) = (quotes, dashes) }
    isApplying = true
    defer { isApplying = false }
    // The step before this one can still be open while the person types.
    undoManager?.beginUndoGrouping()
    for edit in edits.reversed() {
      guard let start = position(from: beginningOfDocument, offset: edit.range.location),
        let end = position(from: start, offset: edit.range.length), let range = self.textRange(from: start, to: end)
      else { continue }
      let shift = edit.replacement.utf16.count - edit.range.length
      if cursor.location >= NSMaxRange(edit.range) {
        cursor.location += shift
      } else if NSMaxRange(cursor) > edit.range.location {
        cursor = NSRange(location: edit.range.location + edit.replacement.utf16.count, length: 0)
      }
      replace(range, withText: edit.replacement)
    }
    undoManager?.endUndoGrouping()
    selectedRange = cursor
    var shift = 0
    let new = edits.map { edit in
      let range = NSRange(location: edit.range.location + shift, length: edit.replacement.utf16.count)
      shift += range.length - edit.range.length
      return range
    }
    reveal(new[0])
    layoutIfNeeded()
    sweep(new)
  }

  /// One step of Undo or Redo. iOS selects all between the first and the last change and goes to the end of it.
  func step(_ work: (UndoManager) -> Void) {
    guard let undoManager else { return }
    let place = contentOffset
    work(undoManager)
    guard selectedRange.length > 0 else { return }
    selectedRange = NSRange(location: selectedRange.location, length: 0)
    setContentOffset(place, animated: false)
    reveal(selectedRange)
  }

  /// The keyboard or a card came up, maybe over the words of that card or over the cursor.
  private func staysInView() {
    if let picked, let mark = marks.first(where: { $0.correction == picked }) {
      reveal(mark.range)
    } else if isFirstResponder, selectedRange.length == 0 {
      reveal(selectedRange)
    }
  }

  func reveal(_ range: NSRange) {
    layoutIfNeeded()
    guard let place = places(of: range).first ?? caret(at: range.location) else { return }
    let top = adjustedContentInset.top, height = bounds.height - top - adjustedContentInset.bottom
    let seen = CGRect(x: 0, y: contentOffset.y + top, width: bounds.width, height: height).insetBy(dx: 0, dy: 24)
    guard !seen.contains(CGPoint(x: 1, y: place.frame.midY)) else { return }
    let highest = max(-top, contentSize.height + adjustedContentInset.bottom - bounds.height)
    let y = min(highest, max(-top, place.frame.midY - top - height / 3))
    setContentOffset(CGPoint(x: contentOffset.x, y: y), animated: !isReduced)
  }

  private func caret(at offset: Int) -> MarkLine.Place? {
    position(from: beginningOfDocument, offset: offset).map {
      MarkLine.Place(frame: caretRect(for: $0), baseline: 0)
    }
  }

  private func sweep(_ ranges: [NSRange]) {
    // A new text of many lines needs no more than its first ones.
    let places = ranges.flatMap(places).prefix(14)
    for (index, place) in places.enumerated() {
      let light = UIView(frame: place.frame.insetBy(dx: -2, dy: 1))
      light.backgroundColor = UIColor(Theme.success).withAlphaComponent(0.24)
      light.layer.cornerRadius = 4
      ground.addSubview(light)
      let full = light.frame
      if isReduced { light.alpha = 0 } else { light.frame.size.width = 0 }
      let wait = Double(index) * Motion.stagger
      UIView.animate(Motion.pick(Motion.sweep, reduce: isReduced).delay(wait)) {
        light.alpha = 1
        light.frame = full
      } completion: {
        UIView.animate(Motion.smooth.delay(0.35)) {
          light.alpha = 0
        } completion: {
          light.removeFromSuperview()
        }
      }
    }
  }

  // MARK: Tap

  private func mark(at point: CGPoint) -> OpenCorrection.ID? {
    marks.first { mark in lines[mark.id]?.isTouched(at: point) == true }?.correction
  }

  @objc private func tapped() {
    guard let id = mark(at: tap.location(in: self)) else { return }
    tappedMark?(id)
  }
}

extension MarkedTextView: UIGestureRecognizerDelegate {
  /// A tap on a marked word opens its card and leaves the cursor where it is. A long press and a double tap still
  /// select the word.
  override func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
    recognizer === tap ? mark(at: tap.location(in: self)) != nil : super.gestureRecognizerShouldBegin(recognizer)
  }

  func gestureRecognizer(
    _ recognizer: UIGestureRecognizer, shouldBeRequiredToFailBy other: UIGestureRecognizer
  ) -> Bool {
    guard recognizer === tap, let other = other as? UITapGestureRecognizer else { return false }
    return other.numberOfTapsRequired == 1
  }
}

/// The line under one marked place, with a tint behind the words while its card is open.
private final class MarkLine: UIView {
  struct Place: Equatable {
    var frame: CGRect
    var baseline: CGFloat
  }

  private let tint = CAShapeLayer()
  private let line = CAShapeLayer()
  private let cover = UIView()
  private var places: [Place] = []
  private var kind = Correction.Kind.mistake
  private var isPicked = false

  init() {
    super.init(frame: .zero)
    layer.addSublayer(tint)
    layer.addSublayer(line)
    line.fillColor = nil
    line.lineCap = .round
    line.lineJoin = .round
    cover.backgroundColor = .black
    registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (view: Self, _) in view.color() }
  }

  required init?(coder: NSCoder) { nil }

  func isTouched(at point: CGPoint) -> Bool {
    places.contains { $0.frame.insetBy(dx: -8, dy: -6).contains(point) }
  }

  func show(_ places: [Place], kind: Correction.Kind, isPicked: Bool) {
    guard places != self.places || kind != self.kind || isPicked != self.isPicked else { return }
    (self.places, self.kind, self.isPicked) = (places, kind, isPicked)
    frame = places.dropFirst().reduce(places[0].frame) { $0.union($1.frame) }.insetBy(dx: -4, dy: -4)
    let stroke = CGMutablePath(), fill = CGMutablePath()
    for place in places {
      let box = place.frame.offsetBy(dx: -frame.minX, dy: -frame.minY)
      let y = box.minY + place.baseline + 4.5
      if kind == .mistake || kind == .spelling { Self.squiggle(stroke, from: box.minX, to: box.maxX, y: y) } else {
        stroke.move(to: CGPoint(x: box.minX + 1, y: y))
        stroke.addLine(to: CGPoint(x: box.maxX - 1, y: y))
      }
      let words = CGRect(x: box.minX - 2, y: box.minY, width: box.width + 4, height: place.baseline + 8)
      fill.addRoundedRect(in: words, cornerWidth: 4, cornerHeight: 4)
    }
    CATransaction.begin()
    CATransaction.setDisableActions(true)
    line.path = stroke
    tint.path = fill
    line.lineWidth = kind == .mistake || kind == .spelling ? 1.5 : 2
    tint.isHidden = !isPicked
    color()
    CATransaction.commit()
  }

  private func color() {
    line.strokeColor = UIColor(kind.tone.color).resolvedColor(with: traitCollection).cgColor
    tint.fillColor = UIColor(kind.tone.fill).resolvedColor(with: traitCollection).cgColor
  }

  private static func squiggle(_ path: CGMutablePath, from start: CGFloat, to end: CGFloat, y: CGFloat) {
    let step: CGFloat = 2.6, height: CGFloat = 1.4
    let end = max(end, start + step * 4)
    path.move(to: CGPoint(x: start, y: y + height))
    var (x, isUp) = (start + step, true)
    while x <= end {
      path.addLine(to: CGPoint(x: x, y: isUp ? y - height : y + height))
      (x, isUp) = (x + step, !isUp)
    }
  }

  /// Draws itself under the word, from its first letter on.
  func enter(after wait: Double, isReduced: Bool) {
    cover.frame = bounds
    if isReduced { alpha = 0 } else {
      cover.frame.size.width = 0
      mask = cover
    }
    UIView.animate(Motion.pick(Motion.sweep, reduce: isReduced).delay(wait)) {
      self.alpha = 1
      self.cover.frame = self.bounds
    } completion: {
      self.mask = nil
    }
  }

  func leave() {
    UIView.animate(Motion.exit) { self.alpha = 0 } completion: { self.removeFromSuperview() }
  }
}
