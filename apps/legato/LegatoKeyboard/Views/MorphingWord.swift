import SwiftUI
import UIKit

/// A word that changes as on the bar of the system keyboard: a letter that stays slides to its new place, an old one
/// fades, and the new ones come one after the other. Core Animation moves the letters, so no key waits for them.
struct MorphingWord: UIViewRepresentable {
  let text: String

  func makeUIView(context: Context) -> MorphingWordView { MorphingWordView() }
  func updateUIView(_ view: MorphingWordView, context: Context) { view.show(text) }
  func sizeThatFits(_ proposal: ProposedViewSize, uiView: MorphingWordView, context: Context) -> CGSize? {
    proposal.replacingUnspecifiedDimensions()
  }
}

final class MorphingWordView: UIView {
  private struct Letter {
    let sign: String
    let layer: StillLayer
  }
  /// Where the signs of a word stand, from its left end.
  private struct Line {
    var signs: [String] = []
    var places: [CGFloat] = []
    var width: CGFloat = 0
    var font = UIFont.systemFont(ofSize: 17)
  }

  /// The numbers of the system keyboard of iOS 27, from a film of it.
  private enum Pace {
    static let come = 0.16
    static let leave = 0.08
    static let slide = 0.2
    /// Between two letters. A long word has no more time than ``longest`` for all of them.
    static let step = 0.034
    static let longest = 0.2
    static let curve = CAMediaTimingFunction(controlPoints: 0.22, 1, 0.36, 1)
  }

  private var text = ""
  private var letters: [Letter] = []
  private var line = Line()
  private var pictures: [String: CGImage] = [:]
  /// Of the pictures.
  private var size: CGFloat = 0
  /// The bounds that the letters stand in. Nil: they are not those of ``text``.
  private var room: CGSize?
  private static let pad: CGFloat = 2

  override init(frame: CGRect) {
    super.init(frame: frame)
    isUserInteractionEnabled = false
    isAccessibilityElement = false
    let traits: [any UITraitDefinition.Type] = [UITraitUserInterfaceStyle.self, UITraitDisplayScale.self]
    registerForTraitChanges(traits) { (view: MorphingWordView, _: UITraitCollection) in
      view.pictures = [:]
      for letter in view.letters { letter.layer.contents = view.picture(letter.sign) }
    }
  }
  @available(*, unavailable) required init?(coder: NSCoder) { fatalError() }

  override func layoutSubviews() {
    super.layoutSubviews()
    // The first size, or a turn of the phone: nothing moves then.
    if room != bounds.size { build() }
  }

  func show(_ new: String) {
    guard new != text else { return }
    text = new
    guard room == bounds.size, bounds.width > 0, window != nil else {
      room = nil
      return setNeedsLayout()
    }
    let old = letters
    line = Self.line(new, in: bounds.width)
    // Letters of another size have nothing to slide to.
    guard new.isEmpty || size == line.font.pointSize else { return build() }
    let isStill = UIAccessibility.isReduceMotionEnabled
    let signs = line.signs
    let change = signs.difference(from: old.map(\.sign))
    let gone = Set(change.removals.map(\.place)), fresh = Set(change.insertions.map(\.place))
    var staying = old.indices.filter { !gone.contains($0) }.map { old[$0] }[...]
    letters = signs.enumerated().map { place, sign in
      fresh.contains(place) ? Letter(sign: sign, layer: makeLayer(sign)) : staying.removeFirst()
    }

    // The first letter that changes does not wait.
    let first = gone.union(fresh).min() ?? 0
    let count = max(signs.count, old.count) - first
    let step = isStill ? 0 : min(Pace.step, Pace.longest / Double(max(count, 1)))
    let now = layer.convertTime(CACurrentMediaTime(), from: nil)
    for place in gone { leave(old[place].layer, at: now + step * Double(place - first)) }
    for (place, letter) in letters.enumerated() {
      let end = point(of: place)
      if fresh.contains(place) {
        letter.layer.position = end
        // An old letter in this place goes first.
        let turn = Double(place - first) + (gone.contains(place) ? 1 : 0)
        come(letter.layer, at: now + step * turn, grows: !isStill)
      } else {
        slide(letter.layer, to: end, isStill: isStill)
      }
    }
  }

  // MARK: Motion

  private func come(_ part: CALayer, at time: CFTimeInterval, grows: Bool) {
    add("opacity", to: part, from: 0, for: Pace.come, at: time)
    if grows { add("transform.scale", to: part, from: 0.5, for: Pace.come, at: time) }
  }

  private func leave(_ part: CALayer, at time: CFTimeInterval) {
    CATransaction.begin()
    CATransaction.setCompletionBlock { part.removeFromSuperlayer() }
    let now = part.presentation()?.opacity ?? part.opacity
    part.opacity = 0
    add("opacity", to: part, from: now, for: Pace.leave, at: time)
    CATransaction.commit()
  }

  private func slide(_ part: CALayer, to end: CGPoint, isStill: Bool) {
    let start = part.presentation()?.position ?? part.position
    part.position = end
    guard start != end, !isStill else { return part.removeAnimation(forKey: "position") }
    add("position", to: part, from: NSValue(cgPoint: start), for: Pace.slide, at: nil)
  }

  private func add(_ path: String, to part: CALayer, from: Any, for duration: Double, at time: CFTimeInterval?) {
    let motion = CABasicAnimation(keyPath: path)
    motion.fromValue = from
    motion.duration = duration
    motion.timingFunction = Pace.curve
    if let time { motion.beginTime = time }
    motion.fillMode = .backwards
    part.add(motion, forKey: path)
  }

  // MARK: The letters

  private func build() {
    room = bounds.size
    line = Self.line(text, in: bounds.width)
    if size != line.font.pointSize { (size, pictures) = (line.font.pointSize, [:]) }
    layer.sublayers?.forEach { $0.removeFromSuperlayer() }
    letters = line.signs.map { Letter(sign: $0, layer: makeLayer($0)) }
    for (place, letter) in letters.enumerated() { letter.layer.position = point(of: place) }
  }

  private func makeLayer(_ sign: String) -> StillLayer {
    let part = StillLayer()
    // From the foot of the letter, so that it grows on the line.
    part.anchorPoint = CGPoint(x: 0.5, y: 0.8)
    part.contentsScale = scale
    if let picture = picture(sign) {
      part.contents = picture
      part.bounds.size = CGSize(width: CGFloat(picture.width) / scale, height: CGFloat(picture.height) / scale)
    }
    layer.addSublayer(part)
    return part
  }

  private var scale: CGFloat { max(1, traitCollection.displayScale) }

  /// Where the anchor of a letter is.
  private func point(of place: Int) -> CGPoint {
    let part = letters[place].layer
    let left = (bounds.width - line.width) / 2 + line.places[place] - Self.pad
    let top = (bounds.height - part.bounds.height) / 2
    let sharp = { [scale] (value: CGFloat) in (value * scale).rounded() / scale }
    return CGPoint(
      x: sharp(left) + part.bounds.width * part.anchorPoint.x, y: sharp(top) + part.bounds.height * part.anchorPoint.y)
  }

  private func picture(_ sign: String) -> CGImage? {
    if let old = pictures[sign] { return old }
    // A keyboard has little memory.
    if pictures.count > 40 { pictures = [:] }
    let color = UIColor.label.resolvedColor(with: traitCollection)
    let string = NSAttributedString(string: sign, attributes: [.font: line.font, .foregroundColor: color])
    let format = UIGraphicsImageRendererFormat()
    format.scale = scale
    let box = CGSize(width: ceil(string.size().width) + Self.pad * 2, height: ceil(line.font.lineHeight))
    let new = UIGraphicsImageRenderer(size: box, format: format)
      .image { _ in string.draw(at: CGPoint(x: Self.pad, y: 0)) }.cgImage
    pictures[sign] = new
    return new
  }

  /// A long word gets smaller letters, and then it loses its end.
  private static func line(_ text: String, in width: CGFloat) -> Line {
    guard !text.isEmpty else { return Line() }
    let full = line(text, size: 17)
    guard full.width > width, width > 0 else { return full }
    let small = line(text, size: 17 * max(0.7, width / full.width))
    guard small.width > width + 1 else { return small }
    var part = text
    while part.count > 1 {
      part.removeLast()
      let short = line(part + "…", size: small.font.pointSize)
      if short.width <= width { return short }
    }
    return small
  }

  private static func line(_ text: String, size: CGFloat) -> Line {
    let font = UIFont.systemFont(ofSize: size)
    let whole = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [.font: font]))
    let width = CTLineGetTypographicBounds(whole, nil, nil, nil)
    guard text.unicodeScalars.allSatisfy(standsAlone) else {
      return Line(signs: [text], places: [0], width: width, font: font)
    }
    var index = 0
    let places = text.map { sign in
      defer { index += sign.utf16.count }
      return CTLineGetOffsetForStringIndex(whole, index, nil)
    }
    return Line(signs: text.map(String.init), places: places, width: width, font: font)
  }

  /// Latin, Greek, Cyrillic and their marks. The letters of Arabic or Hindi change with the ones beside them.
  private static func standsAlone(_ scalar: Unicode.Scalar) -> Bool {
    scalar.value < 0x0590 || (0x1E00..<0x2E80).contains(scalar.value)
  }
}

extension CollectionDifference.Change {
  fileprivate var place: Int {
    switch self {
    case .insert(let offset, _, _), .remove(let offset, _, _): offset
    }
  }
}
