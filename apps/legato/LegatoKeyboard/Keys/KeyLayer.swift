import LegatoKeys
import UIKit

/// A layer that never animates by itself: a key must answer in the same frame.
nonisolated final class StillLayer: CALayer {
  override func action(forKey event: String) -> (any CAAction)? { nil }
}

/// One key.
final class KeyFace {
  let layer = StillLayer()
  private let glyph = StillLayer()

  init() {
    layer.cornerCurve = .continuous
    layer.addSublayer(glyph)
  }

  func show(_ image: CGImage?, scale: CGFloat) {
    let bounds = layer.bounds
    glyph.contents = image
    glyph.contentsScale = scale
    let size = image.map { CGSize(width: CGFloat($0.width) / scale, height: CGFloat($0.height) / scale) } ?? .zero
    glyph.frame = CGRect(
      x: ((bounds.width - size.width) / 2 * scale).rounded() / scale,
      y: ((bounds.height - size.height) / 2 * scale).rounded() / scale, width: size.width, height: size.height)
  }

  func fadeGlyph(_ isVisible: Bool, duration: TimeInterval) {
    let animation = CABasicAnimation(keyPath: "opacity")
    animation.fromValue = glyph.presentation()?.opacity ?? glyph.opacity
    animation.duration = duration
    glyph.opacity = isVisible ? 1 : 0
    glyph.add(animation, forKey: "fade")
  }
}

/// The picture above a pressed key: the letter alone, or the signs of a long press.
final class KeyPopup {
  let layer = StillLayer()
  private(set) var signs: [String] = []
  private(set) var picked = 0
  private let mark = StillLayer()
  private var cells: [StillLayer] = []

  init() {
    layer.cornerCurve = .continuous
    layer.cornerRadius = 16
    layer.shadowColor = UIColor.black.cgColor
    layer.shadowOpacity = 0.14
    layer.shadowRadius = 12
    layer.shadowOffset = CGSize(width: 0, height: 5)
    // Over the keys that change while it stands there.
    layer.zPosition = 1
    layer.addSublayer(mark)
    mark.cornerCurve = .continuous
    mark.cornerRadius = 9
  }

  private static let pad: CGFloat = 5
  /// Between the key and the popup.
  private static let gap: CGFloat = 3

  /// `key`: the face of the key. `top`: how far the popup can go up. `width`: of the keyboard.
  func show(
    _ signs: [String], above key: CGRect, top: CGFloat, width: CGFloat, isPick: Bool, image: (String) -> CGImage?,
    scale: CGFloat
  ) {
    let side = Self.pad
    let goesLeft = key.midX > width / 2
    // A long row gets narrow cells, because a row that moves away from the edge has another sign under the finger.
    let room = ((goesLeft ? key.midX : width - key.midX) - side - 4) / (CGFloat(signs.count) - 0.5)
    // The popup of a letter is as large as the one of the system. Over the first row it ends at the top of the
    // keyboard, because iOS shows nothing of a keyboard above that.
    let space = min(key.height * 1.54, key.minY - Self.gap - top) - side * 2
    let cell = isPick ? CGSize(width: min(room, max(38, min(48, key.width + 4))), height: 44)
      : CGSize(width: max(key.width + 8, min(58, key.width + 24)) - side * 2, height: space)
    let size = CGSize(width: cell.width * CGFloat(signs.count) + side * 2, height: cell.height + side * 2)
    // The sign of the key stands over the key, and the others go to the side with more room.
    let own = key.midX - cell.width / 2 - side
    let x = goesLeft ? own - cell.width * CGFloat(signs.count - 1) : own
    layer.frame = CGRect(
      x: min(max(4, x), max(4, width - size.width - 4)), y: max(top, key.minY - size.height - Self.gap),
      width: size.width, height: size.height)
    layer.shadowPath = UIBezierPath(roundedRect: layer.bounds, cornerRadius: layer.cornerRadius).cgPath
    for cell in cells { cell.removeFromSuperlayer() }
    let shown = goesLeft ? Array(signs.reversed()) : signs
    cells = shown.enumerated().map { index, sign in
      let part = StillLayer()
      let picture = image(sign)
      part.contents = picture
      part.contentsScale = scale
      let box = picture.map { CGSize(width: CGFloat($0.width) / scale, height: CGFloat($0.height) / scale) } ?? .zero
      part.frame = CGRect(
        x: side + cell.width * CGFloat(index) + (cell.width - box.width) / 2, y: side + (cell.height - box.height) / 2,
        width: box.width, height: box.height)
      layer.addSublayer(part)
      return part
    }
    self.signs = shown
    mark.isHidden = !isPick
    mark.frame = CGRect(x: 0, y: side, width: cell.width, height: cell.height)
    pick(goesLeft ? signs.count - 1 : 0)
  }

  func paint(_ traits: UITraitCollection) {
    layer.backgroundColor = KeyColors.popup.resolvedColor(with: traits).cgColor
    mark.backgroundColor = KeyColors.picked.resolvedColor(with: traits).cgColor
  }

  /// True: another sign than before.
  @discardableResult func pick(at x: CGFloat) -> Bool {
    let index = Int((x - layer.frame.minX - Self.pad) / mark.frame.width)
    return pick(min(max(0, index), signs.count - 1))
  }

  @discardableResult private func pick(_ index: Int) -> Bool {
    defer { picked = index }
    mark.frame.origin.x = Self.pad + mark.frame.width * CGFloat(index)
    return picked != index
  }

  var sign: String? { signs.indices.contains(picked) ? signs[picked] : nil }
}
