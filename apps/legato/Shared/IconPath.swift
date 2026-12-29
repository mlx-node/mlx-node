import SwiftUI

/// An icon as text: the paths of its lines, and those of its solid parts.
nonisolated struct IconArt: Sendable {
  var lines: [String] = []
  var solids: [String] = []
}

nonisolated extension Path {
  /// Reads a path of SVG with the absolute commands M, L, H, V, Q, C, A and Z, or a circle as `o x y r`. An arc is
  /// always a part of a circle. Nil: something else is in the text.
  init?(drawing text: String) {
    var reader = PathReader(text: Array(text.utf8))
    guard let path = reader.read() else { return nil }
    self = path
  }
}

private nonisolated struct PathReader {
  let text: [UInt8]
  private var place = 0
  private var path = Path()
  private var point = CGPoint.zero

  init(text: [UInt8]) { self.text = text }

  mutating func read() -> Path? {
    var command: UInt8?
    skipSpace()
    while place < text.count {
      if isLetter(text[place]) {
        command = text[place]
        place += 1
      } else if command == UInt8(ascii: "M") {
        // More places after the first one are lines.
        command = UInt8(ascii: "L")
      }
      guard let command, run(command) else { return nil }
      skipSpace()
    }
    return path.isEmpty ? nil : path
  }

  /// False: the command is not known, or a number is missing.
  private mutating func run(_ command: UInt8) -> Bool {
    switch command {
    case UInt8(ascii: "M"):
      guard let end = pair() else { return false }
      path.move(to: end)
      point = end
    case UInt8(ascii: "L"):
      guard let end = pair() else { return false }
      line(to: end)
    case UInt8(ascii: "H"):
      guard let x = number() else { return false }
      line(to: CGPoint(x: x, y: point.y))
    case UInt8(ascii: "V"):
      guard let y = number() else { return false }
      line(to: CGPoint(x: point.x, y: y))
    case UInt8(ascii: "Q"):
      guard let control = pair(), let end = pair() else { return false }
      path.addQuadCurve(to: end, control: control)
      point = end
    case UInt8(ascii: "C"):
      guard let first = pair(), let second = pair(), let end = pair() else { return false }
      path.addCurve(to: end, control1: first, control2: second)
      point = end
    case UInt8(ascii: "A"):
      guard let radius = number(), number() == radius, number() != nil, let isLarge = number(),
        let isForward = number(), let end = pair()
      else { return false }
      arc(to: end, radius: radius, isLarge: isLarge == 1, isForward: isForward == 1)
    case UInt8(ascii: "Z"): path.closeSubpath()
    case UInt8(ascii: "o"):
      guard let center = pair(), let radius = number() else { return false }
      path.addEllipse(
        in: CGRect(x: center.x - radius, y: center.y - radius, width: 2 * radius, height: 2 * radius))
    default: return false
    }
    return true
  }

  private mutating func line(to end: CGPoint) {
    path.addLine(to: end)
    point = end
  }

  private mutating func arc(to end: CGPoint, radius: CGFloat, isLarge: Bool, isForward: Bool) {
    let (dx, dy) = (end.x - point.x, end.y - point.y)
    let distance = hypot(dx, dy)
    guard distance > 0 else { return }
    // A circle that is too small for the way grows until it fits.
    let radius = max(radius, distance / 2)
    let height = (radius * radius - distance * distance / 4).squareRoot() * (isLarge == isForward ? -1 : 1)
    let center = CGPoint(
      x: (point.x + end.x) / 2 - height * dy / distance, y: (point.y + end.y) / 2 + height * dx / distance)
    let start = atan2(point.y - center.y, point.x - center.x)
    var turn = atan2(end.y - center.y, end.x - center.x) - start
    if isForward, turn <= 0 { turn += 2 * .pi }
    if !isForward, turn >= 0 { turn -= 2 * .pi }
    path.addRelativeArc(center: center, radius: radius, startAngle: .radians(start), delta: .radians(turn))
    point = end
  }

  private mutating func pair() -> CGPoint? {
    guard let x = number(), let y = number() else { return nil }
    return CGPoint(x: x, y: y)
  }

  private mutating func number() -> CGFloat? {
    skipSpace()
    let start = place
    if place < text.count, text[place] == UInt8(ascii: "-") { place += 1 }
    var hasPoint = false
    while place < text.count {
      if text[place] == UInt8(ascii: "."), !hasPoint {
        hasPoint = true
      } else if !(UInt8(ascii: "0")...UInt8(ascii: "9")).contains(text[place]) {
        break
      }
      place += 1
    }
    return Double(String(decoding: text[start..<place], as: UTF8.self)).map { CGFloat($0) }
  }

  private mutating func skipSpace() {
    while place < text.count, text[place] == UInt8(ascii: " ") || text[place] == UInt8(ascii: ",") { place += 1 }
  }

  private func isLetter(_ sign: UInt8) -> Bool {
    (UInt8(ascii: "A")...UInt8(ascii: "Z")).contains(sign) || (UInt8(ascii: "a")...UInt8(ascii: "z")).contains(sign)
  }
}
