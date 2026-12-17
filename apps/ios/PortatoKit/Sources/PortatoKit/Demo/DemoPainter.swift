import CoreGraphics
import Foundation

/// Paper hills that the app draws itself: the pictures of the demo and the art of the page that offers the download.
public enum DemoPainter {
  public enum Light: Int, CaseIterable, Sendable { case sunrise, night, sea, desert, forest }

  /// Sky above, sky below, the sun or the moon, then the hills from far to near.
  private static func colors(_ light: Light) -> [UInt32] {
    switch light {
    case .sunrise: [0xF6C28B, 0xF9E4C8, 0xFFF4DC, 0xE79A76, 0xC96F63, 0x8E4A5B, 0x55304A]
    case .night: [0x141B3C, 0x34437A, 0xF4EFD9, 0x2C3A6C, 0x222D57, 0x182043, 0x0E142D]
    case .sea: [0x9ED8E6, 0xE3F4EF, 0xFFF1C9, 0x63B5C4, 0x3C93AB, 0x236F8C, 0x144B66]
    case .desert: [0xF2A65A, 0xFAD9A6, 0xFFF0CC, 0xE08E45, 0xC5703A, 0x9C4F30, 0x6B3326]
    case .forest: [0xBCD7CF, 0xE8F1E6, 0xFFFBE8, 0x8FB8A2, 0x5E9480, 0x386C5C, 0x1E4A40]
    }
  }

  /// A JPEG with `side` pixels on its long side. Fewer pixels make the soft picture of an early step.
  public static func draw(_ light: Light, shape: Int, size: ImageSize, side: Int = 768) -> Data {
    let scale = Double(side) / Double(max(size.width, size.height, 1))
    let width = max(8, Int(Double(size.width) * scale)), height = max(8, Int(Double(size.height) * scale))
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
      let context = CGContext(
        data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0, space: space,
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { return Data() }
    let colors = colors(light).map { color($0, space) }
    let w = Double(width), h = Double(height), unit = min(w, h)
    if let sky = CGGradient(colorsSpace: space, colors: [colors[1], colors[0]] as CFArray, locations: [0, 1]) {
      context.drawLinearGradient(
        sky, start: CGPoint(x: 0, y: h * 0.3), end: CGPoint(x: 0, y: h), options: .drawsBeforeStartLocation)
    }
    let seed = Double(shape)
    let sun = CGPoint(x: w * (0.28 + 0.44 * fraction(seed * 0.618)), y: h * 0.7)
    for (ring, alpha) in [(0.24, 0.18), (0.18, 0.3), (0.12, 1.0)] {
      context.setFillColor(colors[2].copy(alpha: alpha) ?? colors[2])
      let radius = unit * ring
      context.fillEllipse(in: CGRect(x: sun.x - radius, y: sun.y - radius, width: radius * 2, height: radius * 2))
    }
    for hill in 0..<4 {
      let base = h * (0.52 - 0.125 * Double(hill)), rise = h * (0.07 + 0.012 * Double(hill))
      let turn = seed * 1.7 + Double(hill) * 2.3, waves = 1.1 + 0.35 * Double(hill)
      let path = CGMutablePath()
      path.move(to: .zero)
      for step in 0...96 {
        let x = Double(step) / 96
        let y = base + rise * (sin(x * .pi * 2 * waves + turn) + 0.45 * sin(x * .pi * 5.2 * waves + turn * 2))
        path.addLine(to: CGPoint(x: x * w, y: y))
      }
      path.addLine(to: CGPoint(x: w, y: 0))
      path.closeSubpath()
      context.setShadow(
        offset: CGSize(width: 0, height: unit * 0.012), blur: unit * 0.035, color: CGColor(gray: 0, alpha: 0.32))
      context.setFillColor(colors[3 + hill])
      context.addPath(path)
      context.fillPath()
    }
    return context.makeImage().flatMap { PreparedImage.encode($0, quality: 0.86) } ?? Data()
  }

  private static func fraction(_ value: Double) -> Double { value - value.rounded(.down) }

  private static func color(_ rgb: UInt32, _ space: CGColorSpace) -> CGColor {
    let parts = [rgb >> 16, rgb >> 8, rgb].map { CGFloat($0 & 0xFF) / 255 } + [1]
    return CGColor(colorSpace: space, components: parts) ?? CGColor(gray: 0.5, alpha: 1)
  }
}
