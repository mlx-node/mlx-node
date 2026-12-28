import SwiftUI

/// The sign of the app: two notes and the slur under them, as in a score. The app icon has the same shape
/// (`scripts/make-icon.swift`).
nonisolated struct Slur: Shape {
  func path(in rect: CGRect) -> Path {
    let unit = min(rect.width, rect.height) / 24
    let at = { (x: Double, y: Double) in CGPoint(x: rect.minX + x * unit, y: rect.minY + y * unit) }
    var path = Path()
    path.move(to: at(2.6, 12.6))
    path.addQuadCurve(to: at(21.4, 12.6), control: at(12, 25.4))
    path.addQuadCurve(to: at(2.6, 12.6), control: at(12, 20.2))
    path.closeSubpath()
    return path
  }
}

nonisolated struct Notes: Shape {
  func path(in rect: CGRect) -> Path {
    let unit = min(rect.width, rect.height) / 24
    var path = Path()
    for x in [7.0, 17.0] {
      path.addEllipse(
        in: CGRect(x: rect.minX + (x - 2.5) * unit, y: rect.minY + 4.6 * unit, width: 5 * unit, height: 5 * unit))
    }
    return path
  }
}

struct LegatoMark: View {
  var side: CGFloat = 24

  var body: some View {
    ZStack {
      Notes().fill()
      Slur().fill()
      Slur().stroke(style: StrokeStyle(lineWidth: side / 22, lineCap: .round, lineJoin: .round))
    }
    .frame(width: side, height: side)
    .accessibilityHidden(true)
  }
}
