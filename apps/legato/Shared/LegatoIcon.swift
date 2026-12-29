import SwiftUI

/// An icon of Legato, by the name of the SF Symbol that it stands for. A name without a drawing shows that symbol.
struct LegatoIcon: View {
  /// When the lines draw themselves.
  enum Drawing { case never, onChange, onAppear }

  let name: String
  let drawing: Drawing
  @ScaledMetric private var side: CGFloat
  /// Half the height of a capital letter, for a row that stands on the line of its text.
  @ScaledMetric(relativeTo: .body) private var middle = Theme.bodyCap / 2
  @State private var isShown = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  init(_ name: String, size: CGFloat = 16, draws drawing: Drawing = .never) {
    self.name = name
    self.drawing = drawing
    _side = ScaledMetric(wrappedValue: size, relativeTo: .body)
  }

  var body: some View {
    let middle = middle
    Group {
      if let icon = IconDrawing.named(name) {
        if drawing == .never || reduce { IconBody(icon: icon, side: side) } else { drawn(icon) }
      } else {
        Image(systemName: name).font(.system(size: side * 0.84, weight: .medium))
      }
    }
    .frame(width: side, height: side)
    .flipsForRightToLeftLayoutDirection(IconDrawing.mirrored.contains(name))
    .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + middle }
    .accessibilityHidden(true)
  }

  private func drawn(_ icon: IconDrawing) -> some View {
    KeyframeAnimator(initialValue: drawing == .onAppear ? 0 : 1, trigger: Trigger(name: name, isShown: isShown)) {
      IconBody(icon: icon, side: side, drawn: $0)
    } keyframes: { _ in
      MoveKeyframe(0)
      LinearKeyframe(1, duration: Motion.drawTime, timingCurve: Motion.drawCurve)
    }
    .onAppear { if drawing == .onAppear { isShown = true } }
  }

  private struct Trigger: Equatable {
    var name: String
    var isShown: Bool
  }
}

/// The paths of an icon on their grid of 24.
nonisolated struct IconDrawing: Sendable {
  static let grid: CGFloat = 24
  static let line = StrokeStyle(lineWidth: 1.75, lineCap: .round, lineJoin: .round)
  /// A solid part gets a small line too, so its corners are as round as the ends of the lines.
  static let edge = StrokeStyle(lineWidth: 0.9, lineCap: .round, lineJoin: .round)

  /// They point along the text, or stand for lines of it.
  static let mirrored: Set = [
    "chevron.forward", "chevron.backward", "arrow.forward", "arrow.up.forward", "arrow.turn.down.right",
    "arrow.uturn.backward", "text.alignleft", "text.justify.leading", "text.quote", "list.bullet", "list.number",
    "checklist",
  ]

  let lines: [Path]
  let solids: [Path]

  init(_ art: IconArt) {
    lines = art.lines.compactMap(Path.init(drawing:))
    solids = art.solids.compactMap(Path.init(drawing:))
  }

  @MainActor private static var known: [String: IconDrawing] = [:]

  /// Nil: Legato has no drawing for it.
  @MainActor static func named(_ name: String) -> IconDrawing? {
    let name = IconTable.same[name] ?? name
    if let icon = known[name] { return icon }
    guard let art = IconTable.own[name] ?? IconTable.lucide[name] else { return nil }
    let icon = IconDrawing(art)
    known[name] = icon
    return icon
  }
}

/// `drawn`: how much of the lines is there, from 0 to 1.
private struct IconBody: View {
  let icon: IconDrawing
  let side: CGFloat
  var drawn = 1.0

  var body: some View {
    let unit = side / IconDrawing.grid
    ZStack {
      IconLines(paths: icon.lines, unit: unit, drawn: drawn).stroke(style: IconDrawing.line.scaled(unit))
      IconSolids(paths: icon.solids, unit: unit, scale: 0.6 + 0.4 * drawn).fill()
        .stroke(.foreground, style: IconDrawing.edge.scaled(unit))
        .opacity(min(1, drawn * 2))
    }
  }
}

nonisolated extension StrokeStyle {
  fileprivate func scaled(_ unit: CGFloat) -> StrokeStyle {
    StrokeStyle(lineWidth: lineWidth * unit, lineCap: lineCap, lineJoin: lineJoin)
  }
}

private nonisolated struct IconLines: Shape {
  let paths: [Path]
  let unit: CGFloat
  let drawn: Double
  /// Only the names in ``IconDrawing/mirrored`` turn around from right to left.
  let layoutDirectionBehavior = LayoutDirectionBehavior.fixed

  func path(in rect: CGRect) -> Path {
    var all = Path()
    for path in paths { all.addPath(drawn < 1 ? path.trimmedPath(from: 0, to: drawn) : path) }
    return all.applying(CGAffineTransform(scaleX: unit, y: unit))
  }
}

private nonisolated struct IconSolids: Shape {
  let paths: [Path]
  let unit: CGFloat
  /// Each part grows around its own middle.
  let scale: CGFloat
  let layoutDirectionBehavior = LayoutDirectionBehavior.fixed

  func path(in rect: CGRect) -> Path {
    var all = Path()
    for path in paths {
      let box = path.boundingRect
      all.addPath(
        path,
        transform: CGAffineTransform(translationX: box.midX, y: box.midY).scaledBy(x: scale, y: scale)
          .translatedBy(x: -box.midX, y: -box.midY))
    }
    return all.applying(CGAffineTransform(scaleX: unit, y: unit))
  }
}

#if os(macOS)
  extension NSImage {
    /// An icon for a menu of the system. Nil: it takes the color of the words beside it.
    static func legato(_ name: String, size side: CGFloat = 16, color: NSColor? = nil) -> NSImage {
      guard let icon = IconDrawing.named(name) else { return symbol(name, color) }
      let image = NSImage(size: NSSize(width: side, height: side), flipped: true) { area in
        guard let context = NSGraphicsContext.current?.cgContext else { return false }
        let unit = area.width / IconDrawing.grid
        context.scaleBy(x: unit, y: unit)
        context.setLineCap(.round)
        context.setLineJoin(.round)
        (color ?? .black).set()
        for path in icon.solids {
          context.setLineWidth(IconDrawing.edge.lineWidth)
          context.addPath(path.cgPath)
          context.drawPath(using: .fillStroke)
        }
        context.setLineWidth(IconDrawing.line.lineWidth)
        for path in icon.lines {
          context.addPath(path.cgPath)
          context.strokePath()
        }
        return true
      }
      image.isTemplate = color == nil
      return image
    }

    private static func symbol(_ name: String, _ color: NSColor?) -> NSImage {
      let image =
        NSImage(systemSymbolName: name, accessibilityDescription: nil)
        ?? NSImage(systemSymbolName: "sparkles", accessibilityDescription: nil) ?? NSImage()
      guard let color, let colored = image.withSymbolConfiguration(.init(paletteColors: [color])) else { return image }
      colored.isTemplate = false
      return colored
    }
  }
#endif
