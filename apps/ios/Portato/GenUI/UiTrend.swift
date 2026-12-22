import PortatoKit
import SwiftUI

/// The small line of a `Stat`: the last values, with a dot at the last one.
struct StatTrend: View {
  let values: [Double]
  /// The dot takes the tone of the `Stat`.
  var tone = Tone.neutral
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isDrawn = true
  @State private var isEnded = true

  private static let inset: CGFloat = 3

  var body: some View {
    let heights = UiTrendLine.heights(values), end = heights.last ?? 0.5
    TrendShape(heights: UiVector(heights))
      .trim(from: 0, to: isDrawn ? 1 : 0)
      .stroke(Theme.tertiary, style: StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))
      .overlay {
        GeometryReader { proxy in
          Circle().fill(tone == .neutral ? Theme.accent : tone.color)
            .frame(width: 5, height: 5)
            .scaleEffect(isEnded ? 1 : 0.5)
            .opacity(isEnded ? 1 : 0)
            .position(x: proxy.size.width, y: proxy.size.height * (1 - end))
        }
      }
      .padding(Self.inset)
      .frame(height: 24)
      .animation(reduce ? nil : Motion.smooth, value: values)
      .firstDraw($isDrawn, Motion.trace)
      .firstDraw($isEnded, Motion.press.delay(0.48))
  }
}

/// A curve through heights in even steps, over the whole width.
nonisolated private struct TrendShape: Shape {
  var heights: UiVector

  var animatableData: UiVector {
    get { heights }
    set { heights = newValue }
  }

  func path(in rect: CGRect) -> Path {
    let last = CGFloat(max(1, heights.values.count - 1))
    return Path { path in
      path.addLines(
        heights.values.enumerated().map { index, height in
          CGPoint(x: rect.minX + rect.width * CGFloat(index) / last, y: rect.maxY - rect.height * height)
        })
    }
  }
}

/// The words of a `Stat` with its trend: from 200 points at the end of the line of the value, else on a line of its own.
/// The width decides, not the value, so a new value never moves the line.
nonisolated struct StatTrendPlace: Layout {
  static let gap: CGFloat = 12
  private static let beside: CGFloat = 200
  private static let box = CGSize(width: 64, height: 24)

  private func isBeside(_ width: CGFloat) -> Bool { width >= Self.beside }

  private func words(_ width: CGFloat) -> ProposedViewSize {
    ProposedViewSize(width: isBeside(width) ? width - Self.box.width - Self.gap : width, height: nil)
  }

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    guard subviews.count == 2 else { return .zero }
    let ideal = max(140, subviews[0].sizeThatFits(.unspecified).width)
    let width = proposal.width.map { $0.isFinite ? $0 : ideal } ?? ideal
    let height = subviews[0].sizeThatFits(words(width)).height
    return CGSize(width: width, height: isBeside(width) ? height : height + 8 + Self.box.height)
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    guard subviews.count == 2 else { return }
    let words = words(bounds.width), size = subviews[0].dimensions(in: words)
    subviews[0].place(at: bounds.origin, proposal: words)
    if isBeside(bounds.width) {
      subviews[1].place(
        at: CGPoint(x: bounds.maxX, y: bounds.minY + size[VerticalAlignment.digits]), anchor: .trailing,
        proposal: ProposedViewSize(Self.box))
    } else {
      subviews[1].place(
        at: CGPoint(x: bounds.minX, y: bounds.minY + size.height + 8),
        proposal: ProposedViewSize(width: bounds.width, height: Self.box.height))
    }
  }
}

nonisolated extension VerticalAlignment {
  private enum Digits: AlignmentID {
    static func defaultValue(in context: ViewDimensions) -> CGFloat { context[VerticalAlignment.center] }
  }
  /// The middle of the digits of the value.
  static let digits = VerticalAlignment(Digits.self)
}
