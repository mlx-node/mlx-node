import PortatoKit
import SwiftUI

/// The labels of a chart and the series over them, each with one value for each label.
struct UiSeries {
  let labels: [String]
  let series: [(name: String, values: [Double?])]

  init(_ node: UiNode) {
    let labels = (node.props["labels"]?.array ?? []).map(UiFormat.value)
    self.labels = labels
    series = (node.props["series"]?.array ?? []).enumerated().map { index, one in
      let values = one.values.array
      let name = UiFormat.value(one.name)
      return (
        name.isEmpty ? "Series \(index + 1)" : name,
        labels.indices.map { values.indices.contains($0) ? values[$0].double : nil }
      )
    }
  }
}

extension UiNode {
  /// The title of a chart. One series with no title is named by its name; two or more are named by the legend. A title
  /// that the card has already is not said again.
  func chartTitle(card: String?) -> String? {
    let title = ownTitle
    return title.isEmpty || title.lowercased() == card?.lowercased() ? nil : title
  }

  /// What VoiceOver calls a chart.
  func chartName(card: String?, else name: String) -> String {
    let title = ownTitle
    return title.isEmpty ? card.flatMap { $0.isEmpty ? nil : $0 } ?? name : title
  }

  private var ownTitle: String {
    let series = props["series"]?.array ?? []
    return string("title") ?? (series.count == 1 ? series[0].name.string ?? "" : "")
  }
}

/// The frame of a chart with no axes: the title, the line with the unit or the scale, the plot.
struct UiFigure<Plot: View>: View {
  let title: String?
  let line: String?
  let name: String
  @ViewBuilder let plot: Plot

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let title {
        Text(title).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
          .padding(.bottom, line == nil ? 6 : 2)
      }
      if let line { Text(line).font(.ui(.caption)).foregroundStyle(Theme.secondary).accessibilityHidden(true) }
      plot
    }
    .accessibilityElement(children: .contain)
    .accessibilityLabel(name)
  }
}

/// The square of a series.
struct UiKey: View {
  let color: Color

  var body: some View { RoundedRectangle(cornerRadius: 3, style: .continuous).fill(color).frame(width: 9, height: 9) }
}

extension View {
  /// The raised card of the values under the finger.
  func uiTip() -> some View {
    foregroundStyle(Theme.foreground)
      .padding(.horizontal, 10)
      .padding(.vertical, 6)
      .card(radius: Theme.wellRadius)
      .accessibilityHidden(true)
      .allowsHitTesting(false)
  }

  /// Tells a part to draw itself when it came while the answer streams. A part that was there stands still.
  func firstDraw(_ isDrawn: Binding<Bool>, _ animation: Animation) -> some View {
    modifier(FirstDraw(isDrawn: isDrawn, animation: animation))
  }
}

extension EnvironmentValues {
  /// For a part that came while the answer streams: when it enters, in seconds. Nil for one that was there.
  @Entry var uiArrival: Double?
}

private struct FirstDraw: ViewModifier {
  @Binding var isDrawn: Bool
  let animation: Animation
  @Environment(\.uiArrival) private var arrival
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isSeen = false

  func body(content: Content) -> some View {
    content.onAppear {
      guard !isSeen else { return }
      isSeen = true
      guard let arrival, !reduce else { return }
      isDrawn = false
      withAnimation(animation.delay(arrival)) { isDrawn = true }
    }
  }
}

/// Numbers that move together: the parts of a bar, the points of a shape. One that is not there is 0.
nonisolated struct UiVector: VectorArithmetic {
  var values: [Double]

  init(_ values: [Double]) { self.values = values }

  subscript(index: Int) -> Double { values.indices.contains(index) ? values[index] : 0 }

  static let zero = UiVector([])
  static func + (a: UiVector, b: UiVector) -> UiVector { each(a, b, +) }
  static func - (a: UiVector, b: UiVector) -> UiVector { each(a, b, -) }
  private static func each(_ a: UiVector, _ b: UiVector, _ take: (Double, Double) -> Double) -> UiVector {
    UiVector((0..<max(a.values.count, b.values.count)).map { take(a[$0], b[$0]) })
  }

  mutating func scale(by rhs: Double) { values = values.map { $0 * rhs } }
  var magnitudeSquared: Double { values.reduce(0) { $0 + $1 * $1 } }
}

/// Gives a plot its height before it draws: the height follows from the width.
nonisolated struct UiPlotFrame: Layout {
  /// Side by side with another part, a plot asks for this much.
  static let ideal: CGFloat = 280
  let height: @Sendable (CGFloat) -> CGFloat

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let width = proposal.width ?? Self.ideal
    return CGSize(width: width, height: height(width.isFinite ? width : Self.ideal))
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews { view.place(at: bounds.origin, proposal: ProposedViewSize(bounds.size)) }
  }
}

/// Puts a tip where `place` says for its size, inside the plot. It jumps from mark to mark.
nonisolated struct UiTipPlace: Layout {
  let place: @Sendable (_ tip: CGSize) -> CGPoint

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    proposal.replacingUnspecifiedDimensions()
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews {
      let limit = ProposedViewSize(width: min(240, bounds.width), height: nil)
      let size = view.sizeThatFits(limit), point = place(size)
      view.place(
        at: CGPoint(
          x: bounds.minX + Self.inside(point.x, size.width, bounds.width),
          y: bounds.minY + Self.inside(point.y, size.height, bounds.height)),
        proposal: limit)
    }
  }

  /// `at` moved so that a box of `size` stays from 0 to `room`.
  static func inside(_ at: CGFloat, _ size: CGFloat, _ room: CGFloat) -> CGFloat { max(0, min(at, room - size)) }
}
