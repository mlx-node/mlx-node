import PortatoKit
import SwiftUI

/// Days under each other: the sky, the rain, and a bar from the low to the high on the scale all days share.
struct UiForecastView: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiCardTitle) private var card
  @ScaledMetric(relativeTo: .subheadline) private var icon: CGFloat = 18

  fileprivate struct Day: Identifiable {
    let id: String
    let label: String
    let sky: Sky?
    let low: Double?
    let high: Double?
    let rain: Double?

    init(_ node: UiNode) {
      id = node.id
      label = node.words("label")
      sky = node.string("sky").flatMap(Sky.init)
      (low, high, rain) = (node.number("low"), node.number("high"), node.number("rain"))
    }
  }

  fileprivate enum Sky: String {
    case sun, partly, cloud, fog, rain, storm, snow, wind

    var symbol: String {
      switch self {
      case .sun: "sun.max"
      case .partly: "cloud.sun"
      case .cloud: "cloud"
      case .fog: "cloud.fog"
      case .rain: "cloud.rain"
      case .storm: "cloud.bolt.rain"
      case .snow: "cloud.snow"
      case .wind: "wind"
      }
    }

    var words: String {
      switch self {
      case .sun: "Sunny"
      case .partly: "Partly cloudy"
      case .cloud: "Cloudy"
      case .fog: "Fog"
      case .rain: "Rain"
      case .storm: "Thunderstorm"
      case .snow: "Snow"
      case .wind: "Windy"
      }
    }
  }

  var body: some View {
    let days = part.kids.filter { $0.node.tag == "Day" }.map { Day($0.node) }
    let broken = part.kids.filter { $0.node.tag == "Broken" }
    let numbers = UiFigureNumbers(days.flatMap { [$0.low, $0.high].compactMap(\.self) }, unit: part.node.string("unit"))
    VStack(alignment: .leading, spacing: 8) {
      if !days.isEmpty {
        UiFigure(
          title: part.node.chartTitle(card: card), line: numbers.line,
          name: part.node.chartName(card: card, else: "Forecast")
        ) { rows(days, numbers) }
        .frame(idealWidth: UiPlotFrame.ideal, maxWidth: .infinity, alignment: .leading)
        .modifier(OwnCard(isOn: card == nil))
      }
      if !broken.isEmpty { UiKids(parts: broken, scope: scope) }
    }
  }

  private func rows(_ days: [Day], _ numbers: UiFigureNumbers) -> some View {
    let spans = UiForecast.spans(days.map { (low: $0.low, high: $0.high) })
    return DayRows {
      ForEach(Array(days.enumerated()), id: \.element.id) { index, day in
        Group {
          // The row itself: its line, and what VoiceOver reads.
          Color.clear
            .overlay(alignment: .bottom) { if index < days.count - 1 { Theme.borderSubtle.frame(height: 1) } }
            .accessibilityElement()
            .accessibilityLabel(spoken(day, numbers))
          Group {
            Text(day.label).foregroundStyle(Theme.foreground).fixedSize(horizontal: false, vertical: true)
            ZStack {
              if let sky = day.sky {
                Image(systemName: sky.symbol).foregroundStyle(Theme.secondary).frame(width: icon + 4)
              }
            }
            ZStack {
              if let rain = day.rain {
                HStack(spacing: 2) {
                  Image(systemName: "drop").foregroundStyle(Theme.tertiary)
                  Text("\(UiNumbers.text(rain))%").foregroundStyle(Theme.secondary)
                }
                .font(.ui(.caption))
                .fixedSize()
              }
            }
            value(day.low, numbers).foregroundStyle(Theme.secondary)
            ZStack { if let span = spans[index] { RangeTrack(span: span) } }
            value(day.high, numbers).foregroundStyle(Theme.foreground)
          }
          .accessibilityHidden(true)
        }
        .arrives(day.id, scope)
      }
    }
    .font(.ui(.subheadline))
    .monospacedDigit()
  }

  private func value(_ value: Double?, _ numbers: UiFigureNumbers) -> some View {
    ZStack { if let value { UiNumber(text: numbers.label(value), value: value).fixedSize() } }
  }

  private func spoken(_ day: Day, _ numbers: UiFigureNumbers) -> String {
    let ends = [day.low, day.high].compactMap { $0.map(numbers.full) }
    return [
      day.label, day.sky?.words, ends.isEmpty ? nil : ends.joined(separator: " to "),
      day.rain.map { "\(UiNumbers.text($0))% rain" },
    ].compactMap(\.self).joined(separator: ", ")
  }
}

/// For each day the row, then its label, sky, rain, low, bar and high. All days share the columns; one that is empty in
/// every day has no room. When the words leave no room for the bars, each day has two lines: the bar stands under the
/// label.
private struct DayRows: Layout {
  private static let cells = 7, gap: CGFloat = 12, least: CGFloat = 40, track: CGFloat = 8

  private struct Plan {
    var frames: [CGRect] = []
    var size = CGSize.zero
  }

  nonisolated private func plan(_ subviews: Subviews, _ proposed: CGFloat?) -> Plan {
    let cells = Self.cells, gap = Self.gap, count = subviews.count / cells
    let width = proposed.flatMap { $0.isFinite ? $0 : nil } ?? UiPlotFrame.ideal
    guard count > 0 else { return Plan() }
    func view(_ row: Int, _ cell: Int) -> LayoutSubview { subviews[row * cells + cell] }
    func widest(_ cell: Int) -> CGFloat {
      (0..<count).map { view($0, cell).sizeThatFits(.unspecified).width }.max() ?? 0
    }
    let sky = widest(2), rain = widest(3), low = widest(4), high = widest(6), label = widest(1)
    func taken(_ widths: CGFloat...) -> CGFloat { widths.filter { $0 > 0 }.reduce(0) { $0 + $1 + gap } }
    let named = min(label, width * 0.4)
    let isTall = width - named - taken(sky, rain, low, high) - gap < Self.least
    var plan = Plan(), y: CGFloat = 0
    for row in 0..<count {
      let isFirst = row == 0, isLast = row == count - 1
      let top: CGFloat = isFirst ? 0 : 8, bottom: CGFloat = isLast ? 0 : 8
      let room = isTall ? width - taken(sky, rain) : named
      let words = view(row, 1).sizeThatFits(ProposedViewSize(width: room, height: nil))
      let sizes = (0..<cells).map { cell in
        cell == 0 || cell == 1 || cell == 5 ? .zero : view(row, cell).sizeThatFits(.unspecified)
      }
      let ends = max(sizes[4].height, sizes[6].height)
      let first = max(words.height, sizes[2].height, sizes[3].height, isTall ? 0 : ends)
      let second = isTall ? max(ends, Self.track) : 0
      let inner = max(first + (second > 0 ? 4 + second : 0), isFirst || isLast ? 0 : 36 - top - bottom)
      let line = y + top + (isTall ? first / 2 : inner / 2), under = y + top + first + 4 + second / 2
      var frames = [CGRect](repeating: .zero, count: cells)
      func put(_ cell: Int, _ x: CGFloat, _ size: CGSize, _ middle: CGFloat) {
        frames[cell] = CGRect(x: x, y: middle - size.height / 2, width: size.width, height: size.height)
      }
      frames[0] = CGRect(x: 0, y: y, width: width, height: top + inner + bottom)
      put(1, 0, words, line)
      if isTall {
        put(3, width - sizes[3].width, sizes[3], line)
        put(2, width - taken(rain) - sky + (sky - sizes[2].width) / 2, sizes[2], line)
      } else {
        put(2, named + gap + (sky - sizes[2].width) / 2, sizes[2], line)
        put(3, named + taken(sky) + gap, sizes[3], line)
      }
      let start = isTall ? 0 : named + taken(sky, rain) + (low > 0 ? gap : 0), middle = isTall ? under : line
      put(4, start + low - sizes[4].width, sizes[4], middle)
      put(6, width - sizes[6].width, sizes[6], middle)
      let from = start + low + (isTall && low == 0 ? 0 : gap)
      put(5, from, CGSize(width: max(0, width - from - (high > 0 ? high + gap : 0)), height: Self.track), middle)
      plan.frames += frames
      y += top + inner + bottom
    }
    plan.size = CGSize(width: width, height: y)
    return plan
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    plan(subviews, proposal.width).size
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for (view, frame) in zip(subviews, plan(subviews, bounds.width).frames) {
      view.place(
        at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY), proposal: ProposedViewSize(frame.size))
    }
  }
}

/// A bar on the track of all days. It opens from its middle, and one value is a disc.
private struct RangeTrack: View {
  let span: UiForecast.Span
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isOpen = true

  var body: some View {
    let middle = (span.from + span.to) / 2, hue = Theme.series[0]
    let shape = RangeShape(from: isOpen ? span.from : middle, to: isOpen ? span.to : middle)
    Capsule().fill(Theme.muted)
      .strokeBorder(Theme.borderSubtle, lineWidth: 1)
      .overlay {
        shape.fill(hue.opacity(0.28)).overlay { shape.stroke(hue.opacity(0.65), lineWidth: 2).clipShape(shape) }
          .animation(reduce ? nil : Motion.smooth, value: span)
      }
      .firstDraw($isOpen, Motion.smooth)
      .accessibilityHidden(true)
  }
}

nonisolated private struct RangeShape: Shape {
  var from: Double
  var to: Double

  var animatableData: AnimatablePair<Double, Double> {
    get { AnimatablePair(from, to) }
    set { (from, to) = (newValue.first, newValue.second) }
  }

  func path(in rect: CGRect) -> Path {
    let room = rect.width - rect.height
    let box = CGRect(
      x: rect.minX + from * room, y: rect.minY, width: (to - from) * room + rect.height, height: rect.height)
    return Path(roundedRect: box, cornerRadius: rect.height / 2)
  }
}
