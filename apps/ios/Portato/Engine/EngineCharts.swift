import Charts
import PortatoKit
import SwiftUI

/// The output speed of the last two minutes, and under it the lanes by phase on the same time axis.
struct EngineCharts: View {
  let history: EngineHistory
  @State private var picked: Double?
  @ScaledMetric(relativeTo: .caption) private var labelWidth: CGFloat = 28

  private var now: Date { history.points.last?.at ?? .now }
  private var pickedPoint: EngineHistory.Point? {
    picked.flatMap { x in history.points.min { abs(second($0.at) - x) < abs(second($1.at) - x) } }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      caption
      speed
      lanes.padding(.top, 8)
      FlowLayout(spacing: 14) {
        ForEach(Band.allCases, id: \.self) { band in
          HStack(spacing: 6) {
            RoundedRectangle(cornerRadius: 3, style: .continuous).fill(band.color).frame(width: 9, height: 9)
            Text(band.name)
          }
        }
      }
      .accessibilityHidden(true)
    }
    .font(.ui(.caption))
    .foregroundStyle(Theme.secondary)
    .dynamicTypeSize(...DynamicTypeSize.accessibility1)
  }

  private var caption: some View {
    Group {
      if let point = pickedPoint {
        Text("\(point.output.map(Formats.rate) ?? "—") tok/s, \(Int(-second(point.at).rounded())) s ago")
          .foregroundStyle(Theme.foreground)
      } else {
        Text("tok/s")
      }
    }
    .monospacedDigit()
  }

  private var speed: some View {
    let ticks = Ticks(max: history.points.compactMap(\.output).max() ?? 0)
    let drawn = history.points.filter { $0.output != nil }
    return Chart {
      ForEach(drawn) { point in
        AreaMark(
          x: .value("Second", second(point.at)), y: .value("Speed", point.output ?? 0), series: .value("Run", point.run))
          .foregroundStyle(Theme.accent.opacity(0.1))
        LineMark(
          x: .value("Second", second(point.at)), y: .value("Speed", point.output ?? 0), series: .value("Run", point.run))
          .foregroundStyle(Theme.accent)
          .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
      }
      if let point = pickedPoint ?? history.points.last, let output = point.output {
        if pickedPoint != nil {
          RuleMark(x: .value("Second", second(point.at))).foregroundStyle(Theme.borderStrong).lineStyle(StrokeStyle(lineWidth: 1))
        }
        PointMark(x: .value("Second", second(point.at)), y: .value("Speed", output))
          .symbol { Circle().fill(Theme.accent).stroke(Theme.surface, lineWidth: 2).frame(width: 10, height: 10) }
      }
    }
    .chartYScale(domain: 0...ticks.top)
    .chartYAxis { grid(ticks) }
    .chartXAxis(.hidden)
    .chartXScale(domain: -EngineHistory.window...0)
    .chartXSelection(value: $picked)
    .frame(height: 128)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Output rate of the last two minutes")
    .accessibilityValue(
      history.points.compactMap(\.output).max().map { "Up to \(Formats.rate($0)) tokens per second" } ?? "No output")
  }

  private var lanes: some View {
    let ticks = Ticks(max: history.steps.map(\.total).max() ?? 0, isWhole: true)
    return Chart {
      ForEach(Band.allCases, id: \.self) { band in
        ForEach(edges(band)) { edge in
          AreaMark(
            x: .value("Second", edge.x), yStart: .value("From", edge.low), yEnd: .value("To", edge.high),
            series: .value("Phase", edge.series)
          )
          .foregroundStyle(band.color)
        }
      }
    }
    .chartYScale(domain: 0...ticks.top)
    .chartYAxis { grid(ticks) }
    .chartXScale(domain: -EngineHistory.window...0)
    .chartXAxis {
      AxisMarks(values: [-120.0, -60, 0]) { value in
        let anchor: UnitPoint = value.index == 0 ? .topLeading : value.index == 2 ? .topTrailing : .top
        AxisValueLabel(anchor: anchor, collisionResolution: .disabled, horizontalSpacing: 0) {
          Text(["−2m", "−1m", "now"][value.index])
        }
      }
    }
    .frame(height: 76)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Lanes by phase of the last two minutes")
    .accessibilityValue("Up to \(Formats.rate(history.steps.map(\.total).max() ?? 0)) lanes")
  }

  /// The same label width on both charts puts their time axes on each other.
  private func grid(_ ticks: Ticks) -> some AxisContent {
    AxisMarks(position: .leading, values: ticks.values) { value in
      AxisGridLine(stroke: StrokeStyle(lineWidth: 1)).foregroundStyle(value.index == 0 ? Theme.border : Theme.borderSubtle)
      AxisValueLabel {
        Text(ticks.text(value.index)).monospacedDigit().frame(width: labelWidth, alignment: .trailing)
      }
    }
  }

  private func second(_ date: Date) -> Double { date.timeIntervalSince(now) }

  private struct Edge: Identifiable {
    let id: Int
    let x: Double
    let low: Double
    let high: Double
    let series: String
  }

  /// The outline of one band: two points for each step, so that a change of lanes is a vertical edge.
  private func edges(_ band: Band) -> [Edge] {
    var edges: [Edge] = []
    var run = 0
    for (index, step) in history.steps.enumerated() {
      if index > 0, history.steps[index - 1].to != step.from { run += 1 }
      let low = band.below(step), high = low + band.value(step)
      for (side, date) in [step.from, step.to].enumerated() {
        edges.append(
          Edge(
            id: index * 2 + side, x: max(-EngineHistory.window, second(date)), low: low, high: high,
            series: "\(band.name) \(run)"))
      }
    }
    return edges
  }
}

/// The phases from the bottom of the chart to its top.
private enum Band: CaseIterable {
  case decode, prefill, other, waiting

  var name: String {
    switch self {
    case .decode: "Decode"
    case .prefill: "Prefill"
    case .other: "Other"
    case .waiting: "Waiting"
    }
  }

  var color: Color {
    switch self {
    case .decode: Theme.decode
    case .prefill: Theme.prefill
    case .other: Theme.otherWork
    case .waiting: Theme.waiting
    }
  }

  func value(_ step: EngineHistory.Step) -> Double {
    switch self {
    case .decode: step.decode
    case .prefill: step.prefill
    case .other: step.other
    case .waiting: step.waiting
    }
  }

  func below(_ step: EngineHistory.Step) -> Double {
    Self.allCases.prefix { $0 != self }.reduce(0) { $0 + $1.value(step) }
  }
}

/// Round numbers from zero to a little over the highest value.
private struct Ticks {
  let values: [Double]
  var top: Double { values.last ?? 1 }

  init(max highest: Double, isWhole: Bool = false) {
    let rough = Swift.max(highest, isWhole ? 1 : 10) / 3
    let power = pow(10, floor(log10(rough)))
    let step = [1, 2, 2.5, 5, 10].map { $0 * power }.first { $0 >= rough - 1e-9 && (!isWhole || $0 == $0.rounded()) }
      ?? Swift.max(1, power * 10)
    let count = Int((Swift.max(highest, step) / step - 1e-9).rounded(.up))
    values = (0...Swift.max(1, count)).map { Double($0) * step }
  }

  func text(_ index: Int) -> String {
    let value = values[index]
    return value == value.rounded() ? Formats.count(Int(value)) : Formats.rate(value)
  }
}
