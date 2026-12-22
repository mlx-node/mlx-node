import Charts
import PortatoKit
import SwiftUI

/// Rows under a header. They fill the width, or scroll sideways when they need more. Numbers stand on the right. A tap
/// on a header sorts by it.
struct UiTable: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var sort: Sort?

  private struct Sort: Equatable {
    var column: Int
    var isUp: Bool
  }

  private struct Column {
    let label: String
    let isEnd: Bool
    let numbers: UiNumberStyle

    func text(_ cell: JSON) -> String { cell.double.map { UiNumbers.text($0, numbers) } ?? UiFormat.value(cell) }
  }

  private var columns: [Column] {
    (part.node.props["columns"]?.array ?? []).enumerated().map { index, column in
      let label = column.string ?? column.label.string ?? "", unit = column.unit.string ?? ""
      let values = part.kids.compactMap { $0.node.props["cells"]?[index].double }
      return Column(
        label: UiNumbers.head(label, unit), isEnd: column.align.string == "end",
        numbers: UiNumberStyle(values, unit: unit))
    }
  }

  private var rows: [UiPart] {
    let rows = part.kids.filter { $0.node.tag == "Row" }
    guard let sort else { return rows }
    return rows.sorted { a, b in
      let left = a.node.props["cells"]?[sort.column] ?? .null, right = b.node.props["cells"]?[sort.column] ?? .null
      if left.isNull != right.isNull { return right.isNull }
      let order: ComparisonResult =
        if let x = Self.key(left), let y = Self.key(right) {
          x == y ? .orderedSame : x < y ? .orderedAscending : .orderedDescending
        } else {
          UiFormat.value(left).localizedStandardCompare(UiFormat.value(right))
        }
      return sort.isUp ? order == .orderedAscending : order == .orderedDescending
    }
  }

  /// "$1,200" and "4%" sort by their number.
  private static func key(_ cell: JSON) -> Double? { cell.double ?? cell.string.flatMap(UiNumbers.number(in:)) }

  /// Above this count the rows are not laid out a second time to see if they fit.
  private static let fitted = 60

  var body: some View {
    let columns = columns, rows = rows
    Group {
      if rows.count <= Self.fitted {
        ViewThatFits(in: .horizontal) {
          grid(columns, rows)
          scrolling(columns, rows)
        }
      } else {
        scrolling(columns, rows)
      }
    }
    .animation(reduce ? nil : .default, value: sort)
  }

  private func scrolling(_ columns: [Column], _ rows: [UiPart]) -> some View {
    ScrollView(.horizontal) { grid(columns, rows) }
      .scrollIndicators(.hidden)
      .scrollClipDisabled()
  }

  /// Each column is as wide as its words. The free width goes to the gaps, which are columns of their own.
  private func grid(_ columns: [Column], _ rows: [UiPart]) -> some View {
    let sorts = part.node.props["sort"]?.bool != false
    let gap = Color.clear.frame(minWidth: 0, idealWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: 0)
    return Grid(alignment: .topLeading, horizontalSpacing: 10, verticalSpacing: 0) {
      GridRow {
        ForEach(Array(columns.enumerated()), id: \.offset) { index, column in
          if index > 0 { gap }
          header(column, index, sorts: sorts).fixedSize().gridColumnAlignment(column.isEnd ? .trailing : .leading)
        }
      }
      ForEach(rows) { row in
        Theme.border.frame(height: 1).gridCellUnsizedAxes(.horizontal)
        GridRow {
          let tone = Tone(ui: row.node.props["tone"])
          ForEach(Array(columns.enumerated()), id: \.offset) { index, column in
            if index > 0 { gap }
            CappedWidth(limit: 240) {
              Text(column.text(row.node.props["cells"]?[index] ?? .null))
                .font(.ui(.subheadline))
                .monospacedDigit()
                .foregroundStyle(tone == .neutral ? Theme.foreground : tone.ink)
                .multilineTextAlignment(column.isEnd ? .trailing : .leading)
            }
            .padding(.vertical, 9)
            .arrives(row.id, scope)
          }
        }
      }
    }
  }

  @ViewBuilder private func header(_ column: Column, _ index: Int, sorts: Bool) -> some View {
    let label = HStack(spacing: 4) {
      Text(column.label)
      if sort?.column == index {
        Image(systemName: sort?.isUp == true ? "chevron.up" : "chevron.down").font(.ui(.caption2, .medium))
      }
    }
    .font(.ui(.subheadline, .medium))
    .foregroundStyle(Theme.secondary)
    .padding(.vertical, 9)
    if sorts {
      Button {
        sort = sort?.column == index ? Sort(column: index, isUp: !(sort?.isUp ?? true)) : Sort(column: index, isUp: true)
      } label: {
        label.contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityHint("Sorts the rows")
    } else {
      label
    }
  }
}

/// Bars, lines or areas over labels, in the series colors. A tap shows the values of a label.
struct UiChart: View {
  let node: UiNode
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Environment(\.uiCardTitle) private var card
  /// The place of the picked label.
  @State private var picked: String?

  /// Two labels or two series can have the same name: the chart keeps them apart by place.
  private struct Point: Identifiable, Equatable {
    let id: String
    let place: String
    let label: String
    let line: String
    let series: String
    let value: Double
  }

  private var labels: [String] { (node.props["labels"]?.array ?? []).map(UiFormat.value) }
  private var names: [String] {
    (node.props["series"]?.array ?? []).prefix(8).enumerated().map { $1.name.string ?? "Series \($0 + 1)" }
  }

  private var points: [Point] {
    let labels = labels
    return (node.props["series"]?.array ?? []).prefix(8).enumerated().flatMap { index, series in
      let name = names[index]
      return series.values.array.prefix(labels.count).enumerated().compactMap { at, value in
        value.double.map {
          Point(id: "\(index) \(at)", place: "\(at)", label: labels[at], line: "\(index)", series: name, value: $0)
        }
      }
    }
  }

  /// The legend names two or more series; one series with no title is named by its name. A title that the card has
  /// already is not said again.
  private var title: String? {
    let series = node.props["series"]?.array ?? []
    let title = node.string("title") ?? (series.count == 1 ? series[0].name.string ?? "" : "")
    return title.isEmpty || title.lowercased() == card?.lowercased() ? nil : title
  }

  var body: some View {
    let points = points, names = names, labels = labels
    let kind = node.string("kind") ?? "bar", unit = node.string("unit") ?? ""
    let low = points.map(\.value).min() ?? 0, high = points.map(\.value).max() ?? 0
    let isStacked = node.flag("stacked") && low >= 0
    var style = UiNumberStyle(points.map(\.value), unit: unit)
    style.years = false
    let text = { (value: Double) in UiNumbers.withUnit(UiNumbers.text(value, style), unit) }
    return VStack(alignment: .leading, spacing: 8) {
      if let title {
        Text(title).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
          .padding(.bottom, unit.isEmpty ? 6 : 2)
      }
      if !unit.isEmpty {
        Text(unit).font(.ui(.caption)).foregroundStyle(Theme.secondary).accessibilityHidden(true)
      }
      Chart(points) { point in
        mark(point, kind: kind, isStacked: isStacked, isGrouped: names.count > 1)
          .opacity(kind == "bar" && picked != nil && point.place != picked ? 0.35 : 1)
          .accessibilityLabel(point.label)
          .accessibilityValue("\(point.series) \(text(point.value))")
        if let picked, point.place == picked, point.id.hasPrefix("0 ") {
          RuleMark(x: .value("Label", picked))
            .foregroundStyle(kind == "bar" ? .clear : Theme.borderStrong)
            .lineStyle(StrokeStyle(lineWidth: 1))
            .annotation(
              position: .top, spacing: 4, overflowResolution: .init(x: .fit(to: .chart), y: .disabled)
            ) { tip(points.filter { $0.place == picked }, text) }
        }
      }
      .chartForegroundStyleScale(
        domain: names.indices.map { "\($0)" }, range: names.indices.map { Theme.series[$0 % Theme.series.count] })
      .chartLegend(.hidden)
      // Not `chartXSelection`: it starts on a still finger, and that opens the menu of the answer.
      .chartOverlay { chart in
        GeometryReader { space in
          let label = { (x: CGFloat) in
            chart.plotFrame.flatMap { chart.value(atX: x - space[$0].minX, as: String.self) }
          }
          Color.clear
            .contentShape(.rect)
            .gesture(
              SidewaysPan(isOn: true, moved: { x in if let next = label(x) { picked = next } }, ended: { picked = nil })
            )
            .onTapGesture { point in
              let next = label(point.x)
              picked = next == picked ? nil : next
            }
        }
      }
      // Prices from 180 to 195 are a flat line on an axis that starts at 0.
      .chartYScale(domain: .automatic(includesZero: !(kind == "line" && low > high / 2)))
      .chartYAxis {
        AxisMarks(position: .leading, values: .automatic(desiredCount: 4)) { value in
          let number = value.as(Double.self) ?? 0
          AxisGridLine(stroke: StrokeStyle(lineWidth: 1))
            .foregroundStyle(number == 0 || low >= 0 && value.index == 0 ? Theme.border : Theme.borderSubtle)
          AxisValueLabel { Text(UiNumbers.tick(number)) }.font(.ui(.caption)).foregroundStyle(Theme.secondary)
        }
      }
      .chartXAxis {
        AxisMarks { value in
          AxisValueLabel {
            if let place = value.as(String.self).flatMap(Int.init), labels.indices.contains(place) {
              Text(labels[place])
            }
          }
          .font(.ui(.caption))
          .foregroundStyle(Theme.secondary)
        }
      }
      .frame(height: 180)
      .animation(Motion.pick(Motion.morph, reduce: reduce), value: points)
      .accessibilityLabel(title ?? card.flatMap { $0.isEmpty ? nil : $0 } ?? "Chart")
      if names.count > 1 {
        FlowLayout(spacing: 14) {
          ForEach(Array(names.enumerated()), id: \.offset) { index, name in
            HStack(spacing: 6) {
              RoundedRectangle(cornerRadius: 3, style: .continuous)
                .fill(Theme.series[index % Theme.series.count]).frame(width: 9, height: 9)
              Text(name)
            }
          }
        }
        .font(.ui(.caption))
        .foregroundStyle(Theme.secondary)
        .accessibilityHidden(true)
      }
    }
  }

  @ChartContentBuilder
  private func mark(_ point: Point, kind: String, isStacked: Bool, isGrouped: Bool) -> some ChartContent {
    if kind == "line" {
      LineMark(x: .value("Label", point.place), y: .value("Value", point.value))
        .foregroundStyle(by: .value("Series", point.line))
        .lineStyle(StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
        .symbol(.circle)
        .symbolSize(24)
    } else if kind == "area" {
      AreaMark(
        x: .value("Label", point.place), y: .value("Value", point.value), stacking: isStacked ? .standard : .unstacked
      )
      .foregroundStyle(by: .value("Series", point.line))
      .opacity(isStacked ? 0.85 : 0.35)
    } else if isStacked || !isGrouped {
      BarMark(x: .value("Label", point.place), y: .value("Value", point.value))
        .foregroundStyle(by: .value("Series", point.line))
        .clipShape(.rect(cornerRadius: 3, style: .continuous))
    } else {
      BarMark(x: .value("Label", point.place), y: .value("Value", point.value))
        .foregroundStyle(by: .value("Series", point.line))
        .position(by: .value("Series", point.line))
        .clipShape(.rect(cornerRadius: 3, style: .continuous))
    }
  }

  /// The values of the picked label, over the chart as the desktop's tooltip is.
  private func tip(_ points: [Point], _ text: @escaping (Double) -> String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(points.first?.label ?? "").font(.ui(.caption, .medium))
      ForEach(points) { point in
        HStack(spacing: 6) {
          RoundedRectangle(cornerRadius: 3, style: .continuous)
            .fill(Theme.series[(Int(point.line) ?? 0) % Theme.series.count]).frame(width: 9, height: 9)
          Text(point.series).foregroundStyle(Theme.secondary)
          Text(text(point.value)).monospacedDigit()
        }
      }
      .font(.ui(.caption))
    }
    .foregroundStyle(Theme.foreground)
    .padding(.horizontal, 10)
    .padding(.vertical, 6)
    .card(radius: Theme.wellRadius)
    .fixedSize()
    .accessibilityHidden(true)
  }
}

/// Before and after as word pieces that the host found: removed ones struck out in red, added ones in green.
struct UiDiff: View {
  let node: UiNode

  var body: some View {
    var text = AttributedString()
    var spoken: [String] = []
    for segment in node.props["segments"]?.array ?? [] {
      let words = segment.text.string ?? ""
      var piece = AttributedString(words)
      switch segment.op.string {
      case "add":
        piece.swiftUI.backgroundColor = Tone.success.fill
        piece.swiftUI.foregroundColor = Tone.success.ink
        spoken.append("added \(words)")
      case "del":
        piece.swiftUI.backgroundColor = Tone.danger.fill
        piece.swiftUI.foregroundColor = Tone.danger.ink
        piece.swiftUI.strikethroughStyle = .single
        spoken.append("removed \(words)")
      default: spoken.append(words)
      }
      text += piece
    }
    return Text(text)
      .font(.ui(.subheadline))
      .lineSpacing(4)
      .fixedSize(horizontal: false, vertical: true)
      .padding(12)
      .frame(maxWidth: .infinity, alignment: .leading)
      .well()
      .accessibilityLabel(spoken.joined(separator: ", "))
  }
}
