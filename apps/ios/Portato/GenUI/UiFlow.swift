import PortatoKit
import SwiftUI

/// Where an amount goes: names in columns, ribbons between them as thick as their value. A tap on a name or a ribbon
/// pours its share through the whole way. A plot that needs more room than the card scrolls sideways.
struct UiFlow: View {
  let node: UiNode
  @Environment(\.uiCardTitle) private var card
  @Environment(\.dynamicTypeSize) private var typeSize

  var body: some View {
    let layout = UiFlowLayout(node)
    if !layout.links.isEmpty {
      let numbers = UiFigureNumbers(layout.links.map(\.value), unit: node.string("unit"))
      let plan = FlowPlan(layout: layout, texts: layout.values.map(numbers.label), ruler: TextRuler(typeSize: typeSize))
      UiFigure(title: node.chartTitle(card: card), line: numbers.line, name: node.chartName(card: card, else: "Flow")) {
        GeometryReader { FlowPlot(plan: plan, numbers: numbers, room: $0.size.width) }
          .frame(height: plan.height)
          .frame(idealWidth: UiPlotFrame.ideal)
      }
    }
  }
}

/// The sizes of the labels and the places that follow from them. The width of the card is not in it.
private struct FlowPlan: Equatable {
  let layout: UiFlowLayout
  let texts: [String]
  let labels: [CGSize]
  let height: CGFloat
  let bars: [UiFlowLayout.Bar]
  let ribbons: [UiFlowLayout.Ribbon]
  /// The hue of a name of the first column, up to the eighth.
  let hues: [Color?]

  init(layout: UiFlowLayout, texts: [String], ruler: TextRuler) {
    self.layout = layout
    self.texts = texts
    let isDense = layout.isDense
    labels = layout.names.indices.map { index in
      let name = ruler.size(layout.names[index].text, .caption, width: 120)
      let value = ruler.size(texts[index], isDense ? .caption : .footnote, .medium)
      return isDense
        ? CGSize(width: name.width + 6 + value.width, height: max(name.height, value.height))
        : CGSize(width: max(name.width, value.width), height: name.height + value.height)
    }
    let heights = labels.map { Double($0.height) }
    height = layout.height(labelHeights: heights)
    let (scale, slots) = layout.slots(labelHeights: heights, height: height)
    (bars, ribbons) = layout.marks(slots, scale: scale)
    let first = layout.columns.first ?? []
    hues = layout.names.indices.map { index in
      first.firstIndex(of: index).flatMap { $0 < Theme.series.count ? Theme.series[$0] : nil }
    }
  }

  func hue(_ pick: UiFlowLayout.Pick) -> Color {
    switch pick {
    case .name(let index): hues[index] ?? Theme.accent
    case .link(let index): hues[layout.links[index].from] ?? Theme.accent
    }
  }
}

private struct FlowPlot: View {
  let plan: FlowPlan
  let numbers: UiFigureNumbers
  /// The width of the card.
  let room: CGFloat
  @Environment(\.accessibilityReduceMotion) private var reduce
  /// The id of the picked name or link: the places change when a name comes or goes.
  @State private var picked: String?
  /// The trace drains in the color it came in.
  @State private var glow = Theme.accent
  @State private var isDrawn = true
  @State private var scrolled: CGFloat = 0
  @State private var leavers = FlowLeavers()

  private var layout: UiFlowLayout { plan.layout }

  private var pick: UiFlowLayout.Pick? {
    guard let picked else { return nil }
    if let name = layout.names.firstIndex(where: { $0.id == picked }) { return .name(name) }
    return layout.links.firstIndex { $0.id == picked }.map { .link($0) }
  }

  var body: some View {
    let across = layout.across(labelWidths: plan.labels.map { Double($0.width) }, width: room)
    let starts = layout.names.map { across.starts[$0.column] }
    let pick = pick, lit = layout.trace(pick)
    let ribbons = layout.links.indices.map { index in
      FlowMark(
        id: layout.links[index].id, place: shape(index, starts), hue: plan.hues[layout.links[index].from],
        lit: lit.links[index])
    }
    let bars = layout.names.indices.map { index in
      FlowMark(
        id: layout.names[index].id, place: FlowPlace(bar: plan.bars[index], x: starts[index]), hue: plan.hues[index],
        lit: lit.names[index])
    }
    leavers.see(plan, bars, ribbons)
    return ScrollView(.horizontal) {
      ZStack(alignment: .topLeading) {
        ForEach(leavers.ribbons + ribbons) { mark in
          FlowRibbon(
            mark: mark, isOpen: isDrawn && !mark.isLeft, isNew: leavers.isNew(mark.id),
            color: pick == nil
              ? mark.hue?.opacity(0.22) ?? Theme.foreground.opacity(0.09)
              : mark.hue?.opacity(0.07) ?? Theme.foreground.opacity(0.05),
            glow: glow.opacity(0.34))
        }
        ForEach(leavers.bars + bars) { mark in
          FlowBar(
            mark: mark, isOpen: isDrawn && !mark.isLeft, isNew: leavers.isNew(mark.id),
            color: pick == nil
              ? mark.hue ?? Theme.foreground.opacity(0.72)
              : mark.hue?.opacity(0.4) ?? Theme.foreground.opacity(0.28),
            glow: glow)
        }
        ForEach(Array(layout.names.enumerated()), id: \.element.id) { index, name in
          label(index, isLit: lit.names[index] > 0)
            .offset(x: labelX(starts[index]), y: labelY(index))
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(name.text)
            .accessibilityValue(spoken(index))
            .accessibilitySortPriority(-Double(name.column) * 1e5 - plan.bars[index].top)
            .transition(.opacity)
        }
        if let pick {
          UiTipPlace(place: tipPlace(pick, starts)) { tip(pick).uiTip() }
            .frame(width: room)
            .offset(x: min(max(0, scrolled), max(0, across.width - room)))
            .transition(.opacity)
        }
      }
      .frame(width: across.width, height: plan.height, alignment: .topLeading)
      .animation(reduce ? nil : Motion.smooth, value: plan)
      .motion(Motion.fast, value: pick == nil)
      .accessibilityElement(children: .contain)
      .contentShape(.rect)
      .onTapGesture { point in
        let next = mark(at: point, starts)
        let id = next.map { mark in
          switch mark {
          case .name(let index): layout.names[index].id
          case .link(let index): layout.links[index].id
          }
        }
        if let next { glow = plan.hue(next) }
        picked = id == picked ? nil : id
      }
    }
    .scrollIndicators(.hidden)
    .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
    .scrollClipDisabled()
    // The tip stands in the part that is on the screen, so it follows a scroll only when one is picked.
    .onScrollGeometryChange(for: CGFloat.self) { picked == nil ? $0.contentOffset.x : scrolled } action: { scrolled = $1 }
    .firstDraw($isDrawn, Motion.smooth)
  }

  // MARK: Places

  private func shape(_ index: Int, _ starts: [Double]) -> RibbonShape {
    let link = layout.links[index], ribbon = plan.ribbons[index]
    return RibbonShape(
      start: starts[link.from] + UiFlowLayout.bar, end: starts[link.to], from: ribbon.from, to: ribbon.to,
      height: ribbon.height)
  }

  private func labelX(_ start: Double) -> CGFloat { start + UiFlowLayout.bar + UiFlowLayout.labelGap }

  private func labelY(_ index: Int) -> CGFloat {
    plan.bars[index].top + plan.bars[index].height / 2 - plan.labels[index].height / 2
  }

  /// The bar, label or ribbon under the finger, else the nearest bar within 22 points.
  private func mark(at point: CGPoint, _ starts: [Double]) -> UiFlowLayout.Pick? {
    let bars = layout.names.indices.map { index in
      CGRect(x: starts[index], y: plan.bars[index].top, width: UiFlowLayout.bar, height: plan.bars[index].height)
    }
    if let name = bars.indices.first(where: { index in
      bars[index].contains(point)
        || CGRect(origin: CGPoint(x: labelX(starts[index]), y: labelY(index)), size: plan.labels[index]).contains(point)
    }) {
      return .name(name)
    }
    if let link = layout.links.indices.last(where: { shape($0, starts).path(in: .zero).contains(point) }) {
      return .link(link)
    }
    let away = bars.map { hypot(max($0.minX - point.x, point.x - $0.maxX, 0), max($0.minY - point.y, point.y - $0.maxY, 0)) }
    return away.indices.min { away[$0] < away[$1] }.flatMap { away[$0] <= 22 ? .name($0) : nil }
  }

  // MARK: Words

  @ViewBuilder private func label(_ index: Int, isLit: Bool) -> some View {
    let isDense = layout.isDense, size = plan.labels[index]
    let name = Text(layout.names[index].text)
      .font(.ui(.caption))
      .foregroundStyle(isLit ? Theme.foreground : Theme.secondary)
      .motion(Motion.fast, value: isLit)
      .frame(maxWidth: 120, alignment: .leading)
      .fixedSize(horizontal: isDense && size.width < 120, vertical: true)
    let value = UiNumber(text: plan.texts[index], value: layout.values[index])
      .font(.ui(isDense ? .caption : .footnote, .medium))
      .foregroundStyle(Theme.foreground)
      .fixedSize()
      // With Reduce Motion the old digits else fade out at their old place, over other names.
      .geometryGroup()
    Group {
      if isDense {
        HStack(alignment: .center, spacing: 6) {
          name
          value
        }
      } else {
        VStack(alignment: .leading, spacing: 0) {
          name
          value
        }
      }
    }
    .frame(width: size.width, height: size.height, alignment: .leading)
  }

  private func ofAll(_ index: Int) -> String {
    "\(UiPercent.text(UiPercent.of(layout.values[index], layout.total))) of all"
  }

  private func spoken(_ index: Int) -> String {
    let into = layout.links.filter { $0.to == index }
    // One way in brings the whole value, which is said already.
    let from = into.map { link in
      let name = layout.names[link.from].text
      return into.count == 1 && link.value == layout.values[index] ? name : "\(name) \(numbers.full(link.value))"
    }
    let ways =
      from.isEmpty
      ? "to " + layout.ways(of: index).links.map { layout.names[$0.to].text }.joined(separator: ", ")
      : "from " + from.joined(separator: ", ")
    return "\(numbers.full(layout.values[index])), \(ofAll(index)), \(ways)"
  }

  // MARK: Tip

  private static let tipRows = 4

  private func tip(_ pick: UiFlowLayout.Pick) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      switch pick {
      case .name(let index):
        let ways = layout.ways(of: index)
        Text(layout.names[index].text).font(.ui(.caption, .medium))
        Text(numbers.full(layout.values[index])).font(.ui(.subheadline, .medium)).monospacedDigit()
        Text(ofAll(index)).foregroundStyle(Theme.tertiary)
        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 2) {
          ForEach(ways.links.prefix(Self.tipRows)) { link in
            GridRow {
              Text(ways.isOut ? "to \(layout.names[link.to].text)" : "from \(layout.names[link.from].text)")
                .foregroundStyle(Theme.secondary)
              Text(UiPercent.text(UiPercent.of(link.value, layout.values[index]))).monospacedDigit().fixedSize()
                .gridColumnAlignment(.trailing)
            }
          }
        }
        if ways.links.count > Self.tipRows {
          Text("\(ways.links.count - Self.tipRows) more").foregroundStyle(Theme.tertiary)
        }
      case .link(let index):
        let link = layout.links[index], from = layout.names[link.from].text
        Text("\(from) to \(layout.names[link.to].text)").font(.ui(.caption, .medium))
        Text(numbers.full(link.value)).font(.ui(.subheadline, .medium)).monospacedDigit()
        Text("\(UiPercent.text(UiPercent.of(link.value, layout.values[link.from]))) of \(from)")
          .foregroundStyle(Theme.tertiary)
      }
    }
    .font(.ui(.caption))
  }

  /// The top of a tip over a mark, else under it; nil when it fits at neither.
  nonisolated private static func rise(
    _ tip: CGSize, _ middle: CGFloat, _ half: CGFloat, in height: CGFloat
  ) -> CGFloat? {
    let over = middle - half - tip.height, under = middle + half
    return over >= 0 ? over : under + tip.height <= height ? under : nil
  }

  /// Over the mark, or under it when there is no room, in the part of the plot that is on the screen. With no room at
  /// both, on the line of the mark: past a name, or in the middle of a ribbon.
  private func tipPlace(_ pick: UiFlowLayout.Pick, _ starts: [Double]) -> @Sendable (CGSize) -> CGPoint {
    let room = room, height = plan.height
    switch pick {
    case .name(let index):
      let start = starts[index] - scrolled, middle = plan.bars[index].top + plan.bars[index].height / 2
      let label = plan.labels[index], end = start + UiFlowLayout.bar
      return { tip in
        let before = start - 14 - tip.width
        if let y = Self.rise(tip, middle, label.height / 2 + 6, in: height) {
          return CGPoint(x: end + 14 + tip.width > room ? before : end + 14, y: y)
        }
        let past = end + UiFlowLayout.labelGap + label.width + 14
        return CGPoint(x: past + tip.width > room && before >= 0 ? before : past, y: middle - tip.height / 2)
      }
    case .link(let index):
      let link = layout.links[index], ribbon = plan.ribbons[index]
      let center = (starts[link.from] + UiFlowLayout.bar + starts[link.to]) / 2 - scrolled
      let middle = (ribbon.from + ribbon.to + ribbon.height) / 2
      return { tip in
        let y = Self.rise(tip, middle, ribbon.height / 2 + 6, in: height)
        return CGPoint(x: center - tip.width / 2, y: y ?? middle - tip.height / 2)
      }
    }
  }
}

// MARK: Marks

private struct FlowPlace: Equatable {
  let bar: UiFlowLayout.Bar
  let x: CGFloat
}

/// A bar or a ribbon in its place.
private struct FlowMark<Place: Equatable>: Identifiable {
  let id: String
  let place: Place
  let hue: Color?
  /// The share of it that goes through the picked mark.
  let lit: CGFloat
  var isLeft = false

  var left: FlowMark { FlowMark(id: id, place: place, hue: hue, lit: 0, isLeft: true) }
}

/// The marks that are not in the data any more. They stay closed where they were: a transition cannot close them,
/// because a view that is removed draws no new shape.
private final class FlowLeavers {
  private(set) var bars: [FlowMark<FlowPlace>] = []
  private(set) var ribbons: [FlowMark<RibbonShape>] = []
  private var fresh: Set<String> = []
  private var last: (plan: FlowPlan, bars: [FlowMark<FlowPlace>], ribbons: [FlowMark<RibbonShape>])?

  func see(_ plan: FlowPlan, _ bars: [FlowMark<FlowPlace>], _ ribbons: [FlowMark<RibbonShape>]) {
    defer { last = (plan, bars, ribbons) }
    guard let last, last.plan != plan else { return }
    let known = Set((self.bars + last.bars).map(\.id) + (self.ribbons + last.ribbons).map(\.id))
    fresh = Set(bars.map(\.id) + ribbons.map(\.id)).subtracting(known)
    self.bars = Self.left(self.bars + last.bars, bars)
    self.ribbons = Self.left(self.ribbons + last.ribbons, ribbons)
  }

  /// A mark that opens from its middle.
  func isNew(_ id: String) -> Bool { fresh.contains(id) }

  private static func left<Place>(_ before: [FlowMark<Place>], _ now: [FlowMark<Place>]) -> [FlowMark<Place>] {
    let ids = Set(now.map(\.id))
    return before.filter { !ids.contains($0.id) }.map(\.left)
  }
}

private struct FlowBar: View {
  let mark: FlowMark<FlowPlace>
  let isOpen: Bool
  let isNew: Bool
  let color: Color
  let glow: Color
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isIn = false

  var body: some View {
    let bar = mark.place.bar, height = isOpen && (isIn || !isNew) ? bar.height : 0
    let shape = RoundedRectangle(cornerRadius: 2.5, style: .continuous)
    ZStack(alignment: .top) {
      shape.fill(color).motion(Motion.fast, value: color)
      shape.fill(glow).frame(height: height * mark.lit).animation(reduce ? nil : Motion.smooth, value: mark.lit)
    }
    .frame(width: UiFlowLayout.bar, height: height, alignment: .top)
    .offset(x: mark.place.x, y: bar.top + (bar.height - height) / 2)
    .onAppear { withAnimation(reduce ? nil : Motion.smooth) { isIn = true } }
    .accessibilityHidden(true)
  }
}

private struct FlowRibbon: View {
  let mark: FlowMark<RibbonShape>
  let isOpen: Bool
  let isNew: Bool
  let color: Color
  let glow: Color
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isIn = false

  var body: some View {
    let shape = mark.place.opened(isOpen && (isIn || !isNew) ? 1 : 0)
    ZStack(alignment: .topLeading) {
      shape.fill(color).motion(Motion.fast, value: color)
      shape.poured(mark.lit).fill(glow).animation(reduce ? nil : Motion.smooth, value: mark.lit)
    }
    .onAppear { withAnimation(reduce ? nil : Motion.smooth) { isIn = true } }
    .accessibilityHidden(true)
  }
}

/// A ribbon between two bars: two curves with their handles in the middle.
nonisolated private struct RibbonShape: Shape, Equatable {
  var start: CGFloat
  var end: CGFloat
  var from: CGFloat
  var to: CGFloat
  var height: CGFloat

  /// Closed at 0, to its middle.
  func opened(_ share: CGFloat) -> RibbonShape {
    var shape = self
    shape.from += height * (1 - share) / 2
    shape.to += height * (1 - share) / 2
    shape.height = height * share
    return shape
  }

  /// The part from its top that goes through a picked mark.
  func poured(_ share: CGFloat) -> RibbonShape {
    var shape = self
    shape.height = height * share
    return shape
  }

  var animatableData: UiVector {
    get { UiVector([start, end, from, to, height]) }
    set { (start, end, from, to, height) = (newValue[0], newValue[1], newValue[2], newValue[3], newValue[4]) }
  }

  func path(in rect: CGRect) -> Path {
    guard height > 0.02 else { return Path() }
    let middle = (start + end) / 2
    return Path { path in
      path.move(to: CGPoint(x: start, y: from))
      path.addCurve(
        to: CGPoint(x: end, y: to), control1: CGPoint(x: middle, y: from), control2: CGPoint(x: middle, y: to))
      path.addLine(to: CGPoint(x: end, y: to + height))
      path.addCurve(
        to: CGPoint(x: start, y: from + height), control1: CGPoint(x: middle, y: to + height),
        control2: CGPoint(x: middle, y: from + height))
      path.closeSubpath()
    }
  }
}
