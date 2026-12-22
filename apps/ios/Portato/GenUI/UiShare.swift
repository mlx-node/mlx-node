import PortatoKit
import SwiftUI

/// The parts of one whole on one bar, with a line that reads the picked part and a list of all of them.
struct UiShare: View {
  let node: UiNode
  @Environment(\.uiCardTitle) private var card
  @State private var picked: Int?
  @State private var isWide = false

  var body: some View {
    let data = UiSeries(node)
    let values = data.series.first?.values ?? data.labels.map { _ in nil }
    let numbers = UiFigureNumbers(values.compactMap { $0 }, unit: node.string("unit"))
    let shares = UiShares.of(values), texts = UiShares.texts(shares)
    let total = values.reduce(0) { $0 + max(0, $1 ?? 0) }
    let picked = picked.flatMap { shares.indices.contains($0) && shares[$0] > 0 ? $0 : nil }
    let parts = data.labels.indices.map { index in
      SharePart(
        id: index, name: data.labels[index], color: Self.color(index), share: shares[index], percent: texts[index],
        value: values[index].map(numbers.label) ?? "—",
        spoken: values[index].map { "\(numbers.full($0)), \(texts[index])" } ?? texts[index])
    }
    UiFigure(title: node.chartTitle(card: card), line: numbers.line, name: node.chartName(card: card, else: "Chart")) {
      readout(parts, picked, total: numbers.label(total))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Total")
        .accessibilityValue(numbers.full(total))
      ShareBar(parts: parts, picked: picked) { self.picked = $0 }
        .accessibilityHidden(true)
      list(parts, picked)
        .padding(.top, 4)
    }
    .onGeometryChange(for: Bool.self) { $0.size.width >= 541 } action: { isWide = $0 }
    .sensoryFeedback(.selection, trigger: picked) { _, new in new != nil }
  }

  /// Past the eighth hue two greys take turns, so two neighbors always differ.
  private static func color(_ index: Int) -> Color {
    if index < Theme.series.count { return Theme.series[index] }
    return index.isMultiple(of: 2) ? Theme.seriesOther : Theme.seriesOther.opacity(0.55)
  }

  private func readout(_ parts: [SharePart], _ picked: Int?, total: String) -> some View {
    ZStack(alignment: isWide ? .trailing : .leading) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        if let picked {
          let part = parts[picked]
          UiKey(color: part.color).alignmentGuide(.firstTextBaseline) { $0[.bottom] + 1 }
          Text(part.name).foregroundStyle(Theme.secondary).lineLimit(1)
          UiNumber(text: part.percent, value: part.share).font(.ui(.subheadline, .medium)).fixedSize()
          UiNumber(text: part.value, value: part.share).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).fixedSize()
        } else {
          Text("Total").foregroundStyle(Theme.secondary)
          UiNumber(text: total).font(.ui(.subheadline, .medium))
        }
      }
      .font(.ui(.subheadline))
      .id(picked)
      .transition(ReadoutSwap())
    }
    .frame(maxWidth: .infinity, minHeight: 22, alignment: isWide ? .trailing : .leading)
    .motion(Motion.press, value: picked)
  }

  /// Two columns are read row by row.
  private func list(_ parts: [SharePart], _ picked: Int?) -> some View {
    let columns = isWide ? 2 : 1
    return VStack(spacing: 2) {
      ForEach(Array(stride(from: 0, to: parts.count, by: columns)), id: \.self) { start in
        HStack(alignment: .top, spacing: 24) {
          ForEach(parts[start..<min(start + columns, parts.count)]) { ShareRow(part: $0, isPicked: $0.id == picked) }
          if start + columns > parts.count { Color.clear.frame(maxWidth: .infinity, maxHeight: 0) }
        }
      }
    }
  }
}

private struct SharePart: Identifiable, Equatable {
  /// Its place: two parts can have one name.
  let id: Int
  let name: String
  let color: Color
  let share: Double
  let percent: String
  let value: String
  let spoken: String
}

private struct ShareRow: View {
  let part: SharePart
  let isPicked: Bool
  @ScaledMetric(relativeTo: .footnote) private var percent: CGFloat = 44
  @ScaledMetric(relativeTo: .subheadline) private var cap: CGFloat = 11

  var body: some View {
    let rise = cap / 2
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      UiKey(color: part.color).alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + rise }
      Text(part.name).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
      UiNumber(text: part.value, value: part.share).foregroundStyle(Theme.foreground).fixedSize()
      UiNumber(text: part.percent, value: part.share).foregroundStyle(Theme.secondary).fixedSize()
        .frame(minWidth: percent, alignment: .trailing)
    }
    .font(.ui(.footnote))
    .padding(.vertical, 4)
    .frame(minHeight: 32)
    .background {
      RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Theme.foreground.opacity(isPicked ? 0.05 : 0))
        .padding(.horizontal, -8)
        .motion(Motion.fast, value: isPicked)
    }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(part.name)
    .accessibilityValue(part.spoken)
  }
}

private struct ShareBar: View {
  let parts: [SharePart]
  let picked: Int?
  let pick: (Int?) -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Environment(\.dynamicTypeSize) private var typeSize

  var body: some View {
    let shares = parts.map(\.share), ruler = TextRuler(typeSize: typeSize)
    let sizes = parts.map {
      (name: ruler.size($0.name, .caption).width, share: ruler.size($0.percent, .caption, .medium).width)
    }
    GeometryReader { proxy in
      let width = max(1, proxy.size.width)
      let fit = picked.map { (sizes[$0].name + sizes[$0].share + 30) / width } ?? 0
      let widths = UiShares.widths(shares, picked: picked, fit: fit), edges = UiShares.edges(widths)
      ZStack(alignment: .leading) {
        Theme.muted
        ForEach(parts) { part in
          let edge = edges[part.id], size = sizes[part.id]
          // 1 point from each side of a border inside the bar, none at the ends of the bar.
          let start = edge.start * width + min(1, edge.start * width)
          let end = edge.end * width - min(1, (1 - edge.end) * width)
          SharePiece(
            part: part, width: max(0, end - start),
            label: UiShares.label(width: (edge.end - edge.start) * width, name: size.name, share: size.share),
            nameWidth: size.name + 5,
            isPicked: part.id == picked, isBack: picked != nil && part.id != picked
          )
          .offset(x: start)
          .animation(reduce ? nil : Motion.smooth, value: start)
        }
      }
      .contentShape(.rect)
      // A drag reads the shares as they are: the part under it grows, and the border would run ahead of the finger.
      .gesture(
        SidewaysPan(
          isOn: true, moved: { if let next = UiShares.at($0.x / width, in: shares) { pick(next) } },
          ended: { pick(nil) })
      )
      .onTapGesture { point in
        let next = UiShares.at(point.x / width, in: widths)
        pick(next == picked ? nil : next)
      }
    }
    .frame(height: 44)
    .clipShape(.rect(cornerRadius: 12, style: .continuous))
  }
}

/// One part of the bar: a tint of its hue with a solid edge at its end.
private struct SharePiece: View {
  let part: SharePart
  let width: CGFloat
  let label: UiShares.Label
  let nameWidth: CGFloat
  let isPicked: Bool
  let isBack: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    ZStack(alignment: .leading) {
      Theme.surface
      // Only the opacity: an animation of the whole view takes over its width, and the body leaves its edge.
      part.color.animation(Motion.pick(Motion.fast, reduce: reduce)) { $0.opacity(isPicked ? 0.62 : 0.42) }
      HStack(alignment: .firstTextBaseline, spacing: 0) {
        Text(part.name).font(.ui(.caption))
          .fixedSize()
          .frame(width: label == .full ? nameWidth : 0, alignment: .leading)
          .clipped()
          .opacity(label == .full ? 1 : 0)
        // Without the group the digits take their own way to the new place, over the name.
        UiNumber(text: part.percent, value: part.share).font(.ui(.caption, .medium)).fixedSize().geometryGroup()
      }
      .animation(reduce ? nil : Motion.morph, value: label)
      .foregroundStyle(Theme.foreground)
      .padding(.leading, 9)
      .fixedSize()
      .frame(width: 0, alignment: .leading)
      .opacity(label == .none ? 0 : 1)
      .motion(Motion.fast, value: label)
    }
    .overlay(alignment: .trailing) {
      part.color.frame(width: 3).opacity(min(1, max(0, (width - 4) / 6)))
    }
    .frame(width: width, alignment: .leading)
    .clipShape(.rect(cornerRadius: 4, style: .continuous))
    .animation(reduce ? nil : Motion.smooth, value: width)
    .opacity(isBack ? 0.5 : 1)
    .motion(Motion.fast, value: isBack)
  }
}

/// The line over the bar changes in place: the new one rises into focus.
private struct ReadoutSwap: Transition {
  func body(content: Content, phase: TransitionPhase) -> some View { content.modifier(ReadoutPhase(phase: phase)) }
}

private struct ReadoutPhase: ViewModifier {
  let phase: TransitionPhase
  @Environment(\.accessibilityReduceMotion) private var reduce

  func body(content: Content) -> some View {
    content
      .opacity(phase.isIdentity ? 1 : 0)
      .motion(Motion.fast, value: phase)
      .blur(radius: phase.isIdentity || reduce ? 0 : 2)
      .offset(y: phase.isIdentity || reduce ? 0 : phase == .willAppear ? 6 : -6)
  }
}
