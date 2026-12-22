import PortatoKit
import SwiftUI

/// Stages from top to bottom beside a band that gets thinner from one to the next. A tap brings a stage forward.
struct UiFunnel: View {
  let node: UiNode
  @Environment(\.uiCardTitle) private var card
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var picked: Int?
  @State private var isDrawn = true
  @ScaledMetric(relativeTo: .caption) private var free: CGFloat = 24

  private struct Stage: Identifiable {
    let id: Int
    let name: String
    let value: Double
    let text: String
    let step: UiFunnelShape.Step
    let spoken: String
  }

  var body: some View {
    let data = UiSeries(node), values = data.series.first?.values ?? data.labels.map { _ in nil }
    let numbers = UiFigureNumbers(values.compactMap { $0 }, unit: node.string("unit"))
    let held = values.map { max(0, $0 ?? 0) }, steps = UiFunnelShape.steps(held)
    let stages = held.indices.map { index in
      let step = steps[index]
      let spoken = [
        numbers.full(held[index]), step.ofBefore.map { "\($0) of \(data.labels[index - 1])" },
        step.change.map { "\($0) \(step.isGain ? "more" : "lost")" },
      ]
      return Stage(
        id: index, name: data.labels[index], value: held[index], text: numbers.label(held[index]), step: step,
        spoken: spoken.compactMap { $0 }.joined(separator: ", "))
    }
    let picked = picked.flatMap { stages.indices.contains($0) ? $0 : nil }
    if !stages.isEmpty {
      UiFigure(title: node.chartTitle(card: card), line: numbers.line, name: node.chartName(card: card, else: "Chart")) {
        FunnelRows(free: free) {
          ForEach(stages) { stage in
            words(stage)
              .opacity(picked == nil || picked == stage.id ? 1 : 0.5)
              .motion(Motion.fast, value: picked)
              .accessibilityElement(children: .ignore)
              .accessibilityLabel(stage.name)
              .accessibilityValue(stage.spoken)
          }
        }
        .background { GeometryReader { band($0.size, UiFunnelShape.shares(held), picked) } }
        .overlay { GeometryReader { changes($0.size, stages, picked) } }
      }
      .firstDraw($isDrawn, Motion.smooth)
    }
  }

  private func words(_ stage: Stage) -> some View {
    VStack(alignment: .leading, spacing: 1) {
      Text(stage.name).font(.ui(.caption)).foregroundStyle(Theme.secondary)
      FlowLayout(spacing: 6, lineSpacing: 0) {
        UiNumber(text: stage.text, value: stage.value).font(.ui(.subheadline, .medium))
          .foregroundStyle(Theme.foreground)
        if let share = stage.step.ofFirst {
          UiNumber(text: share, value: stage.value).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
            .geometryGroup()
        }
      }
      .animation(reduce ? nil : Motion.smooth, value: stage.text)
    }
    .fixedSize(horizontal: false, vertical: true)
  }

  private func band(_ size: CGSize, _ shares: [Double], _ picked: Int?) -> some View {
    let row = size.height / CGFloat(max(1, shares.count)), area = UiFunnelShape.area(width: size.width)
    let shape = FunnelBand(shares: UiVector(isDrawn ? shares : shares.map { _ in 0 }))
    return ZStack(alignment: .topLeading) {
      if let picked {
        RoundedRectangle(cornerRadius: 14, style: .continuous).fill(Theme.foreground.opacity(0.035))
          .frame(height: row)
          .offset(y: CGFloat(picked) * row)
          .animation(reduce ? nil : Motion.morph, value: picked)
          .transition(.opacity)
      }
      shape.fill(Theme.series[0].opacity(0.24))
        .frame(width: area)
        .animation(reduce ? nil : Motion.morph, value: shares)
      if let picked {
        shape.fill(Theme.series[0])
          .frame(width: area)
          .animation(reduce ? nil : Motion.morph, value: shares)
          .mask(alignment: .top) {
            Rectangle().frame(height: row).offset(y: CGFloat(picked) * row)
              .animation(reduce ? nil : Motion.morph, value: picked)
          }
          .transition(.opacity)
      }
    }
    .motion(Motion.fast, value: picked == nil)
  }

  /// What was lost at each border of two rows, and the touch area of the rows.
  private func changes(_ size: CGSize, _ stages: [Stage], _ picked: Int?) -> some View {
    let row = size.height / CGFloat(max(1, stages.count))
    return ZStack(alignment: .topLeading) {
      ForEach(stages) { stage in
        if let change = stage.step.change {
          HStack(spacing: 3) {
            Image(systemName: "arrow.down").resizable().scaledToFit().frame(width: 8, height: 8)
              .rotationEffect(.degrees(stage.step.isGain ? 180 : 0))
              .animation(nil, value: stage.step.isGain)
            UiNumber(text: change, value: stage.value)
          }
          .font(.ui(.caption))
          .foregroundStyle(Theme.tertiary)
          .frame(height: row)
          .offset(x: UiFunnelShape.area(width: size.width) + FunnelRows.gap, y: (CGFloat(stage.id) - 0.5) * row)
          .transition(.opacity)
        }
      }
    }
    .motion(Motion.fast, value: stages.map { $0.step.change != nil })
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    .accessibilityHidden(true)
    .contentShape(.rect)
    .onTapGesture { point in
      let next = min(stages.count - 1, max(0, Int(point.y / max(1, row))))
      self.picked = next == picked ? nil : next
    }
  }
}

/// The words of the stages beside the band. All rows are as high as the highest one, so each stage has the same length
/// of band.
nonisolated private struct FunnelRows: Layout {
  static let gap: CGFloat = 20
  let free: CGFloat

  private func row(_ subviews: Subviews, _ width: CGFloat) -> CGFloat {
    let words = max(40, width - UiFunnelShape.area(width: width) - Self.gap)
    let most = subviews.map { $0.sizeThatFits(ProposedViewSize(width: words, height: nil)).height }.max() ?? 0
    return max(60, (most + free).rounded(.up))
  }

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let width = proposal.width ?? UiPlotFrame.ideal
    return CGSize(
      width: width, height: row(subviews, width.isFinite ? width : UiPlotFrame.ideal) * CGFloat(subviews.count))
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    let row = bounds.height / CGFloat(max(1, subviews.count)), x = UiFunnelShape.area(width: bounds.width) + Self.gap
    for (index, view) in subviews.enumerated() {
      view.place(
        at: CGPoint(x: bounds.minX + x, y: bounds.minY + (CGFloat(index) + 0.5) * row), anchor: .leading,
        proposal: ProposedViewSize(width: max(40, bounds.width - x), height: nil))
    }
  }
}

/// Upright: the stages go down, the thickness is across.
nonisolated private struct FunnelBand: Shape {
  var shares: UiVector

  var animatableData: UiVector {
    get { shares }
    set { shares = newValue }
  }

  func path(in rect: CGRect) -> Path {
    let count = max(1, Int((rect.height / 3).rounded(.up)))
    let points = (0...count).map { step in
      let s = min(rect.height, CGFloat(step) * 3)
      return (s, UiFunnelShape.thickness(shares.values, at: s, of: rect.height, cross: rect.width) / 2)
    }
    return Path { path in
      path.addLines(points.map { CGPoint(x: rect.midX - $1, y: rect.minY + $0) })
      for (s, half) in points.reversed() { path.addLine(to: CGPoint(x: rect.midX + half, y: rect.minY + s)) }
      path.closeSubpath()
    }
  }
}
