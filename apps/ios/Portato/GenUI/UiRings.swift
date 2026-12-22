import PortatoKit
import SwiftUI

/// Up to 4 goals as rings of small ticks inside each other, with a list. A tap on a row brings its ring forward.
struct UiRings: View {
  let part: UiPart
  @Environment(\.uiCardTitle) private var card
  @State private var kept: String?
  @State private var isDrawn = true

  fileprivate struct Ring: Identifiable, Equatable {
    let id: String
    let name: String
    let hue: Color
    let band: UiRingDial.Band
    let share: Double
    let amount: String
    let goal: String
    let percent: String
    let spoken: String
    var isFull: Bool { share >= 1 }
  }

  private var rings: [Ring] {
    let nodes = part.kids.filter { $0.node.tag == "Ring" }.prefix(4).map(\.node)
    let bands = UiRingDial.bands(nodes.count)
    return nodes.enumerated().map { index, node in
      let value = node.number("value"), goal = node.number("max") ?? 100
      let numbers = UiFigureNumbers([value, goal].compactMap { $0 }, unit: node.string("unit"))
      let share = UiRingDial.share(value, max: goal), percent = value == nil ? "—" : UiPercent.text(share * 100)
      let amount = value.map(numbers.label) ?? "—", top = numbers.full(goal)
      return Ring(
        id: node.id, name: node.string("label") ?? "", hue: Theme.series[index], band: bands[index], share: share,
        amount: amount, goal: top, percent: percent,
        spoken: ["\(amount) of \(top)", value == nil ? nil : Self.spoken(percent), share >= 1 ? "full" : nil]
          .compactMap { $0 }.joined(separator: ", "))
    }
  }

  /// "82%" as words: VoiceOver does not say the signs of `<0.1%` and `>99%`.
  private static func spoken(_ percent: String) -> String {
    let number = percent.dropLast()
    if number.hasPrefix("<") { return "less than \(number.dropFirst()) percent" }
    if number.hasPrefix(">") { return "more than \(number.dropFirst()) percent" }
    return "\(number) percent"
  }

  var body: some View {
    let rings = rings, title = node("title")
    let kept = rings.contains { $0.id == kept } ? kept : nil
    if !rings.isEmpty {
      VStack(alignment: .leading, spacing: 12) {
        if let title, title.lowercased() != card?.lowercased() {
          Text(title).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
        }
        // A width decides, not the words: the ideal width of the first form is the least one it takes.
        ViewThatFits(in: .horizontal) {
          HStack(alignment: .top, spacing: 28) {
            dial(rings, kept, side: 216)
            list(rings, kept).frame(minHeight: 216)
          }
          .frame(minWidth: 480, idealWidth: 480, maxWidth: .infinity)
          VStack(spacing: 16) {
            dial(rings, kept, side: 184)
            // The rows reach past the text, so their bars stand on the text line of the card.
            list(rings, kept).padding(.horizontal, -12)
          }
          .frame(minWidth: 0, idealWidth: UiPlotFrame.ideal, maxWidth: .infinity)
        }
      }
      .firstDraw($isDrawn, Motion.sweep)
      .accessibilityElement(children: .contain)
      .accessibilityLabel(title ?? "Rings")
    }
  }

  private func node(_ prop: String) -> String? { part.node.string(prop).flatMap { $0.isEmpty ? nil : $0 } }

  private func dial(_ rings: [Ring], _ kept: String?, side: CGFloat) -> some View {
    let shown = kept ?? (rings.count == 1 ? rings[0].id : nil)
    return ZStack {
      ForEach(rings) { ring in
        RingDial(
          share: isDrawn ? ring.share : 0, band: ring.band, hue: ring.hue,
          ground: card == nil ? Theme.background : Theme.surface
        )
        .modifier(Sweep(share: ring.share))
        .opacity(kept == nil || kept == ring.id ? 1 : 0.22)
      }
      ForEach(rings) { ring in
        UiNumber(text: ring.percent, value: ring.share)
          .font(.display(side > 200 && rings.count < 4 ? .largeTitle : .title2))
          .displayTracking(side > 200 && rings.count < 4 ? 32 : 22)
          .lineLimit(1)
          .minimumScaleFactor(0.4)
          // The hole inside the last ring and its second lap.
          .frame(width: (rings[rings.count - 1].band.inner - 8) * 2 * side / UiRingDial.size)
          .opacity(shown == ring.id ? 1 : 0)
      }
    }
    .frame(width: side, height: side)
    .motion(Motion.fast, value: kept)
    .accessibilityHidden(true)
  }

  private func list(_ rings: [Ring], _ kept: String?) -> some View {
    VStack(spacing: 2) {
      ForEach(rings) { ring in
        Button {
          self.kept = kept == ring.id ? nil : ring.id
        } label: {
          RingRow(ring: ring)
            .background(
              kept == ring.id ? Theme.muted : Theme.muted.opacity(0),
              in: .rect(cornerRadius: Theme.wellRadius, style: .continuous)
            )
            .opacity(kept == nil || kept == ring.id ? 1 : 0.5)
            .motion(Motion.fast, value: kept)
            .contentShape(.rect)
        }
        .buttonStyle(.row)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(ring.name)
        .accessibilityValue(ring.spoken)
        .accessibilityAddTraits(kept == ring.id ? [.isButton, .isSelected] : .isButton)
      }
    }
    .sensoryFeedback(.selection, trigger: kept)
  }
}

private struct RingRow: View {
  let ring: UiRings.Ring
  @Environment(\.accessibilityReduceMotion) private var reduce
  @ScaledMetric(relativeTo: .footnote) private var check: CGFloat = 14

  var body: some View {
    HStack(spacing: 0) {
      Capsule().fill(ring.hue).frame(width: 3, height: 32)
      VStack(alignment: .leading, spacing: 0) {
        Text(ring.name).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
        HStack(spacing: 0) {
          UiNumber(text: ring.amount, value: ring.share)
          Text(" / \(ring.goal)").monospacedDigit()
        }
        .font(.ui(.caption))
        .foregroundStyle(Theme.secondary)
      }
      .multilineTextAlignment(.leading)
      .fixedSize(horizontal: false, vertical: true)
      .padding(.horizontal, 12)
      .frame(maxWidth: .infinity, alignment: .leading)
      // Its place is always kept, so the percent does not move when a goal is reached.
      Image(systemName: "checkmark")
        .resizable().scaledToFit().fontWeight(.medium)
        .frame(width: check - 3, height: check - 3)
        .frame(width: check)
        .foregroundStyle(ring.hue)
        .scaleEffect(ring.isFull || reduce ? 1 : 0.6)
        .opacity(ring.isFull ? 1 : 0)
        .motion(Motion.press, value: ring.isFull)
      UiNumber(text: ring.percent, value: ring.share)
        .font(.ui(.footnote))
        .foregroundStyle(Theme.secondary)
        .fixedSize()
        .padding(.leading, 6)
    }
    .fixedSize(horizontal: false, vertical: true)
    .padding(.horizontal, 12)
    .padding(.vertical, 8)
    .frame(minHeight: 44)
  }
}

private struct Sweep: ViewModifier {
  let share: Double
  @Environment(\.accessibilityReduceMotion) private var reduce

  func body(content: Content) -> some View { content.animation(reduce ? nil : Motion.sweep, value: share) }
}

/// One ring: ticks all around, the filled ones up to its share, a thin second lap inside the band, a marker at the end.
@Animatable
private struct RingDial: View {
  var share: Double
  @AnimatableIgnored let band: UiRingDial.Band
  @AnimatableIgnored let hue: Color
  @AnimatableIgnored let ground: Color

  var body: some View {
    Canvas { context, size in
      let scale = size.width / UiRingDial.size, now = UiRingDial.arc(share)
      context.scaleBy(x: scale, y: scale)
      context.translateBy(x: UiRingDial.size / 2, y: UiRingDial.size / 2)
      let ticks = Path { path in
        for tick in 0..<band.ticks {
          let angle = Double(tick) / Double(band.ticks) * 2 * .pi, x = cos(angle), y = sin(angle)
          path.move(to: CGPoint(x: x * (band.inner + 1), y: y * (band.inner + 1)))
          path.addLine(to: CGPoint(x: x * (band.outer - 1), y: y * (band.outer - 1)))
        }
      }
      context.stroke(
        ticks, with: .color(Theme.foreground.opacity(0.11)), style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
      if now.arc > 0 {
        context.drawLayer { layer in
          if now.arc < 1 {
            layer.clip(
              to: Path { path in
                path.move(to: .zero)
                path.addArc(
                  center: .zero, radius: band.outer + 2, startAngle: .degrees(-90),
                  endAngle: .degrees(now.arc * 360 - 90), clockwise: false)
                path.closeSubpath()
              })
          }
          layer.stroke(ticks, with: .color(hue), style: StrokeStyle(lineWidth: 2.6, lineCap: .round))
        }
      }
      if now.lap > 0 {
        let lap = Path { path in
          path.addArc(
            center: .zero, radius: band.inner - 4, startAngle: .degrees(-90), endAngle: .degrees(now.lap * 360 - 90),
            clockwise: false)
        }
        context.stroke(lap, with: .color(hue), style: StrokeStyle(lineWidth: 1.5, lineCap: .round))
      }
      if let turn = now.marker {
        context.rotate(by: .degrees(turn * 360))
        let mark = CGRect(x: -1.5, y: -band.outer - 2, width: 3, height: band.outer - band.inner + 4)
        context.fill(Path(roundedRect: mark.insetBy(dx: -2, dy: -2), cornerRadius: 3.5), with: .color(ground))
        context.fill(Path(roundedRect: mark, cornerRadius: 1.5), with: .color(Theme.foreground))
      }
    }
  }
}
