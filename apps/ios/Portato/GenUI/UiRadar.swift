import PortatoKit
import SwiftUI

/// 1 to 3 profiles on one web of 3 to 8 axes. A tap or a drag reads an axis; a key of the legend brings its profile
/// forward.
struct UiRadar: View {
  let node: UiNode
  @Environment(\.uiCardTitle) private var card
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Environment(\.dynamicTypeSize) private var typeSize
  @State private var picked: Int?
  @State private var kept: Int?
  @State private var isDrawn = true

  private struct Profile: Identifiable, Equatable {
    /// Its place, which gives it its hue.
    let id: Int
    let name: String
    let values: [Double]
    let shares: [Double]
    var hue: Color { Theme.series[id] }
    var isEmpty: Bool { shares.allSatisfy { $0 == 0 } }
  }

  var body: some View {
    let data = UiSeries(node), axes = Array(data.labels.prefix(8)), shown = data.series.prefix(3)
    let numbers = UiFigureNumbers(shown.flatMap { $0.values.compactMap { $0 } }, unit: node.string("unit"))
    let top = node.number("max").flatMap { $0 > 0 ? $0 : nil } ?? max(1, shown.flatMap(\.values).reduce(0) { max($0, $1 ?? 0) })
    let profiles = shown.enumerated().map { index, one in
      let values = one.values.prefix(axes.count)
      return Profile(
        id: index, name: one.name, values: values.map { $0 ?? 0 }, shares: UiRadarWeb.shares(Array(values), max: top))
    }
    let ruler = TextRuler(typeSize: typeSize)
    if axes.count >= 3, !profiles.isEmpty {
      UiFigure(
        title: node.chartTitle(card: card), line: "0 to \(numbers.full(top))",
        name: node.chartName(card: card, else: profiles.map(\.name).joined(separator: ", "))
      ) {
        UiPlotFrame(height: { RadarPlan(axes: axes, width: $0, ruler: ruler).height }) {
          GeometryReader { proxy in
            plot(RadarPlan(axes: axes, width: proxy.size.width, ruler: ruler), axes, profiles, numbers)
          }
        }
        if profiles.count > 1 { legend(profiles) }
      }
      .firstDraw($isDrawn, Motion.smooth)
    }
  }

  private func plot(_ plan: RadarPlan, _ axes: [String], _ profiles: [Profile], _ numbers: UiFigureNumbers) -> some View {
    let picked = picked.flatMap { axes.indices.contains($0) ? $0 : nil }
    // The kept profile can leave the data, and one profile alone has no key to let it go.
    let kept = profiles.count > 1 ? kept.flatMap { profiles.indices.contains($0) ? $0 : nil } : nil
    let ground = card == nil ? Theme.background : Theme.surface
    return ZStack(alignment: .topLeading) {
      web(plan, picked).opacity(isDrawn ? 1 : 0)
      ForEach(profiles) { profile in
        let outline = RadarOutline(
          shares: UiVector(isDrawn ? profile.shares : []), center: plan.center, web: plan.web)
        ZStack {
          outline.fill(profile.hue.opacity(kept == profile.id ? 0.2 : profile.id == 0 ? 0.12 : 0.06))
            .motion(Motion.fast, value: kept)
          outline.stroke(profile.hue, style: StrokeStyle(lineWidth: 2, lineJoin: .round))
          if profile.isEmpty { Circle().fill(profile.hue).frame(width: 4, height: 4).position(plan.center) }
        }
        .animation(reduce ? nil : Motion.morph, value: profile.shares)
        .opacity(kept == nil || kept == profile.id ? 1 : 0.22)
        .motion(Motion.fast, value: kept)
      }
      if let picked {
        ForEach(profiles) { profile in
          Circle().fill(profile.hue).stroke(ground, lineWidth: 2)
            .frame(width: 9, height: 9)
            .position(plan.point(picked, profile.shares[picked]))
            .animation(reduce ? nil : Motion.press, value: picked)
            .animation(reduce ? nil : Motion.morph, value: profile.shares)
            .opacity(kept == nil || kept == profile.id ? 1 : 0.22)
            .motion(Motion.fast, value: kept)
        }
        .transition(.opacity)
      }
      ForEach(Array(axes.enumerated()), id: \.offset) { index, axis in
        let frame = plan.labels[index]
        Text(axis)
          .font(.ui(.caption))
          .foregroundStyle(picked == index ? Theme.foreground : Theme.secondary)
          .multilineTextAlignment(plan.alignment(index).text)
          .lineLimit(plan.lines)
          .fixedSize(horizontal: false, vertical: true)
          .frame(width: frame.width, height: frame.height, alignment: plan.alignment(index).box)
          .opacity(picked == nil || picked == index ? 1 : 0.55)
          .motion(Motion.fast, value: picked)
          .offset(x: frame.minX, y: frame.minY)
          .accessibilityElement(children: .ignore)
          .accessibilityLabel(axis)
          .accessibilityValue(rows(index, profiles).map { "\($0.name) \(numbers.full($0.values[index]))" }.joined(separator: ", "))
          .accessibilitySortPriority(Double(-index))
      }
      if let picked {
        let rows = rows(picked, profiles)
        UiTipPlace(place: plan.tip(picked)) {
          VStack(alignment: .leading, spacing: 2) {
            Text(axes[picked]).font(.ui(.caption, .medium))
            ForEach(rows) { profile in
              HStack(spacing: 6) {
                UiKey(color: profile.hue)
                Text(profile.name).foregroundStyle(Theme.secondary)
                Text(numbers.full(profile.values[picked])).monospacedDigit().fixedSize()
              }
            }
            .font(.ui(.caption))
          }
          .uiTip()
        }
        .transition(.opacity)
      }
    }
    .motion(Motion.fast, value: picked == nil)
    // The axes are read one after the other, and before the legend.
    .accessibilityElement(children: .contain)
    .contentShape(.rect)
    .gesture(SidewaysPan(isOn: true, moved: { if let next = plan.axis(at: $0) { self.picked = next } }, ended: { self.picked = nil }))
    .onTapGesture { point in
      guard let next = plan.axis(at: point) else { return }
      self.picked = next == picked ? nil : next
    }
  }

  /// The profiles on an axis, the highest first.
  private func rows(_ axis: Int, _ profiles: [Profile]) -> [Profile] {
    profiles.sorted { $0.values[axis] == $1.values[axis] ? $0.id < $1.id : $0.values[axis] > $1.values[axis] }
  }

  private func web(_ plan: RadarPlan, _ picked: Int?) -> some View {
    ZStack {
      Path { path in
        for ring in 1...5 { path.addPath(plan.outline(Double(ring) / 5)) }
      }
      .stroke(Theme.border, style: StrokeStyle(lineWidth: 1, lineJoin: .round))
      ForEach(0..<plan.web.count, id: \.self) { axis in
        Path { path in
          path.move(to: plan.center)
          path.addLine(to: plan.point(axis, 1))
        }
        .stroke(picked == axis ? Theme.foreground.opacity(0.45) : Theme.border, lineWidth: 1)
        .motion(Motion.fast, value: picked)
      }
    }
  }

  private func legend(_ profiles: [Profile]) -> some View {
    FlowLayout(spacing: 6, lineSpacing: 4) {
      ForEach(profiles) { profile in
        let isKept = kept == profile.id
        Button {
          kept = isKept ? nil : profile.id
        } label: {
          HStack(spacing: 6) {
            UiKey(color: profile.hue)
            Text(profile.name)
          }
          .padding(.horizontal, 8)
          .padding(.vertical, 4)
          .background(Theme.foreground.opacity(isKept ? 0.08 : 0), in: .rect(cornerRadius: 6, style: .continuous))
          .foregroundStyle(isKept ? Theme.foreground : Theme.secondary)
          .motion(Motion.fast, value: isKept)
          .frame(minHeight: 44)
          .contentShape(.rect)
        }
        .buttonStyle(.press)
        // The touch area keeps its 44 points; the line of the legend is not higher for it.
        .padding(.vertical, -11)
        .accessibilityAddTraits(isKept ? .isSelected : [])
        .accessibilityHint("Brings this one forward")
      }
    }
    .font(.ui(.caption))
    // The first key stands on the text line of the chart.
    .padding(.leading, -8)
    .sensoryFeedback(.selection, trigger: kept)
  }
}

/// The web, its labels and its height in a plot of one width.
nonisolated private struct RadarPlan {
  let web: UiRadarWeb
  let center: CGPoint
  let height: CGFloat
  let width: CGFloat
  let labels: [CGRect]
  /// The most lines of a label: as many as fit between two neighbors on one side, 3 at most. The tip has the whole name.
  let lines: Int
  /// How wide the words of each label are.
  private let wordWidths: [CGFloat]

  init(axes: [String], width: CGFloat, ruler: TextRuler) {
    let count = axes.count, sides = axes.indices.map { UiRadarWeb.side($0, of: count) }
    let words = zip(axes, sides).filter { $1 != .middle }.flatMap { $0.0.split(separator: " ") }
    let longest = words.map { ruler.size(String($0), .caption).width }.max() ?? 0
    // 1 point more, as the ruler keeps free where a text can wrap.
    let web = UiRadarWeb(count: count, width: width, longestWord: longest + 1)
    let x = axes.indices.map { width / 2 + web.labelPoint($0).x }
    let rooms = axes.indices.map { index -> CGFloat in
      switch sides[index] {
      case .middle: min(120, max(1, width))
      case .start: min(160, max(1, width - x[index]))
      case .end: min(160, max(1, x[index]))
      }
    }
    let gaps = zip(axes.indices, axes.indices.dropFirst()).filter { sides[$0] == sides[$1] && sides[$0] != .middle }
      .map { abs(web.labelPoint($1).y - web.labelPoint($0).y) }
    let line = ruler.size("A", .caption).height
    let lines = min(3, max(1, Int((gaps.min() ?? line * 3) / max(1, line))))
    let most = ruler.size(Array(repeating: "A", count: lines).joined(separator: "\n"), .caption).height
    let sizes = axes.indices.map { index in
      let size = ruler.size(axes[index], .caption, width: rooms[index])
      return CGSize(width: size.width, height: min(size.height, most))
    }
    let box = web.box(heights: sizes.map { Double($0.height) })
    labels = axes.indices.map { index in
      let left =
        switch sides[index] {
        case .middle: x[index] - rooms[index] / 2
        case .start: x[index]
        case .end: x[index] - rooms[index]
        }
      return CGRect(
        x: left, y: box.center + web.labelTop(index, height: sizes[index].height), width: rooms[index],
        height: sizes[index].height)
    }
    wordWidths = sizes.map(\.width)
    self.lines = lines
    self.web = web
    self.width = width
    center = CGPoint(x: width / 2, y: box.center)
    height = box.height
  }

  func point(_ axis: Int, _ share: Double) -> CGPoint {
    let way = UiRadarWeb.way(axis, of: web.count)
    return CGPoint(x: center.x + way.x * web.radius * share, y: center.y + way.y * web.radius * share)
  }

  func outline(_ share: Double) -> Path {
    RadarOutline(shares: UiVector(Array(repeating: share, count: web.count)), center: center, web: web)
      .path(in: .zero)
  }

  func alignment(_ axis: Int) -> (text: TextAlignment, box: Alignment) {
    switch UiRadarWeb.side(axis, of: web.count) {
    case .middle: (.center, .center)
    case .start: (.leading, .leading)
    case .end: (.trailing, .trailing)
    }
  }

  func axis(at point: CGPoint) -> Int? { web.nearest(x: point.x - center.x, y: point.y - center.y) }

  /// In a narrow plot the tip stands on the other side of the center, so the point and the finger on it stay free. In
  /// a wide one it stands outside the web, past the label.
  func tip(_ axis: Int) -> @Sendable (CGSize) -> CGPoint {
    let way = UiRadarWeb.way(axis, of: web.count), label = labels[axis], words = wordWidths[axis]
    let side = UiRadarWeb.side(axis, of: web.count), center = center, radius = web.radius
    let width = width, height = height
    return { tip in
      guard width >= 480 else {
        return CGPoint(
          x: center.x - way.x * radius * 0.55 - tip.width / 2, y: center.y - way.y * radius * 0.55 - tip.height / 2)
      }
      let gap = 6.0, beside = label.midY - tip.height / 2
      let past = side == .middle ? label.midX + words / 2 + gap * 2 : label.minX + words + gap * 2
      if side == .middle { return CGPoint(x: past, y: beside) }
      let over = way.y < 0 ? label.minY - gap - tip.height : label.maxY + gap
      if over >= 0, over + tip.height <= height {
        return CGPoint(x: side == .start ? label.minX : label.maxX - tip.width, y: over)
      }
      return CGPoint(x: side == .start ? past : label.maxX - words - gap * 2 - tip.width, y: beside)
    }
  }
}

nonisolated private struct RadarOutline: Shape {
  var shares: UiVector
  let center: CGPoint
  let web: UiRadarWeb

  var animatableData: UiVector {
    get { shares }
    set { shares = newValue }
  }

  func path(in rect: CGRect) -> Path {
    // All values 0: a round join would draw a dot.
    guard shares.values.contains(where: { $0 > 0.0005 }) else { return Path() }
    return Path { path in
      path.addLines(
        (0..<web.count).map { axis in
          let way = UiRadarWeb.way(axis, of: web.count), reach = web.radius * shares[axis]
          return CGPoint(x: center.x + way.x * reach, y: center.y + way.y * reach)
        })
      path.closeSubpath()
    }
  }
}
