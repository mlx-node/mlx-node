import PortatoKit
import SwiftUI

/// A way with its stops: a map when it is known where they are, a chip for each stop, and a card for the picked one.
struct UiRouteView: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiCardTitle) private var card
  @State private var move: SketchMove?
  /// A map that comes back with its tab stands still.
  @State private var isLive: Bool

  init(part: UiPart, scope: UiScope) {
    (self.part, self.scope) = (part, scope)
    _isLive = State(initialValue: scope.fence == nil)
  }

  /// A stop of the route with its node.
  struct Stop: Identifiable, Equatable {
    let part: UiPart
    /// The number of its place.
    let number: Int
    let place: Int
    var id: String { part.id }
    var name: String { part.node.string("name") ?? "" }
    var way: UiWay? { part.node.string("by").flatMap(UiWay.init) }
    var leg: String? { part.node.string("leg") }
    var time: String { part.node.string("time") ?? "" }
    var tone: Tone { Tone(ui: part.node.props["tone"]) }
    var find: String { part.node.string("find") ?? name }
    var waySpoken: String? { UiWay.spoken(way, leg: leg) }

    /// What VoiceOver says after a pick.
    var spoken: String {
      let texts = UiPart.flat(part.kids).filter { $0.node.tag == "Text" }.map { $0.node.words() }
      let words = texts.map { String(MarkdownInline.parse($0).characters) }
      return ([name, time, waySpoken ?? ""] + words).filter { !$0.isEmpty }.joined(separator: ", ")
    }
  }

  var body: some View {
    let route = UiRoute(part.node), title = part.node.chartTitle(card: card) ?? ""
    let kids = Dictionary(part.kids.map { ($0.id, $0) }) { first, _ in first }
    let stops = route.stops.compactMap { stop in
      kids[stop.id].map { Stop(part: $0, number: stop.place + 1, place: stop.place) }
    }
    let broken = part.kids.filter { $0.node.tag == "Broken" }
    VStack(alignment: .leading, spacing: 8) {
      if !stops.isEmpty || !title.isEmpty {
        VStack(alignment: .leading, spacing: card == nil ? 16 : 12) {
          if !title.isEmpty {
            if card == nil {
              CardHeading(title: title).fixedSize(horizontal: false, vertical: true)
            } else {
              Text(title).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            }
          }
          if !stops.isEmpty { inside(route, stops) }
        }
        .frame(idealWidth: UiPlotFrame.ideal, maxWidth: .infinity, alignment: .leading)
        .modifier(OwnCard(isOn: card == nil))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(part.node.chartName(card: nil, else: "Route"))
      }
      if !broken.isEmpty { UiKids(parts: broken, scope: scope) }
    }
  }

  private func inside(_ route: UiRoute, _ stops: [Stop]) -> some View {
    let kept = scope.opened.steps[part.id]
    let shown = stops.first { $0.id == kept } ?? stops[0]
    return VStack(alignment: .leading, spacing: 0) {
      UiSketch(
        route: route,
        stops: stops.map { SketchStop(id: $0.id, place: $0.place, way: $0.way, leg: $0.leg, tone: $0.tone) },
        picked: shown.id, move: move, arrival: { isLive ? scope.arrivals.delay($0) : nil },
        pick: { pick($0, stops, from: shown.id) })
      StopStrip(stops: stops, picked: shown.id, arrival: { isLive ? scope.arrivals.delay($0) : nil }) {
        pick($0, stops, from: shown.id)
      }
      StopCard(stops: stops, shown: shown.id, scope: scope).padding(.top, 4)
    }
    .sensoryFeedback(.selection, trigger: move)
  }

  private func pick(_ id: String, _ stops: [Stop], from shown: String) {
    guard id != shown, let stop = stops.first(where: { $0.id == id }) else { return }
    move = SketchMove(stop: id, count: (move?.count ?? 0) + 1)
    scope.opened.steps[part.id] = id
    AccessibilityNotification.Announcement(stop.spoken).post()
  }
}

/// The surface of a part that stands in no card.
struct OwnCard: ViewModifier {
  let isOn: Bool

  func body(content: Content) -> some View {
    if isOn { content.padding(16).card(radius: Theme.cardRadius) } else { content }
  }
}

// MARK: Chips

/// The stops in the order of the trip, each with the number of its place. The row is as wide as the card, and fades at
/// an end that has more.
private struct StopStrip: View {
  let stops: [UiRouteView.Stop]
  let picked: String
  let arrival: (String) -> Double?
  let pick: (String) -> Void
  @Environment(\.uiBeside) private var isBeside
  @Environment(\.accessibilityReduceMotion) private var reduce
  @ScaledMetric(relativeTo: .subheadline) private var widest: CGFloat = 240

  /// Where each chip is. A matched geometry would let the fill grow into place when the map comes back with its tab.
  private struct Chips: PreferenceKey {
    static let defaultValue: [String: Anchor<CGRect>] = [:]
    static func reduce(value: inout [String: Anchor<CGRect>], nextValue: () -> [String: Anchor<CGRect>]) {
      value.merge(nextValue()) { $1 }
    }
  }

  var body: some View {
    PickScroll(picked: picked, first: stops.first?.id, edge: isBeside ? 0 : 16) {
      HStack(spacing: 4) {
        ForEach(stops) { stop in
          StopChip(stop: stop, isPicked: stop.id == picked, widest: widest, delay: { arrival(stop.id) }) {
            pick(stop.id)
          }
          .anchorPreference(key: Chips.self, value: .bounds) { [stop.id: $0] }
        }
      }
      .backgroundPreferenceValue(Chips.self) { chips in
        GeometryReader { row in
          if let chip = chips[picked].map({ row[$0] }) {
            Capsule().fill(Theme.picked)
              .frame(width: chip.width, height: max(0, chip.height - 8))
              .offset(x: chip.minX, y: chip.minY + 4)
              .animation(reduce ? nil : Motion.morph, value: picked)
          }
        }
        .accessibilityHidden(true)
      }
    }
    .accessibilityElement(children: .contain)
    .accessibilityLabel("Stops")
  }
}

private struct StopChip: View {
  let stop: UiRouteView.Stop
  let isPicked: Bool
  let widest: CGFloat
  let delay: () -> Double?
  let pick: () -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    Button(action: pick) {
      HStack(spacing: 6) {
        Text("\(stop.number)").monospacedDigit().foregroundStyle(Theme.tertiary)
        CappedWidth(limit: widest) { Text(stop.name).lineLimit(1) }
          .foregroundStyle(isPicked ? Theme.foreground : Theme.secondary)
          .animation(Motion.pick(Motion.fast, reduce: reduce), value: isPicked)
      }
      .font(.ui(.subheadline))
      .padding(.horizontal, 12)
      .padding(.vertical, 10)
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel("Stop \(stop.number): \(stop.name)")
    .accessibilityAddTraits(isPicked ? .isSelected : [])
    .modifier(FadeIn(delay: delay))
  }
}

// MARK: Card

/// What there is to know about one stop. The words change in their place, and the height goes with them. A stop that
/// was seen stays drawn, so that its parts keep their own state.
private struct StopCard: View {
  let stops: [UiRouteView.Stop]
  let shown: String
  let scope: UiScope
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var seen = SeenStops()

  var body: some View {
    let faces = seen.see(shown, of: stops)
    FaceHeight(shares: UiVector(faces.map { $0.stop.id == shown ? 1 : 0 })) {
      ForEach(faces, id: \.stop.id) { face in
        StopFace(stop: face.stop, isShown: face.stop.id == shown, comes: face.comes, scope: scope)
      }
    }
    // With Reduce Motion a short fade would still move what is under the card.
    .animation(reduce ? nil : Motion.smooth, value: shown)
    // A badge stands out over the line of the name.
    .padding(.top, 16)
    .clipped()
    .padding(.horizontal, 16)
    .padding(.bottom, 4)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card(radius: Theme.panelRadius)
  }
}

/// The stops that were on the card, in the order of their first look: a face keeps its place in the list.
private final class SeenStops {
  private var ids: [String] = []

  func see(_ shown: String, of stops: [UiRouteView.Stop]) -> [(stop: UiRouteView.Stop, comes: Bool)] {
    if !ids.contains(shown) { ids.append(shown) }
    return ids.enumerated().compactMap { index, id in
      stops.first { $0.id == id }.map { (stop: $0, comes: index > 0) }
    }
  }
}

/// Faces in one place. It is as high as the one that shows, also on the way from one to another.
@Animatable
private struct FaceHeight: Layout {
  var shares: UiVector

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let sizes = subviews.map { $0.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil)) }
    let all = sizes.indices.reduce(0) { $0 + shares[$1] }
    let height = sizes.enumerated().reduce(0) { $0 + $1.element.height * shares[$1.offset] }
    return CGSize(width: sizes.map(\.width).max() ?? 0, height: all > 0 ? max(0, height / all) : 0)
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews { view.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: nil)) }
  }
}

private struct StopFace: View {
  let stop: UiRouteView.Stop
  let isShown: Bool
  let scope: UiScope
  @Environment(\.accessibilityReduceMotion) private var reduce
  @ScaledMetric(relativeTo: .footnote) private var icon: CGFloat = 15
  @State private var isIn: Bool

  /// `comes`: it takes the place of another one.
  init(stop: UiRouteView.Stop, isShown: Bool, comes: Bool, scope: UiScope) {
    (self.stop, self.isShown, self.scope) = (stop, isShown, scope)
    _isIn = State(initialValue: !comes)
  }

  var body: some View {
    let isClear = isShown && isIn
    let isLong = Self.columns(stop.time) > 20
    VStack(alignment: .leading, spacing: 12) {
      VStack(alignment: .leading, spacing: 2) {
        FaceHead {
          Text(stop.name).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityAddTraits(.isHeader)
          if !stop.time.isEmpty, !isLong {
            Badge(tone: stop.tone) { Text(stop.time).lineLimit(nil).fixedSize(horizontal: false, vertical: true) }
          }
        }
        if isLong {
          Text(stop.time).font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
        if let words = stop.leg ?? stop.way?.words {
          HStack(alignment: .firstTextBaseline, spacing: 6) {
            if let way = stop.way {
              WayIcon(way: way, side: icon).foregroundStyle(Theme.tertiary)
                .alignmentGuide(.firstTextBaseline) { $0.height * 0.82 }
            }
            Text(words).monospacedDigit().foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
              .accessibilityLabel(stop.waySpoken ?? words)
          }
          .font(.ui(.footnote))
        }
      }
      if !stop.part.kids.isEmpty {
        VStack(alignment: .leading, spacing: 12) { UiRows(parts: stop.part.kids, scope: scope, gap: 12) }
          .environment(\.uiCardTitle, stop.name)
          .environment(\.uiTextStyle, .subheadline)
          .environment(\.uiHugs, false)
          .environment(\.uiBeside, false)
      }
      Button { MapApp.open(stop.find) } label: {
        HStack(spacing: 8) {
          Image(systemName: "mappin.and.ellipse").imageScale(.small)
          Text("Open in Maps")
        }
        .font(.ui(.subheadline))
        .foregroundStyle(Theme.secondary)
        .padding(.vertical, 10)
        .frame(minHeight: 44)
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      .padding(.top, -6)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .animation(Motion.pick(isShown ? Motion.reveal : Motion.fast, reduce: reduce)) {
      $0.opacity(isClear ? 1 : 0).blur(radius: isClear || reduce ? 0 : 2)
    }
    .allowsHitTesting(isShown)
    .accessibilityElement(children: .contain)
    .accessibilityLabel(stop.name)
    .accessibilityHidden(!isShown)
    .onAppear { isIn = true }
  }
}

extension StopFace {
  /// The width of words in narrow letters: a Chinese one is two wide.
  static func columns(_ text: String) -> Int {
    text.unicodeScalars.reduce(0) { $0 + ($1.value > 0x2E80 ? 2 : 1) }
  }
}

/// A name and, at the end of its first line, a badge. A badge that needs half of the row stands under the name.
private struct FaceHead: Layout {
  private struct Places {
    var size: CGSize
    var name: ProposedViewSize
    var badge: CGPoint
  }

  nonisolated private func places(_ subviews: Subviews, _ width: CGFloat?) -> Places {
    guard let name = subviews.first else { return Places(size: .zero, name: .zero, badge: .zero) }
    let width = width.flatMap { $0.isFinite ? $0 : nil }
    let whole = ProposedViewSize(width: width, height: nil)
    guard subviews.count > 1 else { return Places(size: name.sizeThatFits(whole), name: whole, badge: .zero) }
    let badge = subviews[1].sizeThatFits(whole)
    if let width, badge.width > width / 2 {
      let size = name.sizeThatFits(whole)
      return Places(
        size: CGSize(width: width, height: size.height + 4 + badge.height), name: whole,
        badge: CGPoint(x: 0, y: size.height + 4))
    }
    let rest = ProposedViewSize(width: width.map { $0 - badge.width - 12 }, height: nil)
    let size = name.dimensions(in: rest), middle = min(size.height, size[.firstTextBaseline] * 1.24) / 2
    let row = width ?? size.width + 12 + badge.width
    return Places(
      size: CGSize(width: row, height: max(size.height, middle + badge.height / 2)), name: rest,
      badge: CGPoint(x: row - badge.width, y: middle - badge.height / 2))
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    places(subviews, proposal.width).size
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    let places = places(subviews, bounds.width)
    subviews.first?.place(at: bounds.origin, proposal: places.name)
    guard subviews.count > 1 else { return }
    subviews[1].place(
      at: CGPoint(x: bounds.minX + places.badge.x, y: bounds.minY + places.badge.y),
      proposal: ProposedViewSize(width: bounds.width, height: nil))
  }
}
