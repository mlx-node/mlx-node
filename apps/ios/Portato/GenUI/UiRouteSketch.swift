import PortatoKit
import SwiftUI

/// The numbers of the map of a route.
private nonisolated enum SketchLook {
  static let widest: CGFloat = 560
  /// The side of a place, and of what a finger hits.
  static let dot = UiRouteLabels.dot * 2
  static let touch: CGFloat = 44
  /// A name or the words of a leg are at most this wide.
  static let words: CGFloat = 132
  /// Words that must stand further than this from what they go with do not glide there: they come in anew.
  static let far = 12.0
}

/// A stop as the map needs it.
struct SketchStop: Equatable, Identifiable {
  let id: String
  /// An index into the places.
  let place: Int
  let way: UiWay?
  let leg: String?
  let tone: Tone
}

/// A stop that somebody picked: `count` tells one pick from the next.
struct SketchMove: Equatable {
  let stop: String
  let count: Int
}

/// The map of a route: areas, a line for each leg, a numbered circle for each place, and the words that have room. It
/// opens over stops that were there before it.
struct UiSketch: View {
  let route: UiRoute
  let stops: [SketchStop]
  let picked: String?
  let move: SketchMove?
  /// When a stop of the newest batch comes in; nil for one that is there.
  let arrival: (String) -> Double?
  let pick: (String) -> Void
  /// Under the map.
  static let below: CGFloat = 8
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let height = route.height
    SketchStage(ratio: height ?? 0, open: height == nil ? 0 : 1, below: Self.below) {
      if let height {
        GeometryReader { proxy in
          SketchMap(
            route: route, height: height, stops: stops, picked: picked, move: move, width: proxy.size.width,
            arrival: arrival, pick: pick)
        }
        .background { SketchGround() }
        .clipShape(.rect(cornerRadius: Theme.panelRadius, style: .continuous))
        // Over the areas, so that they end at the edge.
        .overlay {
          RoundedRectangle(cornerRadius: Theme.panelRadius, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
        }
        .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
        .accessibilityElement()
        .accessibilityLabel(spoken)
        .accessibilityAddTraits(.isImage)
      }
    }
    .clipped()
    .opacity(height == nil ? 0 : 1)
    .animation(reduce ? nil : Motion.smooth, value: height)
    .frame(maxWidth: SketchLook.widest)
    .frame(maxWidth: .infinity)
  }

  private var spoken: String {
    (["Sketch map with \(route.places.count) places"] + route.areas.compactMap(\.name)).joined(separator: ", ")
  }
}

/// The height of a map follows from its width.
@Animatable
private struct SketchStage: Layout {
  var ratio: Double
  /// The share of the height that is open.
  var open: Double
  @AnimatableIgnored var below: CGFloat

  nonisolated private func width(_ proposal: ProposedViewSize) -> CGFloat {
    let width = proposal.width ?? UiPlotFrame.ideal
    return min(SketchLook.widest, width.isFinite ? width : UiPlotFrame.ideal)
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let width = width(proposal)
    return CGSize(width: width, height: max(0, (width * ratio + below) * open))
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews {
      view.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: bounds.width * ratio))
    }
  }
}

/// A quiet grid of dots.
struct DotGrid: View {
  let color: Color
  /// The side that the first column stands at.
  var isFromEnd = false
  private static let step: CGFloat = 12

  var body: some View {
    Canvas { context, size in
      let dots = Path { path in
        for y in stride(from: Self.step / 2, to: size.height + 1, by: Self.step) {
          for x in stride(from: Self.step / 2, to: size.width + 1, by: Self.step) {
            let x = isFromEnd ? size.width - x : x
            path.addEllipse(in: CGRect(x: x - 0.75, y: y - 0.75, width: 1.5, height: 1.5))
          }
        }
      }
      context.fill(dots, with: .color(color))
    }
    .accessibilityHidden(true)
    .allowsHitTesting(false)
  }
}

private struct SketchGround: View {
  var body: some View { DotGrid(color: Theme.foreground.opacity(0.13)).background(Theme.muted) }
}

/// The colors of what is on the ground of a map.
private struct SketchInk {
  let isDark: Bool

  var water: Color { (isDark ? Theme.muted : Theme.surface).mix(with: Theme.info, by: isDark ? 0.2 : 0.16) }
  /// See-through: a park has the dots of the land.
  var park: Color { Theme.success.opacity(0.14) }

  func fill(_ kind: UiRoute.Area.Kind) -> Color { kind == .water ? water : park }
  func name(_ kind: UiRoute.Area.Kind) -> Color {
    Theme.tertiary.mix(with: kind == .water ? Theme.info : Theme.success, by: 0.7)
  }
  /// What is under a name: a line behind it does not touch the letters.
  func halo(_ kind: UiRoute.Area.Kind?) -> Color {
    switch kind {
    case nil: Theme.muted
    case .water: water
    case .park: Theme.muted.mix(with: Theme.success, by: 0.13)
    }
  }
}

// MARK: Where things stand

/// The sizes of the words, and all places that follow from them, for one width and one text size.
private struct SketchPlan: Equatable {
  struct Input: Equatable {
    let route: UiRoute
    let height: Double
    let stops: [SketchStop]
    let width: CGFloat
    let typeSize: DynamicTypeSize
  }

  /// Words beside a place, a leg or an area.
  struct Label: Equatable {
    /// From the point they go with.
    let offset: CGPoint
    let size: CGSize

    var middle: CGPoint { CGPoint(x: offset.x + size.width / 2, y: offset.y + size.height / 2) }

    init(_ box: CGRect, from point: CGPoint) {
      offset = CGPoint(x: box.minX.rounded() - point.x, y: box.minY.rounded() - point.y)
      size = box.size
    }
  }

  let points: [CGPoint]
  let legs: [UiLeg]
  let areas: [[CGPoint]]
  let marks: [UiRouteLabels.Mark?]
  /// For each label that has room.
  let labels: [String: Label]
  /// What is under the name of each place.
  let under: [UiRoute.Area.Kind?]
  let corner: UiRouteLabels.Corner
  let cells: [[CGPoint]]
  let look: MarkLook

  static func name(_ place: String) -> String { "name \(place)" }
  static func mark(_ stop: String) -> String { "mark \(stop)" }
  static func area(_ index: Int) -> String { "area \(index)" }
  static func middle(_ shape: [CGPoint]) -> CGPoint {
    let count = CGFloat(max(1, shape.count))
    return CGPoint(x: shape.reduce(0) { $0 + $1.x } / count, y: shape.reduce(0) { $0 + $1.y } / count)
  }

  init(_ input: Input) {
    let route = input.route, stops = input.stops, width = input.width
    let ruler = TextRuler(typeSize: input.typeSize), look = MarkLook(typeSize: input.typeSize)
    let map = CGSize(width: width, height: (input.height * width).rounded())
    func words(_ text: String) -> CGSize {
      let size = ruler.size(text, .caption, isTabular: false)
      return CGSize(width: min(SketchLook.words, size.width), height: size.height)
    }
    let points = route.places.map { CGPoint(x: ($0.at.x * width).rounded(), y: ($0.at.y * width).rounded()) }
    let legs = UiRouteLabels.legs(points, stops: stops.map(\.place))
    let areas = route.areas.map { $0.shape.map { CGPoint(x: $0.x * width, y: $0.y * width) } }
    let names = UiRouteLabels.names(in: map, points: points, sizes: route.places.map { words($0.name) }, legs: legs)
    let marks = UiRouteLabels.marks(
      in: map, points: points,
      sizes: stops.dropFirst().map { stop in
        guard stop.way != nil || stop.leg != nil else { return nil }
        return look.size(stop.leg.map { words($0).width }, hasIcon: stop.way != nil)
      }, icon: look.side, legs: legs, names: names)
    let taken = names + marks.map { $0?.box }
    let areaNames = UiRouteLabels.areaNames(
      in: map, areas: areas, sizes: route.areas.map { $0.name.map(words) }, points: points, legs: legs, taken: taken)
    var labels: [String: Label] = [:]
    for (index, box) in names.enumerated() {
      if let box { labels[Self.name(route.places[index].name)] = Label(box, from: points[index]) }
    }
    for (index, mark) in marks.enumerated() {
      if let mark { labels[Self.mark(stops[index + 1].id)] = Label(mark.box, from: legs[index].point(0.5)) }
    }
    for (index, box) in areaNames.enumerated() {
      if let box { labels[Self.area(index)] = Label(box, from: Self.middle(areas[index])) }
    }
    self.points = points
    self.legs = legs
    self.areas = areas
    self.marks = marks
    self.labels = labels
    self.look = look
    under = names.map { box in
      box.flatMap { box in
        let middle = CGPoint(x: box.midX, y: box.midY)
        return areas.lastIndex { UiRouteLabels.holds($0, middle) }.map { route.areas[$0].kind }
      }
    }
    corner = UiRouteLabels.corner(
      in: map, size: words(Self.sketch), points: points, legs: legs, taken: taken + areaNames)
    cells = UiRouteLabels.cells(points, reach: SketchLook.touch / 2)
  }

  static let sketch = "Sketch"
}

/// The mark in the middle of a leg grows with the text.
private struct MarkLook: Equatable {
  /// A disc with only the icon, and the height of a mark with words.
  let side: CGFloat
  let icon: CGFloat

  init(typeSize: DynamicTypeSize) {
    let scale = UIFontMetrics(forTextStyle: .caption1).scaledValue(
      for: 1, compatibleWith: UITraitCollection(preferredContentSizeCategory: UIContentSizeCategory(typeSize)))
    side = (20 * scale).rounded()
    icon = 14 * scale
  }

  func size(_ words: CGFloat?, hasIcon: Bool) -> CGSize {
    guard let words else { return CGSize(width: side, height: side) }
    return CGSize(width: (hasIcon ? 7 + icon + 4 : 7) + words + 9, height: side)
  }
}

/// What the map worked out, and where its words stood.
private final class SketchMemory {
  struct Spot {
    var label: SketchPlan.Label
    var isHidden: Bool
    /// Another number is another place: the words come in anew.
    var turn = 0
  }

  private var last: (input: SketchPlan.Input, plan: SketchPlan)?
  private(set) var spots: [String: Spot] = [:]
  /// The newest plan is for another width or text size: nothing glides to it.
  private(set) var isResized = false

  func plan(_ input: SketchPlan.Input) -> SketchPlan {
    if let last, last.input == input { return last.plan }
    let plan = SketchPlan(input)
    isResized = last.map { $0.input.width != input.width || $0.input.typeSize != input.typeSize } ?? true
    let before = spots
    spots = before.mapValues { Spot(label: $0.label, isHidden: true, turn: $0.turn) }
    for (key, label) in plan.labels {
      let old = before[key], from = old?.label.middle ?? label.middle
      let isFar = hypot(from.x - label.middle.x, from.y - label.middle.y) > SketchLook.far
      let comesAnew = old?.isHidden == false && !isResized && isFar
      spots[key] = Spot(label: label, isHidden: false, turn: (old?.turn ?? 0) + (comesAnew ? 1 : 0))
    }
    last = (input, plan)
    return plan
  }
}

// MARK: Map

private struct SketchMap: View {
  let route: UiRoute
  let height: Double
  let stops: [SketchStop]
  let picked: String?
  let move: SketchMove?
  let width: CGFloat
  let arrival: (String) -> Double?
  let pick: (String) -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Environment(\.dynamicTypeSize) private var typeSize
  @Environment(\.colorScheme) private var scheme
  @State private var memory = SketchMemory()
  @State private var landed: SketchMove?

  /// The place a stop goes to is there when its line has come to it.
  private func arrivalOfPlace(_ index: Int) -> Double? {
    guard let stop = stops.firstIndex(where: { $0.place == index }) else { return nil }
    return arrival(stops[stop].id).map { $0 + (stop == 0 || reduce ? 0 : Motion.traceTime) }
  }

  var body: some View {
    let plan = memory.plan(
      SketchPlan.Input(route: route, height: height, stops: stops, width: width, typeSize: typeSize))
    let ink = SketchInk(isDark: scheme == .dark), spots = memory.spots
    let now = stops.firstIndex { $0.id == picked } ?? 0, ways = Array(stops.dropFirst())
    ZStack(alignment: .topLeading) {
      ForEach(Array(plan.areas.enumerated()), id: \.offset) { index, shape in
        AreaShape(points: shape).fill(ink.fill(route.areas[index].kind))
          .transition(.opacity.animation(Motion.pick(Motion.standard, reduce: reduce)))
      }
      ForEach(ways) { stop in
        if let index = stops.firstIndex(of: stop), index > 0 {
          LegLine(
            shape: LegShape(plan.legs[index - 1]), dashes: stop.way?.dashes ?? [],
            isLit: now == index || now == index - 1, delay: { arrival(stop.id) }
          )
          .transition(.asymmetric(insertion: .identity, removal: .opacity.animation(Motion.fast)))
        }
      }
      if let move, move != landed, !reduce, let index = stops.firstIndex(where: { $0.id == move.stop }) {
        TripDot(way: index > 0 ? LegShape(plan.legs[index - 1]) : nil) { landed = move }.id(move.count)
      }
      ForEach(Array(route.areas.enumerated()), id: \.offset) { index, area in
        if let name = area.name, let spot = spots[SketchPlan.area(index)] {
          Spotted(spot: spot, from: SketchPlan.middle(plan.areas[index]), delay: { nil }) {
            SketchName(text: name, color: ink.name(area.kind), halo: ink.halo(area.kind))
          }
        }
      }
      ForEach(ways) { stop in
        if let index = stops.firstIndex(of: stop), index > 0, let spot = spots[SketchPlan.mark(stop.id)] {
          let words = plan.marks[index - 1]?.hasWords == false ? nil : stop.leg
          Spotted(
            spot: spot, isOff: words == nil && stop.way == nil, from: plan.legs[index - 1].point(0.5),
            delay: { arrival(stop.id).map { $0 + (reduce ? 0 : Motion.traceTime / 2) } }
          ) {
            LegMark(way: stop.way, words: words, look: plan.look, isLit: now == index || now == index - 1)
          }
        }
      }
      ForEach(Array(route.places.enumerated()), id: \.element.name) { index, place in
        if let spot = spots[SketchPlan.name(place.name)] {
          Spotted(spot: spot, from: plan.points[index], delay: { arrivalOfPlace(index) }) {
            SketchName(
              text: place.name, color: stops[now].place == index ? Theme.foreground : Theme.secondary,
              halo: ink.halo(plan.under[index]))
          }
        }
      }
      ForEach(Array(route.places.enumerated()), id: \.element.name) { index, place in
        let visits = stops.filter { $0.place == index }, point = plan.points[index]
        let corner = CGPoint(x: point.x - SketchLook.touch / 2, y: point.y - SketchLook.touch / 2)
        Button { press(index, now) } label: {
          PlaceDot(
            number: index + 1, tone: visits.first { $0.tone != .neutral }?.tone ?? .neutral,
            isPicked: stops[now].place == index,
            ping: landed.flatMap { move in visits.contains { $0.id == move.stop } ? move.count : nil },
            delay: { arrivalOfPlace(index) })
        }
        .buttonStyle(
          PlacePress(cell: plan.cells[index].map { CGPoint(x: $0.x - corner.x, y: $0.y - corner.y) }))
        .offset(x: corner.x, y: corner.y)
        .transition(.asymmetric(insertion: .identity, removal: .opacity.animation(Motion.exit)))
      }
      Text(SketchPlan.sketch)
        .font(.ui(.caption))
        .foregroundStyle(Theme.tertiary)
        .fixedSize()
        .padding(8)
        .frame(width: width, height: (height * width).rounded(), alignment: plan.corner.alignment)
        .animation(nil, value: plan.corner)
        .allowsHitTesting(false)
    }
    .frame(width: width, height: (height * width).rounded(), alignment: .topLeading)
    .animation(reduce || memory.isResized ? nil : Motion.smooth, value: plan)
  }

  /// A place with more than one visit: each press goes to the next one.
  private func press(_ place: Int, _ now: Int) {
    let visits = stops.indices.filter { stops[$0].place == place }
    guard let first = visits.first else { return }
    let next = stops[now].place == place ? visits.first { $0 > now } ?? first : first
    pick(stops[next].id)
  }
}

extension UiRouteLabels.Corner {
  fileprivate var alignment: Alignment {
    switch self {
    case .bottomEnd: .bottomTrailing
    case .bottomStart: .bottomLeading
    case .topEnd: .topTrailing
    case .topStart: .topLeading
    }
  }
}

// MARK: Marks

/// A closed curve through all points: at each one it goes in the direction of the line between its neighbors. The
/// handles follow the length of their side, so sides of very different length make no loops.
nonisolated private struct AreaShape: Shape {
  var points: [CGPoint]
  /// The share of a side that the handles at its ends are long.
  private static let soft = 0.3

  init(points: [CGPoint]) { self.points = points }

  var animatableData: UiVector {
    get { UiVector(points.flatMap { [$0.x, $0.y] }) }
    set { points = points.indices.map { CGPoint(x: newValue[$0 * 2], y: newValue[$0 * 2 + 1]) } }
  }

  func path(in rect: CGRect) -> Path {
    let count = points.count
    guard count > 2 else { return Path() }
    let ways = points.indices.map { index in
      let before = points[(index + count - 1) % count], after = points[(index + 1) % count]
      let length = hypot(after.x - before.x, after.y - before.y), far = length == 0 ? 1 : length
      return CGPoint(x: (after.x - before.x) / far, y: (after.y - before.y) / far)
    }
    return Path { path in
      path.move(to: points[0])
      for (index, p) in points.enumerated() {
        let next = (index + 1) % count, q = points[next], reach = hypot(q.x - p.x, q.y - p.y) * Self.soft
        path.addCurve(
          to: q, control1: CGPoint(x: p.x + ways[index].x * reach, y: p.y + ways[index].y * reach),
          control2: CGPoint(x: q.x - ways[next].x * reach, y: q.y - ways[next].y * reach))
      }
      path.closeSubpath()
    }
  }
}

nonisolated private struct LegShape: Shape {
  var from: CGPoint
  var over: CGPoint
  var to: CGPoint

  init(_ leg: UiLeg) { (from, over, to) = (leg.a, leg.c, leg.b) }

  var animatableData: UiVector {
    get { UiVector([from.x, from.y, over.x, over.y, to.x, to.y]) }
    set {
      from = CGPoint(x: newValue[0], y: newValue[1])
      over = CGPoint(x: newValue[2], y: newValue[3])
      to = CGPoint(x: newValue[4], y: newValue[5])
    }
  }

  func path(in rect: CGRect) -> Path {
    Path { path in
      path.move(to: from)
      path.addQuadCurve(to: to, control: over)
    }
  }

  func point(_ t: Double) -> CGPoint {
    let u = 1 - t
    return CGPoint(
      x: u * u * from.x + 2 * u * t * over.x + t * t * to.x, y: u * u * from.y + 2 * u * t * over.y + t * t * to.y)
  }
}

/// A leg draws itself from its start to its end. The dashes stay where they are.
private struct LegLine: View {
  let shape: LegShape
  let dashes: [CGFloat]
  let isLit: Bool
  let delay: () -> Double?
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var share = 1.0
  @State private var isSeen = false

  var body: some View {
    shape.trim(from: 0, to: reduce ? 1 : share)
      .stroke(style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: dashes))
      .animation(Motion.pick(Motion.standard, reduce: reduce)) {
        $0.foregroundStyle(isLit ? Theme.accent : Theme.tertiary)
      }
      .opacity(reduce ? share : 1)
      .onAppear {
        guard !isSeen else { return }
        isSeen = true
        guard let delay = delay() else { return }
        share = 0
        withAnimation(Motion.pick(Motion.trace, reduce: reduce).delay(delay)) { share = 1 }
      }
  }
}

/// Goes once along the leg to the stop that was picked.
private struct TripDot: View {
  /// Nil for the first stop, which no leg goes to.
  let way: LegShape?
  let landed: () -> Void
  @State private var share = 0.0

  var body: some View {
    ZStack {
      if let way {
        Circle().fill(Theme.accent).frame(width: 8, height: 8)
          .padding(2)
          .background(Theme.muted, in: .circle)
          .modifier(Along(way: way, share: share))
      }
    }
    .onAppear {
      guard way != nil else { return landed() }
      withAnimation(Motion.trip) { share = 1 } completion: { landed() }
    }
    .transition(.identity)
    .allowsHitTesting(false)
  }
}

private struct Along: ViewModifier, Animatable {
  var way: LegShape
  var share: Double

  nonisolated var animatableData: AnimatablePair<UiVector, Double> {
    get { AnimatablePair(way.animatableData, share) }
    set { (way.animatableData, share) = (newValue.first, newValue.second) }
  }

  func body(content: Content) -> some View {
    let point = way.point(share)
    content.offset(x: point.x - 6, y: point.y - 6)
  }
}

/// The numbered circle of a place.
private struct PlaceDot: View {
  let number: Int
  let tone: Tone
  let isPicked: Bool
  /// Another number sends the ring once more.
  let ping: Int?
  let delay: () -> Double?
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isIn = true
  @State private var isSeen = false

  var body: some View {
    ZStack {
      if let ping, !reduce { PingRing().id(ping).transition(.identity) }
      Circle().fill(isPicked ? Theme.accent : Theme.surface)
        .strokeBorder(isPicked ? Theme.accent : tone == .neutral ? Theme.tertiary : tone.color, lineWidth: 1.5)
        .overlay {
          Text("\(number)")
            .font(.ui(.caption2, .medium))
            .monospacedDigit()
            .foregroundStyle(isPicked ? Theme.background : Theme.foreground)
            .fixedSize()
            // The circle keeps its size, or places that stand close together would cover each other.
            .dynamicTypeSize(...DynamicTypeSize.xLarge)
        }
        .animation(Motion.pick(Motion.standard, reduce: reduce), value: isPicked)
        .scaleEffect(isIn || reduce ? 1 : 0.7)
        .opacity(isIn ? 1 : 0)
    }
    .frame(width: SketchLook.dot, height: SketchLook.dot)
    .frame(width: SketchLook.touch, height: SketchLook.touch)
    .onAppear {
      guard !isSeen else { return }
      isSeen = true
      guard let delay = delay() else { return }
      isIn = false
      withAnimation(Motion.pick(Motion.press, reduce: reduce).delay(delay)) { isIn = true }
    }
  }
}

private struct PingRing: View {
  @State private var isOut = false

  var body: some View {
    Circle().strokeBorder(Theme.accent, lineWidth: 1.5)
      .scaleEffect(isOut ? 1.9 : 1)
      .opacity(isOut ? 0 : 0.9)
      .onAppear { withAnimation(Motion.ping) { isOut = true } }
  }
}

/// A place gets smaller under the finger. The finger hits the nearest one, and only that one.
private struct PlacePress: ButtonStyle {
  let cell: [CGPoint]
  @Environment(\.accessibilityReduceMotion) private var reduce

  private struct Cell: Shape {
    let points: [CGPoint]
    nonisolated func path(in rect: CGRect) -> Path {
      Path { path in
        path.addLines(points)
        path.closeSubpath()
      }
    }
  }

  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .contentShape(Cell(points: cell))
      .scaleEffect(!reduce && configuration.isPressed ? 0.9 : 1)
      .opacity(reduce && configuration.isPressed ? 0.6 : 1)
      .motion(Motion.press, value: configuration.isPressed)
  }
}

/// How a leg is made, in its middle: the icon and the words, or only the icon.
private struct LegMark: View {
  let way: UiWay?
  let words: String?
  let look: MarkLook
  let isLit: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    HStack(spacing: 4) {
      if let way { WayIcon(way: way, side: words == nil ? look.icon * 12 / 14 : look.icon) }
      if let words { Text(words).font(.ui(.caption)).lineLimit(1) }
    }
    .padding(.leading, words == nil ? 0 : 7)
    .padding(.trailing, words == nil ? 0 : 9)
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .clipShape(.capsule)
    .foregroundStyle(isLit ? Theme.foreground : Theme.secondary)
    .background(Theme.surface, in: .capsule)
    .overlay { Capsule().strokeBorder(isLit ? Theme.borderStrong : Theme.border, lineWidth: 1) }
    .animation(Motion.pick(Motion.standard, reduce: reduce), value: isLit)
  }
}

private struct SketchName: View {
  let text: String
  let color: Color
  let halo: Color
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    Text(text)
      .font(.ui(.caption))
      .lineLimit(1)
      .frame(maxWidth: .infinity, alignment: .leading)
      .foregroundStyle(color)
      .animation(Motion.pick(Motion.standard, reduce: reduce), value: color)
      .shadow(color: halo, radius: 1)
      .shadow(color: halo, radius: 2)
  }
}

/// Words beside what they go with. With no room for them any more they fade out where they are.
private struct Spotted<Content: View>: View {
  let spot: SketchMemory.Spot
  /// The words say nothing in the room there is.
  var isOff = false
  /// Where that is.
  let from: CGPoint
  let delay: () -> Double?
  @ViewBuilder let content: Content
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let isShown = !spot.isHidden && !isOff
    // The place glides, and a new side of it is taken at once.
    ZStack(alignment: .topLeading) {
      content
        .frame(width: spot.label.size.width, height: spot.label.size.height)
        .modifier(FadeIn(delay: { spot.turn > 0 ? 0 : delay() }))
        .animation(Motion.pick(Motion.standard, reduce: reduce)) { $0.opacity(isShown ? 1 : 0) }
        .offset(x: spot.label.offset.x, y: spot.label.offset.y)
        .id(spot.turn)
        .transition(.identity)
    }
    // Or words that come while the place glides would wait at its end.
    .geometryGroup()
    .offset(x: from.x, y: from.y)
    .allowsHitTesting(false)
  }
}

/// Comes in once, when `delay` says; nil: it was there.
struct FadeIn: ViewModifier {
  let delay: () -> Double?
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isIn = true
  @State private var isSeen = false

  func body(content: Content) -> some View {
    content.opacity(isIn ? 1 : 0)
      .onAppear {
        guard !isSeen else { return }
        isSeen = true
        guard let delay = delay() else { return }
        isIn = false
        withAnimation(Motion.pick(Motion.standard, reduce: reduce).delay(delay)) { isIn = true }
      }
  }
}
