import PortatoKit
import SwiftUI

/// Events on a line, in the order of the answer. It stands on the grid of `Steps`.
struct UiTimeline: View {
  let part: UiPart
  let scope: UiScope
  /// From the baseline to the middle of the capitals.
  @ScaledMetric(relativeTo: .subheadline) private var rise: CGFloat = 5.5
  @ScaledMetric(relativeTo: .subheadline) private var column: CGFloat = 22
  @ScaledMetric(relativeTo: .subheadline) private var dot: CGFloat = 8

  var body: some View {
    let events = part.kids.filter { $0.node.tag == "Event" }
    TimelineLayout(column: column, rise: rise) {
      ForEach(events) { event in
        let way = event.node.way, side = way == nil ? dot : column
        EventDot(id: event.id, tone: Tone(ui: event.node.props["tone"]), way: way, side: side, arrivals: scope.arrivals)
          .arrives(event.id, scope)
        EventWords(event: event, way: way, scope: scope).arrives(event.id, scope)
      }
      ForEach(Array(zip(events, events.dropFirst())), id: \.1.id) { event, next in
        EventLine(id: next.id, way: event.node.way, tone: Tone(ui: event.node.props["tone"]), arrivals: scope.arrivals)
      }
    }
  }
}

extension UiNode {
  /// How somebody gets on from an event.
  fileprivate var way: UiWay? { string("by").flatMap(UiWay.init) }
}

/// For each event its dot and its words, then for each event but the first the line that comes down to it.
private struct TimelineLayout: Layout {
  let column: CGFloat
  let rise: CGFloat

  private struct Row {
    /// The top of the words, and the end of all of the row.
    var top: CGFloat
    var end: CGFloat
    /// The middle of the dot, and half of its height.
    var middle: CGFloat
    var half: CGFloat
  }

  nonisolated private var indent: CGFloat { column + 12 }

  nonisolated private func words(_ width: CGFloat?) -> ProposedViewSize {
    ProposedViewSize(width: width.map { max(0, $0 - indent) }, height: nil)
  }

  nonisolated private func rows(_ subviews: Subviews, _ width: CGFloat?) -> [Row] {
    let count = (subviews.count + 1) / 3
    var rows: [Row] = []
    var y: CGFloat = 0
    for index in 0..<count {
      let size = subviews[index * 2 + 1].dimensions(in: words(width))
      let half = subviews[index * 2].sizeThatFits(.unspecified).height / 2
      let middle = size[.firstTextBaseline] - rise
      // A disc is higher than the first line of the title.
      let top = y + max(0, half - middle)
      let end = max(top + size.height, top + middle + half)
      rows.append(Row(top: top, end: end, middle: top + middle, half: half))
      // Room for the line of a ride with only a title.
      y = end + 14 + (half * 2 > column - 1 ? 8 : 0)
    }
    return rows
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let count = (subviews.count + 1) / 3
    let width = proposal.width.flatMap { $0.isFinite ? $0 : nil }
    let widest = (0..<count).map { subviews[$0 * 2 + 1].sizeThatFits(.unspecified).width }.max() ?? 0
    return CGSize(width: width ?? indent + widest, height: rows(subviews, width).last?.end ?? 0)
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    let rows = rows(subviews, bounds.width)
    let x = bounds.minX + column / 2
    for (index, row) in rows.enumerated() {
      subviews[index * 2].place(at: CGPoint(x: x, y: bounds.minY + row.middle), anchor: .center, proposal: .unspecified)
      subviews[index * 2 + 1].place(
        at: CGPoint(x: bounds.minX + indent, y: bounds.minY + row.top), proposal: words(bounds.width))
      guard index > 0 else { continue }
      let top = rows[index - 1].middle + rows[index - 1].half + 4
      subviews[rows.count * 2 + index - 1].place(
        at: CGPoint(x: x, y: bounds.minY + top), anchor: .top,
        proposal: ProposedViewSize(width: nil, height: max(0, row.middle - row.half - 4 - top)))
    }
  }
}

/// A dot, or for an event with a way a disc with its icon.
private struct EventDot: View {
  let id: String
  let tone: Tone
  let way: UiWay?
  let side: CGFloat
  let arrivals: UiArrivals
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isIn = true

  var body: some View {
    Circle().fill(tone == .neutral ? Theme.surface : tone.color)
      .strokeBorder(tone == .neutral ? Theme.borderStrong : .clear, lineWidth: 1.5)
      .overlay {
        if let way {
          WayIcon(way: way, side: side * 14 / 22).foregroundStyle(tone == .neutral ? Theme.tertiary : Theme.surface)
        }
      }
      .frame(width: side, height: side)
      .scaleEffect(isIn || reduce ? 1 : 0.7)
      .onAppear {
        guard !reduce, let delay = arrivals.delay(id) else { return }
        isIn = false
        withAnimation(Motion.press.delay(delay)) { isIn = true }
      }
      .accessibilityHidden(true)
  }
}

/// The line down to an event, in the look of the way from the one before it. It opens from its top when that event
/// comes.
private struct EventLine: View {
  let id: String
  let way: UiWay?
  let tone: Tone
  let arrivals: UiArrivals
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var share: CGFloat = 1

  var body: some View {
    line
      .clipShape(LineCut(share: reduce ? 1 : share))
      .opacity(reduce ? share : 1)
      .onAppear {
        guard let delay = arrivals.delay(id) else { return }
        share = 0
        withAnimation(reduce ? Motion.reduced : Motion.smooth.delay(delay)) { share = 1 }
      }
      .accessibilityHidden(true)
  }

  @ViewBuilder private var line: some View {
    let hue = tone == .neutral ? Theme.borderStrong : tone.color
    switch way {
    case nil: Theme.border.frame(width: 1)
    case .walk: StepDots().fill(hue).frame(width: 2)
    default: Capsule().fill(hue).frame(width: 2)
    }
  }
}

/// Dots of 2 points, one every 4 points.
nonisolated private struct StepDots: Shape {
  func path(in rect: CGRect) -> Path {
    let side = rect.width, count = max(1, Int((rect.height - side) / (side * 2)) + 1)
    let step = count > 1 ? (rect.height - side) / CGFloat(count - 1) : 0
    return Path { path in
      guard rect.height >= side else { return }
      for index in 0..<count {
        path.addEllipse(in: CGRect(x: rect.minX, y: rect.minY + CGFloat(index) * step, width: side, height: side))
      }
    }
  }
}

/// The start of a line, up to a share of its height.
@Animatable
private struct LineCut: Shape {
  var share: CGFloat

  nonisolated func path(in rect: CGRect) -> Path {
    Path(CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: rect.height * min(1, max(0, share))))
  }
}

private struct EventWords: View {
  let event: UiPart
  let way: UiWay?
  let scope: UiScope

  var body: some View {
    let node = event.node, time = node.string("time") ?? "", title = node.string("title") ?? "", detail = node.words()
    VStack(alignment: .leading, spacing: 8) {
      VStack(alignment: .leading, spacing: 2) {
        TitleLine {
          // First, as it is read aloud.
          if !time.isEmpty {
            Text(time)
              .font(.ui(.caption))
              .monospacedDigit()
              .foregroundStyle(Theme.tertiary)
              .multilineTextAlignment(.trailing)
          }
          Text(title).font(.ui(.subheadline))
            .accessibilityLabel([title, way?.words].compactMap(\.self).joined(separator: ", "))
        }
        if !detail.isEmpty {
          Text(MarkdownInline.parse(detail)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
      }
      .accessibilityElement(children: .combine)
      if !event.kids.isEmpty {
        VStack(alignment: .leading, spacing: 8) { UiRows(parts: event.kids, scope: scope, gap: 8) }
          .environment(\.uiHugs, false)
          .environment(\.uiBeside, true)
      }
    }
  }
}

/// A title, and before it in the content maybe a short text, which stands at the end of the title's first line and
/// takes at most 40% of the width.
private struct TitleLine: Layout {
  private struct Parts {
    var title: ProposedViewSize
    var side: ProposedViewSize
    var size: CGSize
    var baseline: CGFloat
    var sideBaseline: CGFloat
  }

  nonisolated private func parts(_ views: (side: LayoutSubview?, title: LayoutSubview), _ width: CGFloat?) -> Parts {
    let width = width.flatMap { $0.isFinite ? $0 : nil }
    var parts = Parts(title: .unspecified, side: .unspecified, size: .zero, baseline: 0, sideBaseline: 0)
    var side: CGFloat = 0
    if let view = views.side {
      side = max(44, view.sizeThatFits(.unspecified).width.rounded(.up))
      if let width { side = min(side, width * 0.4) }
      parts.side = ProposedViewSize(width: side, height: nil)
    }
    let gap: CGFloat = views.side == nil ? 0 : 8
    parts.title = ProposedViewSize(width: width.map { max(0, $0 - side - gap) }, height: nil)
    let title = views.title.dimensions(in: parts.title)
    parts.baseline = title[.firstTextBaseline]
    var below = title.height - parts.baseline
    if let size = views.side?.dimensions(in: parts.side) {
      parts.sideBaseline = size[.firstTextBaseline]
      parts.baseline = max(parts.baseline, parts.sideBaseline)
      below = max(below, size.height - parts.sideBaseline)
    }
    parts.size = CGSize(width: width ?? title.width + gap + side, height: parts.baseline + below)
    return parts
  }

  nonisolated private func views(_ subviews: Subviews) -> (side: LayoutSubview?, title: LayoutSubview)? {
    subviews.last.map { (subviews.count > 1 ? subviews.first : nil, $0) }
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    views(subviews).map { parts($0, proposal.width).size } ?? .zero
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    guard let views = views(subviews) else { return }
    let parts = parts(views, bounds.width), base = bounds.minY + parts.baseline
    let title = views.title.dimensions(in: parts.title)
    views.title.place(at: CGPoint(x: bounds.minX, y: base - title[.firstTextBaseline]), proposal: parts.title)
    views.side?.place(
      at: CGPoint(x: bounds.maxX, y: base - parts.sideBaseline), anchor: .topTrailing, proposal: parts.side)
  }

  nonisolated func explicitAlignment(
    of guide: VerticalAlignment, in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
  ) -> CGFloat? {
    guard guide == .firstTextBaseline, let views = views(subviews) else { return nil }
    return bounds.minY + parts(views, bounds.width).baseline
  }
}

/// A row that opens its parts under it. Open or closed stays on this phone.
struct UiDetails: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.accessibilityReduceMotion) private var reduce
  /// The `open` of the first look: a value that changes later does not move the row.
  @State private var startsOpen: Bool
  @State private var wasOpen = false
  @Environment(\.placeHold) private var thread

  init(part: UiPart, scope: UiScope) {
    (self.part, self.scope) = (part, scope)
    _startsOpen = State(initialValue: part.node.flag("open"))
  }

  private var isOpen: Bool { scope.opened.rows[part.id] ?? startsOpen }
  /// The parts are drawn from the first opening on, so that they keep their own state.
  private var isDrawn: Bool { isOpen || wasOpen }

  var body: some View {
    let label = part.node.string("label") ?? ""
    VStack(alignment: .leading, spacing: 0) {
      Button {
        thread?.hold()
        scope.opened.rows[part.id] = !isOpen
      } label: {
        HStack(spacing: 20) {
          Text(label)
            .font(.ui(.subheadline, .medium))
            .foregroundStyle(Theme.foreground)
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
          Image(systemName: "chevron.down")
            .font(.ui(.footnote))
            .animation(Motion.pick(Motion.fast, reduce: reduce)) {
              $0.foregroundStyle(isOpen ? Theme.foreground : Theme.tertiary)
            }
            .animation(reduce ? nil : Motion.press) { $0.rotationEffect(.degrees(isOpen ? 180 : 0)) }
        }
        .padding(.vertical, 8)
        .frame(minHeight: 44)
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityLabel(label.isEmpty ? "Details" : label)
      .accessibilityValue(isOpen ? "Open" : "Closed")
      if !part.kids.isEmpty { inside }
    }
    .overlay(alignment: .top) { Theme.border.frame(height: 1) }
    .overlay(alignment: .bottom) { Theme.border.frame(height: 1) }
    .onChange(of: isOpen, initial: true) {
      if isOpen { wasOpen = true }
      // The chat and its page have the same first look.
      if scope.opened.rows[part.id] == nil { scope.opened.rows[part.id] = isOpen }
    }
  }

  private var inside: some View {
    let share: CGFloat = isOpen ? 1 : 0
    return Fold(share: share) {
      VStack(alignment: .leading, spacing: 16) {
        if isDrawn {
          UiRows(parts: part.kids, scope: scope, gap: 16).environment(\.uiHugs, false).transition(.identity)
        }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.top, 4)
      .padding(.bottom, 16)
      .animation(reduce ? Motion.reduced : isOpen ? Motion.reveal : Motion.fast) {
        $0.opacity(share).blur(radius: isOpen || reduce ? 0 : 2)
      }
      .animation(isOpen ? Motion.smooth : Motion.fast) { $0.offset(y: isOpen || reduce ? 0 : -6) }
    }
    .clipShape(FoldEdge(share: share))
    .animation(reduce ? nil : Motion.smooth, value: isOpen)
    .allowsHitTesting(isOpen)
    .accessibilityHidden(!isOpen)
  }
}

/// Its content at its full height, of which it takes `share`.
@Animatable
private struct Fold: Layout {
  var share: CGFloat

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let size = subviews.first?.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil)) ?? .zero
    return CGSize(width: size.width, height: size.height * min(1, max(0, share)))
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    subviews.first?.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: nil))
  }
}

/// Cuts what is under a fold on its way. Sideways, and once it is open, a part may reach past it.
@Animatable
private struct FoldEdge: Shape {
  var share: CGFloat

  nonisolated func path(in rect: CGRect) -> Path {
    let room: CGFloat = 400
    return Path(rect.insetBy(dx: -room, dy: share >= 1 ? -room : 0))
  }
}

/// Stars: a score that a person gives, or one that is only shown.
struct UiRating: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let count = UiStars.count(part.node.number("max"))
    VStack(alignment: .leading, spacing: 6) {
      FieldLabel(text: bound.label).accessibilityHidden(true)
      if bound.name != nil {
        ScoreInput(bound: bound, count: count, value: UiStars.whole(part.value?.double ?? 0, of: count))
      } else {
        let value = part.node.number("value")
        let shown = value.map { UiStars.halves($0, of: count) } ?? 0
        let words =
          value.map { $0 > 0 ? "\(UiNumbers.text($0)) of \(count)" : "Not rated" } ?? part.node.string("value") ?? "—"
        RatingLayout(look: .shown, count: count) {
          StarRow(look: .shown) {
            ForEach(1...count, id: \.self) { number in
              Star(look: .shown, share: shown - Double(number - 1), isRated: shown > 0)
            }
          }
          Text(words).foregroundStyle(shown > 0 ? Theme.secondary : Theme.tertiary)
        }
        .font(.ui(.subheadline))
        .monospacedDigit()
        .accessibilityElement()
        .accessibilityAddTraits(.isImage)
        .accessibilityLabel(spoken(bound.label, value, count))
      }
    }
  }

  private func spoken(_ label: String, _ value: Double?, _ count: Int) -> String {
    let score = value.map { $0 > 0 ? "\(UiNumbers.text($0)) out of \(count)" : "Not rated" } ?? "No value"
    return label.isEmpty ? score : "\(label): \(score)"
  }
}

/// The row of stars is one control: a tap gives a score, and clears it on the present one; a drag follows the finger.
private struct ScoreInput: View {
  let bound: Bound
  let count: Int
  let value: Int
  @Environment(\.accessibilityReduceMotion) private var reduce
  /// The score under the finger. Only the last one goes to the host.
  @State private var held: Int?
  /// Counts the stars that a finger reached.
  @State private var ticks = 0
  @State private var width: CGFloat = 0

  private func drag(to x: CGFloat) {
    let next = UiStars.score(at: x, width: width + StarLook.gap, of: count)
    if next != held ?? value { ticks += 1 }
    held = next
  }

  private func drop() {
    guard let next = held else { return }
    held = nil
    if next != value { bound.send(.number(Double(next))) }
  }

  private func tap(_ number: Int) {
    ticks += 1
    bound.send(.number(Double(number == value ? 0 : number)))
  }

  var body: some View {
    let shown = held ?? value
    let words = shown > 0 ? "\(shown) of \(count)" : "Not rated"
    RatingLayout(look: .input, count: count) {
      StarRow(look: .input) {
        ForEach(1...count, id: \.self) { number in
          Button { tap(number) } label: {
            Star(
              look: .input, share: Double(shown - number + 1), kept: Double(value - number + 1), isRated: shown > 0)
          }
          .buttonStyle(StarPress(isHeld: held == number))
        }
      }
      .onGeometryChange(for: CGFloat.self, of: \.size.width) { width = $0 }
      .gesture(SidewaysPan(isOn: bound.isEnabled, moved: { drag(to: $0.x) }, ended: drop, cancelled: { held = nil }))
      ZStack(alignment: .leading) {
        // The place is as wide as the longest words, so nothing moves while the score changes.
        Text("Not rated").hidden()
        Text("\(count) of \(count)").hidden()
        Text(words)
          .foregroundStyle(shown > 0 ? Theme.secondary : Theme.tertiary)
          .contentTransition(.opacity)
          .animation(Motion.pick(Motion.instant, reduce: reduce), value: words)
      }
      .fixedSize()
    }
    .font(.ui(.subheadline))
    .monospacedDigit()
    .disabled(!bound.isEnabled)
    .opacity(bound.isEnabled ? 1 : 0.5)
    .sensoryFeedback(.selection, trigger: ticks)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(bound.label.isEmpty ? "Rating" : bound.label)
    .accessibilityValue(words)
    .accessibilityAdjustableAction { direction in
      let next = min(count, max(0, value + (direction == .increment ? 1 : -1)))
      if next != value { bound.send(.number(Double(next))) }
    }
  }
}

private struct StarPress: ButtonStyle {
  /// A drag is over it.
  let isHeld: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  func makeBody(configuration: Configuration) -> some View {
    let isPressed = (configuration.isPressed || isHeld) && !reduce
    configuration.label.contentShape(.rect).scaleEffect(isPressed ? 0.97 : 1)
      .animation(Motion.instant, value: isPressed)
  }
}

private nonisolated enum StarLook {
  case input, shown

  static let gap: CGFloat = 2

  var cell: CGFloat { self == .input ? 44 : 20 }
  var star: CGFloat { self == .input ? 24 : 18 }
  /// Around the star in its cell, at least.
  var edge: CGFloat { self == .input ? 3 : 1 }
  /// The touch area reaches this far past the row, so that the row is no higher than on the desktop.
  var overhang: CGFloat { self == .input ? 4 : 0 }

  func cell(in width: CGFloat?, _ count: Int) -> CGFloat {
    guard let width, width.isFinite, count > 0 else { return cell }
    return min(cell, max(edge * 2 + 4, (width - Self.gap * CGFloat(count - 1)) / CGFloat(count)))
  }
  func row(_ cell: CGFloat, _ count: Int) -> CGFloat { cell * CGFloat(count) + Self.gap * CGFloat(max(0, count - 1)) }
  /// From the edge of a cell to its star.
  func inset(_ cell: CGFloat) -> CGFloat { (cell - min(star, cell - edge * 2)) / 2 }
}

/// Cells side by side, narrower when they do not fit.
private struct StarRow: Layout {
  let look: StarLook

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    CGSize(width: look.row(look.cell(in: proposal.width, subviews.count), subviews.count), height: look.cell)
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    let cell = look.cell(in: bounds.width, subviews.count)
    for (index, view) in subviews.enumerated() {
      view.place(
        at: CGPoint(x: bounds.minX + (cell + StarLook.gap) * CGFloat(index), y: bounds.minY),
        proposal: ProposedViewSize(width: cell, height: bounds.height))
    }
  }
}

/// The stars, then their words: beside them, or under them when there is no room. The first star, not its cell, stands
/// at the edge.
private struct RatingLayout: Layout {
  let look: StarLook
  let count: Int

  private struct Places {
    var size: CGSize
    var stars: CGPoint
    var words: CGPoint
  }

  nonisolated private func places(_ subviews: Subviews, _ width: CGFloat?) -> Places {
    guard subviews.count == 2 else { return Places(size: .zero, stars: .zero, words: .zero) }
    let width = width.flatMap { $0.isFinite ? $0 : nil }
    let row = subviews[0].sizeThatFits(ProposedViewSize(width: width, height: nil))
    let words = subviews[1].sizeThatFits(ProposedViewSize(width: width, height: nil))
    let inset = look.inset(look.cell(in: width, count))
    let stars = row.width - inset * 2, height = row.height - look.overhang * 2
    let origin = CGPoint(x: -inset, y: -look.overhang)
    if stars + 8 + words.width <= width ?? .infinity {
      let line = max(height, words.height)
      return Places(
        size: CGSize(width: stars + 8 + words.width, height: line),
        stars: CGPoint(x: origin.x, y: origin.y + (line - height) / 2),
        words: CGPoint(x: stars + 8, y: (line - words.height) / 2))
    }
    return Places(
      size: CGSize(width: max(stars, words.width), height: height + 2 + words.height), stars: origin,
      words: CGPoint(x: 0, y: height + 2))
  }

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    places(subviews, proposal.width).size
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    guard subviews.count == 2 else { return }
    let places = places(subviews, proposal.width), proposal = ProposedViewSize(width: proposal.width, height: nil)
    subviews[0].place(
      at: CGPoint(x: bounds.minX + places.stars.x, y: bounds.minY + places.stars.y), proposal: proposal)
    subviews[1].place(
      at: CGPoint(x: bounds.minX + places.words.x, y: bounds.minY + places.words.y), proposal: proposal)
  }
}

private struct Star: View {
  let look: StarLook
  /// How much of it is filled, from the start; under 0 and over 1 count as those.
  let share: Double
  /// What the score that stands fills, while a finger shows a smaller one.
  var kept = 0.0
  let isRated: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    ZStack {
      glyph("star", .light).foregroundStyle(Theme.borderStrong).opacity(isRated ? 0 : 1)
      glyph("star.fill").foregroundStyle(Theme.border).opacity(isRated ? 1 : 0)
      glyph("star.fill").foregroundStyle(Theme.accent.opacity(0.3)).clipShape(StarCut(share: kept))
      glyph("star.fill").foregroundStyle(Theme.accent).clipShape(StarCut(share: share))
    }
    .animation(reduce ? nil : Motion.instant, value: share)
    .animation(reduce ? nil : Motion.instant, value: kept)
    .animation(reduce ? nil : Motion.instant, value: isRated)
    .frame(maxWidth: look.star, maxHeight: look.star)
    .padding(look.edge)
    .frame(maxWidth: .infinity, maxHeight: .infinity)
  }

  private func glyph(_ name: String, _ weight: Font.Weight = .regular) -> some View {
    Image(systemName: name).resizable().fontWeight(weight).scaledToFit()
  }
}

/// The start of a rectangle, up to a share of its width.
@Animatable
private struct StarCut: Shape {
  var share: Double

  nonisolated func path(in rect: CGRect) -> Path {
    Path(CGRect(x: rect.minX, y: rect.minY, width: rect.width * min(1, max(0, share)), height: rect.height))
  }
}
