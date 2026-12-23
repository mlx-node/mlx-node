import Foundation

/// How somebody gets to a place, as the engine sends it.
public enum UiWay: String, Sendable, CaseIterable {
  case walk, bike, car, taxi, bus, train, metro, tram, cablecar, ship, flight

  private var name: String {
    switch self {
    case .cablecar: "cable car"
    case .flight: "plane"
    default: rawValue
    }
  }

  /// "By cable car", "On foot".
  public var words: String { self == .walk ? "On foot" : "By \(name)" }

  /// "By cable car, 20 min": an icon says the way to the eyes.
  public static func spoken(_ way: UiWay?, leg: String?) -> String? {
    let words = [way?.words, leg].compactMap(\.self)
    return words.isEmpty ? nil : words.joined(separator: ", ")
  }
}

/// The sketch map of a `Route`. The engine did the geography: places are in units of the map's width, y down.
public struct UiRoute: Sendable, Equatable {
  public struct Stop: Sendable, Equatable, Identifiable {
    /// Of its `Stop` node.
    public let id: String
    /// An index into ``UiRoute/places``.
    public let place: Int
  }

  public struct Place: Sendable, Equatable {
    public let name: String
    public let at: CGPoint
  }

  public struct Area: Sendable, Equatable {
    public enum Kind: String, Sendable { case water, park }
    public let kind: Kind
    public let name: String?
    public let shape: [CGPoint]
  }

  public let title: String?
  /// In the order of the trip. A place that is visited twice is here twice.
  public let stops: [Stop]
  /// In the order of the first visit: the number of a place is its index + 1.
  public let places: [Place]
  /// Nil when there is no map to draw.
  public let height: Double?
  public let areas: [Area]

  public init(_ node: UiNode) {
    title = node.props["title"]?.string
    let list = node.props["places"]?.array ?? []
    places = list.map {
      Place(name: $0.name.string ?? "", at: CGPoint(x: $0.x.double ?? 0, y: $0.y.double ?? 0))
    }
    stops = (node.props["stops"]?.array ?? []).compactMap { stop in
      guard let id = stop.id.string, let place = stop.place.int, list.indices.contains(place) else { return nil }
      return Stop(id: id, place: place)
    }
    let isDrawn = list.allSatisfy { $0.x.double != nil && $0.y.double != nil }
    height = isDrawn ? node.props["height"]?.double : nil
    areas = (node.props["areas"]?.array ?? []).compactMap { area in
      let shape = area.shape.array.compactMap { point in
        point[0].double.flatMap { x in point[1].double.map { CGPoint(x: x, y: $0) } }
      }
      guard shape.count >= 3 else { return nil }
      return Area(kind: Area.Kind(rawValue: area.kind.string ?? "") ?? .water, name: area.name.string, shape: shape)
    }
  }
}

/// A leg of a route: a curve from `a` over `c` to `b`.
public struct UiLeg: Sendable, Equatable {
  public let a: CGPoint
  public let b: CGPoint
  public let c: CGPoint

  public func point(_ t: Double) -> CGPoint {
    let u = 1 - t
    return CGPoint(
      x: u * u * a.x + 2 * u * t * c.x + t * t * b.x, y: u * u * a.y + 2 * u * t * c.y + t * t * b.y)
  }
}

/// Where the legs, the names and the marks of a map stand, in points. The same numbers as `route-map/labels.ts` on the
/// desktop, with the same cases in the tests.
public enum UiRouteLabels {
  /// The radius of a place.
  public static let dot = 11.0
  static let gap = 5.0
  static let edge = 6.0
  /// How far two legs between the same places stand apart, each from the middle.
  static let bow = 14.0
  static let clear = 3.0

  /// `stops`: indexes into `points`. One leg for each stop after the first.
  public static func legs(_ points: [CGPoint], stops: [Int]) -> [UiLeg] {
    struct Pair: Hashable {
      let low: Int
      let high: Int
    }
    var counts: [Pair: Int] = [:]
    let list = zip(stops, stops.dropFirst()).map { a, b in
      let pair = Pair(low: min(a, b), high: max(a, b))
      let nth = counts[pair, default: 0]
      counts[pair] = nth + 1
      return (a: a, b: b, pair: pair, nth: nth)
    }
    return list.map { leg in
      let count = counts[leg.pair] ?? 1
      let p = points[leg.a], q = points[leg.b], low = points[leg.pair.low], high = points[leg.pair.high]
      let length = hypot(high.x - low.x, high.y - low.y), far = length == 0 ? 1 : length
      let side = count > 1 ? (Double(leg.nth) - Double(count - 1) / 2) * 2 * bow : 0
      // A curve goes half as far as its control point.
      let c = CGPoint(
        x: (p.x + q.x) / 2 - (high.y - low.y) / far * side * 2, y: (p.y + q.y) / 2 + (high.x - low.x) / far * side * 2)
      return UiLeg(a: p, b: q, c: c)
    }
  }

  /// The box of each name, or nil when no place around its dot is free.
  public static func names(in map: CGSize, points: [CGPoint], sizes: [CGSize], legs: [UiLeg]) -> [CGRect?] {
    var out = [CGRect?](repeating: nil, count: points.count)
    var left = Array(points.indices)
    let ways = Self.points(on: legs)
    var free = points.indices.map { i in
      spots(points[i], sizes[i]).enumerated()
        .filter { _, box in
          fits(box, map) && !points.indices.contains { $0 != i && covers(box, points[$0], 2) }
        }
        .map { spot, box in (box: box, spot: spot, cost: spot + 4 * crossed(box, ways)) }
        .sorted { ($0.cost, $0.spot) < ($1.cost, $1.spot) }
        .map(\.box)
    }
    while let next = left.min(by: { (free[$0].count, $0) < (free[$1].count, $1) }) {
      left.removeAll { $0 == next }
      guard let box = free[next].first else { continue }
      out[next] = box
      for i in left { free[i].removeAll { meets($0, box) } }
    }
    return out
  }

  public struct Mark: Sendable, Equatable {
    public let box: CGRect
    /// Without words it is only the icon.
    public let hasWords: Bool
  }

  /// `sizes`: of the mark with its words, nil for a leg that says nothing. `icon`: the side of a mark without words. A
  /// mark stands on its own leg only, and that leg is still to be seen.
  public static func marks(
    in map: CGSize, points: [CGPoint], sizes: [CGSize?], icon: Double, legs: [UiLeg], names: [CGRect?]
  ) -> [Mark?] {
    var taken = names.compactMap(\.self)
    let ways = legs.map { Self.points(on: [$0], parts: 96) }
    return zip(legs, sizes).enumerated().map { index, item in
      let (leg, size) = item
      guard let size else { return nil }
      let others = ways.enumerated().filter { $0.offset != index }.flatMap(\.element)
      // In the middle of the words, else on their icon or their end, so that they stand beside the leg; else the icon
      // alone.
      let tries = [
        (size, size.width / 2, true), (size, icon / 2, true), (size, size.width - icon / 2, true),
        (CGSize(width: icon, height: icon), icon / 2, false),
      ]
      for (size, at, hasWords) in tries {
        for t in [0.5, 0.42, 0.58, 0.34, 0.66] {
          let p = leg.point(t)
          let box = CGRect(x: p.x - at, y: p.y - size.height / 2, width: size.width, height: size.height)
          guard fits(box, map), !points.contains(where: { covers(box, $0, 1) }),
            !taken.contains(where: { meets($0, box) }), seen(leg, beside: box) >= 16, crossed(box, others) == 0
          else { continue }
          taken.append(box)
          return Mark(box: box, hasWords: hasWords)
        }
      }
      return nil
    }
  }

  /// How much of a leg is neither under a box nor under the dots at its ends.
  private static func seen(_ leg: UiLeg, beside box: CGRect) -> Double {
    let points = (0...48).map { leg.point(Double($0) / 48) }
    return zip(points, points.dropFirst()).reduce(0) { sum, side in
      let (p, q) = side
      let middle = CGPoint(x: (p.x + q.x) / 2, y: (p.y + q.y) / 2)
      let isHidden =
        crossed(box, [middle]) > 0 || [leg.a, leg.b].contains { hypot(middle.x - $0.x, middle.y - $0.y) < dot }
      return isHidden ? sum : sum + hypot(q.x - p.x, q.y - p.y)
    }
  }

  /// The places of a name around its dot, the best first: right, left, below, above, then the corners.
  private static func spots(_ p: CGPoint, _ size: CGSize) -> [CGRect] {
    let far = dot + gap, near = dot * 0.7 + gap * 0.5, w = size.width, h = size.height
    let corners = [
      (p.x + far, p.y - h / 2), (p.x - far - w, p.y - h / 2), (p.x - w / 2, p.y + far), (p.x - w / 2, p.y - far - h),
      (p.x + near, p.y + near), (p.x + near, p.y - near - h), (p.x - near - w, p.y + near),
      (p.x - near - w, p.y - near - h),
    ]
    return corners.map { CGRect(x: $0.0, y: $0.1, width: w, height: h) }
  }

  static func fits(_ box: CGRect, _ map: CGSize) -> Bool {
    box.minX >= edge && box.minY >= edge && box.maxX <= map.width - edge && box.maxY <= map.height - edge
  }

  static func meets(_ a: CGRect, _ b: CGRect) -> Bool {
    a.minX < b.maxX + clear && b.minX < a.maxX + clear && a.minY < b.maxY + clear && b.minY < a.maxY + clear
  }

  static func covers(_ box: CGRect, _ p: CGPoint, _ more: Double) -> Bool {
    let x = max(box.minX, min(p.x, box.maxX)), y = max(box.minY, min(p.y, box.maxY))
    return hypot(p.x - x, p.y - y) < dot + more
  }

  /// How many of 23 points on each leg are in the box.
  static func crossed(_ box: CGRect, _ legs: [UiLeg]) -> Int { crossed(box, points(on: legs)) }

  static func points(on legs: [UiLeg], parts: Int = 24) -> [CGPoint] {
    legs.flatMap { leg in (1..<parts).map { leg.point(Double($0) / Double(parts)) } }
  }

  static func crossed(_ box: CGRect, _ points: [CGPoint]) -> Int {
    points.count { $0.x > box.minX && $0.x < box.maxX && $0.y > box.minY && $0.y < box.maxY }
  }
}
