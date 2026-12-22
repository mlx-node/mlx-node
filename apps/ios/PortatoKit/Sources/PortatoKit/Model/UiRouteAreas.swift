import Foundation

/// The names of areas, the word in the corner and the place a finger hits, on the map of a route.
extension UiRouteLabels {
  /// Whether a closed shape with straight sides holds a point.
  public static func holds(_ shape: [CGPoint], _ point: CGPoint) -> Bool {
    var isIn = false
    for (index, p) in shape.enumerated() {
      let q = shape[(index + 1) % shape.count]
      guard (p.y > point.y) != (q.y > point.y) else { continue }
      if point.x < (q.x - p.x) * (point.y - p.y) / (q.y - p.y) + p.x { isIn.toggle() }
    }
    return isIn
  }

  /// The box of the name of each area: free, all of it over the area, as near as it can be to the middle of the part of
  /// the area that is on the map. Nil when there is no such place, and for an area with no name.
  public static func areaNames(
    in map: CGSize, areas: [[CGPoint]], sizes: [CGSize?], points: [CGPoint], legs: [UiLeg], taken: [CGRect?]
  ) -> [CGRect?] {
    /// Between two tries.
    let step = 8.0
    let ways = Self.points(on: legs, parts: 96)
    var boxes = taken.compactMap(\.self)
    return zip(areas, sizes).map { shape, size in
      guard let size else { return nil }
      let held = stride(from: step / 2, to: map.height, by: step).flatMap { y in
        stride(from: step / 2, to: map.width, by: step).lazy.map { CGPoint(x: $0, y: y) }.filter { holds(shape, $0) }
      }
      let count = Double(max(1, held.count))
      let middle = CGPoint(x: held.reduce(0) { $0 + $1.x } / count, y: held.reduce(0) { $0 + $1.y } / count)
      var best: (box: CGRect, cost: Double)?
      for p in held {
        let box = CGRect(x: p.x - size.width / 2, y: p.y - size.height / 2, width: size.width, height: size.height)
        let corners = [
          CGPoint(x: box.minX, y: box.minY), CGPoint(x: box.maxX, y: box.minY), CGPoint(x: box.minX, y: box.maxY),
          CGPoint(x: box.maxX, y: box.maxY),
        ]
        guard fits(box, map), corners.allSatisfy({ holds(shape, $0) }), !points.contains(where: { covers(box, $0, 4) }),
          !boxes.contains(where: { meets($0, box) })
        else { continue }
        let near = 15 * crossed(box, ways) + 5 * crossed(box.insetBy(dx: -4, dy: -4), ways)
        let cost = hypot(p.x - middle.x, p.y - middle.y) + Double(near)
        if cost < best?.cost ?? .infinity { best = (box, cost) }
      }
      if let best { boxes.append(best.box) }
      return best?.box
    }
  }

  public enum Corner: String, Sendable, CaseIterable {
    case bottomEnd = "bottom-end"
    case bottomStart = "bottom-start"
    case topEnd = "top-end"
    case topStart = "top-start"
  }

  /// The corner for the word "Sketch": the first one where it covers nothing, else the one where it covers least.
  public static func corner(
    in map: CGSize, size: CGSize, points: [CGPoint], legs: [UiLeg], taken: [CGRect?]
  ) -> Corner {
    let near = edge + 2, right = map.width - near - size.width, bottom = map.height - near - size.height
    let ways = Self.points(on: legs), boxes = taken.compactMap(\.self)
    func cost(_ corner: Corner) -> Int {
      let origin =
        switch corner {
        case .bottomEnd: CGPoint(x: right, y: bottom)
        case .bottomStart: CGPoint(x: near, y: bottom)
        case .topEnd: CGPoint(x: right, y: near)
        case .topStart: CGPoint(x: near, y: near)
        }
      let box = CGRect(origin: origin, size: size)
      return crossed(box, ways) + 100 * points.count { covers(box, $0, 2) } + 100 * boxes.count { meets($0, box) }
    }
    let costs = Corner.allCases.map { ($0, cost($0)) }
    return costs.min { $0.1 < $1.1 }?.0 ?? .bottomEnd
  }

  /// For each place the points that are nearer to it than to any other place, and at most `reach` from it. Places can
  /// stand closer together than a finger is wide.
  public static func cells(_ points: [CGPoint], reach: Double) -> [[CGPoint]] {
    let sides = 24
    return points.enumerated().map { index, p in
      var cell = (0..<sides).map { side in
        let angle = 2 * Double.pi * Double(side) / Double(sides)
        return CGPoint(x: p.x + cos(angle) * reach, y: p.y + sin(angle) * reach)
      }
      for (other, q) in points.enumerated() where other != index && hypot(q.x - p.x, q.y - p.y) < reach * 2 {
        // On one point the first place has it.
        if p == q, other < index { return [] }
        cell = cut(cell, nearer: p, than: q)
      }
      return cell
    }
  }

  /// The part of a shape without holes that is nearer to `p` than to `q`.
  private static func cut(_ shape: [CGPoint], nearer p: CGPoint, than q: CGPoint) -> [CGPoint] {
    let middle = CGPoint(x: (p.x + q.x) / 2, y: (p.y + q.y) / 2)
    /// Above 0 on the side of `p`.
    func side(_ a: CGPoint) -> Double { (a.x - middle.x) * (p.x - q.x) + (a.y - middle.y) * (p.y - q.y) }
    return shape.indices.flatMap { index -> [CGPoint] in
      let a = shape[index], b = shape[(index + 1) % shape.count], from = side(a), to = side(b)
      let stays = from >= 0 ? [a] : []
      guard (from >= 0) != (to >= 0) else { return stays }
      let t = from / (from - to)
      return stays + [CGPoint(x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t)]
    }
  }
}
