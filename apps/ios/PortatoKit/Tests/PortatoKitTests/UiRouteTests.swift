import Foundation
import Testing

@testable import PortatoKit

@Suite struct UiRouteTests {
  /// The cases of the desktop's tests, so that both draw one map.
  private static func cases(_ name: String) -> [JSON] {
    let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
      .appending(path: "../../../../../packages/dashboard/__test__/fixtures/\(name).json")
    return ((try? Data(contentsOf: file)).flatMap { try? JSON(data: $0) } ?? .null).array
  }

  private func point(_ json: JSON) -> CGPoint { CGPoint(x: json.x.double ?? .nan, y: json.y.double ?? .nan) }
  private func size(_ json: JSON) -> CGSize? {
    json.w.double.flatMap { w in json.h.double.map { CGSize(width: w, height: $0) } }
  }
  private func box(_ json: JSON) -> CGRect? { size(json).map { CGRect(origin: point(json), size: $0) } }

  private func same(_ a: CGPoint, _ b: CGPoint) -> Bool { abs(a.x - b.x) < 0.02 && abs(a.y - b.y) < 0.02 }
  private func same(_ a: CGRect?, _ b: CGRect?) -> Bool {
    guard let a, let b else { return a == nil && b == nil }
    return same(a.origin, b.origin) && a.size == b.size
  }

  @Test func legsNamesAndMarksStandWhereTheDesktopHasThem() throws {
    let cases = Self.cases("route-labels")
    #expect(cases.count == 12)
    for one in cases {
      let name = one.name.string ?? "", map = try #require(size(one.map))
      let points = one.points.array.map(point), stops = one.stops.array.compactMap(\.int)
      let legs = UiRouteLabels.legs(points, stops: stops)
      #expect(legs.count == one.legs.array.count, "\(name)")
      for (leg, want) in zip(legs, one.legs.array) {
        #expect(same(leg.a, point(want.a)) && same(leg.b, point(want.b)) && same(leg.c, point(want.c)), "\(name)")
      }
      let names = UiRouteLabels.names(
        in: map, points: points, sizes: one.nameSizes.array.compactMap(size), legs: legs)
      #expect(names.count == one.names.array.count, "\(name)")
      for (got, want) in zip(names, one.names.array) { #expect(same(got, box(want)), "\(name)") }
      let marks = UiRouteLabels.marks(
        in: map, points: points, sizes: one.markSizes.array.map(size), icon: 20, legs: legs, names: names)
      #expect(marks.count == one.marks.array.count, "\(name)")
      for (got, want) in zip(marks, one.marks.array) {
        #expect(same(got?.box, box(want.box)) && got?.hasWords == want.words.bool, "\(name)")
      }
    }
  }

  @Test func theNamesOfAreasAndTheWordInTheCornerStandWhereTheDesktopHasThem() throws {
    let cases = Self.cases("route-areas")
    #expect(cases.count == 8)
    for one in cases {
      let name = one.name.string ?? "", map = try #require(size(one.map)), sketch = try #require(size(one.sketch))
      let points = one.points.array.map(point)
      let legs = UiRouteLabels.legs(points, stops: one.stops.array.compactMap(\.int))
      let taken = one.taken.array.map(box)
      let boxes = UiRouteLabels.areaNames(
        in: map, areas: one.areas.array.map { $0.array.map(point) }, sizes: one.areaSizes.array.map(size),
        points: points, legs: legs, taken: taken)
      #expect(boxes.count == one.areaNames.array.count, "\(name)")
      for (got, want) in zip(boxes, one.areaNames.array) { #expect(same(got, box(want)), "\(name)") }
      let corner = UiRouteLabels.corner(in: map, size: sketch, points: points, legs: legs, taken: taken + boxes)
      #expect(corner.rawValue == one.corner.string, "\(name)")
    }
  }

  @Test func theWordGoesToTheFirstCornerWithNothingInIt() {
    let map = CGSize(width: 300, height: 200), word = CGSize(width: 34, height: 16)
    let low = CGPoint(x: 280, y: 180), left = CGPoint(x: 20, y: 180)
    func corner(_ points: [CGPoint], _ taken: [CGRect?] = []) -> UiRouteLabels.Corner {
      UiRouteLabels.corner(in: map, size: word, points: points, legs: [], taken: taken)
    }
    #expect(corner([]) == .bottomEnd && corner([low]) == .bottomStart && corner([low, left]) == .topEnd)
    #expect(corner([low, left], [CGRect(x: 250, y: 6, width: 40, height: 16)]) == .topStart)
  }

  /// A finger hits the nearest place, and only one.
  @Test func aCellIsWhatIsNearerToItsPlace() {
    let points = [
      CGPoint(x: 50, y: 50), CGPoint(x: 62, y: 50), CGPoint(x: 56, y: 70), CGPoint(x: 140, y: 60),
      CGPoint(x: 140, y: 60),
    ]
    let cells = UiRouteLabels.cells(points, reach: 22)
    for x in stride(from: 20.3, to: 170, by: 3) {
      for y in stride(from: 20.7, to: 100, by: 3) {
        let finger = CGPoint(x: x, y: y), away = points.map { hypot($0.x - x, $0.y - y) }
        let near = away.indices.min { (away[$0], $0) < (away[$1], $1) } ?? 0
        let hits = cells.indices.filter { UiRouteLabels.holds(cells[$0], finger) }
        // The sides of a cell cut a little of the circle.
        if away[near] < 21.8 { #expect(hits == [near], "\(finger)") }
        if away[near] > 22 { #expect(hits.isEmpty, "\(finger)") }
      }
    }
    #expect(cells[4].isEmpty)
  }

  @Test func readsTheRouteOfTheRecording() throws {
    let trees = UiTrees(UiFixture(.travel).end.ui)
    let routes = trees.entries.values.flatMap(\.fences).flatMap { fence in
      fence.nodes.values.filter { $0.tag == "Route" }.map { (fence, $0) }
    }
    #expect(!routes.isEmpty)
    for (fence, node) in routes {
      let route = UiRoute(node)
      let drawn = node.kids.filter { fence.nodes[$0]?.tag == "Stop" && fence.nodes[$0]?.hidden == false }
      #expect(route.stops.map(\.id) == drawn && !route.places.isEmpty)
      let height = try #require(route.height)
      #expect(route.places.allSatisfy { (0...1).contains($0.at.x) && (0...height).contains($0.at.y) })
    }
  }

  @Test func aRouteWithNoPositionsHasNoMap() {
    let route = UiRoute(
      UiNode(
        id: "0", tag: "Route",
        props: [
          "stops": [["id": "0/0", "place": 0], ["id": "0/1", "place": 7]], "places": [["name": "A"]], "height": 0.5,
        ]))
    #expect(route.height == nil && route.stops.map(\.id) == ["0/0"] && route.places.map(\.name) == ["A"])
  }

  @Test func theWordsOfALeg() {
    #expect(UiWay.flight.words == "By plane" && UiWay.walk.words == "On foot" && UiWay.bus.words == "By bus")
    #expect(UiWay.spoken(.cablecar, leg: "20 min") == "By cable car, 20 min")
    #expect(UiWay.spoken(.walk, leg: nil) == "On foot" && UiWay.spoken(nil, leg: "2 h") == "2 h")
    #expect(UiWay.spoken(nil, leg: nil) == nil)
  }

  @Test func theFirstTabIsTheOneOfToday() throws {
    func tab(_ id: String, date: JSON = nil, open: JSON = nil) -> UiNode {
      UiNode(id: id, tag: "Tab", props: ["date": date, "open": open])
    }
    let tabs = [tab("a", date: "2027-03-03"), tab("b", date: "2027-03-04"), tab("c", date: "2027-03-05", open: true)]
    #expect(UiFirstTab.pick(tabs, today: "2027-03-04") == "b")
    #expect(UiFirstTab.pick(tabs, today: "2026-12-30") == "c")
    #expect(UiFirstTab.pick([tab("x"), tab("y")], today: "2027-03-04") == "x")
    #expect(UiFirstTab.pick([], today: "2027-03-04") == nil)
    let tokyo = try #require(TimeZone(identifier: "Asia/Tokyo")), late = Date(timeIntervalSince1970: 1_804_172_400)
    #expect(UiFirstTab.day(late, in: tokyo) == "2027-03-05")
    #expect(UiFirstTab.day(late, in: .gmt) == "2027-03-04")
  }
}
