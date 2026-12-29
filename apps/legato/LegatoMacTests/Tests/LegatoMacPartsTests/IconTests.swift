import LegatoKit
import SwiftUI
import Testing

@testable import LegatoMacParts

struct IconTests {
  private let grid = CGRect(x: 0, y: 0, width: IconDrawing.grid, height: IconDrawing.grid)

  @Test func eachDrawingIsReadAndStaysInItsBox() {
    let all = Array(IconTable.own) + Array(IconTable.lucide)
    #expect(all.count > 80)
    for (name, art) in all {
      let icon = IconDrawing(art)
      #expect(icon.lines.count == art.lines.count && icon.solids.count == art.solids.count, "\(name) is not read")
      let box = (icon.lines + icon.solids).reduce(CGRect.null) { $0.union($1.boundingRect) }
      #expect(grid.contains(box), "\(name) leaves the box: \(box)")
      #expect(max(box.width, box.height) > 8, "\(name) is too small: \(box)")
    }
  }

  @Test func eachNameHasOneDrawing() {
    #expect(Set(IconTable.own.keys).isDisjoint(with: IconTable.lucide.keys))
    for (name, drawn) in IconTable.same {
      #expect(IconTable.own[name] == nil && IconTable.lucide[name] == nil, "\(name)")
      #expect(IconTable.own[drawn] != nil || IconTable.lucide[drawn] != nil, "\(drawn)")
    }
  }

  @Test func eachSymbolOfAnActionHasADrawing() {
    let names =
      ActionTemplates.symbols + ActionTemplates.all.map(\.symbol) + WritingAction.defaults.map(\.symbol)
      + ActionChoice.all(WritingSettings()).map(\.symbol)
    for name in names { #expect(IconDrawing.named(name) != nil, "\(name)") }
    #expect(IconDrawing.named("no.such.symbol") == nil)
  }

  @Test func pathHasTheCommandsOfTheDrawings() throws {
    // The upper half of a circle, and the lower one.
    let over = try #require(Path(drawing: "M3 12A9 9 0 0 1 21 12"))
    #expect(isNear(over.boundingRect, CGRect(x: 3, y: 3, width: 18, height: 9)))
    let under = try #require(Path(drawing: "M3 12A9 9 0 0 0 21 12"))
    #expect(isNear(under.boundingRect, CGRect(x: 3, y: 12, width: 18, height: 9)))
    // Three quarters of it, the long way around.
    let long = try #require(Path(drawing: "M12 3A9 9 0 1 0 21 12"))
    #expect(isNear(long.boundingRect, CGRect(x: 3, y: 3, width: 18, height: 18)))
    let circle = try #require(Path(drawing: "o 12 12 2.5"))
    #expect(isNear(circle.boundingRect, CGRect(x: 9.5, y: 9.5, width: 5, height: 5)))
    // More places after the first one are lines.
    let corner = try #require(Path(drawing: "M1 2 5 2V8H1Z"))
    #expect(corner.boundingRect == CGRect(x: 1, y: 2, width: 4, height: 6))
    #expect(corner.contains(CGPoint(x: 3, y: 5)))
  }

  @Test(arguments: ["", " ", "M", "M1", "M1 2L", "M1 2X3", "m1 2l3 4", "5 6", "M1 2A3 4 0 0 1 5 6"])
  func aPathWithSomethingElseIsNone(_ text: String) {
    #expect(Path(drawing: text) == nil)
  }

  private func isNear(_ one: CGRect, _ other: CGRect) -> Bool {
    max(abs(one.minX - other.minX), abs(one.minY - other.minY), abs(one.maxX - other.maxX), abs(one.maxY - other.maxY))
      < 0.05
  }
}
