import Testing

@testable import PortatoKit

@Suite struct UiRangeTests {
  private func node(_ tag: String, _ props: [String: JSON]) -> UiNode {
    UiNode(id: "1", tag: tag, props: props, kids: [], text: nil, hidden: false)
  }

  @Test func aNumberWithoutMinimumSnapsFromZero() {
    let field = UiRange(node("NumberField", ["step": 1]))
    #expect([-1, 1, 5, 2.4, -2.6].map(field.snap) == [-1, 1, 5, 2, -3])
    #expect(field.start == 0 && field.min == nil && field.max == nil)
  }

  /// The rule of `fix_value` in `crates/mlx-genui/src/catalog.rs`: an end stays the end, else snap from the minimum.
  @Test func snapsAsTheHostDoes() {
    let edge = UiRange(min: 0, max: 10, step: 3)
    #expect(edge.snap(10) == 10 && edge.snap(12) == 10 && edge.snap(9.6) == 9 && edge.snap(-4) == 0)
    #expect(UiRange(min: 1, max: nil, step: 2).snap(4) == 5)
    let loan = UiRange(min: 1000, max: 1_000_000, step: 5000)
    #expect([300_000, 6000, 1200, 0].map(loan.snap) == [300_000, 5000, 1000, 1000])
    #expect(UiRange(min: 1, max: 9, step: 2).snap(6.5) == 7)
    #expect(UiRange(min: 0, max: 1, step: 0.1).snap(0.1 + 0.2) == 0.3)
    #expect(UiRange(min: 5, max: 2, step: 0).max == 5 && UiRange(min: 5, max: 2, step: 0).step == 1)
  }

  @Test func stepsGoFromLineToLine() {
    func walk(_ range: UiRange, _ from: Double, up: Bool, _ count: Int) -> [Double] {
      var value = from
      return (0..<count).map { _ in
        value = range.next(value, up: up)
        return value
      }
    }
    let loan = UiRange(min: 3000, max: 1_000_000, step: 5000)
    #expect(walk(loan, 3000, up: true, 3) == [5000, 10_000, 15_000])
    #expect(walk(loan, 10_000, up: false, 3) == [5000, 3000, 3000])
    #expect(walk(UiRange(min: 0, max: 10, step: 3), 10, up: false, 4) == [9, 6, 3, 0])
    #expect(walk(UiRange(min: 0, max: 1, step: 0.1), 0.2, up: true, 3) == [0.3, 0.4, 0.5])
    #expect(walk(UiRange(min: nil, max: nil, step: 1), 0, up: false, 2) == [-1, -2])
  }

  @Test func aMinWithManyDecimalsIsKept() {
    let fine = UiRange(min: 0.123456789123, max: 1, step: 0.5)
    #expect(fine.snap(0.2) == 0.123456789123 && fine.snap(fine.snap(0.2)) == 0.123456789123)
  }

  @Test func aHugeNumberKeepsItsValue() {
    let field = UiRange(node("NumberField", ["step": 1]))
    #expect(field.snap(1e20) == 1e20 && field.snap(6.022e23) == 6.022e23)
  }

  @Test func aSliderWithoutEndsGoesFromZeroToAHundred() {
    let slider = UiRange(node("Slider", [:]))
    #expect(slider.min == 0 && slider.max == 100 && slider.step == 1 && slider.snap(140) == 100)
    #expect(UiRange(node("Slider", ["min": 10])).start == 10)
  }
}
