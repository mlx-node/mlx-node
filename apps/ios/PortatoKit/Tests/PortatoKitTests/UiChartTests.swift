import Foundation
import Testing

@testable import PortatoKit

/// The numbers behind the chart parts of generated views. The same cases as `gen-ui-charts.test.ts` on the desktop, so
/// both draw one picture: a number changed here changes there too.
@Suite struct UiChartTests {
  /// To a thousandth, so a list of numbers reads as in the design.
  private func round(_ value: Double) -> Double { (value * 1000).rounded() / 1000 + 0 }

  // MARK: Numbers

  @Test func percentsReadAsAPersonWritesThem() {
    let cases: [(Double, String)] = [
      (0, "0%"), (0.03, "<0.1%"), (0.05, "0.1%"), (3, "3%"), (3.4, "3.4%"), (9.94, "9.9%"), (9.96, "10%"),
      (42.4, "42%"), (42.5, "43%"), (99.4, "99%"), (99.5, ">99%"), (99.7, ">99%"), (100, "100%"), (112, "112%"),
      (1234.5, "1,235%"), (-3, "0%"), (.nan, "0%"),
    ]
    for (percent, text) in cases { #expect(UiPercent.text(percent) == text) }
    #expect(UiPercent.text(UiPercent.of(0.3, 0.1 + 0.2)) == "100%")
    #expect(UiPercent.of(5, 0) == 0)
  }

  @Test func aSignIsAPartOfTheNumberAndAnyOtherUnitStandsOnce() {
    let money = UiFigureNumbers([1500, 620], unit: "$"), people = UiFigureNumbers([10000, 760], unit: "people")
    #expect(money.line == nil && money.label(1500) == "$1,500" && money.full(620) == "$620")
    #expect(people.line == "people" && people.label(10000) == "10,000" && people.full(760) == "760 people")
    let heat = UiFigureNumbers([14, 20], unit: "°C"), plain = UiFigureNumbers([2024, 1998], unit: nil)
    #expect(heat.line == nil && heat.label(14) == heat.full(14))
    #expect(plain.line == nil && plain.label(2024) == plain.full(2024))
  }

  // MARK: share

  private let uneven = UiShares.of([1500, 1200, 800, 700])

  @Test func sharesHaveOneFormForAll() {
    #expect(UiShares.texts(UiShares.of([1500, 800, 1200, 1500])) == ["30%", "16%", "24%", "30%"])
    #expect(UiShares.texts(uneven) == ["35.7%", "28.6%", "19.0%", "16.7%"])
    #expect(UiShares.texts(UiShares.of([31240, 3, nil, -4])) == ["100.0%", "<0.1%", "0%", "0%"])
    #expect(UiShares.texts(UiShares.of([0, nil, -4])) == ["0%", "0%", "0%"])
  }

  @Test func aPickedPartGetsWiderAndTheOthersGiveWay() {
    #expect(UiShares.widths(uneven, picked: 1, fit: 0).map(round) == [0.335, 0.331, 0.178, 0.156])
    #expect(UiShares.widths(uneven, picked: nil, fit: 0) == uneven)
    #expect(UiShares.widths(uneven, picked: 3, fit: 0.3).map(round) == [0.3, 0.24, 0.16, 0.3])
    #expect(UiShares.widths([0.99, 0.01], picked: 1, fit: 0.8).map(round) == [0.58, 0.42])
    #expect(UiShares.widths([1, 0], picked: 0, fit: 0.3) == [1, 0])
    #expect(UiShares.widths(uneven, picked: 9, fit: 0) == uneven)
  }

  @Test func aPlaceOnTheBarFindsItsPart() {
    let edges = UiShares.edges([0.5, 0, 0.5])
    #expect(edges.map(\.start) == [0, 0.5, 0.5] && edges.map(\.end) == [0.5, 0.5, 1])
    #expect([0.2, 0.5, 1, -0.1].map { UiShares.at($0, in: [0.5, 0, 0.5]) } == [0, 2, nil, nil])
  }

  @Test func aPartIsLabeledByItsWidth() {
    let labels = [90.0, 89, 56, 55, 0].map { UiShares.label(width: $0, name: 30, share: 30) }
    #expect(labels == [.full, .short, .short, .none, .none])
  }

  // MARK: radar

  @Test func theWebLeavesRoomForItsLabels() {
    #expect([0.0, 36, 37, 60, 74, 90].map(UiRadarWeb.room) == [46, 46, 47, 70, 84, 84])
    let webs = [(660.0, 90.0), (308, 0), (308, 90), (200, 90)]
    #expect(webs.map { UiRadarWeb(count: 5, width: $0.0, longestWord: $0.1).radius * 2 } == [240, 216, 140, 140])
  }

  @Test func theBoxEndsUnderTheLowestPoint() {
    func box(_ heights: [Double]) -> [Double] {
      let box = UiRadarWeb(count: heights.count, width: 660, longestWord: 0).box(heights: heights)
      return [box.center, box.height]
    }
    #expect(box(Array(repeating: 14, count: 8)) == [160, 320])
    #expect(box(Array(repeating: 14, count: 5)) == [160, 298])
    #expect(box(Array(repeating: 14, count: 3)) == [160, 261])
    #expect(box([42, 14, 14, 14, 42, 14, 14, 14]) == [174, 348])
  }

  @Test func aLabelStandsPastItsAxis() {
    let web = UiRadarWeb(count: 8, width: 660, longestWord: 0)
    #expect([0, 1, 2, 4, 6].map { UiRadarWeb.side($0, of: 8) } == [.middle, .start, .start, .middle, .end])
    #expect(round(web.labelPoint(2).x) == 130)
    #expect([0, 2, 4].map { round(web.labelTop($0, height: 28)) } == [-160, -14, 132])
  }

  @Test func aRadarHoldsItsValuesAndFindsTheNearestAxis() {
    #expect(UiRadarWeb.shares([5, 12, -1, nil], max: 10) == [0.5, 1, 0, 0])
    #expect(UiRadarWeb.shares([5], max: 0) == [0])
    let five = UiRadarWeb(count: 5, width: 660, longestWord: 0), eight = UiRadarWeb(count: 8, width: 660, longestWord: 0)
    #expect(five.nearest(x: 0, y: -50) == 0)
    #expect(eight.nearest(x: 50, y: 0) == 2 && eight.nearest(x: -5, y: -50) == 0 && eight.nearest(x: 5, y: 5) == nil)
  }

  // MARK: funnel

  @Test func theBandIsFlatAcrossAStageAndEasedBetweenTwo() {
    #expect([200.0, 308, 660].map { round(UiFunnelShape.area(width: $0)) } == [120, 135.52, 220])
    let shares = UiFunnelShape.shares([420, 210, 100, 0])
    #expect(shares.map(round) == [1, 0.5, 0.238, 0])
    let at = [0.0, 50, 76, 100, 120, 150, 200, 300, 400].map {
      round(UiFunnelShape.thickness(shares, at: $0, of: 400, cross: 200))
    }
    #expect(at == [184, 184, 184, 138, 92.468, 92, 67.905, 21.905, 2])
    #expect(UiFunnelShape.thickness(UiFunnelShape.shares([0, 0]), at: 10, of: 400, cross: 200) == 2)
    #expect(UiFunnelShape.thickness([], at: 10, of: 400, cross: 200) == 2)
  }

  @Test func aStageSaysWhatWasLostOrGained() {
    let steps = UiFunnelShape.steps([48200, 12350, 4200, 4700, 4700, 0, 5])
    #expect(steps.map(\.ofFirst) == ["100%", "26%", "8.7%", "9.8%", "9.8%", "0%", "<0.1%"])
    #expect(steps.map(\.ofBefore) == [nil, "26%", "34%", "112%", "100%", "0%", nil])
    #expect(steps.map(\.change) == [nil, "74%", "66%", "12%", nil, "100%", nil])
    #expect(steps[3].isGain && !steps[1].isGain && !steps[5].isGain)
    let empty = UiFunnelShape.steps([0, 5])
    #expect(empty.allSatisfy { $0.ofFirst == nil && $0.ofBefore == nil && $0.change == nil })
  }

  // MARK: Flow

  private static let budget = UiFlowLayout(
    names: [
      ("Salary", 0), ("Freelance", 0), ("Budget", 1), ("Rent", 2), ("Food", 2), ("Savings", 2), ("Other", 2),
    ],
    links: [(0, 2, 4000), (1, 2, 1000), (2, 3, 1500), (2, 4, 800), (2, 5, 1200), (2, 6, 1500)])
  private static let labels = Array(repeating: 30.0, count: 7)

  @Test func slotsTakeTheLargestScaleThatFits() {
    let flow = Self.budget, (scale, slots) = flow.slots(labelHeights: Self.labels, height: 220)
    #expect(flow.values == [4000, 1000, 5000, 1500, 800, 1200, 1500] && flow.total == 5000)
    #expect(abs(scale - 0.0328) < 1e-7 && 5000 * scale + 4 * 14 <= 220)
    #expect(slots.map { round($0.top) } == [28, 173.2, 25.367, 0, 63.2, 103.44, 156.8])
    #expect(slots.map { round($0.height) } == [145.2, 46.8, 178, 63.2, 40.24, 53.36, 63.2])
  }

  @Test func barsStandInTheirSlotsAndRibbonsOnTheBars() {
    let flow = Self.budget, (scale, slots) = flow.slots(labelHeights: Self.labels, height: 220)
    let (bars, ribbons) = flow.marks(slots, scale: scale)
    #expect(bars.map { round($0.top) } == [35, 180.2, 32.367, 7, 70.2, 110.44, 163.8])
    #expect(bars.map { round($0.height) } == [131.2, 32.8, 164, 49.2, 26.24, 39.36, 49.2])
    #expect(ribbons.map { round($0.from) } == [35, 180.2, 32.367, 81.567, 107.807, 147.167])
    #expect(ribbons.map { round($0.to) } == [32.367, 163.567, 7, 70.2, 110.44, 163.8])
    #expect(ribbons.map { round($0.height) } == [131.2, 32.8, 49.2, 26.24, 39.36, 49.2])
  }

  @Test func aValueNextToNothingKeepsALine() {
    let flow = UiFlowLayout(names: [("a", 0), ("b", 0), ("c", 1)], links: [(0, 2, 1_000_000), (1, 2, 1)])
    let (scale, slots) = flow.slots(labelHeights: [30, 30, 30], height: 220)
    let (bars, ribbons) = flow.marks(slots, scale: scale)
    #expect(bars[1].height == 2 && ribbons[1].height == 1)
  }

  @Test func theFreeWidthGoesBetweenTheColumns() {
    let widths = [40.0, 50, 41, 41, 34, 44, 41]
    let wide = Self.budget.across(labelWidths: widths, width: 660), tight = Self.budget.across(labelWidths: widths, width: 200)
    #expect(wide.starts == [0, 304, 599] && wide.width == 660)
    #expect(tight.starts == [0, 83, 157] && tight.width == 218)
  }

  @Test func theHeightComesFromTheLabels() {
    func column(_ count: Int) -> UiFlowLayout { UiFlowLayout(names: (0..<count).map { ("\($0)", 0) }, links: []) }
    #expect(Self.budget.height(labelHeights: Self.labels) == 220)
    #expect(column(8).height(labelHeights: Array(repeating: 30, count: 8)) == 340)
    #expect(column(23).height(labelHeights: Array(repeating: 16, count: 23)) == 575)
    #expect(!column(8).isDense && column(9).isDense)
  }

  @Test func aPickPoursThroughTheWholeWay() {
    let rent = Self.budget.trace(.name(3)), salary = Self.budget.trace(.name(0)), freelance = Self.budget.trace(.link(1))
    #expect(rent.links.map(round) == [0.3, 0.3, 1, 0, 0, 0] && rent.names.map(round) == [0.3, 0.3, 0.3, 1, 0, 0, 0])
    #expect(salary.links.map(round) == [1, 0, 0.8, 0.8, 0.8, 0.8])
    #expect(salary.names.map(round) == [1, 0, 0.8, 0.8, 0.8, 0.8, 0.8])
    #expect(freelance.links.map(round) == [0, 1, 0.2, 0.2, 0.2, 0.2])
    #expect(freelance.names.map(round) == [0, 1, 0.2, 0.2, 0.2, 0.2, 0.2])
    #expect(Self.budget.trace(nil).links.allSatisfy { $0 == 0 } && Self.budget.trace(.name(99)).names.allSatisfy { $0 == 0 })
  }

  @Test func aNameThatGivesMoreThanItGetsIsNeverOverfull() {
    let flow = UiFlowLayout(names: [("a", 0), ("b", 1), ("c", 2), ("d", 3)], links: [(0, 1, 2), (1, 2, 5), (2, 3, 5)])
    let lit = flow.trace(.name(3))
    #expect(lit.links == [1, 1, 1] && lit.names == [1, 1, 1, 1])
    let first = flow.trace(.name(0))
    #expect(first.links.map(round) == [1, 0.4, 0.4] && first.names.map(round) == [1, 0.4, 0.4, 0.4])
  }

  @Test func theWaysOfANameStartWithTheLargest() {
    let budget = Self.budget.ways(of: 2), rent = Self.budget.ways(of: 3)
    #expect(budget.isOut && budget.links.map(\.to) == [3, 6, 5, 4])
    #expect(!rent.isOut && rent.links.map(\.from) == [2])
  }

  @Test func oddLinksAreLeftOut() {
    let flow = UiFlowLayout(
      names: [("a", 0), ("a", 1), ("b", 900)],
      links: [(0, 1, 5), (1, 0, 5), (0, 0, 5), (0, 7, 5), (-1, 1, 5), (0, 1, 0), (0, 1, -2), (0, 1, .nan), (0, 1, 3)])
    #expect(flow.links.map(\.value) == [5, 3] && Set(flow.links.map(\.id)).count == 2)
    #expect(flow.names.map(\.text) == ["a", "a (2)", "b"])
    let empty = UiFlowLayout(names: [], links: [(0, 1, 5)])
    #expect(empty.links.isEmpty && empty.columns.isEmpty && empty.height(labelHeights: []) == 220)
    #expect(empty.slots(labelHeights: [], height: 220).slots.isEmpty && empty.across(labelWidths: [], width: 300).width == 300)
  }

  // MARK: Rings

  @Test func ringsStandInsideEachOther() {
    let bands = UiRingDial.bands(3)
    #expect(bands.map { [$0.outer, $0.inner, $0.middle] } == [[106, 93, 99.5], [86, 73, 79.5], [66, 53, 59.5]])
    #expect(bands.map(\.ticks) == [56, 44, 32] && UiRingDial.bands(4).map(\.ticks) == [56, 48, 36, 28])
    #expect(UiRingDial.bands(0).isEmpty)
  }

  @Test func theArcClosesFirstAndThenTheSecondLapStarts() {
    let arcs = [0, 0.43, 1, 1.12, 2.3].map(UiRingDial.arc)
    #expect(arcs.map { round($0.arc) } == [0, 0.43, 1, 1, 1] && arcs.map { round($0.lap) } == [0, 0, 0, 0.12, 1])
    #expect(arcs.map { $0.marker.map { round($0 * 360) } } == [nil, 154.8, 0, 43.2, 108])
    #expect([0, 0.005, 0.006].map { UiRingDial.arc($0).marker != nil } == [false, false, true])
    let shares = [(nil, 8.0), (5, 0), (-1, 8), (6, 8), (1e300, 1e-300)].map { UiRingDial.share($0.0, max: $0.1) }
    #expect(shares == [0, 0, 0, 0.75, 0])
  }

  // MARK: The trend of a Stat

  @Test func aTrendGoesThroughEveryValueAndNeverPastOne() {
    let line = UiTrendLine.heights([1, 3, 2, 2, 5], count: 9)
    #expect([0, 2, 4, 6, 8].map { round(line[$0]) } == [0, 0.5, 0.25, 0.25, 1])
    #expect(line[1] > 0 && line[1] < 0.5 && round(line[5]) == 0.25 && line.allSatisfy { $0 >= 0 && $0 <= 1 })
    #expect(UiTrendLine.heights([4, 1]).count == UiTrendLine.count)
    #expect(UiTrendLine.heights([4, 1]).first == 1 && UiTrendLine.heights([4, 1]).last == 0)
    #expect(UiTrendLine.heights([7, 7], count: 3) == [0.5, 0.5, 0.5])
  }
}
