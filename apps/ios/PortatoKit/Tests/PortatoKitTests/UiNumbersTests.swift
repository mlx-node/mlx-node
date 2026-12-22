import Foundation
import Testing

@testable import PortatoKit

/// The same cases as `gen-ui-numbers.test.ts` on the desktop and `polish_tests.rs` in the engine.
@Suite struct UiNumbersTests {
  @Test func numbersReadAsAPersonWritesThem() {
    let cases: [(Double, String)] = [
      (100.0 / 3, "33.33"), (0.1 + 0.2, "0.3"), (0.0042, "0.0042"), (0.000123456, "0.000123"), (1.0842, "1.0842"),
      (1.08421, "1.08"), (1_234_567, "1,234,567"), (-1234.5, "-1,234.5"), (2026, "2026"), (1899, "1,899"),
      (2026.5, "2,026.5"), (0, "0"),
    ]
    for (value, text) in cases { #expect(UiNumbers.text(value) == text) }
  }

  @Test func aUnitStandsWhereItBelongs() {
    let cases: [(JSON, String?, String, String?)] = [
      (1284000, "$", "$1,284,000", nil), (1580.5, "$", "$1,580.50", nil), (-3250, "€", "-€3,250", nil),
      (2000, "$", "$2,000", nil), (2000, nil, "2000", nil), (14, "°C", "14", "°C"), ("$1,200", "$", "$1,200", nil),
      ("25%", "%", "25%", nil), ("—", "$", "—", nil), ("Pro", nil, "Pro", nil),
    ]
    for (value, unit, text, after) in cases {
      let reading = UiNumbers.reading(value, unit: unit)
      #expect(reading.text == text && reading.unit == after)
    }
    #expect(UiNumbers.withUnit("10", "%") == "10%" && UiNumbers.withUnit("3", "nights") == "3 nights")
  }

  @Test func aHalfGoesAwayFromZeroAsOnTheDesktop() {
    let cents: [(Double, String)] = [
      (1.125, "$1.13"), (0.005, "$0.01"), (-1.125, "-$1.13"), (0.625, "$0.63"), (2.675, "$2.68"),
    ]
    for (value, text) in cents { #expect(UiNumbers.reading(.number(value), unit: "$").text == text) }
    let ticks: [(Double, String)] = [(12345, "12.35K"), (1_234_500, "1.23M"), (-12345, "-12.35K"), (99999, "100K")]
    for (value, text) in ticks { #expect(UiNumbers.tick(value) == text) }
  }

  @Test func aColumnHeadNamesItsUnitOnce() {
    let heads = [("Done %", "%"), ("Weight (g)", "g"), ("Weight", "g"), ("Price", "$/mo"), ("City", "")]
    #expect(heads.map { UiNumbers.head($0.0, $0.1) } == ["Done %", "Weight (g)", "Weight (g)", "Price ($/mo)", "City"])
  }

  @Test func aColumnReadsOneWay() {
    let years = UiNumberStyle([1998, 2024], unit: nil), mixed = UiNumberStyle([1998, 2600], unit: nil)
    #expect(UiNumbers.text(1998, years) == "1998" && UiNumbers.text(1998, mixed) == "1,998")
    let price = UiNumberStyle([1580.5, 1720], unit: "$")
    #expect(UiNumbers.text(1720, price) == "1,720.00")
    #expect(UiNumbers.tick(3_000_000) == "3M" && UiNumbers.tick(250_500) == "250.5K" && UiNumbers.tick(2000) == "2000")
  }

  @Test func textThatIsANumberSortsAsOne() {
    #expect(["$1,200", "4%", "-3.5", "+12", "−2%"].map(UiNumbers.number(in:)) == [1200, 4, -3.5, 12, -2])
    #expect(["Pro", "2024-05-01", "3 seats", "", "$"].map(UiNumbers.number(in:)) == [nil, nil, nil, nil, nil])
  }

  @Test func aTypedNumberFollowsTheKeyboard() {
    let german = Locale(identifier: "de_DE"), english = Locale(identifier: "en_US")
    #expect(UiNumbers.typed("250000,5", locale: german) == 250_000.5)
    #expect(UiNumbers.typed("250,000.5", locale: english) == 250_000.5)
    #expect(UiNumbers.typed("", locale: english) == nil && UiNumbers.typed("1.2.3", locale: english) == nil)
    #expect(UiNumbers.editable(250_000.5, locale: german) == "250000,5")
  }
}
