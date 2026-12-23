import Foundation
import Testing

@testable import PortatoKit

/// The desktop has the same cases (`packages/dashboard/__test__/gen-ui-dates.test.ts`).
@Suite struct UiDateTests {
  private static let zones = ["Pacific/Kiritimati", "America/Los_Angeles", "Pacific/Apia", "Asia/Kolkata", "GMT"]

  private func day(_ text: String) throws -> UiDay { try #require(UiDay(text), "\(text) is no day") }

  @Test(arguments: [
    ("2027-01-05", "Jan 5, 2027", "January 5, 2027"), ("2026-12-31", "Dec 31, 2026", "December 31, 2026"),
    ("2028-02-29", "Feb 29, 2028", "February 29, 2028"), ("2000-02-29", "Feb 29, 2000", "February 29, 2000"),
    ("0099-07-04", "Jul 4, 99", "July 4, 99"), ("0001-01-01", "Jan 1, 1", "January 1, 1"),
    ("9999-12-31", "Dec 31, 9999", "December 31, 9999"),
  ])
  func aDayHasItsText(_ text: String, _ shown: String, _ spoken: String) throws {
    let day = try day(text)
    #expect(day.text == text && day.shown == shown && day.spoken == spoken)
  }

  @Test(arguments: [
    "", "2027-1-5", "2027-01-5", "27-01-05", "2027/01/05", "2027-01-05T00:00", " 2027-01-05", "2027-13-01",
    "2027-00-10", "2027-04-31", "2027-01-00", "2027-02-29", "1900-02-29", "0000-01-01", "-001-01-01", "+027-01-05",
    "2027-0a-05", "２０２７-01-05", "tomorrow!!",
  ])
  func otherTextIsNoDay(_ text: String) { #expect(UiDay(text) == nil) }

  @Test func aMonthHasItsDays() {
    let months = [(2027, 2), (2028, 2), (1900, 2), (2000, 2), (4, 2), (2027, 4), (2027, 12)]
    #expect(months.map { UiDay.days(of: $0.1, $0.0) } == [28, 29, 28, 29, 29, 30, 31])
  }

  @Test func holdsADayInItsLimits() throws {
    let min = try day("2027-05-03"), max = try day("2027-06-10")
    let held = ["2027-05-02", "2027-05-03", "2027-05-20", "2027-06-10", "2027-06-11", "2030-01-01"]
      .map { UiDay($0)?.held(min: min, max: max).text }
    #expect(held == ["2027-05-03", "2027-05-03", "2027-05-20", "2027-06-10", "2027-06-10", "2027-06-10"])
    let old = try day("1999-01-01")
    #expect(old.held(min: nil, max: nil) == old)
    #expect(old.held(min: min, max: nil) == min && old.held(min: nil, max: max) == old)
    // The engine sends no max before the min; the min holds then.
    #expect(try day("2027-05-20").held(min: max, max: min) == max)
  }

  /// A day that goes through the system's picker is the same day, whatever the zone of the phone. Kiritimati had no
  /// January 1, 1995, Samoa no December 30, 2011, and the clocks of Los Angeles change on March 14, 2027.
  @Test(arguments: zones)
  func theZoneOfThePhoneMovesNoDay(_ name: String) throws {
    let zone = try #require(TimeZone(identifier: name))
    for now in ["2027-01-05T12:00:00Z", "2027-07-05T12:00:00Z"] {
      let calendar = UiDay.calendar(in: zone, now: try Date(now, strategy: .iso8601))
      for text in [
        "2027-01-05", "1995-01-01", "1994-12-31", "2011-12-30", "2027-03-14", "2027-11-07", "2028-02-29", "1970-01-01",
        "0099-07-04", "0001-01-01", "9999-12-31",
      ] {
        let day = try day(text), date = day.date(in: calendar)
        #expect(UiDay(date, in: calendar) == day)
        // The first and the last minute of the day in the picker are in it too.
        #expect(UiDay(calendar.startOfDay(for: date), in: calendar) == day)
        #expect(UiDay(calendar.startOfDay(for: date).addingTimeInterval(86_399), in: calendar) == day)
      }
    }
  }

  @Test func todayIsTheDayOnTheClockOfThePhone() throws {
    // 23:30 on January 4 in Los Angeles is 21:30 on January 5 in Kiritimati.
    let now = try Date("2027-01-05T07:30:00Z", strategy: .iso8601)
    let days = try ["America/Los_Angeles", "GMT", "Pacific/Kiritimati"].map {
      UiDay(now, in: UiDay.calendar(in: try #require(TimeZone(identifier: $0)), now: now)).text
    }
    #expect(days == ["2027-01-04", "2027-01-05", "2027-01-05"])
  }

  /// Before October 15, 1582 the system's calendar is the Julian one.
  @Test func aDateOutsideTheCalendarIsTheNearestDay() throws {
    let calendar = UiDay.calendar(in: .gmt)
    let leap = try #require(calendar.date(from: DateComponents(year: 1500, month: 2, day: 29, hour: 12)))
    #expect(UiDay(leap, in: calendar).text == "1500-02-28")
    #expect(UiDay(.distantPast.addingTimeInterval(-9_000_000), in: calendar) == .first)
    let late = try #require(calendar.date(from: DateComponents(year: 10_000, month: 1, day: 1)))
    #expect(UiDay(late, in: calendar) == .last)
  }

  @Test(arguments: [("00:00", 0), ("09:30", 570), ("16:05", 965), ("23:59", 1439)])
  func aTimeHasItsText(_ text: String, _ minutes: Int) {
    #expect(UiTime(text)?.minutes == minutes && UiTime(minutes: minutes).text == text)
  }

  @Test(arguments: ["", "9:30", "24:00", "12:60", "09.30", "09:3", "09:30:00", "-1:30", "ab:cd"])
  func otherTextIsNoTime(_ text: String) { #expect(UiTime(text) == nil) }

  @Test(arguments: [
    ("09:07", 1, "09:07"), ("09:07", 5, "09:05"), ("09:07", 10, "09:00"), ("09:44", 15, "09:30"),
    ("09:59", 30, "09:30"), ("00:04", 5, "00:00"), ("23:59", 30, "23:30"), ("09:30", 30, "09:30"),
  ])
  func aTimeGoesDownToTheStep(_ from: String, _ step: Int, _ to: String) {
    #expect(UiTime(from)?.down(to: step).text == to)
  }

  @Test func theWheelsOfAnUnsetFieldShowTheTimeOfNow() throws {
    let now = try Date("2026-12-22T14:38:59Z", strategy: .iso8601)
    #expect(UiTime.now(step: 5, in: .gmt, at: now).text == "14:35")
    #expect(UiTime.now(step: 30, in: .gmt, at: now).text == "14:30")
    #expect(UiTime.now(step: 1, in: try #require(TimeZone(identifier: "Asia/Kolkata")), at: now).text == "20:08")
    #expect(UiTime.now(step: 15, in: try #require(TimeZone(identifier: "Pacific/Kiritimati")), at: now).text == "04:30")
  }

  @Test func takesTheNearestStep() {
    #expect(UiTime.steps.map { UiTime.step(Double($0)) } == UiTime.steps)
    #expect([0, 3, 7, 7.5, 20, 22.5, 60, -5].map(UiTime.step) == [1, 1, 5, 5, 15, 15, 30, 1])
    #expect([nil, .nan].map(UiTime.step) == [5, 5])
  }

  @Test func showsAValueAtTheNearestHalf() {
    #expect(
      [4.3, 4.2, 4.25, 4.74, 4.75, 0.2, 0, -1, 5, 7].map { UiStars.halves($0, of: 5) }
        == [4.5, 4, 4.5, 4.5, 5, 0, 0, 0, 5, 5])
  }

  @Test func keepsABoundScoreWhole() {
    #expect([0, 3, 3.4, 3.5, 9, -2, 1e300, .nan].map { UiStars.whole($0, of: 5) } == [0, 3, 3, 4, 5, 0, 5, 0])
  }

  @Test func hasOneToTenStars() {
    #expect([5, 10, 3.6, 40, 0, nil, .nan].map(UiStars.count) == [5, 10, 4, 10, 1, 5, 5])
  }

  @Test func readsTheScoreUnderTheFinger() {
    // Five cells of 38 points.
    #expect(
      [-0.1, 0, 37.9, 38, 113.9, 114, 189.9, 190, 400].map { UiStars.score(at: $0, width: 190, of: 5) }
        == [0, 1, 1, 2, 3, 4, 5, 5, 5])
    // Ten cells on a narrow card.
    #expect([-5, 0, 100, 299, 301].map { UiStars.score(at: $0, width: 300, of: 10) } == [0, 1, 4, 10, 10])
    #expect(UiStars.score(at: 10, width: 0, of: 5) == 0)
  }
}
