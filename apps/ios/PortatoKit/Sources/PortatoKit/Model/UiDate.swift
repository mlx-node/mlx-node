import Foundation

/// A day of the Gregorian calendar as a year, a month and a day: never a moment, so no time zone moves it. The engine
/// (`date.rs`) and the desktop (`calendar-day.ts`) read and write the same text.
public struct UiDay: Sendable, Equatable, Comparable {
  public let year: Int
  public let month: Int
  public let day: Int

  public static let first = UiDay(real: 1, 1, 1)
  public static let last = UiDay(real: 9999, 12, 31)

  private static let months = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December",
  ]

  private init(real year: Int, _ month: Int, _ day: Int) { (self.year, self.month, self.day) = (year, month, day) }

  /// A real day of the years 1 to 9999.
  public init?(year: Int, month: Int, day: Int) {
    guard (1...9999).contains(year), (1...12).contains(month), day >= 1, day <= Self.days(of: month, year) else {
      return nil
    }
    self.init(real: year, month, day)
  }

  /// `2027-01-05`, in exactly this form.
  public init?(_ text: String) {
    let bytes = Array(text.utf8)
    guard bytes.count == 10, bytes[4] == UInt8(ascii: "-"), bytes[7] == UInt8(ascii: "-"),
      let year = number(bytes[0..<4]), let month = number(bytes[5..<7]), let day = number(bytes[8..<10])
    else { return nil }
    self.init(year: year, month: month, day: day)
  }

  public static func days(of month: Int, _ year: Int) -> Int {
    switch month {
    case 2: year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) ? 29 : 28
    case 4, 6, 9, 11: 30
    default: 31
    }
  }

  /// `2027-01-05`
  public var text: String { "\(padded(year, 4))-\(padded(month, 2))-\(padded(day, 2))" }
  /// `Jan 5, 2027`, the text of `format(x, "date")`.
  public var shown: String { "\(Self.months[month - 1].prefix(3)) \(day), \(year)" }
  /// `January 5, 2027`
  public var spoken: String { "\(Self.months[month - 1]) \(day), \(year)" }

  public static func < (a: UiDay, b: UiDay) -> Bool { (a.year, a.month, a.day) < (b.year, b.month, b.day) }

  /// The day, or the limit it is past. With a `max` before the `min` the `min` holds.
  public func held(min: UiDay?, max: UiDay?) -> UiDay {
    let low = min ?? Self.first
    return Swift.max(low, Swift.min(max ?? Self.last, self))
  }
}

extension UiDay {
  /// The calendar of the system's picker. It stays at the offset that `zone` has now: its "today" is the person's, and
  /// each day has a noon. A real zone can miss a whole day (Kiritimati had no January 1, 1995).
  public static func calendar(in zone: TimeZone = .current, now: Date = .now) -> Calendar {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = TimeZone(secondsFromGMT: zone.secondsFromGMT(for: now)) ?? .gmt
    calendar.locale = Locale(identifier: "en_US")
    calendar.firstWeekday = 1
    return calendar
  }

  /// The day that `date` is in `calendar`. The years before 1583 of the system's calendar have a February 29 that is no
  /// day here; it is the 28th.
  public init(_ date: Date, in calendar: Calendar) {
    let parts = calendar.dateComponents([.era, .year, .month, .day], from: date)
    guard let year = parts.year, let month = parts.month, let day = parts.day, parts.era != 0, year >= 1 else {
      self = .first
      return
    }
    let last = Self.days(of: month, year)
    self = UiDay(year: year, month: month, day: min(day, last)) ?? .last
  }

  /// Noon of the day.
  public func date(in calendar: Calendar) -> Date {
    calendar.date(from: DateComponents(era: 1, year: year, month: month, day: day, hour: 12)) ?? .now
  }
}

/// A time of day on a 24-hour clock, as minutes from 00:00.
public struct UiTime: Sendable, Equatable {
  public let minutes: Int

  /// The steps a `TimeField` can have, in minutes.
  public static let steps = [1, 5, 10, 15, 30]

  /// Any other number is the nearest step, the smaller of two that are as near.
  public static func step(_ value: Double?) -> Int {
    guard let value, !value.isNaN else { return 5 }
    return steps.min { abs(Double($0) - value) < abs(Double($1) - value) } ?? 5
  }

  public init(minutes: Int) { self.minutes = Swift.min(24 * 60 - 1, Swift.max(0, minutes)) }

  /// `09:30`, in exactly this form.
  public init?(_ text: String) {
    let bytes = Array(text.utf8)
    guard bytes.count == 5, bytes[2] == UInt8(ascii: ":"), let hour = number(bytes[0..<2]),
      let minute = number(bytes[3..<5]), hour < 24, minute < 60
    else { return nil }
    self.init(minutes: hour * 60 + minute)
  }

  /// `09:30`
  public var text: String { "\(padded(minutes / 60, 2)):\(padded(minutes % 60, 2))" }

  public func down(to step: Int) -> UiTime { UiTime(minutes: minutes - minutes % Swift.max(1, step)) }

  /// The time of now, for the wheels of a field that has none.
  public static func now(step: Int, in zone: TimeZone = .current, at now: Date = .now) -> UiTime {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = zone
    let parts = calendar.dateComponents([.hour, .minute], from: now)
    return UiTime(minutes: (parts.hour ?? 0) * 60 + (parts.minute ?? 0)).down(to: step)
  }
}

/// The stars of a `Rating`.
public enum UiStars {
  public static func count(_ max: Double?) -> Int {
    guard let max, max.isFinite else { return 5 }
    return Int(Swift.min(10, Swift.max(1, max.rounded())))
  }

  /// What a bound value fills.
  public static func whole(_ value: Double, of count: Int) -> Int {
    value.isFinite ? Int(Swift.min(Double(count), Swift.max(0, value.rounded()))) : 0
  }

  /// What a value that is only shown fills: the nearest half.
  public static func halves(_ value: Double, of count: Int) -> Double {
    value.isFinite ? Swift.min(Double(count), Swift.max(0, (value * 2).rounded() / 2)) : 0
  }

  /// The score under a finger at `x` of a row that is `width` wide. Left of the first star it is 0.
  public static func score(at x: Double, width: Double, of count: Int) -> Int {
    guard width > 0, x >= 0 else { return 0 }
    return Int(Swift.min(Double(count), (x / width * Double(count)).rounded(.down) + 1))
  }
}

private func number(_ digits: ArraySlice<UInt8>) -> Int? {
  var out = 0
  for digit in digits {
    guard (UInt8(ascii: "0")...UInt8(ascii: "9")).contains(digit) else { return nil }
    out = out * 10 + Int(digit - UInt8(ascii: "0"))
  }
  return out
}

private func padded(_ value: Int, _ size: Int) -> String {
  let digits = String(value)
  return String(repeating: "0", count: max(0, size - digits.count)) + digits
}
