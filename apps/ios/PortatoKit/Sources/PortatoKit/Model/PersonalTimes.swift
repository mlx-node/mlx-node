import Foundation

/// Times in words, in the form of this phone: `today 17:00`, `Friday 08:00`, `3 January 08:00`.
public struct PersonalTimes: Sendable {
  /// The zone of the computer; nil from an older one, which does not say it.
  public var zone: TimeZone?
  public var now: Date
  /// This phone's.
  public var calendar: Calendar
  public var locale: Locale

  public init(
    zone: TimeZone? = nil, now: Date = .now, calendar: Calendar = .current, locale: Locale = .autoupdatingCurrent
  ) {
    (self.zone, self.now, self.calendar, self.locale) = (zone, now, calendar, locale)
  }

  private func style(_ time: Date.FormatStyle.TimeStyle? = nil) -> Date.FormatStyle {
    Date.FormatStyle(
      date: time == nil ? nil : .omitted, time: time, locale: locale, calendar: calendar, timeZone: calendar.timeZone)
  }

  public func clock(_ date: Date) -> String { date.formatted(style(.shortened)) }

  /// `today`, `tomorrow`, `Friday`, `3 January`.
  public func day(_ date: Date) -> String {
    let days = calendar.dateComponents([.day], from: calendar.startOfDay(for: now), to: calendar.startOfDay(for: date))
    switch days.day ?? 0 {
    case 0: return "today"
    case 1: return "tomorrow"
    case -1: return "yesterday"
    case -6...6: return date.formatted(style().weekday(.wide))
    default:
      let short = style().day().month(.wide)
      return date.formatted(calendar.isDate(date, equalTo: now, toGranularity: .year) ? short : short.year())
    }
  }

  public func time(_ date: Date) -> String { "\(day(date)) \(clock(date))" }

  /// When something has to be done: `By 17:00` for today, else with its day.
  public func by(_ date: Date) -> String { "By \(calendar.isDate(date, inSameDayAs: now) ? clock(date) : time(date))" }

  /// This phone's calendar with the clock of the computer.
  var hostCalendar: Calendar {
    var host = calendar
    if let zone { host.timeZone = zone }
    return host
  }

  /// From 18:00 on the clock of the computer ``When/evening`` is in two hours.
  public var isEveningOver: Bool { hostCalendar.component(.hour, from: now) >= 18 }

  /// The clock of the computer, when it shows another time than this phone's.
  private func there(_ date: Date) -> PersonalTimes? {
    guard let zone, zone.secondsFromGMT(for: date) != calendar.timeZone.secondsFromGMT(for: date) else { return nil }
    var there = self
    there.calendar.timeZone = zone
    return there
  }

  /// What this phone's clock shows then: `10:00 here`. Nil when the computer's shows the same.
  public func here(_ date: Date) -> String? {
    guard let there = there(date) else { return nil }
    let day: Set<Calendar.Component> = [.year, .month, .day]
    let isSameDay = calendar.dateComponents(day, from: date) == there.calendar.dateComponents(day, from: date)
    return "\(isSameDay && there.day(date) == self.day(date) ? clock(date) : time(date)) here"
  }

  /// A time that a routine has on the clock of the computer: `Friday 16:00 (10:00 here)`.
  public func planned(_ date: Date) -> String {
    guard let there = there(date), let here = here(date) else { return time(date) }
    return "\(there.time(date)) (\(here))"
  }

  /// A time that the computer wrote on its own clock.
  public func planned(_ time: LocalTime) -> String { time.date(in: hostCalendar).map(planned) ?? "" }

  /// `Paused until Friday 16:00 (10:00 here)`. Nil: until the person resumes it.
  public func paused(until date: Date?) -> String { date.map { "Paused until \(planned($0))" } ?? "Paused" }

  /// When a job that is on comes next. The plan of one that comes once says its time already, on the clock of the
  /// computer. A look takes a moment, and the list has its end within a minute.
  public func next(_ job: PersonalJob) -> String? {
    guard job.state == .on, let next = job.nextAt else { return nil }
    let late = now.timeIntervalSince(next)
    if late >= 0 { return job.kind == .monitor && late < 120 ? "Next: in 1 min" : "Due now" }
    if case .once = job.input.plan { return here(next) }
    return "Next: \(planned(next))"
  }
}
