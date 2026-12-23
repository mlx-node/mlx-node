import Foundation

/// Times in words, in the form of this phone: `today 17:00`, `Friday 08:00`, `3 January 08:00`.
public struct PersonalTimes: Sendable {
  /// The zone of the computer; nil from an older one, which does not say it.
  public var zone: TimeZone?
  public var now: Date
  /// This phone's, with the dates of the computer.
  public private(set) var calendar: Calendar
  public var locale: Locale

  public init(
    zone: TimeZone? = nil, now: Date = .now, calendar: Calendar = .current, locale: Locale = .autoupdatingCurrent
  ) {
    (self.zone, self.now, self.calendar, self.locale) = (zone, now, calendar.gregorian, locale)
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

  /// When a job that is on comes next. The plan of one that comes once says its time already. A look takes a moment,
  /// and the list has its end within a minute.
  public func next(_ job: PersonalJob) -> String? {
    guard job.state == .on, let next = job.nextAt else { return nil }
    let late = now.timeIntervalSince(next)
    if late >= 0 { return job.kind == .monitor && late < 120 ? "Next: in 1 min" : "Due now" }
    if case .once = job.input.plan { return nil }
    return "Next: \(planned(next))"
  }

  // MARK: Plans

  /// When a job comes, in words. A task that waits for the person starts with the press, once its time has come.
  public func when(_ job: PersonalJob) -> String {
    let isWaiting = job.state == .draft || job.wasNeverOn
    if job.kind == .task, isWaiting, case .once(let at) = job.input.plan, at <= now { return "At once" }
    return words(job.input.plan)
  }

  public func when(_ change: PersonalJob.Proposal) -> String { change.when ?? words(change.input.plan) }

  /// `Weekdays at 16:00`, `Every hour`, `Tomorrow at 17:00 (11:00 here)`: the sentences of `planWords` in
  /// `packages/dashboard/src/personal/plan.ts`, with the days and the clock in the form of this phone.
  public func words(_ plan: JobPlan) -> String {
    switch plan {
    case .once(let at):
      let there = there(at) ?? self
      let words = "\(Self.capital(there.day(at))) at \(there.clock(at))"
      return here(at).map { "\(words) (\($0))" } ?? words
    case .every(let minutes): return "Every \(Self.duration(minutes))"
    case .week(let days, let time, let every, _): return "\(week(days, isSecond: every == 2)) at \(wall(time))"
    case .month(let day, let time):
      return "\(day == 31 ? "On the last day of each month" : "Monthly on the \(Self.ordinal(day))") at \(wall(time))"
    case .year(let month, let day, let time):
      // A year with a 29 February.
      let date = onWall.calendar.date(from: DateComponents(year: 2028, month: month, day: day))
      let name = date.map { $0.formatted(onWall.style().day().month(.wide)) } ?? "\(day)/\(month)"
      return "Every year on \(name) at \(wall(time))"
    }
  }

  /// For a date or a clock time that is no moment: no summer time moves it.
  private var onWall: PersonalTimes {
    var wall = self
    (wall.calendar.timeZone, wall.calendar.locale) = (.gmt, locale)
    return wall
  }

  /// `HH:MM` of a plan.
  private func wall(_ time: String) -> String {
    PlanEdit.minutes(time).map { onWall.clock(Date(timeIntervalSince1970: Double($0) * 60)) } ?? time
  }

  private func week(_ given: [Weekday], isSecond: Bool) -> String {
    let days = Weekday.allCases.filter(given.contains), symbols = onWall.calendar.standaloneWeekdaySymbols
    let names = days.map { symbols[$0.calendarNumber - 1] }
    let group: String? =
      switch Set(days) {
      case Set(Weekday.allCases): "every day"
      case Weekday.working: "weekdays"
      case [.sat, .sun]: "weekends"
      default: nil
      }
    let list = names.count < 2 ? names.joined() : "\(names.dropLast().joined(separator: ", ")) and \(names.last ?? "")"
    if isSecond {
      if let group { return "Every second week, \(group)" }
      return names.count == 1 ? "Every second \(list)" : "Every second week on \(list)"
    }
    return group.map(Self.capital) ?? "Every \(list)"
  }

  private static func capital(_ text: String) -> String { text.prefix(1).uppercased() + text.dropFirst() }

  private static func ordinal(_ number: Int) -> String {
    let isTeen = (11...13).contains(number % 100)
    return "\(number)\(isTeen ? "th" : [1: "st", 2: "nd", 3: "rd"][number % 10] ?? "th")"
  }

  /// What stands after "every": `90 minutes`, `2 hours`, `day`.
  private static func duration(_ minutes: Int) -> String {
    let units = [(10_080, "week"), (1_440, "day"), (60, "hour"), (1, "minute")]
    let (size, unit) = units.first { minutes % $0.0 == 0 } ?? (1, "minute")
    return minutes == size ? unit : "\(minutes / size) \(unit)s"
  }
}
