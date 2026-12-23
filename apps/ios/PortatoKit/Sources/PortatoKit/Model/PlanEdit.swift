import Foundation

extension String {
  /// The start of a text that fits a limit of the host, which counts UTF-16 units.
  public func prefix(utf16 most: Int) -> String {
    var units = 0
    return String(prefix { character in
      units += character.utf16.count
      return units <= most
    })
  }
}

/// What the small editor holds while the person sets the title and the time of a reminder or a plan. Clock times are
/// those of the computer.
public struct PlanEdit: Sendable, Equatable {
  public enum Repeats: String, Sendable, CaseIterable { case never, week, month, year, minutes }

  public var title: String
  public var repeats: Repeats
  /// For ``Repeats/never``.
  public var at: Date
  /// A task without a time.
  public var isAtOnce: Bool
  public var days: Set<Weekday>
  public var isEverySecondWeek: Bool
  /// 1 to 31. A month without it takes its last day.
  public var day: Int
  public var month: Int
  /// Minutes since 00:00.
  public var clock: Int
  /// Minutes between two runs.
  public var interval: Int

  /// The repeats that this kind of job can have.
  public let choices: [Repeats]
  /// Only a task can start at once.
  public let canStartAtOnce: Bool
  /// The intervals of the menu.
  public let intervals: [Int]
  /// The week that every second week counts from.
  private let from: String

  /// A new reminder. The first time is the next full hour.
  public init(reminder title: String, now: Date = .now, calendar: Calendar = .current) {
    self.init(
      title: title.prefix(utf16: JobInput.maxTitle), kind: .reminder, target: nil,
      plan: .once(at: Self.nextHour(now, calendar)), calendar: calendar, now: now)
  }

  public init(_ input: JobInput, now: Date = .now, calendar: Calendar = .current) {
    self.init(
      title: input.title, kind: input.kind, target: input.target, plan: input.plan, calendar: calendar, now: now)
  }

  private init(title: String, kind: JobKind, target: MonitorTarget?, plan: JobPlan, calendar: Calendar, now: Date) {
    // The computer counts days and months in this one, whatever the phone shows.
    let calendar = calendar.gregorian
    self.title = title
    choices =
      switch kind {
      case .task: [.never]
      case .monitor: [.minutes, .week, .month, .year]
      case .reminder, .routine: Repeats.allCases
      }
    let parts = calendar.dateComponents([.month, .day, .hour, .minute, .weekday], from: now)
    at = Self.nextHour(now, calendar)
    (canStartAtOnce, isAtOnce) = (kind == .task, false)
    days = [Weekday(calendarNumber: parts.weekday ?? 2)]
    (isEverySecondWeek, day, month) = (false, parts.day ?? 1, parts.month ?? 1)
    clock = 9 * 60
    interval = max(60, Self.shortest(kind, target))
    var from = Self.monday(of: now, calendar)
    switch plan {
    case .once(let at):
      repeats = .never
      isAtOnce = kind == .task && at <= now
      // A time that passed is of no use.
      if at > now { self.at = at }
      let parts = calendar.dateComponents([.hour, .minute], from: self.at)
      clock = (parts.hour ?? 9) * 60 + (parts.minute ?? 0)
    case .week(let days, let time, let every, let start):
      (repeats, self.days, isEverySecondWeek) = (.week, Set(days), every == 2)
      clock = Self.minutes(time) ?? clock
      if !start.isEmpty { from = start }
    case .month(let day, let time):
      (repeats, self.day, clock) = (.month, day, Self.minutes(time) ?? clock)
    case .year(let month, let day, let time):
      (repeats, self.month, self.day, clock) = (.year, month, day, Self.minutes(time) ?? clock)
    case .every(let minutes): (repeats, interval) = (.minutes, minutes)
    }
    self.from = from
    let shortest = Self.shortest(kind, target)
    intervals = Set([1, 5, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, interval]).filter { $0 >= shortest }.sorted()
  }

  /// The same for a form that opens again. A time that passed meanwhile is of no use.
  func again(now: Date, calendar: Calendar = .current) -> PlanEdit {
    var edit = self
    if at <= now { edit.at = Self.nextHour(now, calendar) }
    return edit
  }

  /// `REMINDER_MIN_MINUTES`, `ROUTINE_MIN_MINUTES` and `MONITOR_MIN_MINUTES`.
  private static func shortest(_ kind: JobKind, _ target: MonitorTarget?) -> Int {
    switch kind {
    case .reminder: 15
    case .routine, .task: 60
    case .monitor: target?.shortestMinutes ?? 60
    }
  }

  private static func nextHour(_ now: Date, _ calendar: Calendar) -> Date {
    calendar.nextDate(after: now, matching: DateComponents(minute: 0), matchingPolicy: .nextTime)
      ?? now.addingTimeInterval(3600)
  }

  private static func monday(of date: Date, _ calendar: Calendar) -> String {
    let back = (calendar.component(.weekday, from: date) + 5) % 7
    let monday = calendar.date(byAdding: .day, value: -back, to: date) ?? date
    let parts = calendar.dateComponents([.year, .month, .day], from: monday)
    return [parts.year ?? 2026, parts.month ?? 1, parts.day ?? 1].map { two($0) }.joined(separator: "-")
  }

  private static func two(_ number: Int) -> String { number < 10 ? "0\(number)" : "\(number)" }

  public static func minutes(_ time: String) -> Int? {
    let parts = time.split(separator: ":", omittingEmptySubsequences: false).map { Int($0) }
    guard parts.count == 2, let hour = parts[0], let minute = parts[1], (0..<24).contains(hour),
      (0..<60).contains(minute)
    else { return nil }
    return hour * 60 + minute
  }

  /// `HH:MM`
  public static func time(_ minutes: Int) -> String { "\(two(minutes / 60)):\(two(minutes % 60))" }

  public var plan: JobPlan {
    let time = Self.time(clock)
    switch repeats {
    case .never: return .once(at: isAtOnce ? Date(timeIntervalSince1970: 0) : at)
    case .week:
      let days = Weekday.allCases.filter(days.contains)
      return .week(days: days, time: time, every: isEverySecondWeek ? 2 : 1, from: from)
    case .month: return .month(day: day, time: time)
    case .year: return .year(month: month, day: day, time: time)
    case .minutes: return .every(minutes: interval)
    }
  }

  /// The title as it goes to the computer.
  public var cleanTitle: String { title.trimmingCharacters(in: .whitespacesAndNewlines) }

  /// What the person has to fill in first. The computer says the rest.
  public var gap: String? {
    if cleanTitle.isEmpty { return "Write what it is." }
    if cleanTitle.utf16.count > JobInput.maxTitle { return "The title can have \(JobInput.maxTitle) characters." }
    if repeats == .week, days.isEmpty { return "Choose at least one day of the week." }
    return nil
  }
}
