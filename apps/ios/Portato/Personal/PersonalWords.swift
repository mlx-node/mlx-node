import PortatoKit
import SwiftUI

/// The words of Personal, the same as on its page of the desktop app.
enum PersonalWords {
  static let agent = "Personal"

  static func name(_ state: PersonalState?) -> String {
    let name = PlainText.wordsLine(state?.agentName ?? "")
    return name.isEmpty ? agent : name
  }

  // MARK: Time

  static func clock(_ date: Date) -> String { date.formatted(date: .omitted, time: .shortened) }

  /// `today`, `tomorrow`, `Friday`, `3 January`.
  static func day(_ date: Date, now: Date = .now, calendar: Calendar = .current) -> String {
    let days = calendar.dateComponents([.day], from: calendar.startOfDay(for: now), to: calendar.startOfDay(for: date)).day
    switch days ?? 0 {
    case 0: return "today"
    case 1: return "tomorrow"
    case -1: return "yesterday"
    case -6...6: return date.formatted(.dateTime.weekday(.wide))
    default:
      let isThisYear = calendar.isDate(date, equalTo: now, toGranularity: .year)
      return date.formatted(isThisYear ? .dateTime.day().month(.wide) : .dateTime.day().month(.wide).year())
    }
  }

  static func time(_ date: Date, now: Date = .now) -> String { "\(day(date, now: now)) \(clock(date))" }

  /// What stands on this phone is from `since`.
  static func away(_ host: String, since: Date?) -> String {
    let line = "\(host) is not connected."
    return since.map { "From \(time($0)). \(line)" } ?? line
  }

  /// The first letter in upper case, for a line that begins with a day.
  static func line(_ text: String) -> String { text.prefix(1).uppercased() + text.dropFirst() }

  // MARK: Messages

  static func name(_ kind: MessageKind?) -> String {
    switch kind {
    case .reminder: "Reminder"
    case .routine: "Routine"
    case .monitor: "Monitor"
    case .task: "Task"
    case .brief: "Brief"
    case .problem: "Problem"
    case .hello: "Hello"
    case nil: "Message"
    }
  }

  static func icon(_ kind: MessageKind?) -> String {
    switch kind {
    case .reminder: "bell"
    case .routine: "repeat"
    case .monitor: "eye"
    case .task: "bolt"
    case .brief: "sun.horizon"
    case .problem: "exclamationmark.triangle"
    case .hello: "sparkles"
    case nil: "bubble.left"
    }
  }

  // MARK: Jobs

  static func name(_ kind: JobKind) -> String {
    switch kind {
    case .routine: "Routine"
    case .monitor: "Monitor"
    case .reminder: "Reminder"
    case .task: "Task"
    }
  }

  static func icon(_ kind: JobKind) -> String {
    switch kind {
    case .routine: "repeat"
    case .monitor: "eye"
    case .reminder: "bell"
    case .task: "bolt"
    }
  }

  static func reads(_ input: JobInput) -> String {
    switch input.reads {
    case .web: "The web, not your notes"
    case .private: "Your notes and records, not the web"
    case .nothing: input.target == nil ? "Only this text" : "Only what it looks at"
    }
  }

  static func tells(_ input: JobInput) -> String {
    let when = PlainText.words(input.tellWhen)
    if !when.isEmpty { return line(when) }
    return input.kind == .task ? "When it is done" : input.target == nil ? "Each time" : "At each change"
  }

  static func goes(_ delivery: JobDelivery) -> String {
    switch delivery {
    case .message: "A message in the chat"
    case .brief: "Your next brief"
    case .log: "Only the Activity page of the computer"
    }
  }

  /// What a monitor looks at, whole.
  static func target(_ target: MonitorTarget) -> (name: String, text: String) {
    switch target {
    case .page(let url, _): ("Watches the page", PlainText.visible(url))
    case .search(let query): ("Searches the web for", PlainText.visible(query))
    case .feed(let url): ("Watches the feed", PlainText.visible(url))
    case .folder(let path): ("Watches the folder", PlainText.visible(path))
    }
  }

  // MARK: Runs

  static func name(_ run: PersonalRun, of kind: JobKind) -> String {
    switch run.state {
    case .waiting: return "Waiting"
    case .running: return "Running"
    default: break
    }
    return switch run.result {
    case .told: "Told you"
    case .brief: "Kept for the brief"
    case .quiet: kind == .monitor ? "No change" : "Nothing to tell"
    case .failed: "Failed"
    case .cancelled: "Stopped"
    case .missed: "Missed"
    case nil: run.state == .failed ? "Failed" : "Done"
    }
  }

  static func tone(_ result: RunResult?) -> Tone {
    switch result {
    case .told: .success
    case .brief: .info
    case .failed: .danger
    case .missed: .warning
    case .quiet, .cancelled, nil: .neutral
    }
  }

  /// Why the run of one job has not started, inside a line.
  static func waits(_ reason: WaitReason?) -> String {
    switch reason {
    case .engineOff: "waits for the engine"
    case .noModel: "waits for a model"
    case .busy: "waits for the model"
    case .memory: "waits for free memory"
    case .battery: "waits for power"
    case .offline: "waits for a connection"
    case .otherComputer: "waits for the other computer"
    case .limit: "waits for tomorrow, today is full"
    case nil: "waits for its turn"
    }
  }

  static func why(_ reason: WaitReason, host: String) -> String {
    switch reason {
    case .engineOff: "The engine is off."
    case .noModel: "No model on \(host). Download one there."
    case .busy: "Another answer runs first."
    case .memory: "\(host) has not enough free memory now."
    case .battery: "\(host) runs on battery."
    case .offline: "\(host) has no Internet now."
    case .otherComputer: "The engine is on another computer, and it may not get your notes. Change this in Portato on \(host)."
    case .limit: "The runs of today are used up."
    }
  }

  // MARK: Notes

  static func title(_ kind: NoteKind) -> String {
    switch kind {
    case .rule: "Rules"
    case .preference: "Preferences"
    case .person: "People"
    case .fact: "Facts"
    case .plan: "Plans"
    }
  }

  static func one(_ kind: NoteKind) -> String {
    switch kind {
    case .rule: "Rule"
    case .preference: "Preference"
    case .person: "Person"
    case .fact: "Fact"
    case .plan: "Plan"
    }
  }

  static func by(_ author: NoteAuthor?) -> String {
    switch author {
    case .person: "You wrote it"
    case .agent: "From the chat"
    case .writer: "Kept from what you typed"
    case .tidy: "From the nightly tidy"
    case nil: "Kept"
    }
  }
}

extension Weekday {
  /// `Mon`, in the language of the phone.
  var short: String { Calendar.current.shortStandaloneWeekdaySymbols[calendarNumber - 1] }
  var long: String { Calendar.current.standaloneWeekdaySymbols[calendarNumber - 1] }
}
