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

  /// A moment on this phone's clock. The times of a routine are those of the computer: ``PersonalStore/times(at:)``.
  static func clock(_ date: Date) -> String { PersonalTimes().clock(date) }
  static func day(_ date: Date) -> String { PersonalTimes().day(date) }
  static func time(_ date: Date) -> String { PersonalTimes().time(date) }
  static func by(_ date: Date) -> String { PersonalTimes().by(date) }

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
    case .mail: "Your mail, not the web"
    case .messages: "Your messages, not the web"
    case .github: "GitHub, not the web"
    case .nothing: input.target == nil ? "Only this text" : "Only what it looks at"
    }
  }

  static func tells(_ input: JobInput) -> String {
    let when = PlainText.words(input.tellWhen)
    if !when.isEmpty { return PersonalPhrases.when(when) }
    return input.kind == .task ? "When it is done" : input.target == nil ? "Each time" : "At each change"
  }

  static func stops(_ input: JobInput) -> String {
    let when = PlainText.words(input.stopWhen)
    return when.isEmpty ? "When you turn it off" : PersonalPhrases.when(when)
  }

  static func goes(_ place: JobPlace) -> String {
    switch place {
    case .message: "A message in Personal"
    case .brief: "Your next brief"
    case .log: "Activity only"
    case .silent: "A message without a notification, the brief is off"
    }
  }

  /// What Less of this does to a job, and did.
  static func less(isBriefOff: Bool) -> String {
    isBriefOff ? "without a notification from now on" : "with the brief from now on"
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

  static func name(_ run: PersonalRun) -> String {
    switch run.state {
    case .waiting: return "Waiting"
    case .running: return "Running"
    default: break
    }
    return switch run.result {
    case .told: "Told you"
    case .brief: "Kept for the brief"
    case .quiet: "Nothing to tell"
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

  /// Why it ran at another moment than its plan says. A monitor always runs after a change.
  static func cause(_ run: PersonalRun, of kind: JobKind) -> String? {
    switch run.cause {
    case .late: "later than planned"
    case .change: kind == .monitor ? nil : "after a change"
    case .person: "started by you"
    case .time, nil: nil
    }
  }

  /// Why work has not started, as the pages of the desktop app say it. "This computer" there has a name here.
  static func why(_ reason: WaitReason?, host: String) -> String {
    switch reason {
    case .engineOff: "The engine is off"
    case .noModel: "No model on \(host)"
    case .busy: "Starts when you and the engine are free"
    case .memory: "Waits for free memory"
    case .battery: "Waits until the computer has power"
    case .offline: "Waits for the internet"
    case .otherComputer: "Waits until Portato uses the engine of \(host)"
    case .limit: "Today's limit is reached"
    case .retry: "It did not start. It tries again soon."
    case nil: "Waits for its turn"
    }
  }

  // MARK: Notes

  /// Why a rule of the app kept a note out.
  static func why(_ reason: PersonalCall.NoNote) -> String {
    switch reason {
    case .notYourWords: "Not in your words"
    case .onlyAsked: "It was a question"
    case .saidNo: "Against your words"
    case .learnOff: "Learning is off"
    case .secret: "It looks like a password"
    case .tooLong: "Too long for a note"
    }
  }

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

  /// Who saved a note.
  static func by(_ note: PersonalNote) -> String {
    switch note.by {
    case .person: note.isChangedByPerson ? "Changed by you" : "Added by you"
    case .agent: "Saved in the conversation"
    case .writer: "Learned from your messages"
    case .tidy: "Tidied up"
    case nil: "Saved"
    }
  }
}

extension Weekday {
  /// `Mon`, in the language of the phone.
  var short: String { Calendar.current.shortStandaloneWeekdaySymbols[calendarNumber - 1] }
  var long: String { Calendar.current.standaloneWeekdaySymbols[calendarNumber - 1] }
}
