import Foundation

/// One part of the thread as the page draws it.
public struct ThreadPiece: Sendable, Equatable, Identifiable {
  public var part: ThreadPart
  public var entries: [TranscriptEntry]
  public var messages: [PersonalMessage]
  public var id: String { part.sessionId }

  public init(part: ThreadPart, entries: [TranscriptEntry], messages: [PersonalMessage]) {
    self.part = part
    self.entries = entries
    self.messages = messages
  }
}

/// What the thread of Personal shows from top to bottom: turns, the cards of messages, and the lines between them.
public struct PersonalRow: Sendable, Equatable, Identifiable {
  public enum Body: Sendable, Equatable {
    /// The day changes here.
    case day(Date)
    /// The agent starts with an empty context in the middle of a day. The names are files that are no longer open.
    case fresh(files: [String])
    /// The first card that nobody opened comes next. The date is the last thing before it.
    case news(since: Date?)
    case card(PersonalMessage)
    /// One turn: these entries of the part.
    case turn(session: String, entries: Range<Int>)
  }
  public var id: String
  public var body: Body

  /// The card rule of `docs/personal-agent.md`: before the first entry that starts a turn and is newer than the card,
  /// else at the end. The result has one place for each message, in the order of the messages.
  static func places(of messages: [PersonalMessage], in entries: [TranscriptEntry]) -> [Int] {
    messages.map { message in
      let at = message.at.timeIntervalSince1970 * 1000
      return entries.firstIndex { $0.startsTurn && $0.ts > 0 && $0.ts > at.rounded() } ?? entries.count
    }
  }

  /// `news` is the first card that nobody opened.
  public static func make(
    _ pieces: [ThreadPiece], news: String? = nil, now: Date = .now, calendar: Calendar = .current
  ) -> [PersonalRow] {
    var rows: [PersonalRow] = []
    var last: Date?
    func add(_ id: String, _ body: Body, at: Date?, before lines: [PersonalRow] = []) {
      let day = at.map(calendar.startOfDay(for:))
      // The day of the first row is worth a line only when it is not today.
      if let at, let day, last.map({ day > calendar.startOfDay(for: $0) }) ?? !calendar.isDate(at, inSameDayAs: now) {
        rows.append(PersonalRow(id: "day:\(Int(day.timeIntervalSince1970))", body: .day(day)))
      } else {
        rows += lines
      }
      if case .card(let message) = body, message.id == news {
        rows.append(PersonalRow(id: "news", body: .news(since: last)))
      }
      rows.append(PersonalRow(id: id, body: body))
      if let at { last = max(last ?? at, at) }
    }

    for piece in pieces {
      var fresh: [PersonalRow] = []
      if piece.part.why == .full || piece.part.why == .forgot {
        fresh = [PersonalRow(id: "fresh:\(piece.id)", body: .fresh(files: piece.part.closedFiles))]
      }
      func addCard(_ message: PersonalMessage) {
        add("card:\(message.id)", .card(message), at: message.at, before: fresh)
        fresh = []
      }
      let messages = piece.messages.enumerated().sorted {
        ($0.element.at, $0.element.number, $0.offset) < ($1.element.at, $1.element.number, $1.offset)
      }.map(\.element)
      let places = places(of: messages, in: piece.entries)
      var next = 0
      var starts = piece.entries.indices.filter { piece.entries[$0].startsTurn }
      if starts.first != 0, !piece.entries.isEmpty { starts.insert(0, at: 0) }
      for (index, start) in starts.enumerated() {
        while next < messages.count, places[next] <= start {
          addCard(messages[next])
          next += 1
        }
        let range = start..<(index + 1 < starts.count ? starts[index + 1] : piece.entries.count)
        let at = piece.entries[range].first { $0.ts > 0 }?.at
        add("turn:\(piece.id):\(start)", .turn(session: piece.id, entries: range), at: at, before: fresh)
        fresh = []
      }
      messages[next...].forEach(addCard)
    }
    return rows
  }

  /// The messages of each part, from its start until the next one's. `parts` are oldest first; the first one also gets
  /// what was before it when there is no older part.
  static func messages(
    _ all: some Collection<PersonalMessage>, of parts: [ThreadPart], hasOlder: Bool
  ) -> [String: [PersonalMessage]] {
    var found: [String: [PersonalMessage]] = [:]
    for message in all {
      let part = parts.last { $0.startedAt <= message.at } ?? (hasOlder ? nil : parts.first)
      if let part { found[part.sessionId, default: []].append(message) }
    }
    return found
  }
}

/// What a call of `mlx_personal` did, from the first line of its result: `MEMORY_SAVED id=n_31 change=45`. The rules are
/// those of `packages/dashboard/src/chat/personal/result-text.ts`: a part that this app does not know is skipped.
public enum PersonalHead: Sendable, Equatable {
  /// A new or a changed note, and the change that Undo takes back.
  case saved(note: String, change: Int)
  /// The note was there already.
  case known(note: String)
  case forgotten(note: String, change: Int)
  case reminder(job: String, at: LocalTime)
  /// A background task. Without a time it starts at once.
  case task(job: String, at: LocalTime?)
  /// A job that waits for the person: a new one, or a change of one that is on.
  case draft(job: String)
  /// The time or the title of a job that is on. It counts at once.
  case changed(job: String)
  /// `job` can also be `brief` or `all`.
  case jobSet(job: String, state: JobSwitch, until: LocalTime?)
  /// The tool refused or failed: `no-web`, `past`.
  case refused(code: String)

  public enum JobSwitch: String, Sendable { case on, off, paused }

  init?(_ output: String) {
    let words = output.prefix { !$0.isNewline }.split(separator: " ")
    guard let word = words.first else { return nil }
    var values: [String: Substring] = [:]
    for part in words.dropFirst() {
      guard let mark = part.firstIndex(of: "="), mark != part.startIndex else { continue }
      let name = String(part[..<mark])
      if values[name] == nil { values[name] = part[part.index(after: mark)...] }
    }
    let id = values["id"].flatMap(Self.id), change = values["change"].flatMap(Self.count)
    let at = values["at"].flatMap(LocalTime.init)
    switch (word, id) {
    case ("PERSONAL_ERROR", _): self = .refused(code: words.dropFirst().first.flatMap(Self.id) ?? "")
    case ("MEMORY_SAVED", let id?):
      guard let change else { return nil }
      self = .saved(note: id, change: change)
    case ("MEMORY_KNOWN", let id?): self = .known(note: id)
    case ("MEMORY_FORGOTTEN", let id?):
      guard let change else { return nil }
      self = .forgotten(note: id, change: change)
    case ("REMINDER_SET", let id?):
      guard let at else { return nil }
      self = .reminder(job: id, at: at)
    case ("TASK_STARTED", let id?): self = .task(job: id, at: nil)
    case ("TASK_SET", let id?):
      guard let at else { return nil }
      self = .task(job: id, at: at)
    case ("REMINDER_DRAFT", let id?), ("TASK_DRAFT", let id?), ("ROUTINE_DRAFT", let id?), ("MONITOR_DRAFT", let id?):
      self = .draft(job: id)
    case ("ROUTINE_CHANGED", let id?), ("MONITOR_CHANGED", let id?): self = .changed(job: id)
    case ("JOB_SET", let id?):
      guard let state = values["state"].flatMap({ JobSwitch(rawValue: String($0)) }) else { return nil }
      self = .jobSet(job: id, state: state, until: values["until"].flatMap(LocalTime.init))
    default: return nil
    }
  }

  /// A whole number without a sign.
  private static func count(_ text: Substring) -> Int? {
    text.utf8.allSatisfy { (48...57).contains($0) } ? Int(text) : nil
  }

  /// 1 to 64 letters, digits, `_` and `-`, so that an id is safe in the path of a route.
  private static func id(_ text: Substring) -> String? {
    let isId = text.utf8.allSatisfy { byte in
      switch byte {
      case UInt8(ascii: "a")...UInt8(ascii: "z"), UInt8(ascii: "A")...UInt8(ascii: "Z"),
        UInt8(ascii: "0")...UInt8(ascii: "9"), UInt8(ascii: "_"), UInt8(ascii: "-"):
        true
      default: false
      }
    }
    return isId && (1...64).contains(text.utf8.count) ? String(text) : nil
  }

  /// The job that waits for the person.
  public var draft: String? { if case .draft(let job) = self { job } else { nil } }
  /// The reminder that was set.
  public var reminder: String? { if case .reminder(let job, _) = self { job } else { nil } }
  /// The change of a note that Undo takes back.
  public var change: Int? {
    switch self {
    case .saved(_, let change), .forgotten(_, let change): change
    default: nil
    }
  }
}

/// A time on the clock of the computer, `YYYY-MM-DDTHH:MM`. This phone can be in another zone.
public struct LocalTime: Sendable, Equatable {
  public var year: Int
  public var month: Int
  public var day: Int
  public var hour: Int
  public var minute: Int

  init?(_ text: Substring) {
    let shape = "0000-00-00T00:00"
    guard text.utf8.count == shape.utf8.count,
      zip(text.utf8, shape.utf8).allSatisfy({ $1 == UInt8(ascii: "0") ? (48...57).contains($0) : $0 == $1 })
    else { return nil }
    let parts = text.split { !$0.isNumber }.compactMap { Int($0) }
    (year, month, day, hour, minute) = (parts[0], parts[1], parts[2], parts[3], parts[4])
    guard (1...12).contains(month), (1...31).contains(day), hour < 24, minute < 60 else { return nil }
  }

  /// The same clock time in the zone of `calendar`, to write it with the words of this phone. The numbers are of the
  /// Gregorian calendar, whatever the phone counts in.
  public func date(in calendar: Calendar = .current) -> Date? {
    calendar.gregorian.date(from: DateComponents(year: year, month: month, day: day, hour: hour, minute: minute))
  }
}

/// A call of `mlx_personal`.
public struct PersonalCall: Sendable, Equatable {
  public enum Tool: String, Sendable, CaseIterable {
    case searchMemory = "memory_search"
    case saveNote = "memory_save"
    case forgetNote = "memory_forget"
    case remind = "reminder_set"
    case startTask = "task_start"
    case draftRoutine = "routine_draft"
    case draftMonitor = "monitor_draft"
    case listJobs = "jobs_list"
    case setJob = "job_set"
    case readActivity = "activity_read"
    case openSkill = "skill_open"
    case readJobData = "job_data"
  }
  public static let prefix = "mlx_personal__"
  /// A rule of the app kept a note out: a guard that worked, and no failure. The codes are those of `noNoteWhy` in
  /// `packages/dashboard/ui/src/lib/personal/personal-strings.ts`.
  public enum NoNote: String, Sendable, CaseIterable {
    case notYourWords = "not-your-words"
    case onlyAsked = "only-asked"
    case saidNo = "said-no"
    case learnOff = "learn-off"
    case secret
    case tooLong = "too-long"
  }

  /// The id of the tool call.
  public var call: String
  public var tool: Tool
  /// What the agent wrote: a title, the words of a note, or what it looked for.
  public var title: String
  /// The title and the times that a changed job got: `New papers · Weekdays at 09:30`.
  public var changed: String?
  public var isRunning: Bool
  public var isFailed: Bool
  /// Why the computer refused the call: the code of ``PersonalHead/refused(code:)``.
  public var refusal: String?
  public var noNote: NoNote? { tool == .saveNote ? refusal.flatMap(NoNote.init) : nil }
  /// Nil while it runs, and for a call that made no record.
  public var head: PersonalHead?
  /// Its card is the newest one of its job, or it set the newest reminder. Whoever has all the calls sets it.
  public var isNewest = false

  public init?(_ tool: ToolCall) {
    let (name, input) = tool.inner
    guard name.hasPrefix(Self.prefix), let kind = Tool(rawValue: String(name.dropFirst(Self.prefix.count))) else {
      return nil
    }
    call = tool.id
    self.tool = kind
    title = input.title.string ?? input.text.string ?? input.query.string ?? ""
    isRunning = tool.isRunning
    let head = tool.output.flatMap(PersonalHead.init)
    if case .refused(let code) = head { refusal = code }
    isFailed = tool.isFailed || tool.blocked != nil || refusal != nil
    self.head = isRunning || isFailed ? nil : head
    if noNote != nil { isFailed = false }
    if case .changed = self.head { changed = tool.output.flatMap(PersonalPhrases.changed) }
  }

  /// It made or changed a record, which gets a row of its own in the thread.
  public var hasRecord: Bool { head != nil }

  /// The call with the newest card of each job that waits for the person. `calls` are oldest first.
  public static func newest(_ calls: some Sequence<PersonalCall>) -> [String: String] {
    var found: [String: String] = [:]
    for call in calls { if let job = call.head?.draft { found[job] = call.call } }
    return found
  }

  /// The places of calls that kept a note out and need no row: one like it stands before it in its turn, or a later try
  /// of the turn saved the note.
  public static func idle(in entries: [TranscriptEntry]) -> Set<Int> {
    var idle: Set<Int> = [], first: [NoNote: Int] = [:]
    for (index, entry) in entries.enumerated() {
      if entry.startsTurn { first = [:] }
      guard let call = entry.personalCall else { continue }
      switch call.head {
      case .saved, .known:
        idle.formUnion(first.values)
        first = [:]
      default:
        guard let why = call.noNote else { continue }
        if first[why] == nil { first[why] = index } else { idle.insert(index) }
      }
    }
    return idle
  }
}

extension ToolCall {
  /// How the agent ends a call that was refused with a note, whoever refused it.
  private static let notedRefusal = "The user elected to avoid running the "

  /// In Personal no card asks the person, so a rule of the app refused the call. In Chat and Work the same words mean
  /// the person.
  public func isRefusedByApp(inPersonal: Bool) -> Bool {
    inPersonal && status == "failed" && output?.hasPrefix(Self.notedRefusal) == true
  }
}

extension TranscriptEntry {
  public var personalCall: PersonalCall? { if case .tool(let call) = body { PersonalCall(call) } else { nil } }
}

extension Calendar {
  /// The calendar of the computer's dates, with the zone, the language and the first weekday of this one.
  public var gregorian: Calendar {
    var calendar = Calendar(identifier: .gregorian)
    (calendar.timeZone, calendar.locale, calendar.firstWeekday) = (timeZone, locale, firstWeekday)
    return calendar
  }
}
