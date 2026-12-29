import Foundation

/// The records of Personal, with the field names of `packages/dashboard/src/personal/types.ts`.

extension Date {
  /// The host's number for a time.
  var milliseconds: JSON { .number((timeIntervalSince1970 * 1000).rounded()) }
}

/// A moment that the host works out in the zone of the computer.
public enum When: Sendable, Equatable {
  /// 60 minutes from now.
  case hour
  /// Today at 19:00, and after 18:00 in two hours.
  case evening
  /// The end of the next day's quiet hours.
  case tomorrow
  case at(Date)

  var json: JSON {
    switch self {
    case .hour: "hour"
    case .evening: "evening"
    case .tomorrow: "tomorrow"
    case .at(let date): date.milliseconds
    }
  }

  init?(_ json: JSON) {
    switch json {
    case "hour": self = .hour
    case "evening": self = .evening
    case "tomorrow": self = .tomorrow
    default:
      guard let date = json.date else { return nil }
      self = .at(date)
    }
  }

  /// The same moment as a time, for an answer that the computer gets later. The hour of a morning is only known on the
  /// computer; 08:00 stands in for it.
  public func fixed(now: Date, calendar: Calendar = .current) -> When {
    let hours = { (count: Double) in When.at(now.addingTimeInterval(count * 3600)) }
    switch self {
    case .at: return self
    case .hour: return hours(1)
    case .evening:
      guard calendar.component(.hour, from: now) < 18,
        let evening = calendar.date(bySettingHour: 19, minute: 0, second: 0, of: now)
      else { return hours(2) }
      return .at(evening)
    case .tomorrow:
      guard let next = calendar.date(byAdding: .day, value: 1, to: calendar.startOfDay(for: now)),
        let morning = calendar.date(bySettingHour: 8, minute: 0, second: 0, of: next)
      else { return hours(12) }
      return .at(morning)
    }
  }
}

// MARK: Notes

public enum NoteKind: String, Sendable, CaseIterable {
  /// Always or never, in the person's own words.
  case rule
  case preference, person, fact
  /// Something with a date.
  case plan
}

public enum NoteAuthor: String, Sendable {
  case person, agent
  /// The memory writer, after the conversation went quiet.
  case writer
  /// The nightly tidy.
  case tidy
}

public struct PersonalNote: Sendable, Equatable, Identifiable {
  /// `PERSONAL_LIMITS.noteText`
  public static let maxText = 400

  public var id: String
  public var kind: NoteKind
  public var text: String
  /// The person's own words; nil for a note that was typed on a page.
  public var quote: String?
  public var by: NoteAuthor?
  public var createdAt: Date
  public var updatedAt: Date
  public var expiresAt: Date?
  public var isPinned: Bool
  /// The agent has it in the current session.
  public var inPrompt: Bool
  /// The person wrote it another way after somebody saved it.
  public var isChangedByPerson: Bool { by == .person && updatedAt > createdAt }

  init?(_ json: JSON) {
    guard let id = json.id.string, let kind = json.kind.string.flatMap(NoteKind.init) else { return nil }
    self.id = id
    self.kind = kind
    text = json.text.string ?? ""
    quote = json.quote.string
    by = json.by.string.flatMap(NoteAuthor.init)
    createdAt = json.createdAt.date ?? .distantPast
    updatedAt = json.updatedAt.date ?? createdAt
    expiresAt = json.expiresAt.date
    isPinned = json.pinned.bool ?? false
    inPrompt = json.inPrompt.bool ?? false
  }
}

/// One change of a note, with what Undo needs.
public struct NoteChange: Sendable, Equatable, Identifiable {
  public enum Operation: String, Sendable { case add, edit, forget, restore, merge, end }
  public var id: Int
  public var noteId: String
  public var at: Date
  public var by: NoteAuthor?
  public var op: Operation?
  public var text: String
  public var isUndone: Bool
  /// An undo would work now: nothing newer has changed the note.
  public var canUndo: Bool

  init?(_ json: JSON) {
    guard let id = json.id.int else { return nil }
    self.id = id
    noteId = json.noteId.string ?? ""
    at = json.at.date ?? .distantPast
    by = json.by.string.flatMap(NoteAuthor.init)
    op = json.op.string.flatMap(Operation.init)
    text = json.text.string ?? ""
    isUndone = json.undone.bool ?? false
    canUndo = json.canUndo.bool == true && !isUndone
  }
}

// MARK: Jobs

public enum JobKind: String, Sendable, CaseIterable { case routine, monitor, reminder, task }

public enum JobState: String, Sendable {
  /// Made by the agent, and off until the person turns it on.
  case draft
  case on, paused, ended
}

/// In the order of the computer: Monday first.
public enum Weekday: String, Sendable, CaseIterable {
  case mon, tue, wed, thu, fri, sat, sun

  public static let working: Set<Weekday> = [.mon, .tue, .wed, .thu, .fri]
  /// The number of `Calendar`, where Sunday is 1.
  public var calendarNumber: Int { ((Self.allCases.firstIndex(of: self) ?? 0) + 1) % 7 + 1 }
  public init(calendarNumber: Int) { self = Self.allCases[(calendarNumber + 5) % 7] }
}

/// When a job runs. A clock time is `HH:MM` in the zone of the computer.
public enum JobPlan: Sendable, Equatable {
  case once(at: Date)
  /// `every` 2: each second week, counted from the week that holds the local date `from` (`YYYY-MM-DD`).
  case week(days: [Weekday], time: String, every: Int, from: String)
  case month(day: Int, time: String)
  case year(month: Int, day: Int, time: String)
  case every(minutes: Int)

  init?(_ json: JSON) {
    let time = json.time.string ?? "09:00"
    switch json.type.string {
    case "once":
      guard let at = json.at.date else { return nil }
      self = .once(at: at)
    case "week":
      let days = json.days.array.compactMap { $0.string.flatMap(Weekday.init) }
      self = .week(days: days, time: time, every: json.every.int ?? 1, from: json.from.string ?? "")
    case "month": self = .month(day: json.day.int ?? 1, time: time)
    case "year": self = .year(month: json.month.int ?? 1, day: json.day.int ?? 1, time: time)
    case "every":
      guard let minutes = json.minutes.int else { return nil }
      self = .every(minutes: minutes)
    default: return nil
    }
  }

  var json: JSON {
    switch self {
    case .once(let at): ["type": "once", "at": at.milliseconds]
    case .week(let days, let time, let every, let from):
      [
        "type": "week", "days": .array(days.map { .string($0.rawValue) }), "time": .string(time),
        "every": .number(Double(every)), "from": .string(from),
      ]
    case .month(let day, let time): ["type": "month", "day": .number(Double(day)), "time": .string(time)]
    case .year(let month, let day, let time):
      ["type": "year", "month": .number(Double(month)), "day": .number(Double(day)), "time": .string(time)]
    case .every(let minutes): ["type": "every", "minutes": .number(Double(minutes))]
    }
  }
}

/// What a monitor looks at.
public enum MonitorTarget: Sendable, Equatable {
  /// `lookFor`: words that pick the part of the page to compare.
  case page(url: String, lookFor: String?)
  case search(String)
  case feed(url: String)
  /// Names, sizes and times only.
  case folder(path: String)

  init?(_ json: JSON) {
    switch json.type.string {
    case "page": self = .page(url: json.url.string ?? "", lookFor: json.lookFor.string)
    case "search": self = .search(json.query.string ?? "")
    case "feed": self = .feed(url: json.url.string ?? "")
    case "folder": self = .folder(path: json.path.string ?? "")
    default: return nil
    }
  }

  var json: JSON {
    switch self {
    case .page(let url, let lookFor):
      ["type": "page", "url": .string(url), "lookFor": lookFor.map(JSON.string) ?? .null]
    case .search(let query): ["type": "search", "query": .string(query)]
    case .feed(let url): ["type": "feed", "url": .string(url)]
    case .folder(let path): ["type": "folder", "path": .string(path)]
    }
  }

  /// The shortest time between two looks (`MONITOR_MIN_MINUTES`).
  public var shortestMinutes: Int {
    switch self {
    case .page, .feed: 15
    case .search: 60
    case .folder: 1
    }
  }
}

/// What a run may read beside its own data: one thing only.
public enum JobReads: String, Sendable { case web, `private`, mail, messages, github, nothing }

/// Where a result goes: a message, the next brief, or the Activity page of the computer only.
public enum JobDelivery: String, Sendable { case message, brief, log }

/// Why due work has not started.
public enum WaitReason: String, Sendable {
  case engineOff = "engine-off"
  case noModel = "no-model"
  case busy, memory, battery, offline
  case otherComputer = "other-computer"
  /// The day's runs are used up.
  case limit
  /// It did not start, and it tries again later.
  case retry
}

public struct PersonalSource: Sendable, Equatable {
  public var title: String
  /// Nil for a source that is no page: a file name, a note.
  public var url: URL?

  init(_ json: JSON) {
    title = json.title.string ?? ""
    url = json.url.string.flatMap(URL.init(string:)).flatMap { url in
      ["http", "https"].contains(url.scheme?.lowercased()) ? url : nil
    }
  }
}

/// `brief`: kept for the brief. `quiet`: nothing to tell. `missed`: it did not run in its time.
public enum RunResult: String, Sendable { case told, brief, quiet, failed, cancelled, missed }

public struct RunTick: Sendable, Equatable, Identifiable {
  public var id: String
  public var at: Date
  /// Nil while it runs or waits.
  public var result: RunResult?

  init?(_ json: JSON) {
    guard let id = json.id.string, let at = json.at.date else { return nil }
    self.id = id
    self.at = at
    result = json.result.string.flatMap(RunResult.init)
  }
}

public struct PersonalRun: Sendable, Equatable, Identifiable {
  public enum State: String, Sendable { case waiting, running, done, failed, cancelled }
  /// `late`: later than planned. `change`: a monitor saw something new.
  public enum Cause: String, Sendable { case time, late, change, person }
  public var id: String
  public var jobId: String?
  public var title: String
  public var cause: Cause?
  public var state: State?
  public var createdAt: Date
  public var startedAt: Date?
  public var endedAt: Date?
  public var result: RunResult?
  /// One sentence: why it told, stayed quiet or failed.
  public var why: String
  public var messageId: String?
  public var sources: [PersonalSource]
  public var isLive: Bool { state == .waiting || state == .running }
  /// The time that a list shows.
  public var at: Date { startedAt ?? createdAt }

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    jobId = json.jobId.string
    title = json.title.string ?? ""
    cause = json.cause.string.flatMap(Cause.init)
    state = json.state.string.flatMap(State.init)
    createdAt = json.createdAt.date ?? .distantPast
    startedAt = json.startedAt.date
    endedAt = json.endedAt.date
    result = json.result.string.flatMap(RunResult.init)
    why = json.why.string ?? ""
    messageId = json.messageId.string
    sources = json.sources.array.map(PersonalSource.init)
  }
}

/// One run with what it wrote.
public struct RunDetail: Sendable, Equatable {
  /// Markdown without links, of a run that told no message.
  public struct Output: Sendable, Equatable {
    public var message: String
    public var report: String?
    public var question: String?
  }
  public var run: PersonalRun
  public var output: Output?

  init?(_ json: JSON) {
    guard let run = PersonalRun(json.run) else { return nil }
    self.run = run
    guard !json.output.isNull else { return }
    let said = json.output
    output = Output(message: said.message.string ?? "", report: said.report.string, question: said.question.string)
  }
}

/// What a person may set when they make or change a job.
public struct JobInput: Sendable, Equatable {
  /// `PERSONAL_LIMITS.title`
  public static let maxTitle = 80

  public var kind: JobKind
  /// For a reminder it is what the person is told.
  public var title: String
  public var task: String
  /// What is worth a message. Empty: tell each time.
  public var tellWhen: String
  /// Ends the job. Empty: the person stops it.
  public var stopWhen: String
  public var reads: JobReads
  public var delivery: JobDelivery
  public var plan: JobPlan
  /// Monitors only.
  public var target: MonitorTarget?
  /// Its notification comes in the quiet hours too.
  public var atNight: Bool
  /// The computer wrote something here that this app does not know, so the app cannot show all that the job does.
  public var isUnknown = false

  init?(_ json: JSON) {
    guard let kind = json.kind.string.flatMap(JobKind.init), let plan = JobPlan(json.plan) else { return nil }
    self.kind = kind
    title = json.title.string ?? ""
    task = json.task.string ?? ""
    tellWhen = json.tellWhen.string ?? ""
    stopWhen = json.stopWhen.string ?? ""
    let reads = json.reads.string.flatMap(JobReads.init), delivery = json.delivery.string.flatMap(JobDelivery.init)
    self.reads = reads ?? .nothing
    self.delivery = delivery ?? .message
    self.plan = plan
    target = MonitorTarget(json.target)
    atNight = json.atNight.bool ?? false
    let hasTarget = kind == .monitor || !json.target.isNull
    isUnknown = reads == nil || delivery == nil || (hasTarget && target == nil)
  }

  /// Its one time is over: only a new time turns it on. A task starts at once then.
  public func hasPassed(at now: Date = .now) -> Bool {
    guard kind != .task, case .once(let at) = plan else { return false }
    return at <= now
  }

  /// A reminder comes in the quiet hours too: the person chose its time.
  public init(reminder title: String, plan: JobPlan) {
    kind = .reminder
    self.title = title
    (task, tellWhen, stopWhen) = ("", "", "")
    reads = .nothing
    delivery = .message
    self.plan = plan
    target = nil
    atNight = true
  }

  /// Every field: the host takes no other form.
  var json: JSON {
    [
      "kind": .string(kind.rawValue), "title": .string(title), "task": .string(task), "tellWhen": .string(tellWhen),
      "stopWhen": .string(stopWhen), "reads": .string(reads.rawValue), "delivery": .string(delivery.rawValue),
      "plan": plan.json, "target": target?.json ?? .null, "atNight": .bool(atNight),
    ]
  }
}

public struct PersonalJob: Sendable, Equatable, Identifiable {
  /// A change that the agent proposes to a job that is on.
  public struct Proposal: Sendable, Equatable {
    public var input: JobInput
    /// Its plan in the words of the computer, only when this app does not know it.
    public var when: String?
  }

  public var id: String
  public var input: JobInput
  public var state: JobState
  /// The person's own words; nil for a job made on a page.
  public var quote: String?
  /// The plan in the words of the computer. ``PersonalTimes/when(_:)`` has it in the form of this phone.
  public var when: String
  public var nextAt: Date?
  public var pausedUntil: Date?
  public var proposal: Proposal?
  /// The run that waits or runs now.
  public var live: PersonalRun?
  public var waiting: WaitReason?
  /// A sentence when the app paused the job or its last run failed.
  public var problem: String?
  /// The version of the job: what the person saw goes back with Turn on.
  public var updatedAt: Date
  public var createdAt: Date
  public var checkedAt: Date?
  public var changedAt: Date?
  public var looksToday: Int
  public var last: PersonalRun?
  /// Oldest first.
  public var ticks: [RunTick]
  /// The agent proposed it, and it ended before the person ever turned it on.
  public var wasNeverOn: Bool
  /// The draft or the change that waits was written in a chat with text of somebody else.
  public var isFromPage: Bool

  public var kind: JobKind { input.kind }
  public var title: String { input.title }
  /// It waits for the person: a draft, or a change to a job that is on.
  public var isProposed: Bool { state == .draft || proposal != nil }
  /// See ``JobInput/hasPassed(at:)``.
  public func hasPassed(at now: Date = .now) -> Bool { input.hasPassed(at: now) }
  /// It is over because its last run told the person something, now or with the brief. The end of a run and the end
  /// that it gives its job are written together, so a later end is one by the person or the app.
  public var didItsWork: Bool {
    guard state == .ended, let last, last.result == .told || last.result == .brief, let end = last.endedAt else {
      return false
    }
    return abs(updatedAt.timeIntervalSince(end)) < 1
  }

  init?(_ json: JSON) {
    guard let id = json.id.string, let input = JobInput(json), let state = json.state.string.flatMap(JobState.init)
    else { return nil }
    self.id = id
    self.input = input
    self.state = state
    quote = json.quote.string
    when = json.when.string ?? ""
    nextAt = json.nextAt.date
    pausedUntil = json.pausedUntil.date
    if !json.proposal.isNull {
      let known = JobInput(json.proposal.input)
      var change = known ?? input
      if known == nil { change.isUnknown = true }
      proposal = Proposal(input: change, when: known == nil ? json.proposal.when.string ?? "" : nil)
    }
    live = PersonalRun(json.live)
    waiting = json.waiting.string.flatMap(WaitReason.init)
    problem = json.problem.string
    updatedAt = json.updatedAt.date ?? .distantPast
    createdAt = json.createdAt.date ?? updatedAt
    checkedAt = json.checkedAt.date
    changedAt = json.changedAt.date
    looksToday = json.looksToday.int ?? 0
    last = PersonalRun(json.last)
    ticks = json.ticks.array.compactMap(RunTick.init)
    wasNeverOn = state == .ended && json.neverOn.bool == true
    isFromPage = json.fromPage.bool == true
  }
}

public struct JobPreview: Sendable, Equatable {
  public var when: String
  /// The next three times.
  public var next: [Date]
  /// A sentence when the plan or target cannot work.
  public var problem: String?

  init(_ json: JSON) {
    when = json.when.string ?? ""
    next = json.next.array.compactMap(\.date)
    problem = json.problem.string
  }
}

// MARK: Messages

public enum MessageKind: String, Sendable { case reminder, routine, monitor, task, brief, problem, hello }

/// One line of a brief.
public struct MessagePoint: Sendable, Equatable {
  public var text: String
  public var actBy: Date?
  public var jobId: String?
  /// The run that it came from.
  public var runId: String?
  public var source: PersonalSource?

  init(_ json: JSON) {
    text = json.text.string ?? ""
    actBy = json.actBy.date
    jobId = json.jobId.string
    runId = json.runId.string
    source = json.source.isNull ? nil : PersonalSource(json.source)
  }
}

/// Something Personal says without being asked.
public struct PersonalMessage: Sendable, Equatable, Identifiable {
  public enum State: String, Sendable { case open, later, done }

  public var id: String
  /// Nil for a kind this app does not know: the words still show.
  public var kind: MessageKind?
  public var title: String
  /// Markdown without links.
  public var text: String
  /// Nil in lists: ``hasReport`` says that the message's own route has one.
  public var report: String?
  public var hasReport: Bool
  public var points: [MessagePoint]
  /// One question that the person has to decide.
  public var question: String?
  public var actBy: Date?
  /// The only things in a message that open a page.
  public var sources: [PersonalSource]
  public var jobId: String?
  /// Its place in the thread.
  public var at: Date
  public var state: State
  /// When it comes back after Later.
  public var laterUntil: Date?
  /// What the person answered with a message.
  public var reply: String?
  public var isRead: Bool
  /// It came without a notification.
  public var isSilent: Bool
  /// It ended its job, by the condition of the job, and the job is still over.
  public var hasEndedJob: Bool
  /// Its job was deleted.
  public var isJobGone: Bool
  /// The number in ``id``, such as `m_12`: the computer counts its messages, so it orders those of one moment.
  var number: Int { id.split(separator: "_").last.flatMap { Int($0) } ?? 0 }
  /// What an answer to it is about, as the computer writes it above the answer.
  public var subject: String { PersonalPhrases.plain(question ?? title) }

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    kind = json.kind.string.flatMap(MessageKind.init)
    title = json.title.string ?? ""
    text = json.text.string ?? ""
    report = json.report.string
    hasReport = json.hasReport.bool ?? (json.report.string != nil)
    points = json.points.array.map(MessagePoint.init)
    question = json.question.string
    actBy = json.actBy.date
    sources = json.sources.array.map(PersonalSource.init)
    jobId = json.jobId.string
    at = json.at.date ?? .distantPast
    state = json.state.string.flatMap(State.init) ?? .open
    laterUntil = json.laterUntil.date
    reply = json.reply.string
    isRead = json.read.bool ?? true
    isSilent = json.silent.bool ?? false
    hasEndedJob = json.jobEnded.bool ?? false
    isJobGone = json.jobGone.bool ?? false
  }
}

/// `quieter` is "Less of this": the results of the job go to the brief from now on.
public enum MessageAnswer: Sendable, Equatable {
  case done
  case later(When)
  case quieter

  var json: JSON {
    switch self {
    case .done: ["answer": "done"]
    case .later(let until): ["answer": "later", "until": until.json]
    case .quieter: ["answer": "quieter"]
    }
  }

  init?(_ json: JSON) {
    switch json.answer.string {
    case "done": self = .done
    case "later": self = .later(When(json.until) ?? .hour)
    case "quieter": self = .quieter
    default: return nil
    }
  }

  /// The same answer for a computer that gets it later.
  func fixed(now: Date, calendar: Calendar = .current) -> MessageAnswer {
    if case .later(let until) = self { .later(until.fixed(now: now, calendar: calendar)) } else { self }
  }
}

// MARK: Today

/// One thing that waits for the person.
public struct NeedItem: Sendable, Equatable, Identifiable {
  public enum Kind: String, Sendable {
    case draft
    /// A proposal for a job that is on.
    case change
    case message, problem
  }
  public var id: String
  public var kind: Kind
  public var title: String
  public var detail: String
  public var at: Date
  public var jobId: String?
  public var messageId: String?
  /// A message with a question that has no answer yet.
  public var asks: Bool

  init?(_ json: JSON) {
    guard let id = json.id.string, let kind = json.kind.string.flatMap(Kind.init) else { return nil }
    self.id = id
    self.kind = kind
    title = json.title.string ?? ""
    detail = json.detail.string ?? ""
    at = json.at.date ?? .distantPast
    jobId = json.jobId.string
    messageId = json.messageId.string
    asks = json.asks.bool ?? false
  }
}

public struct ComingItem: Sendable, Equatable {
  public var jobId: String?
  /// A message that the person put off, and that comes back then.
  public var messageId: String?
  /// Nil for the next brief.
  public var kind: JobKind?
  public var title: String
  public var at: Date

  init?(_ json: JSON) {
    guard let at = json.at.date else { return nil }
    jobId = json.jobId.string
    messageId = json.messageId.string
    kind = json.kind.string.flatMap(JobKind.init)
    title = json.title.string ?? ""
    self.at = at
  }
}

public struct PersonalToday: Sendable, Equatable {
  /// Nil before the brief of today.
  public var brief: PersonalMessage?
  public var needs: [NeedItem]
  public var comingUp: [ComingItem]
  /// The monitors that are on.
  public var watching: Int
  public var checkedAt: Date?
  /// The messages that one button can close. A question stays: its answer is what somebody waits for.
  public var closable: [String] { needs.filter { !$0.asks }.compactMap(\.messageId) }
  public var hasQuestions: Bool { needs.contains(where: \.asks) }

  init(_ json: JSON) {
    brief = PersonalMessage(json.brief)
    needs = json.needs.array.compactMap(NeedItem.init)
    comingUp = json.comingUp.array.compactMap(ComingItem.init)
    watching = json.watching.count.int ?? 0
    checkedAt = json.watching.checkedAt.date
  }
}

// MARK: State

/// What Personal says about itself with each change.
public struct PersonalState: Sendable, Equatable {
  static let maxUnread = 50
  /// Why the store does not open.
  public enum Problem: String, Sendable {
    /// Another copy of the app has it.
    case locked
    case unreadable
    /// A newer app wrote it.
    case newer
  }
  /// The run that works now.
  public struct Running: Sendable, Equatable {
    public var runId: String
    public var jobId: String?
    public var title: String
    public var startedAt: Date
    /// What it does, in a few words.
    public var step: String
  }
  public struct Waiting: Sendable, Equatable {
    public var count: Int
    public var why: WaitReason?
  }
  /// The person asked for a reminder or a note, and the answer made no record.
  public struct NotSet: Sendable, Equatable {
    public enum Wish: String, Sendable { case reminder, note }
    public var sessionId: String
    public var text: String
    public var at: Date
    public var wish: Wish
  }
  /// A list is loaded again when its number moved.
  public struct Revisions: Sendable, Equatable {
    public var thread = 0
    public var messages = 0
    public var jobs = 0
    public var notes = 0
    public var settings = 0
  }

  public var isOn: Bool
  /// The first run is done. It stays true when Personal is off.
  public var isSetUp: Bool
  public var problem: Problem?
  public var agentName: String
  /// Every time of Personal is in it; nil from an older computer.
  public var zone: TimeZone?
  public var isPaused: Bool
  /// Nil with ``isPaused``: until the person resumes it.
  public var pausedUntil: Date?
  /// The live session of the thread; nil before the first message.
  public var conversationId: String?
  /// The thread answers now.
  public var isAnswering: Bool
  public var running: Running?
  public var waiting: Waiting?
  public var needs: Int
  /// Messages that nobody opened, newest first, at most ``maxUnread``.
  public var unread: [String]
  public var notSet: NotSet?
  /// The engine of another computer answers, and the person did not allow that it gets the notes.
  public var keepsNotesBack: Bool
  public var rev: Revisions

  public init(_ json: JSON) {
    isOn = json.on.bool ?? false
    isSetUp = json.isSetUp.bool ?? false
    problem = json.problem.string.map { Problem(rawValue: $0) ?? .unreadable }
    agentName = json.agentName.string ?? ""
    zone = json.zone.string.flatMap(TimeZone.init(identifier:))
    isPaused = json.isPaused.bool ?? false
    pausedUntil = json.pausedUntil.date
    conversationId = json.conversationId.string
    let now = json.now
    isAnswering = !now.turn.isNull
    running = now.running.runId.string.map { id in
      Running(
        runId: id, jobId: now.running.jobId.string, title: now.running.title.string ?? "",
        startedAt: now.running.startedAt.date ?? .now, step: now.running.step.string ?? "")
    }
    waiting =
      now.waiting.isNull
      ? nil : Waiting(count: now.waiting.count.int ?? 1, why: now.waiting.why.string.flatMap(WaitReason.init))
    needs = json.needs.int ?? 0
    unread = json.unread.array.compactMap(\.string)
    notSet = json.notSet.sessionId.string.map {
      NotSet(
        sessionId: $0, text: json.notSet.text.string ?? "", at: json.notSet.at.date ?? .distantPast,
        wish: json.notSet.wish.string.flatMap(NotSet.Wish.init) ?? .reminder)
    }
    keepsNotesBack = json.engineElsewhere.allowed.bool == false
    let rev = json.rev
    self.rev = Revisions(
      thread: rev.thread.int ?? 0, messages: rev.messages.int ?? 0, jobs: rev.jobs.int ?? 0,
      notes: rev.notes.int ?? 0, settings: rev.settings.int ?? 0)
  }

  /// The person can use it now.
  public var isRunning: Bool { isOn && isSetUp && problem == nil }
}

public enum WritingStyle: String, Sendable, CaseIterable { case short, warm, thorough }

/// The answers of the first run.
public struct PersonalStart: Sendable, Equatable {
  public enum Days: String, Sendable, CaseIterable { case daily, weekdays }

  public var userName = ""
  /// A tag such as `de`; nil: the computer's language.
  public var language: String?
  /// The languages of the first run, as on the computer (`ui/src/lib/personal/languages.ts`).
  public static let languages = [
    "cs", "da", "de", "el", "en-GB", "en-US", "es", "fi", "fr", "hi", "hr", "hu", "id", "it", "ja", "ko", "nb", "nl",
    "pl", "pt-BR", "pt-PT", "ro", "sl", "sv", "tr", "uk", "vi", "zh-Hans", "zh-Hant",
  ]
  public var style = WritingStyle.short
  public var hasBrief = true
  /// `HH:MM` in the zone of the computer.
  public var briefTime = "08:00"
  public var briefDays = Days.daily
  public var isQuietAtNight = true
  public var quietFrom = "22:00"
  public var quietTo = "07:30"
  public var learns = true

  public init() {}

  var json: JSON {
    [
      "userName": .string(userName.trimmingCharacters(in: .whitespacesAndNewlines)),
      "language": language.map(JSON.string) ?? .null, "style": .string(style.rawValue),
      "brief": [
        "on": .bool(hasBrief), "time": .string(briefTime), "days": .string(briefDays.rawValue), "wishes": "",
      ],
      "quiet": ["on": .bool(isQuietAtNight), "from": .string(quietFrom), "to": .string(quietTo)],
      "learn": .bool(learns),
    ]
  }
}

// MARK: Thread

/// One session of the thread. An ended one is read only.
public struct ThreadPart: Sendable, Equatable, Identifiable {
  public enum Why: String, Sendable {
    case first, day
    /// The last session was full.
    case full
    /// A note was forgotten.
    case forgot
    /// Web search went on or off.
    case web
  }
  public var sessionId: String
  public var startedAt: Date
  public var endedAt: Date?
  public var why: Why?
  /// Names of files of the part before it that are no longer open here.
  public var closedFiles: [String]
  public var id: String { sessionId }

  /// A session that the list of parts does not have yet.
  init(new sessionId: String, startedAt: Date) {
    self.sessionId = sessionId
    self.startedAt = startedAt
    closedFiles = []
  }

  init?(_ json: JSON) {
    guard let id = json.sessionId.string else { return nil }
    sessionId = id
    startedAt = json.startedAt.date ?? .distantPast
    endedAt = json.endedAt.date
    why = json.why.string.flatMap(Why.init)
    closedFiles = json.closedFiles.array.compactMap(\.string)
  }
}

/// One part with its rows.
public struct ThreadPartBody: Sendable, Equatable {
  public var part: ThreadPart
  public var entries: [TranscriptEntry]
  public var metrics: [TurnMetric]
  public var messages: [PersonalMessage]
  /// What a message of the person answers or changes, in words, by its place among the person's messages of this part.
  public var about: [Int: String]
  public var transcriptError: String?

  init?(_ json: JSON) {
    guard let part = ThreadPart(json.part) else { return nil }
    self.part = part
    entries = json.entries.array.map(TranscriptEntry.init)
    metrics = json.turns.array.map(TurnMetric.init)
    messages = json.messages.array.compactMap(PersonalMessage.init)
    about = [:]
    for (place, subject) in json.about.object ?? [:] {
      if let place = Int(place), let subject = subject.string { about[place] = subject }
    }
    transcriptError = json.transcriptError.string
  }
}

/// What a message of the person is about: the answer to a message, or a change of a job.
public struct PersonalSubject: Sendable, Equatable {
  public enum Kind: Sendable, Equatable { case message, job }
  public var kind: Kind
  public var id: String
  /// What the box shows above the text.
  public var title: String
  /// `about` of the request.
  public var about: String { (kind == .message ? "message:" : "job:") + id }

  public init(_ message: PersonalMessage) {
    kind = .message
    id = message.id
    title = message.subject
  }
  public init(_ job: PersonalJob) {
    kind = .job
    id = job.id
    title = job.title
  }
}
