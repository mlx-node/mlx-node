import Foundation

/// The Personal of the demo host: its records in the shapes of the dashboard's routes, and what the routes do to them.
struct DemoPersonal: Sendable {
  enum Start: String, Sendable {
    case ready, first, off, empty, paused
    /// A change to a job that is on waits for the person.
    case draft
    /// The person asked for a reminder, and the answer made none.
    case unset
    /// The computer has a Portato from before Personal.
    case old
  }

  static let live = "demo-personal"
  static let earlier = "demo-personal-1"

  let start: Start
  private var isOn: Bool
  private var isSetUp: Bool
  private var pausedUntil: JSON?
  private var jobs: [[String: JSON]] = []
  /// Oldest first.
  private var messages: [[String: JSON]] = []
  private var notes: [[String: JSON]] = []
  private var changes: [[String: JSON]] = []
  /// Deleted jobs, for Undo.
  private var bin: [String: [String: JSON]] = [:]
  private var running: JSON = nil
  private var notSet: JSON = nil
  /// What the messages of the person in the live part answer or change, by their place.
  private var about: [String: JSON] = [:]
  private var hasThread: Bool
  private var rev = ["thread": 1.0, "messages": 1.0, "jobs": 1.0, "notes": 1.0, "activity": 1.0, "settings": 1.0]
  private var count = 100

  init(_ start: Start) {
    self.start = start
    isOn = start != .first && start != .off
    isSetUp = start != .first
    hasThread = start != .first && start != .empty
    guard isSetUp else { return }
    messages = start == .empty ? [Self.hello] : Self.startMessages
    guard start != .empty else { return }
    (jobs, notes, changes) = (Self.startJobs, Self.startNotes, Self.startChanges)
    if start == .paused { pausedUntil = Self.time(at: 14, 0) }
    if start == .ready { running = Self.running("j_gpu", "GPU prices") }
    if start == .unset {
      let words: JSON = "Can you make sure I do not forget the dentist on Thursday?"
      notSet = ["sessionId": .string(Self.live), "text": words, "at": DemoData.time(60)]
    }
    if start == .draft {
      change("j_week") { job in
        let input = Self.input(
          "routine", "Weekly review", task: "Go through the week and list what is still open.",
          ["type": "week", "days": ["fri"], "time": "15:00", "every": 1, "from": ""], reads: "private")
        job["proposal"] = ["input": .object(input), "when": "Every Friday at 15:00", "at": DemoData.time(120)]
      }
    }
  }

  // MARK: State

  func state(isAnswering: Bool) -> JSON {
    let open = messages.filter { $0["read"] == false }.reversed().compactMap { $0["id"] }
    return [
      "on": .bool(isOn), "isSetUp": .bool(isSetUp), "problem": nil, "agentName": "Ada",
      "zone": .string(TimeZone.current.identifier),
      "isPaused": .bool(pausedUntil != nil), "pausedUntil": pausedUntil ?? nil,
      "conversationId": hasThread ? .string(Self.live) : nil,
      "now": [
        "turn": isAnswering ? ["conversationId": .string(Self.live), "startedAt": DemoData.time(0)] : nil,
        "running": running, "waiting": nil, "next": nil,
      ],
      "needs": .number(Double(needs.count)), "unread": .array(Array(open)), "notSet": notSet, "engineElsewhere": nil,
      "rev": .object(rev.mapValues(JSON.number)),
    ]
  }

  private mutating func moved(_ lists: String...) { for list in lists { rev[list, default: 0] += 1 } }

  private var needs: [JSON] {
    var found: [JSON] = []
    for job in jobs where job["state"] == "draft" || job["proposal"]?.isNull == false {
      let isDraft = job["state"] == "draft", id = job["id"]?.string ?? ""
      let title = job["title"]?.string ?? ""
      found.append([
        "id": .string("\(isDraft ? "draft" : "change"):\(id)"), "kind": isDraft ? "draft" : "change",
        "title": .string(title), "detail": job[isDraft ? "when" : "proposal"]?.string.map(JSON.string) ?? job["when"] ?? "",
        "at": job["updatedAt"] ?? nil, "jobId": .string(id), "messageId": nil,
      ])
    }
    for message in messages where message["state"] == "open" && message["question"]?.isNull == false {
      found.append([
        "id": .string("message:\(message["id"]?.string ?? "")"), "kind": "message", "title": message["title"] ?? "",
        "detail": message["question"] ?? "", "at": message["at"] ?? nil, "jobId": message["jobId"] ?? nil,
        "messageId": message["id"] ?? nil, "asks": true,
      ])
    }
    return found
  }

  private var today: JSON {
    let brief = messages.last { $0["kind"] == "brief" }
    let coming = jobs.filter { $0["state"] == "on" && $0["kind"] != "monitor" && $0["nextAt"]?.isNull == false }
      .sorted { ($0["nextAt"]?.double ?? 0) < ($1["nextAt"]?.double ?? 0) }
    let rows = coming.map { job -> JSON in
      ["jobId": job["id"] ?? nil, "kind": job["kind"] ?? nil, "title": job["title"] ?? "", "at": job["nextAt"] ?? nil]
    }
    let later = messages.filter { $0["state"] == "later" }.map { message -> JSON in
      [
        "jobId": message["jobId"] ?? nil, "kind": message["kind"] ?? nil, "title": message["title"] ?? "",
        "at": message["laterUntil"] ?? nil, "messageId": message["id"] ?? nil,
      ]
    }
    let next: JSON = ["jobId": nil, "kind": "brief", "title": "Brief", "at": Self.time(at: 8, 0)]
    let watching = jobs.count { $0["kind"] == "monitor" && $0["state"] == "on" }
    return [
      "brief": brief.map(JSON.object) ?? nil, "needs": .array(needs), "comingUp": .array(isOn ? rows + later + [next] : []),
      "watching": [
        "count": .number(Double(watching)), "checkedAt": watching > 0 ? DemoData.time(240) : nil, "changedAt": nil,
      ],
    ]
  }

  // MARK: Routes

  /// `route` starts after `personal`. The thread and the messages of the person belong to ``DemoChannel``.
  mutating func answer(
    _ method: String, _ route: [String], _ query: (String) -> String?, _ body: JSON
  ) throws(RemoteError) -> JSON {
    let id = route.dropFirst().first ?? "", last = route.count > 2 ? route[2] : ""
    switch (method, route.first ?? "", last) {
    case ("GET", "state", _): break
    case ("POST", "start", _):
      (isOn, isSetUp) = (true, true)
      messages = [Self.hello]
      moved("messages", "settings")
    case ("POST", "power", _):
      isOn = body.on.bool ?? false
      if !isOn { (running, notSet) = (nil, nil) }
      moved("jobs", "settings")
    case ("POST", "pause", _): pausedUntil = body.until.isNull ? .null : Self.time(body.until)
    case ("POST", "resume", _): pausedUntil = nil
    case ("POST", "typing", _): return [:]
    case ("GET", "today", _): return today
    case ("GET", "settings", _): return ["settings": ["brief": ["on": true]]]
    case ("GET", "export", _): return ["name": "Personal.md", "text": .string(export)]
    case (_, "messages", _): return try answerMessages(method, id, last, query, body)
    case ("POST", "jobs", _) where id == "preview": return Self.preview(body.plan)
    case (_, "jobs", _): return try answerJobs(method, id, last, body)
    case ("GET", "runs", _):
      guard let run = jobs.flatMap(Self.runs).first(where: { $0.id.string == id }) else { throw Self.gone }
      return ["run": run, "message": nil, "output": id == "r_2" ? Self.output : nil, "entries": []]
    case ("POST", "runs", "stop"):
      running = nil
      return [:]
    case (_, "notes", _): return try answerNotes(method, id, query, body)
    case ("GET", "changes", _): return ["changes": .array(changes.reversed().map(JSON.object)), "hasMore": false]
    case ("POST", "changes", "undo"): return try undo(Int(id))
    default: throw DemoChannel.refuse(status: 404)
    }
    return ["state": state(isAnswering: false)]
  }

  private static let gone = DemoChannel.refuse("This is not there any more.", status: 404)

  private mutating func answerMessages(
    _ method: String, _ id: String, _ last: String, _ query: (String) -> String?, _ body: JSON
  ) throws(RemoteError) -> JSON {
    let ids = body.ids.array.compactMap(\.string)
    switch (method, id, last) {
    case ("GET", "", _):
      let end = query("before").flatMap { id in messages.firstIndex { $0["id"]?.string == id } } ?? messages.count
      return ["messages": .array(messages[..<end].reversed().map(JSON.object)), "hasMore": false]
    case ("POST", "read", _):
      for id in ids { edit(message: id) { $0["read"] = true } }
    case ("POST", "done", _):
      for id in ids { edit(message: id) { ($0["read"], $0["state"]) = (true, "done") } }
    case ("GET", _, ""):
      guard let message = messages.first(where: { $0["id"]?.string == id }) else { throw Self.gone }
      var whole = message
      if message["hasReport"] == true { whole["report"] = .string(Self.report) }
      return ["message": .object(whole)]
    case ("POST", _, "answer"):
      guard messages.contains(where: { $0["id"]?.string == id }) else { throw Self.gone }
      let answer = body.answer.string
      edit(message: id) { message in
        message["read"] = true
        message["state"] = answer == "later" ? "later" : "done"
        message["laterUntil"] = answer == "later" ? Self.time(body.until) : nil
      }
      if answer == "quieter", let job = messages.first(where: { $0["id"]?.string == id })?["jobId"]?.string {
        change(job) { $0["delivery"] = "brief" }
      }
      return ["message": messages.first { $0["id"]?.string == id }.map(JSON.object) ?? nil]
    default: throw DemoChannel.refuse(status: 404)
    }
    return [:]
  }

  private mutating func edit(message id: String, _ edit: (inout [String: JSON]) -> Void) {
    guard let index = messages.firstIndex(where: { $0["id"]?.string == id }) else { return }
    edit(&messages[index])
    moved("messages")
  }

  private mutating func change(_ id: String, _ edit: (inout [String: JSON]) -> Void) {
    guard let index = jobs.firstIndex(where: { $0["id"]?.string == id }) else { return }
    edit(&jobs[index])
    let plan = jobs[index]["plan"] ?? nil, isOn = jobs[index]["state"] == "on"
    jobs[index]["updatedAt"] = DemoData.time(0)
    jobs[index]["when"] = .string(Self.words(plan))
    jobs[index]["nextAt"] = isOn ? Self.times(plan).first.map(DemoData.time) ?? nil : nil
    moved("jobs")
  }

  private mutating func answerJobs(
    _ method: String, _ id: String, _ last: String, _ body: JSON
  ) throws(RemoteError) -> JSON {
    if method == "GET", id.isEmpty { return ["jobs": .array(jobs.map(JSON.object))] }
    if method == "POST", id.isEmpty { return ["job": add(job: body)] }
    if method == "POST", last == "restore", let job = bin.removeValue(forKey: id) { jobs.append(job) }
    guard let job = jobs.first(where: { $0["id"]?.string == id }) else { throw Self.gone }
    switch (method, last) {
    case ("GET", ""): return ["job": .object(job), "runs": .array(Self.runs(of: job))]
    case ("PATCH", ""): change(id) { job in job.merge(body.object ?? [:]) { $1 } }
    case ("DELETE", ""):
      bin[id] = job
      jobs.removeAll { $0["id"]?.string == id }
      moved("jobs")
      return [:]
    case ("POST", "restore"): moved("jobs")
    case ("POST", "state"):
      change(id) { job in
        job["state"] = body.state
        job["pausedUntil"] = body.until.isNull ? nil : Self.time(body.until)
      }
    case ("POST", "proposal"):
      guard body.seen == job["updatedAt"] else {
        throw DemoChannel.refuse("It changed in the meantime. Look at it again.", status: 409)
      }
      let accepts = body.accept.bool == true
      change(id) { job in
        if accepts, let input = job["proposal"]?.input.object { job.merge(input) { $1 } }
        if job["state"] == "draft" { (job["state"], job["neverOn"]) = (accepts ? "on" : "ended", .bool(!accepts)) }
        job["proposal"] = nil
      }
    case ("POST", "run"):
      running = Self.running(id, job["title"]?.string ?? "")
      return ["run": running]
    default: throw DemoChannel.refuse(status: 404)
    }
    return ["job": jobs.first { $0["id"]?.string == id }.map(JSON.object) ?? nil]
  }

  private mutating func add(job input: JSON) -> JSON {
    count += 1
    let id = "j_\(count)"
    jobs.append(Self.job(id, input.object ?? [:], ago: 0))
    if notSet.isNull == false { notSet = nil }
    moved("jobs")
    return jobs.last.map(JSON.object) ?? nil
  }

  private mutating func answerNotes(
    _ method: String, _ id: String, _ query: (String) -> String?, _ body: JSON
  ) throws(RemoteError) -> JSON {
    if method == "GET" {
      let words = (query("query") ?? "").lowercased()
      let found = notes.reversed().filter { note in
        (query("kind").map { note["kind"]?.string == $0 } ?? true)
          && (words.isEmpty || (note["text"]?.string ?? "").lowercased().contains(words))
      }
      return ["notes": .array(found.map(JSON.object)), "hasMore": false, "total": .number(Double(found.count))]
    }
    moved("notes")
    if method == "POST" {
      count += 1
      let note = Self.note("n_\(count)", body.kind.string ?? "fact", body.text.string ?? "", quote: nil, ago: 0)
      notes.append(note)
      return ["note": .object(note)]
    }
    guard let index = notes.firstIndex(where: { $0["id"]?.string == id }) else { throw Self.gone }
    if method == "PATCH" {
      notes[index]["text"] = body.text
      notes[index]["updatedAt"] = DemoData.time(0)
      return ["note": .object(notes[index])]
    }
    let note = notes.remove(at: index)
    count += 1
    var change = Self.change(count, id, note["text"]?.string ?? "", "forget", ago: 0)
    changes.append(change)
    bin[id] = note
    change["before"] = nil
    return ["change": .object(change)]
  }

  private mutating func undo(_ id: Int?) throws(RemoteError) -> JSON {
    guard let id, let index = changes.firstIndex(where: { $0["id"]?.int == id }), changes[index]["undone"] == false,
      let note = changes[index]["noteId"]?.string
    else { throw DemoChannel.refuse("This note changed again.", status: 409) }
    (changes[index]["undone"], changes[index]["canUndo"]) = (true, false)
    if changes[index]["op"] == "add" {
      notes.removeAll { $0["id"]?.string == note }
    } else if let old = bin.removeValue(forKey: note) {
      notes.append(old)
    }
    moved("notes")
    return ["note": notes.first { $0["id"]?.string == note }.map(JSON.object) ?? nil]
  }

  // MARK: The thread

  var parts: JSON {
    let isWhole = hasThread && !startsNow
    let live = Self.part(Self.live, ago: startsNow ? 0 : 3_000, end: nil, why: isWhole ? "day" : "first")
    let earlier = Self.part(Self.earlier, ago: 97_000, end: 90_000, why: "first")
    return ["parts": .array(hasThread ? (isWhole ? [live, earlier] : [live]) : []), "hasMore": false]
  }

  /// The person wrote the first message of this demo.
  private var startsNow = false

  func body(of part: String, entries: [JSON]) throws(RemoteError) -> JSON {
    guard let row = parts.parts.array.first(where: { $0.sessionId.string == part }) else { throw Self.gone }
    let from = row.startedAt.double ?? 0, end = row.endedAt.isNull ? Double.infinity : 0
    let isOldest = parts.parts.array.last?.sessionId == row.sessionId
    let own = messages.filter { message in
      let at = message["at"]?.double ?? 0
      let next = end > 0 ? end : parts.parts[0].startedAt.double ?? 0
      return (at >= from || isOldest) && at < next
    }
    return [
      "part": row, "entries": .array(part == Self.live ? entries : Self.earlierEntries), "turns": [],
      "messages": .array(own.map(JSON.object)), "about": .object(part == Self.live ? about : [:]),
      "transcriptError": nil,
    ]
  }

  /// The person sent a message. `place` counts those of the live part.
  mutating func prompt(about subject: String?, at place: Int) {
    if !hasThread { (hasThread, startsNow) = (true, true) }
    notSet = nil
    moved("thread")
    guard let subject, let mark = subject.firstIndex(of: ":") else { return }
    let id = String(subject[subject.index(after: mark)...])
    if subject.hasPrefix("job:") {
      about["\(place)"] = jobs.first { $0["id"]?.string == id }?["title"]
    } else if let message = messages.first(where: { $0["id"]?.string == id }) {
      about["\(place)"] = message["question"]?.isNull == false ? message["question"] : message["title"]
      edit(message: id) { $0["state"] = "done" }
    }
  }

  /// The reminder that the first answer sets.
  static let wait = 12.0
  mutating func addReminder() -> String {
    let plan: JSON = ["type": "once", "at": DemoData.time(-Self.wait)]
    return add(job: .object(Self.input("reminder", "Stretch", plan, reads: "nothing"))).id.string ?? ""
  }

  /// The run or the reminder of a job ends with a message.
  mutating func tell(_ job: String) {
    guard isOn, let row = jobs.first(where: { $0["id"]?.string == job }) else { return }
    running = nil
    count += 1
    let title = row["title"] ?? "", kind = row["kind"]?.string ?? "task"
    let text = kind == "reminder" ? "" : "This is the demo, so no model ran. A real run writes here what it found."
    messages.append(Self.message("m_\(count)", kind, title.string ?? "", text, ago: 0, job: job, isRead: false))
    if row["plan"]?.type == "once" { change(job) { $0["state"] = "ended" } }
    moved("messages")
  }

  private var export: String {
    let lines = notes.map { "- \($0["text"]?.string ?? "")" }
    let plans = jobs.map { "- \($0["title"]?.string ?? ""): \($0["when"]?.string ?? "")" }
    return "# Personal\n\n## Notes\n\n\(lines.joined(separator: "\n"))\n\n## Routines\n\n\(plans.joined(separator: "\n"))\n"
  }
}

// MARK: Plans

extension DemoPersonal {
  /// The next time that the clock says `hour`:`minute`.
  private static func time(at hour: Int, _ minute: Int) -> JSON {
    let next = Calendar.current.nextDate(
      after: .now, matching: DateComponents(hour: hour, minute: minute), matchingPolicy: .nextTime)
    return DemoData.time(next ?? .now)
  }

  private static func time(_ when: JSON) -> JSON {
    guard let when = When(when), case .at(let date) = when.fixed(now: .now) else { return DemoData.time(-3_600) }
    return DemoData.time(date)
  }

  /// The next three times.
  static func times(_ json: JSON) -> [Date] {
    guard let plan = JobPlan(json) else { return [] }
    func next(_ parts: (DateComponents) -> [DateComponents], _ time: String) -> [Date] {
      let clock = time.split(separator: ":").compactMap { Int($0) }
      guard clock.count == 2 else { return [] }
      var found: [Date] = []
      for part in parts(DateComponents(hour: clock[0], minute: clock[1])) {
        var last = Date.now
        for _ in 0..<3 {
          guard let date = Calendar.current.nextDate(after: last, matching: part, matchingPolicy: .nextTime) else { break }
          found.append(date)
          last = date
        }
      }
      return Array(found.sorted().prefix(3))
    }
    switch plan {
    case .once(let at): return at > .now ? [at] : []
    case .week(let days, let time, _, _):
      return next({ clock in days.map { with(clock) { $0.weekday = $1 }($0.calendarNumber) } }, time)
    case .month(let day, let time): return next({ clock in [with(clock) { $0.day = $1 }(day)] }, time)
    case .year(let month, let day, let time):
      return next({ clock in [with(clock) { ($0.month, $0.day) = (month, $1) }(day)] }, time)
    case .every(let minutes): return (1...3).map { .now + Double($0 * minutes * 60) }
    }
  }

  private static func with(
    _ parts: DateComponents, _ change: @escaping (inout DateComponents, Int) -> Void
  ) -> (Int) -> DateComponents {
    { value in
      var parts = parts
      change(&parts, value)
      return parts
    }
  }

  static func words(_ json: JSON) -> String {
    guard let plan = JobPlan(json) else { return "" }
    let names: [Weekday: String] = [
      .mon: "Monday", .tue: "Tuesday", .wed: "Wednesday", .thu: "Thursday", .fri: "Friday", .sat: "Saturday",
      .sun: "Sunday",
    ]
    switch plan {
    case .once(let at): return at.formatted(.dateTime.weekday(.wide).hour().minute())
    case .week(let days, let time, let every, _):
      if days.count == 7 { return "Every day at \(time)" }
      if Set(days) == Weekday.working { return "Weekdays at \(time)" }
      let list = days.compactMap { names[$0] }.joined(separator: ", ")
      return "Every \(every == 2 ? "second " : "")\(list) at \(time)"
    case .month(let day, let time): return "Every month on day \(day) at \(time)"
    case .year(let month, let day, let time): return "Every year on \(day)/\(month) at \(time)"
    case .every(let minutes):
      return minutes == 60 ? "Every hour" : minutes % 60 == 0 ? "Every \(minutes / 60) hours" : "Every \(minutes) minutes"
    }
  }

  private static func preview(_ plan: JSON) -> JSON {
    let next = times(plan)
    return [
      "when": .string(words(plan)), "next": .array(next.map(DemoData.time)),
      "problem": next.isEmpty ? "This time has passed." : nil,
    ]
  }
}

// MARK: Records

extension DemoPersonal {
  private static func input(
    _ kind: String, _ title: String, task: String = "", _ plan: JSON, reads: String, tellWhen: String = "",
    target: JSON = nil
  ) -> [String: JSON] {
    [
      "kind": .string(kind), "title": .string(title), "task": .string(task), "tellWhen": .string(tellWhen),
      "stopWhen": "", "reads": .string(reads), "delivery": "message", "plan": plan, "target": target, "atNight": false,
    ]
  }

  private static func job(
    _ id: String, _ input: [String: JSON], ago: Double, _ more: [String: JSON] = [:]
  ) -> [String: JSON] {
    let plan = input["plan"] ?? nil
    let fields: [String: JSON] = [
      "id": .string(id), "state": "on", "quote": nil, "when": .string(words(plan)),
      "nextAt": times(plan).first.map(DemoData.time) ?? nil, "pausedUntil": nil, "proposal": nil, "live": nil,
      "waiting": nil, "problem": nil, "answers": [], "by": "agent", "createdAt": DemoData.time(ago),
      "updatedAt": DemoData.time(ago), "checkedAt": nil, "changedAt": nil, "looksToday": 0, "last": nil, "ticks": [],
    ]
    return input.merging(fields) { $1 }.merging(more) { $1 }
  }

  private static func ticks(_ marks: String) -> JSON {
    let names: [Character: JSON] = ["t": "told", "q": "quiet", "f": "failed", "m": "missed", "b": "brief"]
    return .array(
      marks.enumerated().map { index, mark in
        [
          "id": .string("t\(index)"), "at": DemoData.time(Double(marks.count - index) * 86_400),
          "result": names[mark] ?? nil,
        ]
      })
  }

  private static func run(_ id: String, _ job: [String: JSON], ago: Double, _ result: String, _ why: String) -> JSON {
    [
      "id": .string(id), "jobId": job["id"] ?? nil, "kind": job["kind"] ?? nil, "title": job["title"] ?? "",
      "cause": "time", "state": result == "failed" ? "failed" : "done", "createdAt": DemoData.time(ago),
      "startedAt": DemoData.time(ago), "endedAt": DemoData.time(ago - 48), "result": .string(result),
      "why": .string(why), "messageId": nil, "sessionId": nil, "model": .string(DemoData.defaultModel), "tokens": 9_200,
      "sources": [],
    ]
  }

  private static func runs(of job: [String: JSON]) -> [JSON] {
    guard job["kind"] != "reminder", job["state"] != "draft", job["by"] == "agent" else { return [] }
    return [
      run("r_3", job, ago: 2_400, "told", "The price changed from 2,199 to 1,949."),
      run("r_2", job, ago: 90_000, "brief", "Only the number of reviews changed."),
      run("r_1", job, ago: 176_000, "failed", "The page did not answer."),
    ]
  }

  /// What a run wrote that told no message.
  private static let output: JSON = [
    "message": "The page has 12 new reviews. The price is still **2,199**.", "report": nil, "question": nil,
  ]

  private static func running(_ job: String, _ title: String) -> JSON {
    [
      "runId": "r_now", "jobId": .string(job), "kind": "monitor", "title": .string(title), "startedAt": DemoData.time(6),
      "step": "Reads a page",
    ]
  }

  private static var startJobs: [[String: JSON]] {
    let everyMorning: JSON = ["type": "week", "days": ["mon", "tue", "wed", "thu", "fri"], "time": "08:00", "every": 1, "from": ""]
    let page: JSON = ["type": "page", "url": "https://shop.example/gpu/5090", "lookFor": "price"]
    return [
      job(
        "j_week",
        input(
          "routine", "Weekly review", task: "Go through the week and list what is still open.",
          ["type": "week", "days": ["fri"], "time": "16:00", "every": 1, "from": ""], reads: "private"),
        ago: 1_900_000, ["quote": "every Friday tell me what I did not finish", "ticks": ticks("tt")]),
      job(
        "j_gpu",
        input(
          "monitor", "GPU prices", task: "Tell me the new price and whether it is in stock.",
          ["type": "every", "minutes": 60], reads: "nothing", tellWhen: "The price goes down, or it is in stock again.",
          target: page), ago: 1_200_000,
        [
          "quote": "watch the price of the 5090 for me", "checkedAt": DemoData.time(240), "looksToday": 9,
          "changedAt": DemoData.time(2_400), "ticks": ticks("qqqtqqfqqqqqqt"),
        ]),
      job(
        "j_school",
        input("reminder", "Call the school", ["type": "once", "at": time(at: 17, 0)], reads: "nothing"), ago: 2_900,
        ["quote": "remind me at 5 to call the school"]),
      job(
        "j_bins",
        input(
          "reminder", "Put the bins out", ["type": "week", "days": ["mon"], "time": "19:00", "every": 1, "from": ""],
          reads: "nothing"), ago: 2_400_000, ["by": "person"]),
      job(
        "j_papers",
        input(
          "routine", "Battery papers",
          task: "Look for new papers about solid state batteries and tell me the two that matter most.", everyMorning,
          reads: "web", tellWhen: "There is a new paper with measured results."), ago: 2_700,
        [
          "state": "draft", "nextAt": nil, "quote": "look for new papers about solid state batteries every morning",
        ]),
    ]
  }

  private static func message(
    _ id: String, _ kind: String, _ title: String, _ text: String, ago: Double, job: String? = nil, isRead: Bool = true,
    _ more: [String: JSON] = [:]
  ) -> [String: JSON] {
    let fields: [String: JSON] = [
      "id": .string(id), "kind": .string(kind), "title": .string(title), "text": .string(text), "report": nil,
      "hasReport": false, "points": [], "question": nil, "actBy": nil, "sources": [],
      "jobId": job.map(JSON.string) ?? nil, "runId": nil, "at": DemoData.time(ago), "state": "open", "laterUntil": nil,
      "reply": nil, "read": .bool(isRead), "notifyAt": nil, "silent": false,
    ]
    return fields.merging(more) { $1 }
  }

  private static var hello: [String: JSON] {
    message(
      "m_1", "hello", "Hello",
      """
      I am Ada. I can remind you, watch a page for you, look things up at a time you choose, and keep notes of what you \
      tell me. I work only while Portato runs. Your notes stay on your computer.
      """, ago: 0)
  }

  private static var startMessages: [[String: JSON]] {
    [
      message("m_2", "reminder", "Put the bins out", "", ago: 95_000, job: "j_bins", ["state": "done"]),
      message(
        "m_3", "brief", "Your day", "One thing needs you today.", ago: 10_800,
        [
          "points": [
            ["text": "17:00 Call the school", "actBy": nil, "jobId": "j_school", "source": nil],
            ["text": "The graphics card has 12 new reviews.", "actBy": nil, "jobId": "j_gpu", "source": nil, "runId": "r_2"],
            [
              "text": "One new paper about solid state batteries has measured results.", "actBy": nil, "jobId": nil,
              "source": ["title": "arxiv.example", "url": "https://arxiv.example/abs/2612.01234"],
            ],
          ]
        ]),
      message(
        "m_4", "monitor", "GPU prices", "The card is back at list price: **1,949**, and it is in stock.", ago: 2_400,
        job: "j_gpu", isRead: false,
        [
          "question": "Do you want to go on watching it?", "hasReport": true,
          "sources": [["title": "shop.example", "url": "https://shop.example/gpu/5090"]],
        ]),
    ]
  }

  private static let report = """
    ## What changed

    | | Before | Now |
    | --- | --- | --- |
    | Price | 2,199 | 1,949 |
    | In stock | No | Yes, 7 pieces |

    The shop also writes that the offer ends on Sunday.
    """

  private static func note(
    _ id: String, _ kind: String, _ text: String, quote: String?, ago: Double, _ more: [String: JSON] = [:]
  ) -> [String: JSON] {
    let fields: [String: JSON] = [
      "id": .string(id), "kind": .string(kind), "text": .string(text), "quote": quote.map(JSON.string) ?? nil,
      "by": quote == nil ? "person" : "agent", "sessionId": nil, "createdAt": DemoData.time(ago),
      "updatedAt": DemoData.time(ago), "expiresAt": nil, "pinned": false, "inPrompt": true,
    ]
    return fields.merging(more) { $1 }
  }

  private static var startNotes: [[String: JSON]] {
    [
      note("n_1", "rule", "Always use metric units.", quote: "always use metric units please", ago: 1_300_000),
      note("n_2", "preference", "Letters to the landlord are formal.", quote: nil, ago: 900_000, ["inPrompt": false]),
      note("n_3", "fact", "The workshop is closed on Wednesdays.", quote: nil, ago: 800_000),
      note(
        "n_4", "plan", "Talk about batteries on Friday, with 10 slides.",
        quote: "I give a talk about batteries on Friday, 10 slides", ago: 200_000, ["expiresAt": time(at: 23, 59)]),
      note(
        "n_5", "person", "Lena is allergic to nuts.", quote: "Lena is allergic to nuts, remember that for the party",
        ago: 96_000),
    ]
  }

  private static func change(_ id: Int, _ note: String, _ text: String, _ op: String, ago: Double) -> [String: JSON] {
    [
      "id": .number(Double(id)), "noteId": .string(note), "at": DemoData.time(ago), "by": "agent", "op": .string(op),
      "text": .string(text), "before": nil, "batch": nil, "undone": false, "canUndo": true,
    ]
  }

  private static var startChanges: [[String: JSON]] { [change(5, "n_5", "Lena is allergic to nuts.", "add", ago: 96_000)] }

  private static func part(_ id: String, ago: Double, end: Double?, why: String) -> JSON {
    [
      "sessionId": .string(id), "startedAt": DemoData.time(ago), "endedAt": end.map(DemoData.time) ?? nil,
      "why": .string(why), "closedFiles": [],
    ]
  }

  private static func call(_ id: String, _ tool: String, _ input: JSON, _ ago: Double, _ output: String) -> JSON {
    DemoData.tool(id, PersonalCall.prefix + tool, input, ago, output: output)
  }

  private static var earlierEntries: [JSON] {
    let text: JSON = "Lena is allergic to nuts, remember that for the party."
    return [
      DemoData.entry("user", 96_100, ["text": text]),
      call(
        "p1", "memory_save", ["kind": "person", "text": "Lena is allergic to nuts."], 96_050,
        "MEMORY_SAVED id=n_5 change=5\nperson: \"Lena is allergic to nuts.\""),
      DemoData.entry(
        "assistant", 96_000, end: 95_990,
        ["text": "I will remember it. When you plan the food for the party, I will leave nuts out."]),
      DemoData.entry("turn-end", 95_990, ["stopReason": "end_turn"]),
    ]
  }

  /// The live part as the demo starts.
  static var liveThread: DemoThread {
    var thread = DemoThread(live, .personal, "Personal", ago: 2_600)
    thread.entries = [
      DemoData.entry("user", 2_950, ["text": "Remind me at 5 to call the school."]),
      call(
        "p2", "reminder_set", ["title": "Call the school", "day": "today", "time": "17:00"], 2_930,
        "REMINDER_SET id=j_school at=\(clock(at: 17, 0)) today\n\"Call the school\""),
      DemoData.entry("assistant", 2_920, end: 2_910, ["text": "I will tell you at 17:00."]),
      DemoData.entry("turn-end", 2_910, ["stopReason": "end_turn"]),
      DemoData.entry(
        "user", 2_760, ["text": "And look for new papers about solid state batteries every morning."]),
      call(
        "p3", "routine_draft", ["title": "Battery papers", "repeat": "weekdays", "time": "08:00"], 2_700,
        "ROUTINE_DRAFT shown id=j_papers\nThe user sees it as a card."),
      DemoData.entry(
        "assistant", 2_690, end: 2_680,
        ["text": "Here is the routine. It reads public pages and tells you only about papers with measured results."]),
      DemoData.entry("turn-end", 2_680, ["stopReason": "end_turn"]),
    ]
    return thread
  }

  /// The next time that the clock says it, as a tool writes it.
  static func clock(at hour: Int, _ minute: Int) -> String {
    local(time(at: hour, minute).date ?? .now)
  }

  static func local(_ date: Date) -> String {
    let parts = Calendar.current.dateComponents([.year, .month, .day, .hour, .minute], from: date)
    func two(_ value: Int?) -> String { let text = String(value ?? 0); return text.count < 2 ? "0" + text : text }
    return "\(parts.year ?? 2026)-\(two(parts.month))-\(two(parts.day))T\(two(parts.hour)):\(two(parts.minute))"
  }

  /// What the agent of the demo does with a message. It does not pretend to understand it.
  static func steps(reminder id: String?) -> [DemoStep] {
    guard let id else {
      return [
        .say(
          """
          This is the demo, so **no model read your message**. With your own computer you can write for example:

          - "Watch this page and tell me when the price goes down."
          - "Every Friday at 16:00, list what I did not finish."
          - "Lena is allergic to nuts. Remember that."
          """)
      ]
    }
    let at = local(.now + wait)
    return [
      .call(
        DemoCall(
          name: PersonalCall.prefix + "reminder_set", input: ["title": "Stretch", "in_minutes": 1],
          output: "REMINDER_SET id=\(id) at=\(at) today\n\"Stretch\"")),
      .say(
        """
        This is the demo, so **no model read your message**. I set a reminder to show you how it works: it comes here in \
        a few seconds. With your own computer it also comes as a notification.
        """),
    ]
  }
}
