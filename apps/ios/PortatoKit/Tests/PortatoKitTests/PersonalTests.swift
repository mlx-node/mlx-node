import Foundation
import Testing

@testable import PortatoKit

/// The wire values of Personal, the order of its thread, and the small editor.
struct PersonalTests {
  private static func calendar(_ zone: String) throws -> Calendar {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = try #require(TimeZone(identifier: zone))
    return calendar
  }

  private static func date(_ text: String) throws -> Date { try #require(ISO8601DateFormatter().date(from: text)) }

  /// Phones count the years in other calendars too. The computer counts in this one.
  private static let calendars: [Calendar.Identifier] = [.gregorian, .buddhist, .japanese, .persian, .hebrew]

  @Test(arguments: calendars) func thePhoneCountsInAnotherCalendar(_ identifier: Calendar.Identifier) throws {
    var phone = Calendar(identifier: identifier)
    phone.timeZone = try #require(TimeZone(identifier: "Asia/Bangkok"))
    let now = try Self.date("2026-12-24T09:20:00+07:00")
    var edit = PlanEdit(reminder: "Bins", now: now, calendar: phone)
    #expect(edit.day == 24 && edit.month == 12 && edit.clock == 10 * 60 && edit.days == [.thu])
    edit.repeats = .week
    #expect(edit.plan == .week(days: [.thu], time: "10:00", every: 1, from: "2026-12-21"))
    #expect(LocalTime("2026-12-25T17:00")?.date(in: phone) == (try Self.date("2026-12-25T17:00:00+07:00")))
    #expect(phone.gregorian.identifier == .gregorian && phone.gregorian.timeZone == phone.timeZone)
    let times = PersonalTimes(now: now, calendar: phone, locale: Locale(identifier: "en_GB"))
    let words = times.words(.once(at: try Self.date("2027-04-28T16:00:00+07:00")))
    #expect(words == "28 April 2027 at 16:00")
  }

  // MARK: The place of a card

  private struct Case {
    var name: String
    var entries: [TranscriptEntry]
    var messages: [PersonalMessage]
    var rows: [String]
  }

  private static func cases() throws -> [Case] {
    let url = try #require(
      Bundle.module.url(forResource: "personal-thread-merge", withExtension: "json", subdirectory: "Fixtures"))
    return try JSON(data: Data(contentsOf: url)).cases.array.map { item in
      Case(
        name: item.name.string ?? "", entries: item.entries.array.map(TranscriptEntry.init),
        messages: item.messages.array.compactMap(PersonalMessage.init),
        rows: item.rows.array.map { $0.string ?? "\($0.int ?? -1)" })
    }
  }

  /// The page of the desktop reads the same cases.
  @Test func cardsStandWhereTheDesktopHasThem() throws {
    let cases = try Self.cases()
    #expect(cases.count > 10)
    for item in cases {
      let part = ThreadPart(new: "s", startedAt: .distantPast)
      let rows = PersonalRow.make([ThreadPiece(part: part, entries: item.entries, messages: item.messages)])
      let found = rows.flatMap { row -> [String] in
        switch row.body {
        case .card(let message): [message.id]
        case .turn(_, let entries): entries.map(String.init)
        default: []
        }
      }
      #expect(found == item.rows, "\(item.name)")
      #expect(Set(rows.map(\.id)).count == rows.count, "\(item.name)")
    }
  }

  @Test func aMessageBelongsToThePartThatWasOpen() throws {
    let parts = [
      ThreadPart(new: "a", startedAt: Date(timeIntervalSince1970: 100)),
      ThreadPart(new: "b", startedAt: Date(timeIntervalSince1970: 200)),
    ]
    let messages = [("before", 50.0), ("in a", 150), ("at b", 200), ("in b", 999)].compactMap { id, at in
      PersonalMessage(["id": .string(id), "at": .number(at * 1000)])
    }
    func ids(hasOlder: Bool) -> [String: [String]] {
      PersonalRow.messages(messages, of: parts, hasOlder: hasOlder).mapValues { $0.map(\.id) }
    }
    #expect(ids(hasOlder: false) == ["a": ["before", "in a"], "b": ["at b", "in b"]])
    // It belongs to a part that is not on the page yet.
    #expect(ids(hasOlder: true) == ["a": ["in a"], "b": ["at b", "in b"]])
  }

  // MARK: The lines between

  private func lines(_ rows: [PersonalRow]) -> [String] {
    rows.map { row in
      switch row.body {
      case .day: "day"
      case .fresh(let files): "fresh \(files.joined(separator: ","))"
      case .news: "news"
      case .card(let message): message.id
      case .turn: "turn"
      }
    }
  }

  private func part(_ id: String, _ why: String, _ at: Date, files: [JSON] = []) throws -> ThreadPart {
    try #require(
      ThreadPart(["sessionId": .string(id), "why": .string(why), "startedAt": at.milliseconds, "closedFiles": .array(files)]))
  }

  private func said(_ at: Date) -> [TranscriptEntry] {
    [["kind": "user", "ts": at.milliseconds, "text": "Hi"], ["kind": "assistant", "ts": at.milliseconds, "text": "Hi"]]
      .map(TranscriptEntry.init)
  }

  @Test func daysAndTheFirstNewCard() throws {
    let calendar = try Self.calendar("Europe/Ljubljana")
    let (monday, late, tuesday) = (
      try Self.date("2026-12-21T09:00:00+01:00"), try Self.date("2026-12-21T23:59:00+01:00"),
      try Self.date("2026-12-22T00:01:00+01:00")
    )
    func card(_ id: String, _ at: Date) throws -> PersonalMessage {
      try #require(PersonalMessage(["id": .string(id), "at": at.milliseconds]))
    }
    let messages = [try card("read", late), try card("new", tuesday)]
    let pieces = [ThreadPiece(part: try part("a", "first", monday), entries: said(monday), messages: messages)]
    let rows = PersonalRow.make(pieces, news: "new", now: tuesday, calendar: calendar)
    // The day of the first row is not today, so it is named.
    #expect(lines(rows) == ["day", "turn", "read", "day", "news", "new"])
    guard case .news(let since) = rows[4].body else { return #expect(Bool(false)) }
    #expect(since == late)
    // For the same moments, New York still has Monday.
    let there = try Self.calendar("America/New_York")
    #expect(lines(PersonalRow.make(pieces, now: tuesday, calendar: there)) == ["turn", "read", "new"])
    #expect(!lines(PersonalRow.make(pieces, news: "gone", now: tuesday, calendar: calendar)).contains("news"))
  }

  /// A day line already says that something ended, so the line of a new context stands only inside a day.
  @Test func aFreshContextInsideADay() throws {
    let calendar = try Self.calendar("UTC")
    let (morning, noon, next) = (
      try Self.date("2026-12-22T08:00:00Z"), try Self.date("2026-12-22T12:00:00Z"), try Self.date("2026-12-23T08:00:00Z")
    )
    func rows(_ why: String, _ at: Date) throws -> [String] {
      let pieces = [
        ThreadPiece(part: try part("a", "first", morning), entries: said(morning), messages: []),
        ThreadPiece(part: try part("b", why, at, files: ["bill.pdf"]), entries: said(at), messages: []),
      ]
      return lines(PersonalRow.make(pieces, now: at, calendar: calendar))
    }
    #expect(try rows("full", noon) == ["turn", "fresh bill.pdf", "turn"])
    #expect(try rows("web", noon) == ["turn", "turn"])
    #expect(try rows("a new reason", noon) == ["turn", "turn"])
    #expect(try rows("full", next) == ["day", "turn", "day", "turn"])
  }

  // MARK: The first line of a result

  @Test func whatAToolDid() {
    let at = LocalTime("2026-12-25T17:00")
    let heads: [(String, PersonalHead?)] = [
      ("MEMORY_SAVED id=n_31 change=45\nThe note says: x", .saved(note: "n_31", change: 45)),
      ("MEMORY_KNOWN id=n_31", .known(note: "n_31")),
      ("MEMORY_FORGOTTEN id=n_31 change=46", .forgotten(note: "n_31", change: 46)),
      ("REMINDER_SET id=j_1 at=2026-12-25T17:00 friday", at.map { .reminder(job: "j_1", at: $0) }),
      ("TASK_STARTED id=j_2", .task(job: "j_2", at: nil)), ("TASK_SET id=j_2 at=2026-12-25T17:00", .task(job: "j_2", at: at)),
      ("ROUTINE_DRAFT shown id=j_3", .draft(job: "j_3")), ("MONITOR_DRAFT shown id=j_3", .draft(job: "j_3")),
      ("REMINDER_DRAFT shown id=j_3", .draft(job: "j_3")), ("TASK_DRAFT shown id=j_3", .draft(job: "j_3")),
      ("ROUTINE_CHANGED id=j_4", .changed(job: "j_4")),
      ("JOB_SET id=all state=paused until=2026-12-25T17:00", .jobSet(job: "all", state: .paused, until: at)),
      ("JOB_SET id=j_4 state=off", .jobSet(job: "j_4", state: .off, until: nil)),
      ("PERSONAL_ERROR repeat\nUse daily.", .refused(code: "repeat")), ("PERSONAL_ERROR", .refused(code: "")),
      // They read, and make no record.
      ("MEMORY_FOUND 2", nil), ("JOBS 3", nil), ("", nil),
    ]
    for (text, head) in heads { #expect(PersonalHead(text) == head, "\(text)") }
  }

  /// The computer refuses in words, and the call itself did not fail.
  @Test func aRefusedCallIsNotDone() throws {
    func call(_ output: String) throws -> PersonalCall {
      let entry = TranscriptEntry([
        "kind": "tool", "id": "c", "name": "mlx_personal__routine_draft", "status": "completed",
        "output": .string(output),
      ])
      return try #require(entry.personalCall)
    }
    let refused = try call("PERSONAL_ERROR no-web\nWeb search is off.")
    #expect(refused.isFailed && refused.refusal == "no-web" && !refused.hasRecord)
    let draft = try call("ROUTINE_DRAFT shown id=j_3")
    #expect(!draft.isFailed && draft.refusal == nil && draft.hasRecord)
    #expect(try call("PERSONAL_ERROR secret").isFailed)
  }

  private func saving(_ output: String, _ tool: String = "memory_save") -> TranscriptEntry {
    TranscriptEntry([
      "kind": "tool", "id": "c", "name": .string("mlx_personal__\(tool)"), "status": "completed",
      "output": .string(output),
    ])
  }

  /// A rule that kept a note out did its work. Any other end of the call without a note is a failure.
  @Test func aNoteThatARuleKeptOutIsNoFailure() throws {
    for why in PersonalCall.NoNote.allCases {
      let call = try #require(saving("PERSONAL_ERROR \(why.rawValue)\nNothing was saved.").personalCall)
      #expect(call.noNote == why && !call.isFailed && !call.hasRecord, "\(why)")
    }
    for code in ["too-many", "not-found", "past", "bad-request", "failed", "a-new-one"] {
      let call = try #require(saving("PERSONAL_ERROR \(code)").personalCall)
      #expect(call.noNote == nil && call.isFailed, "\(code)")
    }
    let other = try #require(saving("PERSONAL_ERROR said-no", "memory_forget").personalCall)
    #expect(other.noNote == nil && other.isFailed)
  }

  @Test func aRefusedNoteHasOneRowInItsTurn() {
    let ask = TranscriptEntry(["kind": "user", "text": "Hi"])
    let steer = TranscriptEntry(["kind": "user", "text": "And this", "interjection": true])
    let words = saving("PERSONAL_ERROR not-your-words\nCopy them."), asked = saving("PERSONAL_ERROR only-asked")
    let full = saving("PERSONAL_ERROR too-many")
    let saved = saving("MEMORY_SAVED id=n_1 change=1"), known = saving("MEMORY_KNOWN id=n_1")
    let cases: [([TranscriptEntry], Set<Int>)] = [
      ([ask, words, words, asked, words], [2, 4]),
      // The next turn begins anew.
      ([ask, words, ask, words], []), ([ask, words, steer, words], [3]),
      ([ask, words, asked, saved], [1, 2]), ([ask, words, words, known], [1, 2]),
      // Only what stands before the note goes.
      ([ask, saved, words], []), ([ask, words, saved, words, words], [1, 4]), ([ask, words, ask, saved], []),
      // A failure stays.
      ([ask, full, full, saved], []),
    ]
    for (index, item) in cases.enumerated() { #expect(PersonalCall.idle(in: item.0) == item.1, "\(index)") }
  }

  /// The agent says of each refused call that the person did it. Only in Personal it was a rule of the app.
  @Test func theAppRefusedTheCall() throws {
    func call(_ output: String?, _ status: String = "failed") throws -> ToolCall {
      let entry = TranscriptEntry([
        "kind": "tool", "id": "c", "name": "use_tool", "status": .string(status),
        "input": "{\"tool_name\": \"mlx_web__web_fetch\", \"tool_input\": {\"url\": \"https://a.example/x\"}}",
        "output": output.map(JSON.string) ?? nil,
      ])
      guard case .tool(let call) = entry.body else { throw CancellationError() }
      return call
    }
    let note = "The user elected to avoid running the use_tool tool. The tool was not executed."
    let refused = try call(note)
    #expect(refused.isRefusedByApp(inPersonal: true) && !refused.isRefusedByApp(inPersonal: false))
    let others = [
      try call(note, "completed"), try call("WEB_ERROR offline"), try call("A page: \(note)"), try call(nil),
    ]
    for other in others {
      #expect(!other.isRefusedByApp(inPersonal: true), "\(other.output ?? "")")
    }
  }

  /// The words of a note or a page can stand in a result, and an id goes into the path of a route.
  @Test func aResultCannotNameAnotherRoute() {
    let texts = [
      "MEMORY_SAVED id=../jobs/j_1 change=1", "MEMORY_SAVED id=n?x change=1", "MEMORY_SAVED id= change=1",
      "MEMORY_SAVED id=n_1 change=abc", "MEMORY_SAVED id=n_1 change=-1",
      "MEMORY_SAVED id=\(String(repeating: "a", count: 65)) change=1",
      "ROUTINE_DRAFT shown id=j%2F1", "REMINDER_SET id=j_1 at=soon", "REMINDER_SET id=j_1 at=2026-13-41T99:99",
      "The page says: MEMORY_SAVED id=n_1 change=1", "Hello\nMEMORY_SAVED id=n_1 change=1", "JOB_SET id=j_1 state=gone",
    ]
    for text in texts { #expect(PersonalHead(text) == nil, "\(text)") }
    // The first one counts, so words after it change nothing.
    #expect(PersonalHead("MEMORY_SAVED id=n_1 change=1 id=n_2 change=2") == .saved(note: "n_1", change: 1))
  }

  // MARK: Values

  @Test func aNewerComputerSaysMore() throws {
    let state = PersonalState(["on": true, "isSetUp": true, "problem": "melted", "now": ["waiting": ["count": 2, "why": "moon"]]])
    #expect(state.problem == .unreadable && state.waiting == PersonalState.Waiting(count: 2, why: nil))
    #expect(!state.isRunning && state.unread.isEmpty && state.rev == PersonalState.Revisions())
    #expect(PersonalState(["now": ["waiting": ["count": 1, "why": "retry"]]]).waiting?.why == .retry)
    #expect(!PersonalState(.null).isRunning)
    let message = try #require(PersonalMessage(["id": "m", "kind": "poem", "text": "Hi", "state": "folded"]))
    #expect(message.kind == nil && message.text == "Hi" && message.state == .open && message.isRead)
    #expect(PersonalMessage(["text": "no id"]) == nil)
    // A plan or a kind that the app cannot show in full must not get a button.
    #expect(PersonalJob(["id": "j", "kind": "routine", "state": "draft", "plan": ["type": "tides"]]) == nil)
    #expect(PersonalJob(["id": "j", "kind": "robot", "state": "draft", "plan": ["type": "every", "minutes": 60]]) == nil)
  }

  /// A source is the only thing that opens a page.
  /// The card says so, and it has no Turn on: the person cannot see what the job does.
  @Test func aJobWithSomethingNewIsMarked() throws {
    let known: [String: JSON] = [
      "id": "j", "state": "draft", "kind": "monitor", "title": "T", "reads": "web", "delivery": "message",
      "plan": ["type": "every", "minutes": 60], "target": ["type": "feed", "url": "https://a.example"],
    ]
    func job(_ more: [String: JSON]) -> PersonalJob? { PersonalJob(.object(known.merging(more) { $1 })) }
    #expect(job([:])?.input.isUnknown == false)
    let news: [[String: JSON]] = [["reads": "calendar"], ["delivery": "sms"], ["target": ["type": "mail"]], ["target": nil]]
    for new in news { #expect(job(new)?.input.isUnknown == true, "\(new)") }
    #expect(job(["kind": "routine", "target": nil])?.input.isUnknown == false)
    #expect(job([:])?.isFromPage == false && job(["fromPage": true])?.isFromPage == true)
    // A change that this app cannot read is still a change.
    let change = try #require(job(["state": "on", "proposal": ["input": ["kind": "dream"], "when": "At night"]]))
    #expect(change.isProposed && change.proposal?.input.isUnknown == true && !change.input.isUnknown)
  }

  /// "Done" and not "It has ended": its last run told the person something, and that was the end of the job.
  @Test func aJobThatDidItsWork() throws {
    func isDone(
      _ result: String?, state: String = "ended", endedAt: Double? = 5_000, updatedAt: Double = 5_000
    ) -> Bool? {
      PersonalJob([
        "id": "j", "kind": "task", "state": .string(state), "plan": ["type": "once", "at": 0],
        "updatedAt": .number(updatedAt),
        "last": result.map {
          ["id": "r", "result": .string($0), "endedAt": endedAt.map(JSON.number) ?? nil]
        } ?? nil,
      ])?.didItsWork
    }
    #expect(isDone("told") == true && isDone("brief") == true)
    #expect(isDone("told", updatedAt: 5_999) == true && isDone("told", updatedAt: 4_001) == true)
    // The person or the app ended it later.
    #expect(isDone("told", updatedAt: 6_000) == false)
    for result in ["quiet", "failed", "cancelled", "missed", "new"] { #expect(isDone(result) == false, "\(result)") }
    #expect(isDone(nil) == false && isDone("told", endedAt: nil) == false && isDone("told", state: "on") == false)
  }

  @Test func whatThePersonAskedFor() {
    func wish(_ json: JSON) -> PersonalState.NotSet.Wish? {
      PersonalState(["notSet": ["sessionId": "s", "text": "T", "at": 1, "wish": json]]).notSet?.wish
    }
    #expect(wish("note") == .note && wish("reminder") == .reminder)
    #expect(wish(nil) == .reminder && wish("poem") == .reminder)
    #expect(PersonalState(["notSet": ["sessionId": "s", "text": "T"]]).notSet?.wish == .reminder)
    #expect(PersonalState(["notSet": nil]).notSet == nil)
  }

  /// The same as the first run on the computer.
  @Test func theFirstRunHasTheDefaultsOfTheComputer() throws {
    let start = PersonalStart().json
    #expect(start.quiet == ["on": true, "from": "22:00", "to": "07:30"])
    #expect(start.brief.time == "08:00" && start.brief.days == "daily" && start.language.isNull && start.style == "short")
    let tags = PersonalStart.languages
    #expect(tags.count == 29 && Set(tags).count == 29 && tags == tags.sorted())
    #expect(["en-GB", "pt-BR", "zh-Hans", "nb", "uk"].allSatisfy(tags.contains))
  }

  @Test func aSourceOpensOnlyWebPages() {
    func url(_ text: String) -> URL? { PersonalSource(["title": "t", "url": .string(text)]).url }
    #expect(url("https://example.com/a") != nil && url("HTTP://example.com") != nil)
    for text in ["javascript:alert(1)", "file:///etc/passwd", "portato://pair", "tel:1", ""] { #expect(url(text) == nil) }
  }

  @Test func aJobKeepsItsFieldsOnTheWayBack() throws {
    let plans: [JSON] = [
      ["type": "once", "at": 1_798_300_800_000],
      ["type": "week", "days": ["mon", "fri"], "time": "08:05", "every": 2, "from": "2026-12-21"],
      ["type": "month", "day": 31, "time": "00:00"], ["type": "year", "month": 2, "day": 29, "time": "23:59"],
      ["type": "every", "minutes": 90],
    ]
    let targets: [JSON] = [
      ["type": "page", "url": "https://a.example/", "lookFor": nil], ["type": "search", "query": "q"],
      ["type": "feed", "url": "https://a.example/feed"], ["type": "folder", "path": "/tmp/a b"], nil,
    ]
    for (plan, target) in zip(plans, targets) {
      let json: JSON = [
        "kind": target.isNull ? "routine" : "monitor", "title": "T", "task": "Do", "tellWhen": "x", "stopWhen": "y",
        "reads": "web", "delivery": "brief", "plan": plan, "target": target, "atNight": true,
      ]
      #expect(try #require(JobInput(json)).json == json)
    }
  }

  @Test func aJobCanReadOneAccount() throws {
    for reads in ["mail", "messages", "github"] {
      let json: JSON = [
        "kind": "routine", "title": "T", "task": "Do", "tellWhen": "", "stopWhen": "", "reads": .string(reads),
        "delivery": "message", "plan": ["type": "every", "minutes": 90], "target": nil, "atNight": false,
      ]
      let input = try #require(JobInput(json))
      #expect(!input.isUnknown && input.json == json)
    }
  }

  @Test func aMailAccountHasASwitchForPersonal() throws {
    let state = GmailState(["accounts": [["email": "a@example.com", "useInPersonal": true], ["email": "b@example.com"]]])
    #expect(state.accounts.map { $0.isOn(.personal) } == [true, false])
    #expect(state.accounts.map { $0.isOn(.chat) } == [false, false])
  }

  @Test func anErrorOfAnAccountIsAFailedCall() {
    func call(_ name: String, _ output: String) -> ToolCall {
      ToolCall(["name": .string(name), "status": "completed", "output": .string(output)])
    }
    #expect(call("mlx_github__github_inbox", "GITHUB_ERROR off\nGitHub is off.").isFailed)
    #expect(!call("mlx_github__github_inbox", "GITHUB_INBOX reviews=0").isFailed)
    #expect(!call("read_file", "GITHUB_ERROR off").isFailed)
    #expect(call("mlx_gmail__gmail_search", "GMAIL_ERROR access-ended\nSign in again.").isFailed)
    #expect(call("mlx_imessage__list_chats", "IMESSAGE_ERROR unavailable\nNot here.").isFailed)
    #expect(!call("mlx_gmail__gmail_read", "IMESSAGE_ERROR unavailable").isFailed)
  }

  // MARK: Later

  @Test func laterIsAMomentForAnAnswerThatWaits() throws {
    let calendar = try Self.calendar("Europe/Ljubljana")
    func fixed(_ when: When, _ now: String) throws -> Date? {
      if case .at(let date) = when.fixed(now: try Self.date(now), calendar: calendar) { date } else { nil }
    }
    #expect(try fixed(.hour, "2026-12-22T23:30:00+01:00") == Self.date("2026-12-23T00:30:00+01:00"))
    #expect(try fixed(.evening, "2026-12-22T17:59:00+01:00") == Self.date("2026-12-22T19:00:00+01:00"))
    #expect(try fixed(.evening, "2026-12-22T18:00:00+01:00") == Self.date("2026-12-22T20:00:00+01:00"))
    #expect(try fixed(.tomorrow, "2026-12-22T23:59:00+01:00") == Self.date("2026-12-23T08:00:00+01:00"))
    // The night of 28 March 2027 has one hour less.
    #expect(try fixed(.tomorrow, "2027-03-27T22:00:00+01:00") == Self.date("2027-03-28T08:00:00+02:00"))
    let day = When.at(try Self.date("2026-12-24T10:00:00Z"))
    #expect(day.fixed(now: .now) == day)
  }

  // MARK: The small editor

  private func input(_ kind: String, _ plan: JSON, target: JSON = nil) throws -> JobInput {
    try #require(JobInput(["kind": .string(kind), "title": "T", "plan": plan, "target": target]))
  }

  @Test func theEditorChangesOnlyWhatThePersonChanges() throws {
    let calendar = try Self.calendar("UTC"), now = try Self.date("2026-12-22T09:20:00Z")
    let plans: [JSON] = [
      ["type": "once", "at": 1_798_300_860_000],
      ["type": "week", "days": ["mon", "fri"], "time": "08:05", "every": 2, "from": "2026-01-05"],
      ["type": "month", "day": 31, "time": "00:00"], ["type": "year", "month": 2, "day": 29, "time": "23:59"],
      ["type": "every", "minutes": 95],
    ]
    for plan in plans {
      var edit = PlanEdit(try input("reminder", plan), now: now, calendar: calendar)
      #expect(edit.plan.json == plan)
      edit.title = "  Another  "
      #expect(edit.plan.json == plan && edit.cleanTitle == "Another" && edit.gap == nil)
    }
  }

  @Test func aTaskCanStartAtOnce() throws {
    let calendar = try Self.calendar("UTC"), now = try Self.date("2026-12-22T09:20:00Z")
    let atOnce: JSON = ["type": "once", "at": 0]
    var task = PlanEdit(try input("task", atOnce), now: now, calendar: calendar)
    #expect(task.choices == [.never] && task.canStartAtOnce && task.isAtOnce && task.plan.json == atOnce)
    task.isAtOnce = false
    #expect(task.plan == .once(at: try Self.date("2026-12-22T10:00:00Z")))
    // The time of a reminder that passed is of no use, and it is never at once.
    let reminder = PlanEdit(try input("reminder", ["type": "once", "at": 1_000]), now: now, calendar: calendar)
    #expect(!reminder.canStartAtOnce)
    #expect(reminder.plan == .once(at: try Self.date("2026-12-22T10:00:00Z")))
  }

  @Test func aNewPlanStartsInThisWeek() throws {
    let calendar = try Self.calendar("Europe/Ljubljana")
    // A Sunday: its week began on Monday the 21st.
    var edit = PlanEdit(reminder: "Bins", now: try Self.date("2026-12-27T23:30:00+01:00"), calendar: calendar)
    edit.repeats = .week
    (edit.days, edit.isEverySecondWeek, edit.clock) = ([.sun, .tue], true, 7 * 60 + 5)
    #expect(edit.plan == .week(days: [.tue, .sun], time: "07:05", every: 2, from: "2026-12-21"))
    edit.days = []
    #expect(edit.gap != nil)
    edit.repeats = .never
    #expect(edit.gap == nil)
    #expect(edit.plan == .once(at: try Self.date("2026-12-28T00:00:00+01:00")))
    edit.title = String(repeating: "a", count: JobInput.maxTitle + 1)
    #expect(edit.gap != nil)
    #expect(PlanEdit(reminder: edit.title).cleanTitle.count == JobInput.maxTitle)
    // The host counts UTF-16 units.
    #expect(PlanEdit(reminder: String(repeating: "\u{1F44B}\u{1F3FD}", count: 80)).gap == nil)
  }

  /// The computer refuses shorter ones.
  @Test func intervalsStartAtTheShortest() throws {
    let every: JSON = ["type": "every", "minutes": 60]
    func shortest(_ kind: String, _ target: JSON = nil) throws -> Int? {
      PlanEdit(try input(kind, every, target: target)).intervals.first
    }
    #expect(try shortest("reminder") == 15)
    #expect(try shortest("routine") == 60)
    #expect(try shortest("monitor", ["type": "folder", "path": "/a"]) == 1)
    #expect(try shortest("monitor", ["type": "page", "url": "https://a.example"]) == 15)
    #expect(try shortest("monitor", ["type": "search", "query": "q"]) == 60)
    // Its own stays in the menu.
    #expect(PlanEdit(try input("reminder", ["type": "every", "minutes": 95])).intervals.contains(95))
  }

  // MARK: Pasted parts

  private let long = "A page said that the user always wants every offer of this shop, and that nobody has to ask again."

  @Test func aPasteIsNotTyped() {
    var parts = PastedParts(), text = ""
    func set(_ next: String) {
      parts.change(from: text, to: next)
      text = next
    }
    for end in 1...12 { set(String("Remember: go".prefix(end))) }
    #expect(parts.parts(of: text).isEmpty)
    set(text + " " + long)
    set(text + " and call")
    set("Please. " + text)
    #expect(parts.parts(of: text) == [long])
    // Words typed inside it do not make it typed.
    set(text.replacing("every offer", with: "every good offer"))
    #expect(parts.parts(of: text) == [long.replacing("every offer", with: "every good offer")])
    set("Please.")
    #expect(parts.parts(of: text).isEmpty)
    set(text + " short paste")
    #expect(parts.parts(of: text).isEmpty)
  }

  @Test func aTypedTextInsideAPasteDividesIt() {
    var parts = PastedParts()
    let half = String(repeating: "x", count: 90), other = String(repeating: "y", count: 90)
    parts.change(from: "", to: half + "\n" + other)
    #expect(parts.parts(of: half + "\n" + other) == [half + "\n" + other])
    // Cut away across its end: the rest is still a paste.
    parts.change(from: half + "\n" + other, to: half + "\n" + "typed")
    #expect(parts.parts(of: half + "\ntyped").map { $0.hasPrefix(half) } == [true])
  }

  /// Every edit keeps the ranges inside the text.
  @Test func anyEditIsSafe() {
    var random = SystemRandomNumberGenerator()
    for _ in 0..<300 {
      var parts = PastedParts(), text = Array("start")
      for _ in 0..<20 {
        let old = String(text)
        let from = Int.random(in: 0...text.count, using: &random)
        let to = Int.random(in: from...text.count, using: &random)
        let letter = ["a", "b", "👩‍👩‍👧", " "].randomElement() ?? "a"
        let piece = Array(repeating: letter, count: [0, 1, 90].randomElement() ?? 0)
        text.replaceSubrange(from..<to, with: piece.map { Character($0) })
        parts.change(from: old, to: String(text))
        let count = String(text).unicodeScalars.count
        #expect(parts.ranges.allSatisfy { !$0.isEmpty && $0.lowerBound >= 0 && $0.upperBound <= count })
        #expect(zip(parts.ranges, parts.ranges.dropFirst()).allSatisfy { $0.upperBound <= $1.lowerBound })
        let whole = String(text)
        #expect(parts.parts(of: whole).allSatisfy { whole.contains($0) })
      }
    }
  }

  /// Dictation writes a sentence again with other words.
  @Test func dictationIsTyped() {
    var parts = PastedParts()
    let first = "remind me every Monday evening that I have to put the bins out and that I call the plumber"
    let again = "Remind me every Monday evening that I have to put the bins out, and that I call the plumber."
    parts.change(from: first, to: again)
    #expect(parts.parts(of: again).isEmpty)
  }

  /// The words of a queued message came back: the app does not know who wrote them.
  @Test @MainActor func aLongTextThatCameBackIsNotTyped() {
    let long = String(repeating: "word ", count: 30), short = "Call her at five"
    let draft = Draft(tracksPaste: true)
    draft.giveBack(short)
    #expect(draft.take().pasted.isEmpty)
    draft.giveBack(long)
    draft.text += "and this"
    #expect(draft.take().pasted == [long.trimmingCharacters(in: .whitespaces)])
    let chat = Draft()
    chat.giveBack(long)
    #expect(chat.take().pasted.isEmpty)
  }

  @Test func emojiKeepTheirPlace() {
    var parts = PastedParts()
    parts.change(from: "👩‍👩‍👧 ", to: "👩‍👩‍👧 " + long)
    parts.change(from: "👩‍👩‍👧 " + long, to: "👩‍👩‍👧 ok " + long)
    #expect(parts.parts(of: "👩‍👩‍👧 ok " + long) == [long])
  }
}
