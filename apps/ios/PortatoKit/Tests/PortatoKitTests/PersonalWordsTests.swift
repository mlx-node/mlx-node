import Foundation
import Testing

@testable import PortatoKit

/// The sentences and the times of Personal, as the desktop app says them too.
struct PersonalWordsTests {
  private static func date(_ text: String) throws -> Date { try #require(ISO8601DateFormatter().date(from: text)) }

  /// A phone in New York, at noon on Tuesday 2026-12-22.
  private func times(
    _ zone: String?, now: String = "2026-12-22T12:00:00-05:00", locale: String = "en_GB"
  ) throws -> PersonalTimes {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = try #require(TimeZone(identifier: "America/New_York"))
    return PersonalTimes(
      zone: zone.flatMap(TimeZone.init(identifier:)), now: try Self.date(now), calendar: calendar,
      locale: Locale(identifier: locale))
  }

  private func job(_ kind: String, _ plan: JSON, nextAt: Date?, state: String = "on", _ more: [String: JSON] = [:]) throws
    -> PersonalJob
  {
    let fields: [String: JSON] = [
      "id": "j_1", "kind": .string(kind), "title": "T", "reads": "nothing", "delivery": "message", "plan": plan,
      "state": .string(state), "nextAt": nextAt?.milliseconds ?? .null, "when": "W",
      "target": kind == "monitor" ? ["type": "search", "query": "q"] : nil,
    ]
    return try #require(PersonalJob(.object(fields.merging(more) { $1 })))
  }

  // MARK: Times

  @Test func aTimeOfTheComputerAndOfThisPhone() throws {
    let friday = try Self.date("2026-12-25T16:00:00+01:00"), morning = try Self.date("2026-12-25T10:00:00+09:00")
    let away = try times("Europe/Ljubljana")
    #expect(away.planned(friday) == "Friday 16:00 (10:00 here)" && away.here(friday) == "10:00 here")
    // The day is another one here.
    #expect(try times("Asia/Tokyo").planned(morning) == "Friday 10:00 (Thursday 20:00 here)")
    // The same clock, and an older computer that does not say its zone.
    for zone in ["America/Toronto", nil] {
      let near = try times(zone)
      #expect(near.planned(friday) == "Friday 10:00" && near.here(friday) == nil)
    }
    #expect(away.time(friday) == "Friday 10:00")
  }

  /// It is Wednesday there already: `today` would be another day here.
  @Test func theWordTodayIsNotTheSameDayEverywhere() throws {
    let away = try times("Europe/Ljubljana", now: "2026-12-22T19:00:00-05:00")
    #expect(away.planned(try Self.date("2026-12-23T16:00:00+01:00")) == "today 16:00 (tomorrow 10:00 here)")
  }

  @Test func aClockTimeOfTheComputerIsAMoment() throws {
    let time = try #require(LocalTime("2026-12-25T16:00"))
    #expect(try times("Europe/Ljubljana").planned(time) == "Friday 16:00 (10:00 here)")
    #expect(try times(nil).planned(time) == "Friday 16:00")
  }

  @Test func daysHaveNames() throws {
    let here = try times(nil)
    let days = ["2026-12-22", "2026-12-23", "2026-12-21", "2026-12-28", "2026-12-29", "2027-01-05"].map {
      "\($0)T12:00:00-05:00"
    }
    #expect(
      try days.map { here.day(try Self.date($0)) }
        == ["today", "tomorrow", "yesterday", "Monday", "29 December", "5 January 2027"])
  }

  @Test func whenAJobComesNext() throws {
    let away = try times("Europe/Ljubljana"), week: JSON = ["type": "week", "days": ["fri"], "time": "16:00"]
    let friday = try Self.date("2026-12-25T16:00:00+01:00"), every: JSON = ["type": "every", "minutes": 15]
    #expect(away.next(try job("routine", week, nextAt: friday)) == "Next: Friday 16:00 (10:00 here)")
    #expect(away.next(try job("routine", week, nextAt: friday, state: "paused")) == nil)
    // Its plan says the time already.
    let once: JSON = ["type": "once", "at": friday.milliseconds]
    #expect(away.next(try job("reminder", once, nextAt: friday)) == nil)
    // A look takes a moment, and the list says its end a little later.
    let looks = try [-30.0, -119, -121].map { try job("monitor", every, nextAt: away.now + $0) }
    #expect(looks.map(away.next) == ["Next: in 1 min", "Next: in 1 min", "Due now"])
    #expect(away.next(try job("routine", week, nextAt: away.now - 30)) == "Due now")
  }

  /// The sentences of the computer, with the clock of this phone.
  @Test(arguments: [
    (["type": "week", "days": ["fri", "wed", "tue", "thu", "mon"], "time": "08:00", "every": 1], "Weekdays at 8:00"),
    (["type": "week", "days": ["fri"], "time": "16:05", "every": 1], "Every Friday at 16:05"),
    (["type": "week", "days": ["fri"], "time": "16:05", "every": 2], "Every second Friday at 16:05"),
    (["type": "week", "days": ["fri", "mon", "wed"], "time": "00:00"], "Every Monday, Wednesday and Friday at 0:00"),
    (["type": "week", "days": ["sun", "sat"], "time": "10:00", "every": 2], "Every second week, weekends at 10:00"),
    (
      ["type": "week", "days": ["mon", "tue"], "time": "9:30", "every": 2],
      "Every second week on Monday and Tuesday at 9:30"
    ),
    (["type": "month", "day": 31, "time": "23:59"], "On the last day of each month at 23:59"),
    (["type": "month", "day": 22, "time": "09:00"], "Monthly on the 22nd at 9:00"),
    (["type": "month", "day": 12, "time": "09:00"], "Monthly on the 12th at 9:00"),
    (["type": "year", "month": 2, "day": 29, "time": "09:00"], "Every year on 29 February at 9:00"),
    (["type": "every", "minutes": 60], "Every hour"), (["type": "every", "minutes": 90], "Every 90 minutes"),
    (["type": "every", "minutes": 2_880], "Every 2 days"), (["type": "every", "minutes": 10_080], "Every week"),
  ] as [(JSON, String)])
  func aPlanInWords(_ json: JSON, _ words: String) throws {
    let plan = try #require(JobPlan(json))
    // The clock of the plan is that of the computer, wherever the phone is.
    #expect(try times("Asia/Tokyo").words(plan) == words && times(nil).words(plan) == words)
  }

  @Test func aPlanAndItsNextTimeHaveOneClock() throws {
    let week: JSON = ["type": "week", "days": ["fri"], "time": "16:00"], here = try times(nil, locale: "en_US")
    let routine = try job("routine", week, nextAt: try Self.date("2026-12-25T16:00:00-05:00"))
    // The space before PM is a narrow one.
    let line = "\(here.when(routine)) · \(here.next(routine) ?? "")".replacing("\u{202F}", with: " ")
    #expect(line == "Every Friday at 4:00 PM · Next: Friday 4:00 PM")
  }

  @Test func aPlanThatComesOnce() throws {
    let friday = try Self.date("2026-12-25T16:00:00+01:00"), once: JSON = ["type": "once", "at": friday.milliseconds]
    let away = try times("Europe/Ljubljana"), draft = try job("reminder", once, nextAt: nil, state: "draft")
    #expect(away.when(draft) == "Friday at 16:00 (10:00 here)")
    #expect(try times(nil).when(draft) == "Friday at 10:00")
    #expect(try times(nil, now: "2026-12-24T08:00:00-05:00").when(draft) == "Tomorrow at 10:00")
    // Its time is over: a task on a card starts with the press, and one that ran keeps its time.
    let late = try times(nil, now: "2026-12-25T11:00:00-05:00")
    #expect(late.when(draft) == "Today at 10:00")
    #expect(late.when(try job("task", once, nextAt: nil, state: "draft")) == "At once")
    #expect(late.when(try job("task", once, nextAt: nil, state: "ended", ["neverOn": true])) == "At once")
    #expect(late.when(try job("task", once, nextAt: nil, state: "ended")) == "Today at 10:00")
  }

  @Test func aChangeSaysItsNewPlan() throws {
    let week: JSON = ["type": "week", "days": ["fri"], "time": "16:00"], every: JSON = ["type": "every", "minutes": 60]
    func words(_ input: JSON) throws -> String {
      let job = try job("routine", every, nextAt: nil, ["proposal": ["input": input, "when": "At full moon"]])
      return try times(nil).when(try #require(job.proposal))
    }
    #expect(try words(["kind": "routine", "plan": week]) == "Every Friday at 16:00")
    // This app does not know such a plan, so the words of the computer stay.
    #expect(try words(["kind": "routine", "plan": ["type": "moon"]]) == "At full moon")
  }

  @Test func untilWhenSomethingCounts() throws {
    let here = try times("Europe/Ljubljana")
    #expect(here.by(try Self.date("2026-12-22T17:00:00-05:00")) == "By 17:00")
    #expect(here.by(try Self.date("2026-12-23T10:00:00-05:00")) == "By tomorrow 10:00")
  }

  /// The computer takes 19:00 for the evening before 18:00 on its clock, and two hours from then on.
  @Test func theEveningIsThatOfTheComputer() throws {
    #expect(try !times(nil, now: "2026-12-22T17:59:59-05:00").isEveningOver)
    #expect(try times(nil, now: "2026-12-22T18:00:00-05:00").isEveningOver)
    // Noon here is 18:00 there, and 18:00 here is midnight there.
    #expect(try times("Europe/Ljubljana").isEveningOver)
    #expect(try !times("Europe/Ljubljana", now: "2026-12-22T11:59:00-05:00").isEveningOver)
    #expect(try !times("Europe/Ljubljana", now: "2026-12-22T18:00:00-05:00").isEveningOver)
  }

  // MARK: Sentences

  @Test(arguments: [
    ("There is a new paper.", "When there is a new paper"),
    ("Only if it rains", "When it rains"),
    ("Whenever a new issue is out", "When a new issue is out"),
    ("As soon as the shop has it again.", "When the shop has it again"),
    ("when the price goes down, or it is in stock again.", "When the price goes down, or it is in stock again"),
    ("until the tickets are sold out", "When the tickets are sold out"),
    ("It’s sold out", "When it’s sold out"),
    ("Apple shows a new Mac", "When Apple shows a new Mac"),
    ("something changes...", "When something changes..."),
    ("  When ", "When When"),
  ])
  func aConditionIsTheRestOfASentence(_ condition: String, _ line: String) {
    #expect(PersonalPhrases.when(condition) == line)
  }

  @Test(arguments: [
    ("Do you want **the blue one**?", "Do you want the blue one?"),
    ("# Prices\n\n- `GPU` is *cheap*", "Prices GPU is cheap"),
    ("2*3 is snake_case", "2*3 is snake_case"),
    ("_Really_ ~~no~~ yes\n---", "Really no yes"),
  ])
  func aSubjectIsPlain(_ markdown: String, _ plain: String) throws {
    #expect(PersonalPhrases.plain(markdown) == plain)
    let message = try #require(PersonalMessage(["id": "m_1", "title": "T", "question": .string(markdown)]))
    #expect(PersonalSubject(message).title == plain)
  }

  @Test(arguments: [
    ("ROUTINE_CHANGED id=j_1\n\"New papers\", weekdays at 09:30, next Monday 2026-12-28 09:30.\nIt counts from now on.",
      "New papers · Weekdays at 09:30"),
    ("ROUTINE_CHANGED id=j_1\n\"Say \"hi\", now\", Friday 2026-12-25 at 10:00.", "Say \"hi\", now · Friday 2026-12-25 at 10:00"),
    ("ROUTINE_CHANGED id=j_1", nil), ("MONITOR_CHANGED id=j_1\nIt is paused.", nil), ("MONITOR_CHANGED id=j_1\n\"\", x.", nil),
  ])
  func aChangedJobSaysItsNewTimes(_ output: String, _ line: String?) throws {
    let entry = TranscriptEntry([
      "kind": "tool", "id": "c", "name": "mlx_personal__routine_draft", "status": "completed", "output": .string(output),
      "input": "{\"title\": \"Papers\"}",
    ])
    let call = try #require(entry.personalCall)
    #expect(call.changed == line && call.title == "Papers")
  }

  // MARK: Records

  @Test func whereAResultEndsUp() throws {
    let plan: JSON = ["type": "every", "minutes": 60]
    func places(_ kind: String, _ delivery: String) throws -> [JobPlace] {
      let input = try job(kind, plan, nextAt: nil, ["delivery": .string(delivery)]).input
      return [input.place(isBriefOff: false), input.place(isBriefOff: true)]
    }
    #expect(try places("routine", "brief") == [.brief, .silent] && places("monitor", "message") == [.message, .message])
    #expect(try places("routine", "log") == [.log, .log])
    // An old one can still have another place.
    #expect(try places("task", "brief") == [.message, .message] && places("task", "log") == [.message, .message])
  }

  @Test func aRefusedProposalWasNeverOn() throws {
    let plan: JSON = ["type": "every", "minutes": 60]
    #expect(try job("routine", plan, nextAt: nil, state: "ended", ["neverOn": true]).wasNeverOn)
    #expect(try !job("routine", plan, nextAt: nil, state: "ended").wasNeverOn)
    #expect(try !job("routine", plan, nextAt: nil, state: "on", ["neverOn": true]).wasNeverOn)
  }

  @Test func whatComesOnceCanPass() throws {
    let once: JSON = ["type": "once", "at": 1_000]
    func passed(_ kind: String, _ plan: JSON, at seconds: Double) throws -> Bool {
      try job(kind, plan, nextAt: nil, state: "draft").hasPassed(at: Date(timeIntervalSince1970: seconds))
    }
    #expect(try passed("reminder", once, at: 1) && !passed("reminder", once, at: 0.9) && passed("routine", once, at: 1))
    // A task whose time is over starts at once.
    #expect(try !passed("task", once, at: 2) && !passed("reminder", ["type": "every", "minutes": 60], at: 2))
  }

  @Test func whatAnOlderComputerDoesNotSay() throws {
    let message = try #require(PersonalMessage(["id": "m_1", "points": [["text": "A"]]]))
    #expect(!message.hasEndedJob && !message.isJobGone && message.points[0].runId == nil)
    let change = try #require(NoteChange(["id": 1, "undone": false]))
    #expect(!change.canUndo && PersonalState([:]).zone == nil)
    #expect(PersonalState(["zone": "Mars/Base"]).zone == nil)
    let today = PersonalToday(["needs": [["id": "message:m", "kind": "message", "messageId": "m"]], "comingUp": [["at": 1]]])
    #expect(today.closable == ["m"] && !today.hasQuestions && today.comingUp[0].messageId == nil)
  }

  @Test func undoOnlyWhileItWorks() throws {
    func canUndo(_ json: JSON) throws -> Bool { try #require(NoteChange(json)).canUndo }
    #expect(try canUndo(["id": 1, "undone": false, "canUndo": true]))
    #expect(try !canUndo(["id": 1, "undone": true, "canUndo": true]) && !canUndo(["id": 1, "canUndo": false]))
  }

  @Test func aQuestionStaysOpen() {
    let needs: JSON = [
      ["id": "message:a", "kind": "message", "messageId": "a"],
      ["id": "message:b", "kind": "message", "messageId": "b", "asks": true],
      ["id": "draft:j", "kind": "draft", "jobId": "j"],
    ]
    let today = PersonalToday(["needs": needs])
    #expect(today.closable == ["a"] && today.hasQuestions)
  }

  @Test func whoChangedANote() throws {
    func isChanged(_ by: String, _ updatedAt: JSON) throws -> Bool {
      try #require(PersonalNote(["id": "n", "kind": "fact", "by": .string(by), "createdAt": 1000, "updatedAt": updatedAt]))
        .isChangedByPerson
    }
    #expect(try isChanged("person", 2000) && !isChanged("person", 1000) && !isChanged("agent", 2000))
  }

  @Test @MainActor func aPhoneOnATableHasNobody() async throws {
    let presence = Presence(limit: .milliseconds(60))
    // The person opens the page, and later comes back to it.
    for _ in 0..<2 {
      presence.sign()
      #expect(presence.isHere)
      for _ in 0..<200 where presence.isHere { try await Task.sleep(for: .milliseconds(10)) }
      #expect(!presence.isHere)
    }
  }
}
