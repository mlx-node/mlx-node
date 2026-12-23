import Foundation
import Testing

@testable import PortatoKit

@MainActor @Suite struct DemoTests {
  private let channel = DemoChannel(picture: Data("picture".utf8), pace: 0)
  private let session: HostSession

  init() { session = HostSession(host: .demo, channel: channel, isDemo: true) }

  /// Follows one conversation until it has its first state.
  private func open(_ id: String) async throws -> ThreadStore {
    let thread = session.thread(id)
    Task { await thread.follow() }
    try await eventually("the conversation \(id)") { @MainActor in thread.state.isLoaded }
    return thread
  }

  private func answers(_ thread: ThreadStore) -> [String] {
    thread.state.entries.compactMap { if case .assistant(let text) = $0.body { text } else { nil } }
  }

  private func tools(_ thread: ThreadStore) -> [ToolCall] {
    thread.state.entries.compactMap { if case .tool(let call) = $0.body { call } else { nil } }
  }

  private func planMarks(_ thread: ThreadStore) -> [Bool] {
    thread.state.entries.compactMap { if case .planMode(let isOn) = $0.body { isOn } else { nil } }
  }

  private func ends(_ thread: ThreadStore) async throws {
    try await eventually("the end of the answer") { @MainActor in thread.state.isLoaded && !thread.state.isBusy }
  }

  @Test func leavesNothingOnTheDevice() async throws {
    let defaults = MemoryDefaults(), secrets = MemorySecretStore()
    let vault = HostVault(defaults: defaults, secrets: secrets)
    let portato = Portato(vault: vault, defaults: defaults)
    let before = defaults.all.mapValues { "\($0)" }
    portato.openDemo(picture: Data())
    let demo = try #require(portato.session)
    #expect(demo.isDemo && vault.hosts.isEmpty)
    try await eventually("the lists") { @MainActor in demo.conversations(.work) != nil }
    _ = try await demo.create(NewConversation(place: .chat, text: "Hello"))
    portato.leaveDemo()
    #expect(portato.session == nil && vault.hosts.isEmpty)
    #expect(defaults.all.mapValues { "\($0)" } == before && secrets.read("demo") == nil)
  }

  @Test func staysAwayFromPairedComputers() {
    let vault = HostVault(defaults: MemoryDefaults(), secrets: MemorySecretStore())
    let portato = Portato(vault: vault, defaults: MemoryDefaults())
    #expect(vault.save(.demo, secrets: HostSecrets(token: "t", relay: nil)))
    portato.openDemo(picture: Data())
    #expect(portato.session == nil)
  }

  @Test func everyConversationOpens() async throws {
    session.start()
    try await eventually("the lists and the state") { @MainActor in
      session.conversations(.chat) != nil && session.conversations(.work) != nil && session.state != nil
    }
    let all = ChatMode.listed.flatMap { session.conversations($0) ?? [] }
    #expect(all.count == 9 && session.state?.waitingCount(.work) == 3)
    #expect(session.state?.model(session.state?.defaultModelId) != nil)
    for item in all {
      let thread = try await open(item.id)
      #expect(!thread.state.entries.isEmpty)
      let unknown = thread.state.entries.contains { if case .unknown = $0.body { true } else { false } }
      #expect(!unknown && thread.state.isBusy == !thread.state.interactions.isEmpty, "\(item.title)")
    }
    let picture = await session.thread("demo-picture").picture(ref: DemoData.pictureRef, block: 0)
    #expect(picture == Data("picture".utf8))
  }

  @Test func answersAMessageAndTheNextOne() async throws {
    let conversation = try await session.create(NewConversation(place: .chat, text: "Hello\nthere"))
    #expect(conversation.title == "Hello")
    let thread = try await open(conversation.id)
    try await ends(thread)
    #expect(answers(thread).count == 1 && answers(thread)[0].contains("no model read your message"))
    try await thread.send("Again")
    try await eventually("the second answer") { @MainActor in !thread.state.isBusy && answers(thread).count == 2 }
    #expect(answers(thread)[0] != answers(thread)[1])
  }

  @Test func theWordPlaysAnAnswerWithViews() async throws {
    let conversation = try await session.create(NewConversation(place: .chat, text: "Show me genui"))
    let thread = try await open(conversation.id)
    try await ends(thread)
    let fixture = UiFixture(.genui)
    #expect(answers(thread) == fixture.end.entries.array.compactMap { $0.kind == "assistant" ? $0.text.string : nil })
    #expect(thread.ui.entries == UiTrees(fixture.end.ui).entries)

    let broken = try await session.create(NewConversation(place: .chat, text: "Show me genui-broken"))
    let again = try await open(broken.id)
    // The fix prompt inside this answer ends one turn and starts the next, so "not busy" alone comes too soon.
    try await eventually("the second answer") { @MainActor in
      !again.state.isBusy && answers(again).count == 2 && again.ui.entries.keys.sorted() == [1, 4]
    }
  }

  #if DEBUG
    @Test func aViewTakesInputAndPresses() async throws {
      let channel = DemoChannel(DemoScene(screen: "chat-ui"), picture: Data(), pace: 0)
      let thread = HostSession(host: .demo, channel: channel, isDemo: true).thread("chat-ui")
      Task { await thread.follow() }
      try await eventually("the views") { @MainActor in !thread.ui.entries.isEmpty }
      #expect(thread.ui.entries == DemoData.settled([.tokyo, .genui, .budget, .widgets]).ui.entries)
      let fence = try #require(thread.ui.fences(1).first)
      let ref = UiFenceRef(entry: 1, ordinal: fence.f, key: try #require(fence.meta.key))
      thread.ui.input(ref, name: "nights", value: 7)
      try await eventually("the host has the value") { @MainActor in
        thread.ui.entries[1]?.fences.first?.live.map { $0.values["nights"] == 7 && $0.echo[thread.ui.client] == 1 }
          == true
      }

      // The budget answer is the third one.
      let budget = try #require(thread.ui.fences(7).first)
      let press = try #require(budget.nodes.values.first { $0.tag == "Button" })
      let pressed = UiFenceRef(entry: 7, ordinal: budget.f, key: try #require(budget.meta.key))
      #expect(budget.live?.sent == [])
      try await thread.send("Go", uiEvent: UiEvent(pressed, node: press.id, kind: .send))
      try await eventually("the mark") { @MainActor in
        thread.ui.fences(7).first?.live?.sent == [press.id] && thread.ui.isFresh(7, key: pressed.key, node: press.id)
      }
      try await eventually("the answer") { @MainActor in !thread.state.isBusy && answers(thread).count == 7 }
      await #expect(throws: RemoteError.self) { try await thread.uiPass(ref) }
      #expect(thread.ui.problem(1, key: ref.key) != nil)
    }
  #endif

  /// Fails when the demo refuses a video, or when its transcript does not show the file.
  @Test func takesAnUpload() async throws {
    let url = FileManager.default.temporaryDirectory.appending(path: "demo-\(UUID().uuidString).mp4")
    try Data(count: 300_000).write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    let item = try await Attachment.read(url, seesImages: false), upload = try #require(item.upload)
    session.uploads.start([item])
    try await eventually("the upload") { @MainActor in !upload.isRunning }
    let name = url.lastPathComponent
    #expect(upload.state == .done(path: "/Users/mia/Portato/Uploads/\(name)"))

    let conversation = try await session.create(
      NewConversation(place: .noFolder, text: "Cut this video", attachments: [item]))
    let thread = try await open(conversation.id)
    guard case .user(let message)? = thread.state.entries.first?.body else { return #expect(Bool(false), "no message") }
    #expect(message.attachments == [.file(name: name, bytes: 300_000)])
  }

  @Test func theOutputLimitChanges() async throws {
    #expect(try await session.maxOutputTokens() == 65_536)
    #expect(try await session.setMaxOutputTokens(131_072) == 131_072)
    #expect(try await session.maxOutputTokens() == 131_072)
  }

  /// A new key turns its provider on, and a key of another form is refused.
  @Test func aKeyIsSaved() async throws {
    let before = try await session.webProviders()
    let exa = try #require(before.provider("exa"))
    #expect(!exa.isConfigured && exa.needsKey && before.picked == "duckduckgo")
    await #expect(throws: RemoteError.self) { try await session.saveKey("short", for: exa) }
    let save = try await session.saveKey("  exa-demo-key-123  ", for: exa)
    #expect(save.isSaved && save.check == .ok)
    #expect(save.providers.provider("exa")?.isConfigured == true && save.providers.picked == "duckduckgo")
    let firecrawl = try #require(before.provider("firecrawl"))
    #expect(try await session.saveKey("fc-demo-key-123", for: firecrawl).providers.usesFirecrawl)
    #expect(try await session.setSearch("exa").picked == "exa")
  }

  /// Two saves at the same time keep both keys.
  @Test func overlappingKeySavesKeepBoth() async throws {
    let slow = HostSession(host: .demo, channel: DemoChannel(picture: Data(), pace: 0.05), isDemo: true)
    let before = try await slow.webProviders()
    let exa = try #require(before.provider("exa")), deepseek = try #require(before.provider("deepseek"))
    async let first = slow.saveKey("exa-demo-key-123", for: exa)
    async let second = slow.saveKey("deepseek-demo-key-123", for: deepseek)
    let saves = try await (first, second)
    #expect(saves.0.isSaved && saves.1.isSaved)
    let after = try await slow.webProviders()
    #expect(after.provider("exa")?.isConfigured == true && after.provider("deepseek")?.isConfigured == true)
  }

  @Test func allowRunsTheCommand() async throws {
    let thread = try await open("demo-reminder")
    let card = try #require(thread.state.interactions.first)
    guard case .permission(let ask) = card.body else { return #expect(Bool(false), "no permission card") }
    #expect(ask.command?.hasPrefix("rm -rf dist") == true && ask.flags == ["deletes"])
    try await thread.answer(card, .option("allow-once"))
    try await eventually("the answer") { @MainActor in !thread.state.isBusy && answers(thread).count == 2 }
    #expect(tools(thread).last?.status == "completed" && thread.state.lastEnd?.outcome == "completed")
  }

  @Test func denyStopsAndANoteGoesOn() async throws {
    let thread = try await open("demo-reminder")
    try await thread.answer(try #require(thread.state.interactions.first), .option("reject-once"))
    try await ends(thread)
    #expect(thread.state.lastEnd?.outcome == "denied" && answers(thread).count == 1)

    try await thread.send("Run the tests")
    try await eventually("the card") { @MainActor in !thread.state.interactions.isEmpty }
    try await thread.answer(try #require(thread.state.interactions.first), .deny(note: "Not now"))
    try await ends(thread)
    #expect(thread.state.lastEnd?.outcome == "completed")
    #expect(answers(thread).last?.contains("I read your note") == true)
  }

  @Test func planAndQuestionsGoOn() async throws {
    let plan = try await open("demo-import")
    let first = try #require(plan.state.interactions.first)
    try await plan.answer(first, .plan(approved: true, feedback: nil))
    try await eventually("the edit card") { @MainActor in plan.state.interactions.contains { $0.id != first.id } }
    try await plan.answer(try #require(plan.state.interactions.first), .option("allow-edits-session"))
    try await ends(plan)
    #expect(tools(plan).last?.edits.first?.isNew == true)

    let names = try await open("demo-names")
    try await names.answer(
      try #require(names.state.interactions.first), .answers([.init(picks: [0]), .init(picks: [0, 1])]))
    try await ends(names)
    #expect(tools(names).last?.questions.last?.answer == "Camera, Screenshots")
  }

  @Test func planModeEndsWhenThePersonTurnsItOff() async throws {
    let thread = try await open("demo-import")
    try await thread.answer(try #require(thread.state.interactions.first), .plan(approved: false, feedback: nil))
    try await ends(thread)
    #expect(planMarks(thread) == [true])
    try await thread.send("Go on", plan: false)
    try await eventually("the card") { @MainActor in !thread.state.interactions.isEmpty }
    #expect(planMarks(thread) == [true, false])
  }

  @Test func stopHoldsTheQueue() async throws {
    let thread = try await open("demo-reminder")
    try await thread.send("Then this", whenBusy: .queue)
    try await eventually("the queue") { @MainActor in thread.state.queue.items.count == 1 }
    try await thread.stop()
    try await eventually("the hold") { @MainActor in
      thread.state.queue.held == .stopped && thread.state.lastEnd?.outcome == "cancelled"
    }
    #expect(thread.state.interactions.isEmpty)
    try await thread.releaseQueue()
    try await eventually("the next card") { @MainActor in !thread.state.interactions.isEmpty }
    #expect(thread.state.queue.items.isEmpty)
  }

  @Test func engineStopEndsTheAnswerAndHoldsTheQueue() async throws {
    let thread = try await open("demo-reminder")
    try await thread.send("Then this", whenBusy: .queue)
    try await session.stopEngine()
    try await ends(thread)
    #expect(thread.state.lastEnd?.outcome == "inference-lost" && thread.state.interactions.isEmpty)
    await #expect(throws: RemoteError.self) { try await thread.releaseQueue() }
    #expect(thread.state.queue.held != nil && thread.state.queue.items.count == 1)
    try await session.startEngine()
    try await thread.releaseQueue()
    try await eventually("the next card") { @MainActor in !thread.state.interactions.isEmpty }
    #expect(thread.state.queue.items.isEmpty)
  }

  @Test func rewindsAndForks() async throws {
    let thread = try await open("demo-settings")
    let copy = try await open(try await thread.fork())
    #expect(copy.state.conversation?.forkOf?.id == "demo-settings" && copy.state.entries.count == thread.state.entries.count)
    let plan = try await thread.planRewind(to: 0, ts: thread.state.entries[0].ts)
    #expect(plan.steps == 1 && plan.files.map(\.path) == [DemoData.garden + "/src/settings.ts"])
    try await thread.rewind(plan, .all)
    try await eventually("the rewind") { @MainActor in thread.state.rewindEnd?.outcome == "done" }
    #expect(thread.state.entries.isEmpty && !copy.state.entries.isEmpty)
    // A reader that comes back after the rewind learns its end too.
    var events = await channel.stream(.conversation("demo-settings")).makeAsyncIterator()
    #expect(await events.next()?.rewindEnd.n.int == 1)
  }

  @Test func saysWhatItCannotDo() async throws {
    let thread = try await open("demo-dinners")
    for action in [thread.compact, thread.recap] {
      let error = await #expect(throws: RemoteError.self) { try await action() }
      #expect(error?.message == DemoChannel.refusal)
    }
    let error = await #expect(throws: RemoteError.self) { try await session.setGmail(true, in: .chat) }
    #expect(error?.message == DemoChannel.refusal)
  }

  @Test func engineStopsAndStarts() async throws {
    session.start()
    Task { await session.watchEngine() }
    try await eventually("a reading") { @MainActor in session.engine?.status == .running }
    #expect(session.engine?.models.isEmpty == false)
    try await session.stopEngine()
    try await eventually("the stop") { @MainActor in
      session.engine?.status == .stopped && session.state?.inference == .stopped
    }
    await #expect(throws: RemoteError.self) { try await session.create(NewConversation(place: .chat, text: "Hello")) }
    try await session.startEngine()
    try await eventually("the start") { @MainActor in session.state?.inference == .ready }
    _ = try await session.create(NewConversation(place: .chat, text: "Hello"))
  }

  @Test func engineReadingsMakeOneLine() {
    let engine = DemoEngine()
    var history = EngineHistory()
    let seconds = engine.seconds(from: 0)
    for second in seconds { history.add(EngineLive(engine.reading(second).snapshot)) }
    #expect(seconds.count == history.points.count)
    #expect(history.steps.count == seconds.count - 1, "\(history.steps.map(\.total)) \(seconds)")
    #expect(history.steps.allSatisfy { $0.total <= 3 && $0.total.rounded() == $0.total })
    #expect(engine.seconds(from: seconds[seconds.count - 1] + 100).isEmpty)
  }

  // MARK: Personal

  /// Opens Personal of `start` with every list, as its page and the sheet do.
  private func personal(_ start: DemoPersonal.Start) async throws -> PersonalStore {
    var scene = DemoScene()
    scene.personal = start
    let session = HostSession(host: .demo, channel: DemoChannel(scene, picture: Data(), pace: 0), isDemo: true)
    session.start()
    for list in PersonalStore.List.allCases { Task { await session.personal.use(list) } }
    try await eventually("Personal") { @MainActor in
      let store = session.personal
      let isReady = store.state?.isRunning != true || (store.jobs != nil && store.messages != nil && store.thread.isLoaded)
      return store.problem != nil || (store.state != nil && isReady)
    }
    return session.personal
  }

  @Test func everyStartOfPersonalOpens() async throws {
    #expect(try await personal(.old).problem == .tooOld)
    #expect(try await personal(.first).state?.isSetUp == false)
    #expect(try await personal(.off).state?.isRunning == false)
    #expect(try await personal(.paused).state?.isPaused == true)
    #expect(try await personal(.unset).state?.notSet != nil)
    let empty = try await personal(.empty)
    #expect(empty.rows().count { if case .card = $0.body { true } else { false } } == 1 && empty.thread.isEmpty)
    let change = try await personal(.draft)
    #expect(change.jobs?.contains { $0.state == .on && $0.proposal != nil } == true)
    let ready = try await personal(.ready)
    let calls = ready.rows().flatMap { row -> [PersonalCall] in
      guard case .turn(let part, let range) = row.body, let entries = ready.thread.store(of: part)?.state.entries
      else { return [] }
      return entries[range].compactMap(\.personalCall)
    }
    // Each record of the thread is in the lists, so that its row has words and buttons.
    #expect(calls.count == 3 && calls.allSatisfy(\.hasRecord))
    #expect(PersonalCall.newest(calls) == ["j_papers": "p3"] && ready.job("j_papers")?.isProposed == true)
    try await eventually("the change") { @MainActor in ready.changes[5]?.isUndone == false }
    #expect(ready.needs == 2 && ready.hasNews)
  }

  @Test func theFirstMessageSetsAReminderThatComes() async throws {
    let store = try await personal(.empty)
    try await store.send("Remind me in 2 minutes to stretch", pasted: [])
    let thread = try #require(store.thread.live)
    Task { await thread.follow() }
    try await eventually("the message") { @MainActor in store.messages?.first?.kind == .reminder }
    try await eventually("the answer") { @MainActor in thread.state.isLoaded && !thread.state.isBusy }
    let set = thread.state.entries.compactMap(\.personalCall).first
    guard case .reminder(let id, _)? = set?.head else { return #expect(Bool(false), "no reminder") }
    #expect(store.messages?.first?.jobId == id && store.isUnread(store.messages?.first?.id ?? ""))
    try await store.send("And now?", pasted: [])
    try await eventually("the second answer") { @MainActor in !thread.state.isBusy && answers(thread).count == 2 }
    #expect(store.thread.live === thread && thread.state.entries.compactMap(\.personalCall).count == 1)
  }

  /// The line above a message that answers a card comes from the computer, in words.
  @Test func anAnswerSaysWhatItIsAbout() async throws {
    var scene = DemoScene()
    scene.personal = .ready
    let channel = DemoChannel(scene, picture: Data(), pace: 0), path = "/api/personal/thread/\(DemoPersonal.live)"
    #expect(try await channel.call("GET", path, nil).about == [:])
    _ = try await channel.call("POST", "/api/personal/prompt", ["text": "The blue one", "about": "message:m_4"])
    let part = try #require(ThreadPartBody(try await channel.call("GET", path, nil)))
    let place = part.entries.count(where: \.isFromPerson) - 1
    let question = try #require(part.messages.first { $0.id == "m_4" })
    #expect(part.about == [place: question.question ?? ""] && question.state == .done)
  }

  @Test func theButtonsOfPersonalWork() async throws {
    let store = try await personal(.ready)
    let draft = try #require(store.job("j_papers"))
    try await store.answer(proposal: draft, accept: true)
    #expect(store.job("j_papers")?.state == .on && store.job("j_papers")?.nextAt != nil)
    // The card of before does not turn on what it does not show.
    await #expect(throws: RemoteError.self) { try await store.answer(proposal: draft, accept: true) }
    #expect(try await store.answer("m_4", .later(.hour)) == .sent)
    #expect(store.message("m_4")?.state == .later && store.message("m_4")?.laterUntil != nil)
    // A state from before the answer can still be on its way.
    try await eventually("the state") { @MainActor in !store.isUnread("m_4") && store.needs == 0 }
    let run = try #require(store.message("m_3")?.points.compactMap(\.runId).first)
    #expect(try await store.open(run: run).output?.message.isEmpty == false)
    let change = try #require(try await store.delete(note: "n_1"))
    #expect(store.notes?.contains { $0.id == "n_1" } == false)
    try await store.undo(change: change)
    try await eventually("the note") { @MainActor in store.notes?.contains { $0.id == "n_1" } == true }
    try await store.delete(job: "j_bins")
    #expect(store.job("j_bins") == nil)
    try await store.restore(job: "j_bins")
    #expect(store.job("j_bins") != nil)
    try await store.pause(until: .tomorrow)
    #expect(store.state?.isPaused == true && store.state?.pausedUntil != nil)
    try await store.turn(on: false)
    #expect(store.state?.isRunning == false && store.needs == 0)
  }
}
