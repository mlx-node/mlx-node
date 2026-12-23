import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// A host whose Images page the test plays.
private final class ImagesHost: HostChannel {
  private struct State {
    var body: JSON
    var calls: [(line: String, body: JSON)] = []
    var refusals: [String: RemoteError] = [:]
    var runGate: Latch<Void>?
    var runs = 0
    var streams = 0
    var downloads: JSON = ["jobs": []]
    var retries: [String: String] = [:]
    var events: AsyncStream<JSON>.Continuation?
  }
  private let state: Mutex<State>

  init(_ body: JSON) { state = Mutex(State(body: body)) }
  func answerRetry(_ failure: String, _ job: String) {
    state.withLock { $0.retries["POST /api/images/failures/\(failure)/retry"] = job }
  }
  func setState(_ body: JSON) { state.withLock { $0.body = body } }

  var streams: Int { state.withLock { $0.streams } }
  var totalCalls: Int { state.withLock { $0.calls.count } }
  func calls(_ line: String) -> [JSON] { state.withLock { $0.calls.filter { $0.line == line }.map(\.body) } }
  func refuse(_ line: String, _ error: RemoteError) { state.withLock { $0.refusals[line] = error } }
  /// The answers to the next runs wait for `gate`.
  func hold(_ gate: Latch<Void>?) { state.withLock { $0.runGate = gate } }
  func setDownloads(_ jobs: JSON) { state.withLock { $0.downloads = ["jobs": jobs] } }
  func say(jobs: [JSON] = [], failures: [JSON] = [], images: [JSON]? = nil) {
    var event: [String: JSON] = ["jobs": .array(jobs), "failures": .array(failures)]
    if let images { event["images"] = .array(images) }
    state.withLock { _ = $0.events?.yield(.object(event)) }
  }

  func states() async -> AsyncStream<LinkState> { AsyncStream { $0.finish() } }
  func start() async {}
  func pause() async {}
  func stop() async {}
  func wake() async {}
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> {
    let (stream, events) = AsyncStream<JSON>.makeStream()
    guard topic == .images else { return stream }
    state.withLock {
      $0.streams += 1
      $0.events = events
    }
    return stream
  }
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    let line = "\(method) \(path)"
    let answer = state.withLock { state -> Result<JSON, RemoteError> in
      state.calls.append((line, body ?? .null))
      if let error = state.refusals[line] { return .failure(error) }
      switch line {
      case "GET /api/images/state": return .success(state.body)
      case "GET /api/downloads": return .success(state.downloads)
      case "POST /api/downloads": return .success(["id": .string("get-" + (body?.slug.string ?? ""))])
      case "POST /api/images/run":
        state.runs += 1
        return .success(["jobId": .string("run\(state.runs)")])
      default: return .success(state.retries[line].map { ["jobId": .string($0)] } ?? [:])
      }
    }
    if line == "POST /api/images/run", let gate = state.withLock({ $0.runGate }) { _ = try? await gate.value() }
    return try answer.get()
  }
}

@MainActor @Suite struct ImagesTests {
  private static func record(
    _ id: String, family: String? = nil, parent: String? = nil, kind: String = "create", at: Double = 1_000_000
  ) -> JSON {
    [
      "id": .string(id), "familyId": .string(family ?? id), "parentId": parent.map(JSON.string) ?? .null,
      "kind": .string(kind), "prompt": "words", "width": 1_024, "height": 1_024, "createdAt": .number(at),
      "sourceIds": [], "speed": "fast",
    ]
  }

  private static func job(
    _ id: String, parent: String? = nil, family: String? = nil, status: String = "drawing", step: Int = 1,
    prompt: String = "words"
  ) -> JSON {
    [
      "id": .string(id), "task": parent == nil ? "create" : "edit", "kind": parent == nil ? "create" : "edit",
      "status": .string(status), "prompt": .string(prompt), "speed": "fast", "width": 1_024, "height": 1_024,
      "sourceIds": .array(parent.map { [.string($0)] } ?? []), "parentId": parent.map(JSON.string) ?? .null,
      "familyId": family.map(JSON.string) ?? .null, "step": .number(Double(step)), "totalSteps": 4,
    ]
  }

  private static func state(images: [JSON] = [], ready: Bool = true) -> JSON {
    [
      "engineRunning": true, "supported": true,
      "models": ["create": ["ready": .bool(ready)], "edit": ["ready": .bool(ready)]],
      "images": .array(images), "jobs": [], "failures": [],
      "parts": [
        ["slug": "text", "sizeBytes": 100, "present": .bool(ready), "tasks": ["create", "edit"]],
        ["slug": "create", "sizeBytes": 50, "present": .bool(ready), "tasks": ["create"]],
        ["slug": "edit", "sizeBytes": 60, "present": .bool(ready), "tasks": ["edit"]],
      ],
    ]
  }

  /// A store that reads `host`, after the first event.
  private func open(_ host: ImagesHost, images: [JSON] = []) async throws -> (ImagesStore, Task<Void, Never>) {
    let store = ImagesStore()
    store.connect(host)
    let watch = Task { await store.watch() }
    try await eventually("the stream") { host.streams == 1 }
    host.say(images: images)
    return (store, watch)
  }

  private func send(_ text: String, in store: ImagesStore) async {
    store.draft.text = text
    await store.send()
  }

  private func follows(_ store: ImagesStore, _ jobs: [String]) async throws {
    try await eventually("the runs \(jobs)") { @MainActor in store.state?.jobs.map(\.id) == jobs }
  }

  @Test func anOldHostGetsNoStream() async throws {
    let host = ImagesHost(Self.state())
    host.refuse("GET /api/images/state", .refused(message: "No such route", code: "E_NOT_FOUND", reason: nil, status: 404))
    let store = ImagesStore()
    store.connect(host)
    let watch = Task { await store.watch() }
    try await eventually("the problem") { @MainActor in store.problem == .tooOld }
    #expect(host.streams == 0 && store.state == nil)
    watch.cancel()
  }

  @Test func aRunBecomesItsPictureOnThePage() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    await send("  A red mug ", in: store)
    #expect(host.calls("POST /api/images/run") == [
      ["prompt": "A red mug", "sources": [], "speed": "fine", "size": ["width": 1_024, "height": 1_024]]
    ])
    #expect(store.openId == "run1" && store.isHolding && store.draft.text.isEmpty)
    host.say(jobs: [Self.job("run1")])
    try await follows(store, ["run1"])
    store.draft.text = "half a tho"
    host.say(images: [Self.record("run1", family: "f")])
    try await follows(store, [])
    #expect(store.openRecord?.id == "run1" && store.openFamilyId == "f" && store.tileIds["f"] == "run1")
    #expect(store.draft.text == "half a tho" && store.task == .edit)
    watch.cancel()
  }

  @Test func aHeldChangeStartsOnTheFinishedPicture() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    await send("A mug", in: store)
    host.say(jobs: [Self.job("run1")])
    try await follows(store, ["run1"])
    await send("Make it blue", in: store)
    await send("Now a hat", in: store)
    #expect(store.held.map(\.text) == ["Make it blue", "Now a hat"] && host.calls("POST /api/images/run").count == 1)
    host.say(images: [Self.record("run1")])
    try await eventually("the change") { @MainActor in store.openId == "run2" }
    let body = try #require(host.calls("POST /api/images/run").last)
    #expect(body.prompt == "Make it blue" && body.sources == [["imageId": "run1"]] && body.size.isNull)
    #expect(store.held.map(\.jobId) == ["run2"])
    watch.cancel()
  }

  @Test func aPictureThatIsReadGoesWithTheWords() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    await send("A mug", in: store)
    host.say(jobs: [Self.job("run1")])
    try await follows(store, ["run1"])
    store.draft.text = "Put this on it"
    let read = store.draft.startRead()
    host.say(images: [Self.record("run1")])
    try await follows(store, [])
    await store.send()
    #expect(host.calls("POST /api/images/run").count == 1 && store.draft.text == "Put this on it")
    read.draft.pictures.append(.saved("x"))
    read.end()
    #expect(store.draft.pictures == [.saved("x")] && store.draft.reads.isEmpty)
    watch.cancel()
  }

  @Test func aFailureThatIsGoneLeavesThePage() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    let failure: JSON = ["id": "e", "job": Self.job("run9"), "code": "failed", "message": "no"]
    host.say(failures: [failure])
    try await eventually("the failure") { @MainActor in store.state?.failures.count == 1 }
    store.open("run9")
    store.draft.text = "A hat"
    host.say()
    try await eventually("the gallery") { @MainActor in store.openId == nil }
    #expect(!store.isHolding && store.draft.text == "A hat")
    watch.cancel()
  }

  @Test func whatWentAwayDuringABreakLeavesThePage() async throws {
    let failure: JSON = ["id": "e", "job": Self.job("run9"), "code": "failed", "message": "no"]
    var body = Self.state(images: [Self.record("a")]).object ?? [:]
    body["failures"] = [failure]
    for id in ["run9", "a"] {
      let host = ImagesHost(.object(body)), store = ImagesStore()
      store.connect(host)
      store.reload()
      try await eventually("the state") { @MainActor in store.state != nil }
      store.open(id)
      host.setState(Self.state())
      store.connect(host)
      store.reload()
      try await eventually("the gallery") { @MainActor in store.openId == nil }
      #expect(!store.isHolding)
    }
  }

  @Test func aDeleteTakesOnlyWhatThePersonSaw() async throws {
    let images = [Self.record("a"), Self.record("b", family: "a", at: 1_000_001)]
    let host = ImagesHost(Self.state(images: images))
    let (store, watch) = try await open(host, images: images)
    try await eventually("the pictures") { @MainActor in store.state?.images.count == 2 }
    let family = ImageFamily(id: "a", versions: try #require(store.state).versions("a"))
    try await store.delete(family)
    #expect(host.calls("DELETE /api/images/families/a").count == 1)
    host.say(images: images + [Self.record("c", family: "a", at: 1_000_002)])
    try await eventually("the new version") { @MainActor in store.state?.images.count == 3 }
    try await store.delete(family)
    #expect(host.calls("DELETE /api/images/families/a").count == 1 && host.calls("DELETE /api/images/c").isEmpty)
    #expect(host.calls("DELETE /api/images/a").count == 1 && host.calls("DELETE /api/images/b").count == 1)
    watch.cancel()
  }

  @Test func aChangeOnItsWayCannotBeRemoved() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    await send("A mug", in: store)
    host.say(jobs: [Self.job("run1")])
    try await follows(store, ["run1"])
    await send("Make it blue", in: store)
    let gate = Latch<Void>()
    host.hold(gate)
    host.say(images: [Self.record("run1")])
    try await eventually("the start") { @MainActor in store.held.first?.isStarting == true }
    store.dropHeld(store.held[0])
    #expect(store.held.count == 1)
    host.hold(nil)
    gate.set(.success(()))
    try await eventually("the change") { @MainActor in store.openId == "run2" && store.held.isEmpty }
    watch.cancel()
  }

  @Test func stopPutsTheWordsBack() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    await send("A mug", in: store)
    host.say(jobs: [Self.job("run1", step: 2, prompt: "A mug")])
    try await follows(store, ["run1"])
    await send("Make it blue", in: store)
    await store.stop(try #require(store.openJob))
    host.say()
    try await follows(store, [])
    #expect(store.openId == nil && store.held.isEmpty)
    #expect(store.draft.text == "A mug\nMake it blue")
    #expect(store.notice == .stopped(step: 2, hasWords: true))
    #expect(host.calls("POST /api/images/jobs/run1/cancel").count == 1)
    watch.cancel()
  }

  @Test func aStoppedChangeGoesBackToItsPicture() async throws {
    let images = [Self.record("a")]
    let host = ImagesHost(Self.state(images: images))
    let (store, watch) = try await open(host, images: images)
    store.open("a")
    await send("Make it blue", in: store)
    host.say(jobs: [Self.job("run1", parent: "a", family: "a", prompt: "Make it blue")])
    try await follows(store, ["run1"])
    await store.stop(try #require(store.openJob))
    host.say()
    try await follows(store, [])
    #expect(store.openId == "a" && store.draft.text == "Make it blue" && store.draft.pictures.isEmpty)
    watch.cancel()
  }

  @Test func wordsTypedDuringTheSendGoToTheNextBox() async throws {
    let images = [Self.record("a", family: "f")]
    let host = ImagesHost(Self.state(images: images)), gate = Latch<Void>()
    let (store, watch) = try await open(host, images: images)
    store.open("a")
    host.hold(gate)
    store.draft.text = "Make it blue"
    let sending = Task { await store.send() }
    try await eventually("the run") { host.calls("POST /api/images/run").count == 1 }
    store.draft.text = "Now a h"
    host.hold(nil)
    gate.set(.success(()))
    await sending.value
    #expect(store.openId == "run1" && store.draft.text == "Now a h")
    // The page knows the picture below before the first event of the run.
    #expect(store.openBase?.id == "a" && store.openFamilyId == "f")
    store.open("a")
    #expect(store.draft.isEmpty)
    store.draft.text = "Then a b"
    await store.vary(try #require(store.openRecord))
    #expect(store.openId == "run2" && store.draft.text == "Then a b")
    store.open("a")
    #expect(store.draft.isEmpty)
    watch.cancel()
  }

  @Test func aRunOutOfTheLineLosesItsWords() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    host.say(jobs: [Self.job("x"), Self.job("y", status: "waiting")])
    try await follows(store, ["x", "y"])
    await send("A mug", in: store)
    // It has to wait, so the gallery stays.
    #expect(store.openId == nil)
    await store.stop(try #require(store.state?.job("y")), keepsWords: false)
    host.say(jobs: [Self.job("x")])
    try await follows(store, ["x"])
    #expect(store.draft.text.isEmpty && store.notice == nil)
    watch.cancel()
  }

  @Test func aFailedChangeShowsItsPicture() async throws {
    let images = [Self.record("a")]
    let host = ImagesHost(Self.state(images: images))
    let (store, watch) = try await open(host, images: images)
    store.open("a")
    await send("Make it blue", in: store)
    let job = Self.job("run1", parent: "a", family: "a")
    host.say(jobs: [job])
    try await follows(store, ["run1"])
    host.say(failures: [["id": "e", "job": job, "code": "out_of_memory", "message": "no"]])
    try await follows(store, [])
    #expect(store.openId == "a" && store.state?.failures.first?.isOutOfMemory == true)
    watch.cancel()
  }

  @Test func aRetryThatIsStoppedGivesThePicturesBack() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    store.draft.pictures = [.saved("x")]
    await send("A hat on it", in: store)
    let job = Self.job("run1", prompt: "A hat on it"), failure: JSON = ["id": "e", "job": job, "code": "failed"]
    host.say(jobs: [job])
    try await follows(store, ["run1"])
    host.say(failures: [failure])
    try await follows(store, [])
    host.answerRetry("e", "run2")
    await store.retry(try #require(store.state?.failures.first))
    #expect(store.openId == "run2")
    host.say(jobs: [Self.job("run2", prompt: "A hat on it")])
    try await follows(store, ["run2"])
    await store.stop(try #require(store.openJob))
    host.say()
    try await follows(store, [])
    #expect(store.draft.text == "A hat on it" && store.draft.pictures == [.saved("x")])
    watch.cancel()
  }

  @Test func aRefusedRunPutsTheWordsBack() async throws {
    let host = ImagesHost(Self.state())
    let error = RemoteError.refused(message: "4 pictures already wait.", code: "E_CONFLICT", reason: nil, status: 409)
    host.refuse("POST /api/images/run", error)
    let (store, watch) = try await open(host)
    await send("A mug", in: store)
    #expect(store.draft.text == "A mug" && store.openId == nil && store.notice == .refused("4 pictures already wait."))
    watch.cancel()
  }

  @Test func aDeletedVersionShowsTheNewestOne() async throws {
    let first = Self.record("a"), second = Self.record("b", family: "a", parent: "a", at: 2_000_000)
    let host = ImagesHost(Self.state(images: [second, first]))
    let (store, watch) = try await open(host, images: [second, first])
    store.open("b")
    host.say(images: [first])
    try await eventually("the other version") { @MainActor in store.openId == "a" }
    host.say(images: [])
    try await eventually("the gallery") { @MainActor in store.openId == nil }
    watch.cancel()
  }

  @Test func theStreamEndsWithThePageAndTheLastRun() async throws {
    let host = ImagesHost(Self.state())
    let (store, watch) = try await open(host)
    host.say(jobs: [Self.job("x")])
    try await follows(store, ["x"])
    watch.cancel()
    await watch.value
    host.say(images: [Self.record("x")])
    try await follows(store, [])
    let again = Task { await store.watch() }
    try await eventually("the second stream") { host.streams == 2 }
    again.cancel()
  }

  @Test func wordsStayWhenThePersonChangesTheComputer() async throws {
    let host = ImagesHost(Self.state()), store = ImagesStore()
    store.connect(host)
    store.draft.text = "A mug"
    store.connect(ImagesHost(Self.state()))
    #expect(store.draft.text == "A mug")
  }

  @Test func downloadsGoOnAndPause() async throws {
    let host = ImagesHost(Self.state(ready: false))
    let (store, watch) = try await open(host)
    let state = try #require(store.state)
    #expect(state.needsSetup)
    let parts = state.parts(of: [.create, .edit])
    #expect(parts.map { $0.parts.map(\.slug) } == [["text", "create"], ["edit"]])
    let all = parts.flatMap(\.parts), downloads = store.downloads
    await downloads.start(downloads.progress(all).missing)
    #expect(host.calls("POST /api/downloads").map(\.slug) == ["text", "create", "edit"])
    host.setDownloads([
      ["id": "get-text", "slug": "text", "state": "running", "receivedBytes": 40],
      ["id": "get-create", "slug": "create", "state": "running", "receivedBytes": 0],
      ["id": "get-edit", "slug": "edit", "state": "running", "receivedBytes": 0],
    ])
    await downloads.refresh(all)
    #expect(downloads.progress(all).received == 40 && downloads.progress(all).total == 210 && downloads.isActive)
    await downloads.pause(all)
    #expect(downloads.isPaused && !downloads.isActive && downloads.progress(all).received == 40)
    #expect(host.calls("DELETE /api/downloads/get-edit").count == 1)
    host.setDownloads([["id": "get-text", "slug": "text", "state": "cancelled", "receivedBytes": 40]])
    await downloads.refresh(all)
    #expect(downloads.isPaused && downloads.problem == nil)
    #expect(host.calls("DELETE /api/downloads/get-text").count == 2)
    watch.cancel()
  }

  @Test func galleryHasDaysAndRows() throws {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = .gmt
    let now = Date(timeIntervalSince1970: 1_000_000_000), hour = 3_600_000.0, time = 1_000_000_000_000.0
    var state = ImagesState(
      Self.state(images: [
        Self.record("a", at: time - hour), Self.record("a2", family: "a", parent: "a", kind: "edit", at: time - 10),
        Self.record("given", kind: "import", at: time), Self.record("old", at: time - 30 * hour),
      ]))
    state.jobs = [Self.job("new"), Self.job("edit", parent: "a", family: "a")].compactMap(ImageJob.init)
    let days = ImageDay.make(state, tileIds: ["a": "run"], now: now, calendar: calendar)
    #expect(days.map { $0.tiles.map(\.id) } == [["new", "run"], ["old"]])
    #expect(days[0].tiles[1].job?.id == "edit")
    let tiles = (0..<5).map { _ in days[1].tiles[0] }
    let rows = ImageRow.make(tiles, width: 361, gap: 8)
    #expect(rows.map(\.tiles.count) == [2, 2, 1] && rows.allSatisfy { abs($0.height - 176.5) < 0.1 })
  }

  @Test func sameEstimateAsTheDesktop() throws {
    let timing = try #require(ImageTiming(["fixedMs": 1_000, "msPerMegapixelStep": 1_000]))
    #expect(timing.rewriteMs == nil)
    #expect(timing.estimate(.create, .fast, size: ImageSize(1_000, 1_000), sources: 0) == 21_000)
    #expect(timing.estimate(.edit, .fine, size: ImageSize(1_000, 1_000), sources: 2) == 61_000)

    let withRewrite = try #require(
      ImageTiming(["fixedMs": 1_000, "msPerMegapixelStep": 1_000, "rewriteMs": 8_500]))
    #expect(withRewrite.rewriteMs == 8_500)
  }

  @Test func estimateMsIncludesRewriteMsOnlyWhenRewriting() async throws {
    let body: JSON = [
      "engineRunning": true, "supported": true,
      "models": [
        "create": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": true],
        "edit": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": false],
      ],
      "timings": [
        "create": [
          "fast": ["fixedMs": 1_000, "msPerMegapixelStep": 1_000],
          "fine": ["fixedMs": 1_000, "msPerMegapixelStep": 1_000, "rewriteMs": 8_500],
        ],
        "edit": [
          "fine": ["fixedMs": 1_000, "msPerMegapixelStep": 1_000, "rewriteMs": 9_000],
        ],
      ],
      "images": [Self.record("pic-1")], "jobs": [], "failures": [], "parts": [],
    ]
    let host = ImagesHost(body), store = ImagesStore()
    store.connect(host)
    store.reload()
    try await eventually("the state") { @MainActor in store.state != nil }

    let createTiming = try #require(store.state?.timing(.create, .fine))
    let expectedDraw = createTiming.estimate(.create, .fine, size: ImageSize(1_024, 1_024), sources: 0)
    #expect(store.isRewritingPrompt == true)
    #expect(store.estimateMs == expectedDraw + 8_500)

    // Turning off prompt rewriting omits rewriteMs from estimateMs.
    store.choices.rewritePrompt = false
    #expect(store.isRewritingPrompt == false)
    #expect(store.estimateMs == expectedDraw)

    // When rewriteMs is absent on a timing row, rewriting adds 0.
    store.choices.rewritePrompt = true
    store.choices.speed = .fast
    let fastTiming = try #require(store.state?.timing(.create, .fast))
    #expect(store.estimateMs == fastTiming.estimate(.create, .fast, size: ImageSize(1_024, 1_024), sources: 0))

    // When the active task has no prompt rewriter ready (edit here), rewriteMs is not added.
    store.choices.speed = .fine
    store.open("pic-1")
    let editTiming = try #require(store.state?.timing(.edit, .fine))
    #expect(store.task == .edit && store.isRewritingPrompt == false)
    #expect(store.estimateMs == editTiming.estimate(.edit, .fine, size: nil, sources: 1))
  }

  @Test func qwenImage21CarriesNonCommercialLicense() throws {
    let license = try #require(ImageModelLicense.forModel("Qwen-Image-2.1"))
    #expect(license.tag == "Non-commercial")
    #expect(license.title == "Qwen Research License")
    #expect(license.url?.absoluteString == "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE")
    #expect(ImageModelLicense.forModel("Qwen-Image-2512") == nil)
    #expect(ImageModelLicense.forModel("") == nil)

    let unified = ImagesState([
      "engineRunning": true, "supported": true,
      "models": [
        "create": ["name": "Qwen-Image-2.1", "ready": false],
        "edit": ["name": "Qwen-Image-2.1", "ready": false],
      ],
      "images": [], "jobs": [], "failures": [], "parts": [],
    ])
    #expect(unified.licenses == [license])

    let qwenRecord = try #require(
      ImageRecord([
        "id": "r1", "familyId": "r1", "kind": "create", "prompt": "a boat", "width": 1_024, "height": 1_024,
        "model": "Qwen-Image-2.1", "createdAt": 1_000_000, "sourceIds": [],
      ]))
    let legacyRecord = try #require(
      ImageRecord([
        "id": "r2", "familyId": "r2", "kind": "create", "prompt": "a boat", "width": 1_024, "height": 1_024,
        "model": "Qwen-Image-2512", "createdAt": 1_000_000, "sourceIds": [],
      ]))
    #expect(qwenRecord.license == license)
    #expect(legacyRecord.license == nil)
  }

  @Test func defaultSpeedIsFineAndDecodesPromptRewritingFields() throws {
    let choices = ImageChoices()
    #expect(choices.speed == .fine)
    #expect(choices.rewritePrompt == true)
    #expect(choices.shape == nil)
    #expect(choices.editShape == .same)

    let fallbackJob = try #require(
      ImageJob([
        "id": "j1", "task": "create", "kind": "create", "status": "rewriting", "prompt": "a cat",
        "width": 1_024, "height": 1_024, "sourceIds": [],
      ]))
    #expect(fallbackJob.speed == .fine)
    #expect(fallbackJob.status == .rewriting)
    #expect(fallbackJob.autoSize == false)
    #expect(fallbackJob.rewrittenPrompt == nil)

    let autoJob = try #require(
      ImageJob([
        "id": "j2", "task": "create", "kind": "create", "status": "drawing", "prompt": "a cat",
        "rewrittenPrompt": "A ginger cat curled up on a warm wooden sill",
        "width": 1_024, "height": 1_024, "autoSize": true, "sourceIds": [],
      ]))
    #expect(autoJob.autoSize == true)
    #expect(autoJob.rewrittenPrompt == "A ginger cat curled up on a warm wooden sill")

    let withRewrite = try #require(
      ImageRecord([
        "id": "r1", "familyId": "r1", "kind": "create", "prompt": "a cat",
        "rewrittenPrompt": "A cozy tabby cat sitting on a sunlit windowsill",
        "width": 1_024, "height": 1_024, "createdAt": 1_000_000, "sourceIds": [],
      ]))
    #expect(withRewrite.rewrittenPrompt == "A cozy tabby cat sitting on a sunlit windowsill")

    let withoutRewrite = try #require(
      ImageRecord([
        "id": "r2", "familyId": "r2", "kind": "create", "prompt": "a cat",
        "width": 1_024, "height": 1_024, "createdAt": 1_000_000, "sourceIds": [],
      ]))
    #expect(withoutRewrite.rewrittenPrompt == nil)

    let state = ImagesState([
      "engineRunning": true, "supported": true,
      "models": [
        "create": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": true],
        "edit": ["name": "Qwen-Image-2.1", "ready": true],
      ],
      "images": [], "jobs": [], "failures": [],
      "parts": [
        ["slug": "core", "label": "Qwen-Image-2.1", "sizeBytes": 100, "present": true, "tasks": ["create", "edit"]],
        [
          "slug": "pe-t2i", "label": "Prompt rewriter (Create)", "sizeBytes": 80, "present": true,
          "folder": "pe-t2i", "optional": true, "tasks": ["create"],
        ],
        [
          "slug": "pe-i2i", "label": "Prompt rewriter (Edit)", "sizeBytes": 90, "present": false,
          "optional": true, "tasks": ["edit"],
        ],
      ],
    ])
    #expect(state.create.promptRewriterReady == true)
    #expect(state.edit.promptRewriterReady == false)
    #expect(state.requiredParts.map(\.slug) == ["core"])
    #expect(state.optionalParts.map(\.slug) == ["pe-t2i", "pe-i2i"])
    #expect(state.requiredParts[0].optional == false)
    #expect(state.optionalParts[0].optional == true && state.optionalParts[0].folder == "pe-t2i")
    #expect(state.optionalParts[1].optional == true && state.optionalParts[1].folder == nil)
    #expect(state.parts(of: [.create, .edit]).flatMap(\.parts).map(\.slug) == ["core"])
  }

  @Test func choicesBodyHandlesRewritePromptAndAutoShape() {
    var choices = ImageChoices()
    // Default Create shape is Auto (nil): when PE is not installed, omit rewritePrompt (best-effort)
    // and fall back from Auto to square.
    #expect(choices.shape == nil)
    #expect(choices.editShape == .same)
    #expect(
      choices.body("A fox", sources: [], promptRewriterReady: false) == [
        "prompt": "A fox", "sources": [], "speed": "fine", "size": ["width": 1_024, "height": 1_024],
      ])

    // When PE is installed and default ON, default Create Auto omits size and rewritePrompt (best-effort)
    // and sends autoSize + targetResolution.
    #expect(choices.isAutoShape(.create, promptRewriterReady: true))
    #expect(
      choices.body("A fox", sources: [], promptRewriterReady: true) == [
        "prompt": "A fox", "sources": [], "speed": "fine",
        "autoSize": true, "targetResolution": 1_024,
      ])

    choices.isLarge = true
    #expect(
      choices.body("A fox", sources: [], promptRewriterReady: true) == [
        "prompt": "A fox", "sources": [], "speed": "fine",
        "autoSize": true, "targetResolution": 2_048,
      ])

    // Explicit shape sends size instead of autoSize/targetResolution and omits rewritePrompt (best-effort).
    choices.shape = ImageShape.all[1]  // 16:9
    #expect(
      choices.body("A fox", sources: [], promptRewriterReady: true) == [
        "prompt": "A fox", "sources": [], "speed": "fine", "size": ["width": 2_752, "height": 1_536],
      ])

    // Edit "Same shape" (.same) omits size, autoSize, and rewritePrompt (best-effort).
    #expect(!choices.isAutoShape(.edit, promptRewriterReady: true))
    #expect(
      choices.body("Add snow", sources: [.saved("pic-1")], promptRewriterReady: true) == [
        "prompt": "Add snow", "sources": [["imageId": "pic-1"]], "speed": "fine",
      ])

    // Edit "Auto" (.auto) sends autoSize + targetResolution when PE is active, and falls back to Same shape when absent.
    choices.editShape = .auto
    #expect(choices.isAutoShape(.edit, promptRewriterReady: true))
    #expect(
      choices.body("Make it cinematic wide", sources: [.saved("pic-1")], promptRewriterReady: true) == [
        "prompt": "Make it cinematic wide", "sources": [["imageId": "pic-1"]], "speed": "fine",
        "autoSize": true, "targetResolution": 2_048,
      ])
    #expect(!choices.isAutoShape(.edit, promptRewriterReady: false))
    #expect(
      choices.body("Make it cinematic wide", sources: [.saved("pic-1")], promptRewriterReady: false) == [
        "prompt": "Make it cinematic wide", "sources": [["imageId": "pic-1"]], "speed": "fine",
      ])

    // Edit explicit shape (.fixed) sends explicit size.
    choices.editShape = .fixed(ImageShape.all[1])
    #expect(
      choices.body("Crop wide", sources: [.saved("pic-1")], promptRewriterReady: true) == [
        "prompt": "Crop wide", "sources": [["imageId": "pic-1"]], "speed": "fine",
        "size": ["width": 2_752, "height": 1_536],
      ])

    // Disabling rewritePrompt ALWAYS sends rewritePrompt: false (both when promptRewriterReady is true and false)
    // and falls back from Auto to explicit square (Create) or Same shape (Edit).
    choices.shape = nil
    choices.editShape = .auto
    choices.isLarge = false
    choices.rewritePrompt = false
    #expect(
      choices.body("A fox", sources: [], promptRewriterReady: true) == [
        "prompt": "A fox", "sources": [], "speed": "fine", "size": ["width": 1_024, "height": 1_024],
        "rewritePrompt": false,
      ])
    #expect(
      choices.body("A fox", sources: [], promptRewriterReady: false) == [
        "prompt": "A fox", "sources": [], "speed": "fine", "size": ["width": 1_024, "height": 1_024],
        "rewritePrompt": false,
      ])
    #expect(
      choices.body("Add snow", sources: [.saved("pic-1")], promptRewriterReady: true) == [
        "prompt": "Add snow", "sources": [["imageId": "pic-1"]], "speed": "fine",
        "rewritePrompt": false,
      ])
    #expect(
      choices.body("Add snow", sources: [.saved("pic-1")], promptRewriterReady: false) == [
        "prompt": "Add snow", "sources": [["imageId": "pic-1"]], "speed": "fine",
        "rewritePrompt": false,
      ])
  }

  @Test func storeSendsRewritePromptTracksRewritingAndDeletesOptionalPart() async throws {
    let body: JSON = [
      "engineRunning": true, "supported": true,
      "models": [
        "create": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": true],
        "edit": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": false],
      ],
      "images": [], "jobs": [], "failures": [],
      "parts": [
        ["slug": "core", "sizeBytes": 100, "present": true, "tasks": ["create", "edit"]],
        [
          "slug": "pe-t2i", "label": "Prompt rewriter (Create)", "sizeBytes": 80, "present": true,
          "folder": "pe-t2i", "optional": true, "tasks": ["create"],
        ],
      ],
    ]
    let host = ImagesHost(body)
    let (store, watch) = try await open(host)
    #expect(store.isPromptRewriterReady == true && store.isRewritingPrompt == true)
    // Default Create shape is already Auto (nil), so no manual override is required.
    await send("A lantern in snow", in: store)
    #expect(host.calls("POST /api/images/run") == [
      [
        "prompt": "A lantern in snow", "sources": [], "speed": "fine",
        "autoSize": true, "targetResolution": 1_024,
      ]
    ])
    host.say(jobs: [Self.job("run1", status: "rewriting", step: 0, prompt: "A lantern in snow")])
    try await follows(store, ["run1"])
    let rewritingJob = try #require(store.openJob)
    #expect(rewritingJob.status == .rewriting)
    #expect(rewritingJob.rewrittenPrompt == nil)
    #expect(store.progress(rewritingJob, now: .now.addingTimeInterval(10)) > 0)

    var drawingJob = Self.job("run1", status: "drawing", step: 1, prompt: "A lantern in snow").object ?? [:]
    drawingJob["rewrittenPrompt"] = "A warm paper lantern glowing softly in deep winter snow"
    host.say(jobs: [.object(drawingJob)])
    try await eventually("live rewritten prompt") { @MainActor in
      store.openJob?.rewrittenPrompt == "A warm paper lantern glowing softly in deep winter snow"
    }

    let optionalPart = try #require(store.state?.optionalParts.first)
    #expect(store.state?.canDeletePart(optionalPart) == true)
    try await store.deletePart(optionalPart)
    #expect(host.calls("POST /api/images/delete-folders") == [["folders": ["pe-t2i"]]])
    #expect(host.calls("POST /api/images/unload").isEmpty)
    #expect(host.calls("DELETE /api/models/pe-t2i").isEmpty)
    watch.cancel()
  }

  @Test func deletePartUsesAtomicDeleteFoldersEndpoint() async throws {
    let body: JSON = [
      "engineRunning": true, "supported": true,
      "models": [
        "create": ["name": "Qwen-Image-2.1", "ready": true, "loaded": true, "promptRewriterReady": true],
        "edit": ["name": "Qwen-Image-2.1", "ready": true, "loaded": false, "promptRewriterReady": false],
      ],
      "images": [], "jobs": [], "failures": [],
      "parts": [
        ["slug": "core", "sizeBytes": 100, "present": true, "tasks": ["create", "edit"]],
        [
          "slug": "pe-t2i", "label": "Prompt rewriter (Create)", "sizeBytes": 80, "present": true,
          "folder": "pe-t2i", "optional": true, "tasks": ["create"],
        ],
      ],
    ]
    let host = ImagesHost(body), store = ImagesStore()
    store.connect(host)
    store.reload()
    try await eventually("the state") { @MainActor in store.state != nil }
    let optionalPart = try #require(store.state?.optionalParts.first)
    try await store.deletePart(optionalPart)
    #expect(host.calls("POST /api/images/delete-folders") == [["folders": ["pe-t2i"]]])
    #expect(host.calls("POST /api/images/unload").isEmpty)
    #expect(host.calls("DELETE /api/models/pe-t2i").isEmpty)
  }

  @Test func rewritingAndLoadingTrackSeparateClocks() throws {
    let store = ImagesStore()
    let t0 = Date(timeIntervalSince1970: 1_000)
    let rewriting = try #require(ImageJob(Self.job("run1", status: "rewriting", step: 0)))
    let loading = try #require(ImageJob(Self.job("run1", status: "loading", step: 0)))
    let drawing = try #require(ImageJob(Self.job("run1", status: "drawing", step: 1)))

    store.tick([rewriting], now: t0)
    #expect(store.phaseElapsed(rewriting, now: t0) == 0)
    #expect(store.progress(rewriting, now: t0) == 0)

    let t30 = t0.addingTimeInterval(30)
    #expect(store.phaseElapsed(rewriting, now: t30) == 30)
    let expectedRewriteProgress = 1 - exp(-30.0 / 22.0)
    #expect(abs(store.progress(rewriting, now: t30) - expectedRewriteProgress) < 0.0001)

    // Transitioning .rewriting -> .loading must start the loading clock fresh at 0.
    store.tick([loading], now: t30)
    #expect(store.phaseElapsed(loading, now: t30) == 0)
    #expect(store.progress(loading, now: t30) == 0)

    let t42 = t30.addingTimeInterval(12)
    #expect(store.phaseElapsed(loading, now: t42) == 12)
    let expectedLoadProgress = 1 - exp(-12.0 / 24.0)
    #expect(abs(store.progress(loading, now: t42) - expectedLoadProgress) < 0.0001)

    // Transitioning .loading -> .drawing clears phaseElapsed and uses step progress.
    store.tick([drawing], now: t42)
    #expect(store.phaseElapsed(drawing, now: t42) == nil)
    #expect(store.progress(drawing, now: t42) > 0)
  }

  @Test func refusesDeletingOptionalPartSharingFolderWithRequiredPart() async throws {
    let body: JSON = [
      "engineRunning": true, "supported": true,
      "models": [
        "create": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": true],
        "edit": ["name": "Qwen-Image-2.1", "ready": true, "promptRewriterReady": false],
      ],
      "images": [], "jobs": [], "failures": [],
      "parts": [
        [
          "slug": "qwen-image-2.1-gguf", "label": "Qwen-Image-2.1", "sizeBytes": 100, "present": true,
          "folder": "shared-qwen", "optional": false, "tasks": ["create", "edit"],
        ],
        [
          "slug": "pe-t2i", "label": "Prompt rewriter (Create)", "sizeBytes": 80, "present": true,
          "folder": "shared-qwen", "optional": true, "tasks": ["create"],
        ],
      ],
    ]
    let host = ImagesHost(body), store = ImagesStore()
    store.connect(host)
    store.reload()
    try await eventually("the state") { @MainActor in store.state != nil }
    let state = try #require(store.state)
    let rewriter = try #require(state.optionalParts.first)
    #expect(state.canDeletePart(rewriter) == false)
    let callsBefore = host.totalCalls
    try await store.deletePart(rewriter)
    #expect(host.calls("POST /api/images/delete-folders").isEmpty)
    #expect(host.calls("DELETE /api/models/shared-qwen").isEmpty)
    #expect(host.totalCalls == callsBefore)
  }

  @Test func theDemoDrawsAndChangesAPicture() async throws {
    let session = HostSession(host: .demo, channel: DemoChannel(picture: Data(), pace: 0), isDemo: true)
    let store = session.images
    let watch = Task { await store.watch() }
    try await eventually("the gallery") { @MainActor in store.state?.images.count == 5 }
    #expect(await store.picture("demo-picture-0").map { $0.count > 5_000 } == true)
    await send("Hills", in: store)
    try await eventually("the picture") { @MainActor in store.openRecord?.prompt == "Hills" }
    await store.vary(try #require(store.openRecord))
    try await eventually("the variation") { @MainActor in store.openRecord?.kind == .variation }
    #expect(store.state?.versions(try #require(store.openFamilyId)).count == 2)
    let family = try #require(store.openFamilyId)
    try await store.delete(ImageFamily(id: family, versions: try #require(store.state).versions(family)))
    try await eventually("the gallery again") { @MainActor in store.openId == nil && store.state?.images.count == 5 }
    watch.cancel()
  }
}
