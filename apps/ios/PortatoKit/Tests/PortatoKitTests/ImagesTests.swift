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
      ["prompt": "A red mug", "sources": [], "speed": "fast", "size": ["width": 1_024, "height": 1_024]]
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
    #expect(timing.estimate(.create, .fast, size: ImageSize(1_000, 1_000), sources: 0) == 21_000)
    #expect(timing.estimate(.edit, .fine, size: ImageSize(1_000, 1_000), sources: 2) == 61_000)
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
