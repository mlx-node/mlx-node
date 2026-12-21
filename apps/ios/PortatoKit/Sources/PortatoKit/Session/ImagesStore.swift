import Foundation
import Observation

/// The pictures of one host, its runs, and the boxes of the person. It outlives the session, so that a change of
/// computer loses no draft. The rules are those of the desktop's `lib/images/store.ts` and `pages/images/draft.ts`.
@MainActor @Observable
public final class ImagesStore {
  public enum Problem: Sendable, Equatable {
    /// The host is older than the Images page.
    case tooOld
    case failed(String)
  }

  /// One line above the box.
  public enum Notice: Sendable, Equatable {
    case stopped(step: Int, hasWords: Bool)
    case refused(String)
  }

  /// One draws and four wait.
  public nonisolated static let maxJobs = 5

  /// Nil until the first answer; kept while the link is down.
  public private(set) var state: ImagesState?
  public private(set) var problem: Problem?
  public private(set) var notice: Notice?
  public var choices = ImageChoices()
  public private(set) var held: [HeldChange] = []
  /// The picture on the page, by its id. A run has the id of its picture. Nil shows the gallery.
  public private(set) var openId: String?
  /// The tile of a family that a run began is the tile of that run.
  public private(set) var tileIds: [String: String] = [:]
  public let downloads = ImageDownloads()

  @ObservationIgnored private var boxes: [String: ImageDraft] = [:]
  private static let newBox = "new"

  private struct Sent {
    var words: ImageDraft.Sent
    var openId: String?
  }
  @ObservationIgnored private var sent: [String: Sent] = [:]
  /// The picture that was on the page when a run of this device began.
  @ObservationIgnored private var origins: [String: String] = [:]
  /// The runs that the person stops here, and whether their words come back.
  @ObservationIgnored private var stopping: [String: Bool] = [:]
  /// The failed runs that the person starts again here.
  @ObservationIgnored private var retrying: Set<String> = []
  /// The runs of the last event. The next one tells how those that are gone have ended.
  @ObservationIgnored private var followed: [ImageJob] = []
  @ObservationIgnored private var clocks: [String: Clock] = [:]

  @ObservationIgnored private var channel: (any HostChannel)?
  @ObservationIgnored private var reader: Task<Void, Never>?
  @ObservationIgnored private var watchers = 0
  @ObservationIgnored private var hasEvents = false
  @ObservationIgnored private var isLoading = false
  @ObservationIgnored private var isStale = false
  /// What `isLoaded` of the models depends on. It does not come with the events.
  @ObservationIgnored private var line = ""
  @ObservationIgnored private let files = NSCache<NSString, NSData>()
  @ObservationIgnored private var reads: [String: Task<Data?, Never>] = [:]

  public init() { files.totalCostLimit = 64 * 1024 * 1024 }

  // MARK: The host

  /// Takes the channel of a new session to the same host.
  func connect(_ channel: any HostChannel) {
    reader?.cancel()
    reader = nil
    (hasEvents, isLoading, isStale) = (false, false, false)
    reads = [:]
    self.channel = channel
    downloads.connect(channel) { [weak self] in self?.reload() }
  }

  /// Reads the host until the calling task ends, and then as long as a run or a held change needs it.
  public func watch() async {
    watchers += 1
    defer {
      watchers -= 1
      rest()
    }
    reload()
    while !Task.isCancelled {
      await downloads.refresh(state?.parts ?? [])
      // The engine's state does not come with the events.
      if state?.isEngineRunning == false { reload() }
      try? await Task.sleep(for: downloads.isActive ? .seconds(1.2) : .seconds(3))
    }
  }

  private var isInUse: Bool { watchers > 0 || !held.isEmpty || !(state?.jobs.isEmpty ?? true) }

  private func rest() {
    guard !isInUse else { return }
    reader?.cancel()
    reader = nil
    hasEvents = false
  }

  /// Asks for the whole state again: after a new link, and when the engine starts or stops.
  func refresh() { if isInUse { reload() } }

  public func reload() {
    guard !isLoading else { return isStale = true }
    guard let channel else { return }
    isLoading = true
    Task {
      repeat {
        isStale = false
        let answer = await Self.ask(channel)
        guard self.channel === channel else { return }
        take(answer)
      } while isStale
      isLoading = false
    }
  }

  private static func ask(_ channel: any HostChannel) async -> Result<JSON, RemoteError> {
    do throws(RemoteError) {
      return .success(try await channel.call("GET", "/api/images/state", nil))
    } catch {
      return .failure(error)
    }
  }

  private func take(_ answer: Result<JSON, RemoteError>) {
    switch answer {
    case .success(let json):
      var next = ImagesState(json)
      if hasEvents, let state {
        (next.jobs, next.failures, next.images, next.timings) =
          (state.jobs, state.failures, state.images, state.timings)
      }
      let before = state
      if next != before { state = next }
      problem = nil
      if let before { leaveGone(before, next) }
      // A host without Images ends the link when it gets an unknown message, so the stream waits for this answer.
      follow()
    case .failure(.refused(_, _, _, 404)): problem = .tooOld
    case .failure(.disconnected): break
    case .failure(let error): problem = .failed(error.message)
    }
  }

  private func follow() {
    guard reader == nil, isInUse, let channel else { return }
    reader = Task { [weak self] in
      for await event in await channel.stream(.images) {
        guard !Task.isCancelled else { return }
        self?.receive(event)
      }
    }
  }

  private func receive(_ event: JSON) {
    guard var next = state else { return }
    let before = next
    next.jobs = event.jobs.array.compactMap(ImageJob.init)
    next.failures = event.failures.array.compactMap(ImageFailure.init)
    if !event.images.isNull { next.images = ImagesState.images(event.images) }
    if !event.timings.isNull { next.timings = ImagesState.timings(event.timings) }
    hasEvents = true
    tick(next.jobs)
    state = next
    let ended = followed.filter { next.job($0.id) == nil }
    followed = next.jobs
    for job in ended { settle(job, next) }
    leaveGone(before, next)
    let first = next.jobs.first
    let line = first.map {
      "\($0.task) \($0.status == .waiting || $0.status == .rewriting || $0.status == .loading)"
    } ?? ""
    if line != self.line { reload() }
    self.line = line
    rest()
  }

  // MARK: The end of a run

  /// The event that ends a run brings its failure or its picture. With neither, somebody stopped it.
  private func settle(_ job: ImageJob, _ state: ImagesState) {
    clocks[job.id] = nil
    origins[job.id] = nil
    let sent = sent.removeValue(forKey: job.id), asked = stopping.removeValue(forKey: job.id)
    let typed = boxes.removeValue(forKey: Self.runBox(job.id))?.take()
    let waiting = held.filter { $0.jobId == job.id }
    if let record = state.image(job.id) {
      if state.versions(record.familyId).allSatisfy({ $0.kind == .given || $0.id == record.id }) {
        tileIds[record.familyId] = job.id
      }
      if let typed { box(record.familyId).giveBack(typed) }
      startHeld(waiting, on: record)
      return
    }
    held.removeAll { $0.jobId == job.id }
    let parent = isDrawn(job.familyId, state) ? state.image(job.parentId) : nil
    let box = box(parent?.familyId ?? Self.newBox)
    if let typed { box.giveBack(typed) }
    for change in waiting.reversed() { box.giveBack(.init(text: change.text, pictures: change.pictures)) }
    if state.failures.contains(where: { $0.job.id == job.id }) {
      // "Try again" can be stopped too.
      self.sent[job.id] = sent
      if openId == job.id, let parent { openId = parent.id }
      return
    }
    // A run of this device that ended somewhere else, for example with the app on the computer.
    let isLost = asked == nil && sent != nil
    let hasWords = (asked == true || isLost) && job.kind != .variation
    if hasWords {
      let open = parent?.id
      // Out of its own box, the picture that was open is one of the pictures.
      let sources = sent.map { ($0.openId.map { [.saved($0)] } ?? []) + $0.words.pictures }
        // The host drops a given picture that nothing uses.
        ?? job.sourceIds.filter { state.image($0).map { $0.kind != .given } ?? false }.map(DraftPicture.saved)
      box.giveBack(.init(text: job.prompt, pictures: sources.filter { $0.id != open }))
    }
    if asked == true || isLost || !waiting.isEmpty {
      notice = .stopped(step: job.step, hasWords: hasWords || !waiting.isEmpty)
    }
    if openId == job.id { openId = parent?.id }
  }

  /// Leaves a picture that is deleted, and a failure that another device dismissed or started again.
  private func leaveGone(_ before: ImagesState, _ next: ImagesState) {
    if let gone = before.image(openId), next.image(openId) == nil, next.job(openId) == nil {
      openId = next.versions(gone.familyId).last?.id
    }
    for failure in before.failures where !retrying.contains(failure.job.id) && !next.failures.contains(failure) {
      sent[failure.job.id] = nil
      leave(failure)
    }
  }

  /// Goes back to the gallery when the failure on the page is gone.
  private func leave(_ failure: ImageFailure) {
    if openRunId == failure.job.id, openJob == nil { openId = nil }
  }

  private func isDrawn(_ familyId: String?, _ state: ImagesState) -> Bool {
    state.images.contains { $0.familyId == familyId && $0.kind != .given }
  }

  /// Starts the first change that waited for `record`. The others wait for its picture.
  private func startHeld(_ waiting: [HeldChange], on record: ImageRecord) {
    guard let first = waiting.first else { return }
    let words = ImageDraft.Sent(text: first.text, pictures: first.pictures)
    for index in held.indices where held[index].id == first.id { held[index].isStarting = true }
    Task {
      do throws(RemoteError) {
        let rewriterReady = state?.model(.edit).promptRewriterReady ?? false
        let next = try await run(
          first.choices.body(
            first.text, sources: [.saved(record.id)] + first.pictures, promptRewriterReady: rewriterReady))
        sent[next] = Sent(words: words, openId: record.id)
        held.removeAll { $0.id == first.id }
        for index in held.indices where held[index].jobId == record.id { held[index].jobId = next }
        show(next, from: record.id)
      } catch {
        for change in waiting.reversed() where held.contains(where: { $0.id == change.id }) {
          box(record.familyId).giveBack(.init(text: change.text, pictures: change.pictures))
        }
        held.removeAll { $0.jobId == record.id }
        notice = .refused(Self.sentence(error))
        rest()
      }
    }
  }

  // MARK: The page

  public func open(_ id: String?) {
    guard openId != id else { return }
    openId = id
    notice = nil
  }

  public var openRecord: ImageRecord? { state?.image(openId) }
  public var openJob: ImageJob? { state?.job(openId) }
  public var openFailure: ImageFailure? { openId.flatMap { id in state?.failures.first { $0.job.id == id } } }
  /// The run on the page. The host took it, and it can be here before its first event.
  private var openRunId: String? { openRecord == nil && openFailure == nil ? openId : nil }
  public var openFamilyId: String? { openRecord?.familyId ?? openJob?.familyId ?? openBase?.familyId }
  /// The picture that the run on the page changes.
  public var openBase: ImageRecord? { state?.image(openJob?.parentId ?? openId.flatMap { origins[$0] }) }
  /// The runs of the open picture's family.
  public var familyJobs: [ImageJob] {
    state?.jobs.filter { $0.id == openId || ($0.familyId != nil && $0.familyId == openFamilyId) } ?? []
  }

  public func dismissNotice() { notice = nil }

  // MARK: The box

  private static func runBox(_ jobId: String) -> String { "run:" + jobId }

  private func box(_ key: String) -> ImageDraft {
    if let box = boxes[key] { return box }
    let box = ImageDraft()
    boxes[key] = box
    return box
  }

  private var boxKey: String {
    openRecord?.familyId ?? openRunId.map(Self.runBox) ?? Self.newBox
  }

  /// The box under what the page shows.
  public var draft: ImageDraft { box(boxKey) }

  /// What Send does now.
  public var task: ImageTask { openRecord != nil || isHolding || !draft.pictures.isEmpty ? .edit : .create }
  /// Send holds the words for the picture that is drawn.
  public var isHolding: Bool { openRunId != nil }
  public var isLineFull: Bool { (state?.jobs.count ?? 0) >= Self.maxJobs }
  /// Whether the optional prompt rewriter for the active task is installed on the host.
  public var isPromptRewriterReady: Bool { state?.model(task).promptRewriterReady ?? false }
  /// Whether prompt rewriting is active for the next run of the box.
  public var isRewritingPrompt: Bool { choices.isRewriting(promptRewriterReady: isPromptRewriterReady) }

  /// Milliseconds that the run of the box takes, without the load of the model; nil with none to go by.
  public var estimateMs: Double? {
    guard let timing = state?.timing(task, choices.speed) else { return nil }
    let sources = draft.pictures.count + (openRecord == nil && !isHolding ? 0 : 1)
    let size =
      choices.isAutoShape(task, promptRewriterReady: isPromptRewriterReady)
      ? ImageShape.square.size(isLarge: choices.isLarge)
      : choices.size(task, promptRewriterReady: isPromptRewriterReady)
    let drawMs = timing.estimate(task, choices.speed, size: size, sources: sources)
    return drawMs + (isRewritingPrompt ? (timing.rewriteMs ?? 0) : 0)
  }

  /// Sends the box. Its words leave at once, and they come back when the host refuses.
  public func send() async {
    let draft = draft, openId = openId
    guard draft.hasText, !draft.isSending, draft.reads.isEmpty else { return }
    notice = nil
    if let openRunId {
      let words = draft.take()
      held.append(HeldChange(jobId: openRunId, text: words.text, pictures: words.pictures, choices: choices))
      return
    }
    let open = openRecord?.id
    let words = draft.take()
    let sources = (open.map { [.saved($0)] } ?? []) + words.pictures
    let rewriterReady = state?.model(sources.isEmpty ? .create : .edit).promptRewriterReady ?? false
    draft.isSending = true
    defer { draft.isSending = false }
    do throws(RemoteError) {
      let id = try await run(choices.body(words.text, sources: sources, promptRewriterReady: rewriterReady))
      sent[id] = Sent(words: words, openId: open)
      show(id, from: openId)
    } catch {
      draft.giveBack(words)
      notice = .refused(Self.sentence(error))
    }
  }

  public func dropHeld(_ change: HeldChange) { held.removeAll { $0.id == change.id && !$0.isStarting } }

  /// Draws the words of `record` again with a new seed.
  public func vary(_ record: ImageRecord) async {
    notice = nil
    do throws(RemoteError) {
      let speed = record.speed ?? choices.speed
      let body: JSON = [
        "prompt": "", "sources": [], "speed": .string(speed.rawValue), "variationOf": .string(record.id),
      ]
      show(try await run(body), from: record.id)
    } catch {
      notice = .refused(Self.sentence(error))
    }
  }

  public func retry(_ failure: ImageFailure) async {
    let from = openId
    notice = nil
    retrying.insert(failure.job.id)
    defer {
      retrying.remove(failure.job.id)
      leave(failure)
    }
    do throws(RemoteError) {
      let body = try await call("POST", "/api/images/failures/\(Self.part(failure.id))/retry")
      guard let id = body.jobId.string else { throw .unknownOutcome }
      sent[id] = sent.removeValue(forKey: failure.job.id)
      show(id, from: from)
    } catch {
      notice = .refused(Self.sentence(error))
    }
  }

  public func dismiss(_ failure: ImageFailure) async {
    do throws(RemoteError) {
      _ = try await call("DELETE", "/api/images/failures/\(Self.part(failure.id))")
      if openId == failure.job.id { openId = nil }
    } catch {
      notice = .refused(Self.sentence(error))
    }
  }

  /// Stops a run. `keepsWords` puts its words back in the box; a run that the person takes out of the line loses them.
  public func stop(_ job: ImageJob, keepsWords: Bool = true) async {
    stopping[job.id] = keepsWords
    do throws(RemoteError) {
      _ = try await call("POST", "/api/images/jobs/\(Self.part(job.id))/cancel")
    } catch {
      stopping[job.id] = nil
      // The run was over before the stop came.
      if case .refused(_, _, _, 404) = error { return }
      notice = .refused(Self.sentence(error))
    }
  }

  public func delete(_ record: ImageRecord) async throws(RemoteError) {
    _ = try await call("DELETE", "/api/images/\(Self.part(record.id))")
  }

  /// Deletes the versions that the person saw. The host would also take one that was finished since then.
  public func delete(_ family: ImageFamily) async throws(RemoteError) {
    let now = state?.versions(family.id) ?? [], seen = Set(family.versions.map(\.id))
    if Set(now.map(\.id)) == seen {
      _ = try await call("DELETE", "/api/images/families/\(Self.part(family.id))")
    } else {
      for record in now where seen.contains(record.id) { try await delete(record) }
    }
  }

  /// Takes the picture models out of the engine's memory.
  public func freeMemory() async throws(RemoteError) {
    _ = try await call("POST", "/api/images/unload")
    reload()
  }

  /// Atomically deletes a downloaded model part folder (e.g. an optional prompt rewriter).
  /// The host handles the active-job lock, model unload, and safe deletion in one request.
  public func deletePart(_ part: ImagePart) async throws(RemoteError) {
    guard state?.canDeletePart(part) == true, let folder = part.folder else { return }
    _ = try await call("POST", "/api/images/delete-folders", ["folders": .array([.string(folder)])])
    downloads.forget(part.slug)
    reload()
  }

  /// Goes to a run that the host took, unless the person went to another page meanwhile. From the gallery, a run that
  /// has to wait stays a tile.
  private func show(_ id: String, from: String?) {
    guard openId == from else { return }
    if from == nil, state?.jobs.contains(where: { $0.id != id }) == true { return }
    origins[id] = from
    // The box changes under the person, so its words go with the page.
    let typed = draft.take()
    openId = id
    draft.giveBack(typed)
    Task {
      // Somebody can stop a run before its first event comes here.
      try? await Task.sleep(for: .seconds(6))
      guard openRunId == id, openJob == nil else { return }
      let waiting = held.filter { $0.jobId == id }
      held.removeAll { $0.jobId == id }
      let typed = draft.take()
      openId = from
      origins[id] = nil
      draft.giveBack(typed)
      for change in waiting.reversed() { draft.giveBack(.init(text: change.text, pictures: change.pictures)) }
    }
  }

  private func run(_ body: JSON) async throws(RemoteError) -> String {
    guard let id = try await call("POST", "/api/images/run", body).jobId.string else { throw .unknownOutcome }
    return id
  }

  private func call(_ method: String, _ path: String, _ body: JSON? = nil) async throws(RemoteError) -> JSON {
    guard let channel else { throw .disconnected }
    return try await channel.call(method, path, body)
  }

  private static func part(_ id: String) -> String {
    id.addingPercentEncoding(withAllowedCharacters: .alphanumerics.union(.init(charactersIn: "-_"))) ?? ""
  }

  private static func sentence(_ error: RemoteError) -> String {
    error == .unknownOutcome
      ? "The connection was lost. Look for the picture before you send it again." : error.message
  }

  // MARK: Files

  /// The bytes of a saved picture: a small JPEG for a tile, or the file itself.
  public func picture(_ id: String, isFull: Bool = false) async -> Data? {
    let path = "/api/images/\(Self.part(id))/file?variant=\(isFull ? "full" : "thumb")"
    if let data = files.object(forKey: path as NSString) { return data as Data }
    if let read = reads[path] { return await read.value }
    let read = Task { [channel] () -> Data? in
      guard let body = try? await channel?.call("GET", path, nil) else { return nil }
      return await Self.bytes(body.dataBase64.string)
    }
    reads[path] = read
    let data = await read.value
    if reads[path] == read { reads[path] = nil }
    if let data { files.setObject(data as NSData, forKey: path as NSString, cost: data.count) }
    return data
  }

  @concurrent
  private static func bytes(_ text: String?) async -> Data? { text.flatMap { Data(base64Encoded: $0) } }

  // MARK: Progress

  /// When this device saw the steps of a run. The clock of the host can be another one.
  private struct Clock {
    var step: Int
    var stepAt: Date
    var firstStep: Int
    var firstAt: Date
    var rewritingAt: Date?
    var loadingAt: Date?
  }

  func tick(_ jobs: [ImageJob], now: Date = .now) {
    for job in jobs {
      switch job.status {
      case .waiting: continue
      case .rewriting:
        if var clock = clocks[job.id] {
          if clock.rewritingAt == nil {
            clock.rewritingAt = now
            clocks[job.id] = clock
          }
        } else {
          clocks[job.id] = Clock(step: 0, stepAt: now, firstStep: 0, firstAt: now, rewritingAt: now)
        }
      case .loading:
        if var clock = clocks[job.id] {
          if clock.loadingAt == nil {
            clock.loadingAt = now
            clocks[job.id] = clock
          }
        } else {
          clocks[job.id] = Clock(step: 0, stepAt: now, firstStep: 0, firstAt: now, loadingAt: now)
        }
      case .drawing, .finishing:
        guard var clock = clocks[job.id], clock.rewritingAt == nil, clock.loadingAt == nil else {
          clocks[job.id] = Clock(step: job.step, stepAt: now, firstStep: job.step, firstAt: now)
          continue
        }
        guard clock.step != job.step else { continue }
        (clock.step, clock.stepAt) = (job.step, now)
        clocks[job.id] = clock
      }
    }
  }

  /// Seconds spent in the current `.rewriting` or `.loading` phase; nil for other phases.
  public func phaseElapsed(_ job: ImageJob, now: Date = .now) -> TimeInterval? {
    guard let clock = clocks[job.id] else { return nil }
    switch job.status {
    case .rewriting: return clock.rewritingAt.map { max(0, now.timeIntervalSince($0)) }
    case .loading: return clock.loadingAt.map { max(0, now.timeIntervalSince($0)) }
    case .waiting, .drawing, .finishing: return nil
    }
  }

  /// How far a run is, from 0 to 1: prompt rewriting, then the load of the model, then the drawing.
  /// Between two steps it moves by the pace of the steps before.
  public func progress(_ job: ImageJob, now: Date = .now) -> Double {
    guard let clock = clocks[job.id] else { return 0 }
    switch job.status {
    case .waiting: return 0
    case .rewriting:
      guard let start = clock.rewritingAt else { return 0 }
      return 1 - exp(-max(0, now.timeIntervalSince(start)) / 22)
    case .loading:
      guard let start = clock.loadingAt else { return 0 }
      return 1 - exp(-max(0, now.timeIntervalSince(start)) / 24)
    case .finishing: return 1
    case .drawing:
      guard job.totalSteps > 0 else { return 0 }
      let seen = Double(clock.step - clock.firstStep)
      let pace =
        seen > 0
        ? clock.stepAt.timeIntervalSince(clock.firstAt) / seen
        : (job.estimateMs ?? 0) / 1_000 / Double(job.totalSteps + 1)
      let part = pace > 0 ? min(0.94, max(0, now.timeIntervalSince(clock.stepAt)) / pace) : 0
      return min(1, (Double(job.step) + part) / Double(job.totalSteps))
    }
  }
}
