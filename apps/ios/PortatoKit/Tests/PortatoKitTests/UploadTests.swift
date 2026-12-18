import CoreGraphics
import Foundation
import Synchronization
import Testing

@testable import PortatoKit

private typealias Attachment = PortatoKit.Attachment

/// A computer that takes uploads by the rules of `packages/dashboard/src/chat/upload-store.ts`.
private final class UploadHost: HostChannel {
  enum Fault {
    /// The computer has the part, and its answer is lost.
    case lostAnswer
    case lostPart(RemoteError)
    case restart
    case refuse(String, reason: String?, status: Int)
  }
  private struct State {
    var files: [String: Data] = [:]
    var calls: [(method: String, path: String, body: JSON)] = []
    /// With the calls that had no link.
    var tries = 0
    var faults: [Fault?] = []
    var times: [Duration] = []
    var link = LinkState.online(.direct)
    var watchers: [AsyncStream<LinkState>.Continuation] = []
    var isOver = false
    var gate: Latch<Void>?
  }
  private let state = Mutex(State())
  private let clock: ManualClock
  init(_ clock: ManualClock) { self.clock = clock }

  var calls: [(method: String, path: String, body: JSON)] { state.withLock { $0.calls } }
  var tries: Int { state.withLock { $0.tries } }
  var offsets: [Int] { calls.compactMap(\.body.offset.int) }
  var files: [Data] { state.withLock { Array($0.files.values) } }
  /// What goes wrong at the next parts, in their order.
  func plan(_ faults: [Fault?]) { state.withLock { $0.faults = faults } }
  /// How long the next parts take.
  func take(_ times: [Duration]) { state.withLock { $0.times = times } }
  /// The next calls reach the computer only when `gate` is open, also when the phone cancels them.
  func hold(_ gate: Latch<Void>?) { state.withLock { $0.gate = gate } }
  func go(_ link: LinkState) {
    state.withLock {
      $0.link = link
      for watcher in $0.watchers { watcher.yield(link) }
    }
  }

  func states() async -> AsyncStream<LinkState> {
    let (stream, watcher) = AsyncStream<LinkState>.makeStream()
    state.withLock {
      watcher.yield($0.link)
      if $0.isOver { watcher.finish() } else { $0.watchers.append(watcher) }
    }
    return stream
  }
  func start() async {}
  func pause() async {}
  func wake() async {}
  func stop() async {
    state.withLock {
      $0.isOver = true
      for watcher in $0.watchers { watcher.finish() }
    }
  }
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> { AsyncStream { $0.finish() } }

  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    let body = body ?? .null
    let (gate, isUp, time) = state.withLock { state in
      let isUp = state.link.isOnline && !state.isOver
      state.tries += 1
      if isUp { state.calls.append((method, path, body)) }
      return (state.gate, isUp, isUp && method == "PUT" && !state.times.isEmpty ? state.times.removeFirst() : .zero)
    }
    guard isUp else { throw .disconnected }
    while gate?.isSet == false { await Task.yield() }
    clock.advance(by: time)
    return try state.withLock { state in Self.answer(&state, method, path, body) }.get()
  }

  private static func answer(
    _ state: inout State, _ method: String, _ path: String, _ body: JSON
  ) -> Result<JSON, RemoteError> {
    if method == "DELETE" {
      state.files[path] = nil
      return .success([:])
    }
    let fault = state.faults.isEmpty ? nil : state.faults.removeFirst()
    switch fault {
    case .lostPart(let error): return .failure(error)
    case .refuse(let message, let reason, let status):
      return .failure(.refused(message: message, code: "E", reason: reason, status: status))
    case .restart: state.files = [:]
    case .lostAnswer, nil: break
    }
    var file = state.files[path] ?? Data()
    if body.offset.int == file.count { file += Data(base64Encoded: body.data.string ?? "") ?? Data() }
    state.files[path] = file
    if case .lostAnswer = fault { return .failure(.unknownOutcome) }
    let kept: JSON = ["path": "/Users/mia/Portato/Uploads/clip-2.mp4", "name": "clip-2.mp4", "bytes": body.bytes]
    return .success(["received": .number(Double(file.count)), "file": file.count == body.bytes.int ? kept : nil])
  }
}

@MainActor @Suite final class UploadTests {
  private let clock = ManualClock()
  private let host: UploadHost
  private let uploads: Uploads
  /// No other run has a copy with this name.
  private let movie = "IMG_\(UUID().uuidString).mov"
  private let folder = FileManager.default.temporaryDirectory.appending(path: "UploadTests-\(UUID().uuidString)")

  init() throws {
    host = UploadHost(clock)
    uploads = Uploads(clock: clock)
    uploads.connect(host, computer: "Studio Mac")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  }
  deinit { try? FileManager.default.removeItem(at: folder) }

  private static func bytes(_ count: Int) -> Data {
    var data = Data(count: count)
    data.withUnsafeMutableBytes { arc4random_buf($0.baseAddress, count) }
    data[0] = 0
    return data
  }

  private func write(_ name: String, _ data: Data, size: Int? = nil) throws -> URL {
    let url = folder.appending(path: name)
    try data.write(to: url)
    if let size {
      let file = try FileHandle(forWritingTo: url)
      try file.truncate(atOffset: UInt64(size))
      try file.close()
    }
    return url
  }

  /// A file as the person picks it, with its upload.
  private func pick(_ name: String, _ data: Data) async throws -> (item: Attachment, upload: Upload) {
    let item = try await Attachment.read(try write(name, data), seesImages: true)
    return (item, try #require(item.upload, "\(name) must be an upload"))
  }

  /// Whether the phone still has its own copy of `movie`.
  private var hasCopy: Bool {
    FileManager.default.enumerator(atPath: UploadFile.copies.path)?
      .contains { ($0 as? String)?.hasSuffix(movie) == true } == true
  }

  private func end(of upload: Upload) async throws {
    try await eventually("the end of the upload") { @MainActor in !upload.isRunning }
  }

  // MARK: The way of one file

  /// Fails when the computer gets other bytes than the file has, or a body that its route refuses.
  @Test func thePartsMakeUpTheFile() async throws {
    let data = Self.bytes(700_000)
    let (item, upload) = try await pick("clip.mp4", data)
    #expect(upload.state == .held && upload.name == "clip.mp4" && upload.bytes == 700_000 && !uploads.isActive)
    uploads.start([item])
    #expect(upload.state == .sending && uploads.isActive)
    try await end(of: upload)

    #expect(host.files == [data] && host.offsets == [0, 131_072, 393_216])
    let first = try #require(host.calls.first)
    #expect(first.method == "PUT" && first.path == "/api/chat/work/uploads/\(upload.id.uuidString.lowercased())")
    #expect(
      first.body == [
        "name": "clip.mp4", "bytes": 700_000, "offset": 0, "data": .string(data.prefix(131_072).base64EncodedString()),
      ])
    let path = "/Users/mia/Portato/Uploads/clip-2.mp4"
    #expect(upload.state == .done(path: path) && upload.name == "clip-2.mp4" && upload.sent == 700_000)
    #expect(item.json == ["kind": "path", "path": .string(path), "bytes": 700_000])
    #expect(upload.file == nil && !uploads.isActive)
    uploads.start([item])
    #expect(upload.isDone, "a second start must not send a finished file again")
  }

  /// Fails when a part whose answer was lost is in the file twice or not at all.
  @Test func aLostAnswerGoesOnFromWhatTheComputerHas() async throws {
    let data = Self.bytes(300_000)
    let (item, upload) = try await pick("clip.mp4", data)
    host.plan([.lostAnswer])
    uploads.start([item])
    try await clock.pass(.seconds(1))
    try await end(of: upload)
    #expect(host.files == [data] && host.offsets == [0, 0, 131_072, 262_144] && upload.isDone)
  }

  /// Fails when a lost link ends the upload, or when parts go out without a link.
  @Test func aLostLinkWaitsAndGoesOn() async throws {
    let data = Self.bytes(300_000)
    let (item, upload) = try await pick("clip.mp4", data)
    host.go(.offline(.unreachable, retryAt: nil))
    uploads.start([item])
    try await clock.pass(.seconds(1))
    for _ in 0..<200 { await Task.yield() }
    #expect(upload.state == .waiting && uploads.isActive && host.calls.isEmpty)
    #expect(host.tries == 1, "it waits for the link and does not ask again and again")

    host.plan([nil, .lostPart(.timeout), .lostPart(.unknownOutcome)])
    host.go(.online(.relay))
    try await clock.pass(.seconds(1))
    try await clock.pass(.seconds(1))
    try await end(of: upload)
    #expect(host.files == [data] && upload.isDone)
  }

  /// Fails when the phone does not see that the computer lost the first parts.
  @Test func aRestartedComputerGetsTheFileAgain() async throws {
    let data = Self.bytes(700_000)
    let (item, upload) = try await pick("clip.mp4", data)
    host.plan([nil, .restart])
    uploads.start([item])
    try await end(of: upload)
    #expect(Array(host.offsets.prefix(3)) == [0, 131_072, 0] && host.files == [data] && upload.isDone)
  }

  /// Fails when a refusal is tried again for ever, or when the person does not see its reason.
  @Test func aRefusalEndsIt() async throws {
    for (fault, sentence) in [
      (UploadHost.Fault.refuse("The disk is full.", reason: "upload-full", status: 503), "The disk is full."),
      (.refuse("No such conversation.", reason: "upload-gone", status: 404), "No such conversation."),
      (.refuse("Not found.", reason: nil, status: 404), "Update Portato on Studio Mac to send this kind of file."),
    ] {
      let (item, upload) = try await pick("clip.mp4", Self.bytes(1_000))
      host.plan([fault])
      uploads.start([item])
      try await end(of: upload)
      #expect(upload.failure == sentence && upload.file == nil && !uploads.isActive)
    }
    #expect(host.calls.count == 3)
  }

  /// Fails when the phone sends a file that became another one.
  @Test func aFileThatChangedIsNotSent() async throws {
    let (item, upload) = try await pick("clip.mp4", Self.bytes(300_000))
    _ = try write("clip.mp4", Self.bytes(200_000))
    uploads.start([item])
    try await end(of: upload)
    #expect(upload.failure == "clip.mp4 could not be read any more. Add it again." && host.calls.isEmpty)
  }

  /// Fails when a slow link gets parts that never arrive, or a fast one only small parts.
  @Test func theSizeOfAPartFollowsTheLink() async throws {
    var size = ChunkSize()
    func step(_ seconds: Double) -> Int {
      size.took(.seconds(seconds))
      return size.bytes / 1024
    }
    #expect(size.bytes == 131_072 && [0.5, 0.9, 0.1, 0.1].map(step) == [256, 512, 1024, 1024])
    #expect([1, 2, 3].map(step) == [1024, 1024, 1024])
    #expect([3.1, 9, 9, 9, 9].map(step) == [512, 256, 128, 64, 64])
    size.took(.zero)
    size.lost()
    #expect(size.bytes == 65_536)
    for _ in 0..<5 { size.took(.zero) }
    size.lost()
    #expect(size.bytes == 131_072, "after a lost link the parts start small again")

    let (item, upload) = try await pick("clip.mp4", Self.bytes(600_000))
    host.take([.seconds(0.5), .seconds(4), .seconds(2)])
    uploads.start([item])
    try await end(of: upload)
    #expect(host.offsets == [0, 131_072, 393_216, 524_288] && upload.isDone)
  }

  // MARK: Removal

  /// Fails when a removed file goes on, stays on the computer, or comes back there after its removal.
  @Test func removeStopsAndDeletes() async throws {
    let upload = Upload(try UploadFile.copy(try write(movie, Self.bytes(700_000))), reason: .kind)
    #expect(hasCopy)
    let gate = Latch<Void>()
    host.hold(gate)
    uploads.start([Attachment(.upload(upload))])
    try await eventually("the first part") { self.host.calls.count == 1 }
    host.hold(nil)
    uploads.remove(upload)
    #expect(!uploads.isActive && upload.file == nil)
    for _ in 0..<200 { await Task.yield() }
    #expect(host.calls.count == 1, "the removal must wait for the part on its way")
    gate.set(.success(()))
    try await eventually("the removal") { self.host.calls.count == 2 }
    for _ in 0..<200 { await Task.yield() }
    #expect(host.calls.map(\.method) == ["PUT", "DELETE"] && host.calls[0].path == host.calls[1].path)
    #expect(host.files.isEmpty && upload.failure == nil && !hasCopy)
  }

  /// Fails when a finished file that no message used stays on the computer, also when the link is down at that time.
  @Test func aFinishedFileIsRemovedToo() async throws {
    let (item, upload) = try await pick("clip.mp4", Self.bytes(1_000))
    uploads.start([item])
    try await end(of: upload)
    host.go(.offline(.unreachable, retryAt: nil))
    uploads.remove(upload)
    #expect(!uploads.isActive)
    try await clock.pass(.seconds(1))
    #expect(host.calls.map(\.method) == ["PUT"])
    host.go(.online(.direct))
    try await eventually("the removal") { self.host.calls.map(\.method) == ["PUT", "DELETE"] }
    #expect(host.files.isEmpty)
  }

  /// Fails when Chat tells the computer of a file that it only holds.
  @Test func aHeldFileIsRemovedWithoutACall() async throws {
    let (_, upload) = try await pick("clip.mp4", Self.bytes(1_000))
    uploads.remove(upload)
    for _ in 0..<50 { await Task.yield() }
    #expect(host.calls.isEmpty && upload.file == nil)
  }

  // MARK: Another channel

  /// Fails when a change of computer, or a new link to the same one, loses the upload.
  @Test func theNextChannelGoesOn() async throws {
    let data = Self.bytes(300_000)
    let (item, upload) = try await pick("clip.mp4", data)
    host.plan([nil, .lostPart(.unknownOutcome)])
    uploads.start([item])
    try await eventually("two parts") { self.host.calls.count == 2 }
    await host.stop()
    try await clock.pass(.seconds(1))
    #expect(upload.state == .waiting && uploads.isActive)

    let next = UploadHost(clock)
    uploads.connect(next, computer: "Studio Mac")
    try await end(of: upload)
    #expect(next.offsets.first == 131_072 && next.files == [data] && upload.isDone)
  }

  // MARK: Videos of Photos

  /// Fails when the chip does not show before Photos has the file, when the video has no real name, or when its copy
  /// stays on the phone.
  @Test func aVideoOfPhotos() async throws {
    let data = Self.bytes(1_000), gate = Latch<Void>()
    let url = try write(movie, data)
    let upload = Upload(video: { () async throws(AttachRefusal) in
      _ = try? await gate.value()
      return try UploadFile.copy(url)
    })
    uploads.start([Attachment(.upload(upload))])
    #expect(upload.state == .loading && upload.name == "Video" && uploads.isActive)
    gate.set(.success(()))
    try await end(of: upload)
    #expect(upload.isDone && host.files == [data] && host.calls[0].body.name == .string(movie))
    #expect(!hasCopy && FileManager.default.fileExists(atPath: url.path))

    let lost = Upload(video: { () async throws(AttachRefusal) in throw AttachRefusal(message: "No video.") })
    uploads.start([Attachment(.upload(lost))])
    try await end(of: lost)
    #expect(lost.failure == "No video." && host.calls.count == 1)
  }

  /// Fails when a video goes to the computer after the person removed its chip.
  @Test func aVideoRemovedBeforeItIsThere() async throws {
    let url = try write(movie, Self.bytes(1_000)), gate = Latch<Void>()
    let upload = Upload(video: { () async throws(AttachRefusal) in
      _ = try? await gate.value()
      return try UploadFile.copy(url)
    })
    uploads.start([Attachment(.upload(upload))])
    await Task.yield()
    uploads.remove(upload)
    try await eventually("the removal") { self.host.calls.map(\.method) == ["DELETE"] }
    try await eventually("no file") { @MainActor in upload.file == nil }
    #expect(host.files.isEmpty && !hasCopy)
  }

  // MARK: Which files go up

  private func pdf(pages: Int, password: String? = nil) -> Data {
    let data = NSMutableData()
    var box = CGRect(x: 0, y: 0, width: 600, height: 800)
    let options = password.map { [kCGPDFContextUserPassword: $0, kCGPDFContextOwnerPassword: $0] as CFDictionary }
    let context = CGContext(consumer: CGDataConsumer(data: data)!, mediaBox: &box, options)!
    for _ in 0..<pages {
      context.beginPDFPage(nil)
      context.fill(CGRect(x: 10, y: 10, width: 100, height: 100))
      context.endPDFPage()
    }
    context.closePDF()
    return data as Data
  }

  private func picture() throws -> Data {
    let context = try #require(
      CGContext(
        data: nil, width: 64, height: 64, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
    return try #require(context.makeImage().flatMap { PreparedImage.encode($0, quality: 0.8) })
  }

  /// Fails when a file that a message can carry goes up, or when one that it cannot carry is refused.
  @Test func whichFilesGoUp() async throws {
    let long = Data(String(repeating: "é", count: 10_100).utf8)
    let files: [(url: URL, chat: String?)] = [
      (try write("notes.md", Data("hello".utf8)), nil),
      (try write("photo.jpg", try picture()), nil),
      (try write("two.pdf", pdf(pages: 2)), nil),
      (try write("clip.mp4", Self.bytes(9_000)), "Chat cannot read clip.mp4, but Work can."),
      (try write("latin.txt", Data([0x61, 0xE9, 0x62])), "Chat cannot read latin.txt, but Work can."),
      (try write("long.txt", long), "long.txt is too long for Chat, but Work can open it."),
      (
        try write("lines.txt", Data(String(repeating: "a\n", count: 5_000).utf8)),
        "lines.txt is too long for Chat, but Work can open it."
      ),
      (try write("book.pdf", pdf(pages: 21)), "book.pdf is too long for Chat, but Work can open it."),
      (
        try write("scan.pdf", Data("%PDF-1.7\n".utf8), size: 50 * 1024 * 1024 + 1),
        "scan.pdf is too large for Chat, but Work can open it."
      ),
      (try write("film.mov", Self.bytes(9_000), size: 4_294_967_296), "Chat cannot read film.mov, but Work can."),
    ]
    for (url, sentence) in files {
      let chat = Draft(), work = Draft()
      chat.attachments = [try await Attachment.read(url, seesImages: true)]
      #expect(chat.chatProblem == sentence && chat.uploads.allSatisfy { $0.state == .held }, "\(url.lastPathComponent)")

      host.go(.offline(.unreachable, retryAt: nil))
      work.attachments = [try await Attachment.read(url, seesImages: true)]
      uploads.start(work.attachments)
      #expect(work.chatProblem == nil && work.uploads.map(\.isRunning) == (sentence == nil ? [] : [true]))
      work.uploads.forEach(uploads.remove)
    }
  }

  /// Fails when the phone adds a file that nobody can read, or sends one that the person should look at first.
  @Test func whichFilesAreRefused() async throws {
    func refusal(_ name: String, _ data: Data, size: Int? = nil, seesImages: Bool = true) async throws -> String? {
      let url = try write(name, data, size: size)
      do throws(AttachRefusal) {
        _ = try await Attachment.read(url, seesImages: seesImages)
        return nil
      } catch {
        return error.message
      }
    }
    #expect(try await refusal("a.mp4", Data()) == "a.mp4 is empty.")
    #expect(
      try await refusal("a.mp4", Self.bytes(10), size: 4_294_967_297) == "a.mp4 is too large. Files can be up to 4 GB.")
    #expect(try await refusal("a.pdf", pdf(pages: 1, password: "x"))?.contains("locked with a password") == true)
    #expect(try await refusal("a.pdf", Data("%PDF-1.7 broken".utf8))?.contains("damaged") == true)
    #expect(try await refusal("a.jpg", try picture(), seesImages: false)?.contains("cannot see images") == true)
    #expect(try await refusal("a.pdf", pdf(pages: 1), seesImages: false)?.contains("cannot see images") == true)
    #expect(try await refusal("a.pdf", pdf(pages: 21), seesImages: false) == nil)
    #expect(try await refusal("a.mp4", Self.bytes(10), seesImages: false) == nil)
    await #expect(throws: AttachRefusal(message: "UploadTests could not be read.")) {
      try await Attachment.read(self.folder.appending(path: "UploadTests"), seesImages: true)
    }
    await #expect(throws: AttachRefusal.self, "a folder is no file") {
      try await Attachment.read(self.folder, seesImages: true)
    }
  }

  // MARK: The draft

  /// Fails when Open in Work loses a word or a file, or when a file that does not fit is not named.
  @Test func openInWorkMovesTheDraft() async throws {
    let chat = Draft(), work = Draft()
    let clip = try await pick("clip.mp4", Self.bytes(1_000)), film = try await pick("film.mov", Self.bytes(1_000))
    chat.text = "What is in this video?"
    chat.attachments = [clip.item]
    work.takeOver(chat)
    #expect(work.text == "What is in this video?" && work.attachments == [clip.item] && work.problem == nil)
    #expect(chat.isEmpty && chat.chatProblem == nil)

    let notes = (1...3).map { Attachment(.text(name: "\($0).txt", text: "x")) }
    chat.text = "And these?"
    chat.attachments = notes + [film.item]
    #expect(chat.chatProblem == "Chat cannot read film.mov, but Work can.")
    work.takeOver(chat)
    #expect(work.text == "What is in this video?\n\nAnd these?" && work.attachments == [clip.item] + notes)
    #expect(chat.attachments == [film.item] && chat.text.isEmpty)
    #expect(work.problem == "Up to 4 files or folders per message. 1 stayed in Chat.")
    chat.attachments.append(clip.item)
    #expect(chat.chatProblem == "Chat cannot take 2 of these files, but Work can.")
  }

  /// Fails when a message that did not go out loses a file, so that nobody can remove it from the computer.
  @Test func aFailedSendGivesEachFileBack() async throws {
    let draft = Draft()
    let clip = try await pick("clip.mp4", Self.bytes(1_000))
    uploads.start([clip.item])
    try await end(of: clip.upload)
    let notes = (1...4).map { Attachment(.text(name: "\($0).txt", text: "x")) }
    (draft.text, draft.attachments) = ("Cut it", [clip.item])
    let sent = draft.take()
    draft.attachments = notes
    draft.giveBack(sent)
    #expect(draft.text == "Cut it" && draft.attachments == [clip.item] + notes)
    #expect(Attachment.problem(draft.attachments, text: "")?.hasPrefix("Up to 4 files") == true)
    uploads.remove(try #require(draft.uploads.first))
    try await eventually("the removal") { self.host.calls.last?.method == "DELETE" }
  }
}
