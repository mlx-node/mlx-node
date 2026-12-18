import Foundation
import Observation

/// The size of the next part: large on a fast link, small on a slow one.
struct ChunkSize {
  static let least = 64 * 1024
  static let first = 128 * 1024
  static let most = 1024 * 1024
  private(set) var bytes = first

  mutating func took(_ time: Duration) {
    if time < .seconds(1) {
      bytes = min(Self.most, bytes * 2)
    } else if time > .seconds(3) {
      bytes = max(Self.least, bytes / 2)
    }
  }

  /// A part that is too large for a slow link would never arrive.
  mutating func lost() { bytes = min(Self.first, max(Self.least, bytes / 2)) }
}

/// The uploads to one computer. They go on over the next link and after a change of computer.
@MainActor @Observable
public final class Uploads {
  /// Whether a file is on its way.
  public var isActive: Bool { !running.isEmpty }
  private var running: Set<UUID> = []

  /// What an upload does now: it sends its file, or it removes the file from the computer.
  private struct Job {
    let upload: Upload
    let removes: Bool
    let task: Task<Void, Never>
  }
  @ObservationIgnored private var jobs: [UUID: Job] = [:]
  @ObservationIgnored private var channel: (any HostChannel)?
  @ObservationIgnored private var computer = ""
  @ObservationIgnored private let clock: any Clock<Duration>

  public convenience init() { self.init(clock: ContinuousClock()) }
  init(clock: any Clock<Duration>) { self.clock = clock }

  func connect(_ channel: any HostChannel, computer: String) {
    (self.channel, self.computer) = (channel, computer)
    for job in jobs.values { begin(job.upload, removes: job.removes) }
  }

  /// Starts each file of these that has not started.
  public func start(_ attachments: [Attachment]) {
    for upload in attachments.compactMap(\.upload) where upload.state == .held {
      upload.state = upload.file == nil ? .loading : .sending
      running.insert(upload.id)
      begin(upload, removes: false)
    }
  }

  /// Stops an upload and removes its file from the computer. The computer keeps a file that a message used.
  public func remove(_ upload: Upload) {
    running.remove(upload.id)
    upload.dropFile()
    if upload.state != .held { begin(upload, removes: true) }
  }

  /// The job before it ends first, so that the computer does not get a late part after the removal.
  private func begin(_ upload: Upload, removes: Bool) {
    let before = jobs[upload.id]?.task
    before?.cancel()
    let task = Task { [channel] in
      await before?.value
      guard let channel, !Task.isCancelled,
        await removes ? remove(upload, over: channel) : send(upload, over: channel), !Task.isCancelled
      else { return }
      jobs[upload.id] = nil
      running.remove(upload.id)
    }
    jobs[upload.id] = Job(upload: upload, removes: removes, task: task)
  }

  // MARK: One job. False when the channel ended before it.

  private func send(_ upload: Upload, over channel: any HostChannel) async -> Bool {
    if upload.file == nil, let load = upload.load {
      do throws(AttachRefusal) {
        upload.take(try await load())
      } catch {
        if !Task.isCancelled { upload.fail(error.message) }
      }
    }
    guard let file = upload.file else { return true }
    var size = ChunkSize()
    while !Task.isCancelled {
      upload.state = .sending
      guard let data = await file.chunk(at: upload.sent, count: size.bytes) else {
        upload.fail("\(upload.name) could not be read any more. Add it again.")
        return true
      }
      let body: JSON = [
        "name": .string(file.name), "bytes": .number(Double(file.bytes)), "offset": .number(Double(upload.sent)),
        "data": .string(data),
      ]
      var answer = JSON.null
      var failure: RemoteError?
      let time = await clock.measure {
        do throws(RemoteError) {
          answer = try await channel.call("PUT", Self.path(upload), body)
        } catch {
          failure = error
        }
      }
      // The answer to a call that was cancelled is not the computer's.
      if Task.isCancelled { break }
      switch failure {
      case nil:
        if let path = answer.file.path.string {
          upload.finish(answer.file, path: path)
          return true
        }
        guard let received = answer.received.int, (0..<file.bytes).contains(received) else {
          upload.fail("\(upload.name) could not be saved on \(computer).")
          return true
        }
        upload.sent = received
        size.took(time)
      case .refused(_, _, nil, 404):
        upload.fail("Update Portato on \(computer) to send this kind of file.")
        return true
      case .refused(let message, _, _, _):
        upload.fail(message)
        return true
      case .disconnected, .unknownOutcome, .timeout:
        upload.state = .waiting
        size.lost()
        guard await isBack(channel) else { return false }
      }
    }
    return true
  }

  private func remove(_ upload: Upload, over channel: any HostChannel) async -> Bool {
    // Photos can have given the file after the upload was removed.
    upload.dropFile()
    while !Task.isCancelled {
      do throws(RemoteError) {
        _ = try await channel.call("DELETE", Self.path(upload), nil)
        break
      } catch {
        if case .refused = error { break }
        guard await isBack(channel) else { return false }
      }
    }
    return true
  }

  private func isBack(_ channel: any HostChannel) async -> Bool {
    // The channel can still call itself online for a moment.
    try? await clock.sleep(for: .seconds(1))
    for await state in await channel.states() where state.isOnline { return true }
    return false
  }

  private static func path(_ upload: Upload) -> String {
    "/api/chat/work/uploads/\(upload.id.uuidString.lowercased())"
  }
}
