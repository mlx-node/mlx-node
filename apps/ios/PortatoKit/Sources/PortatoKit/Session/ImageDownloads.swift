import Foundation
import Observation

/// The downloads of the picture models on the host. It runs them one after the other, also while no app looks.
@MainActor @Observable
public final class ImageDownloads {
  public struct Part: Sendable, Equatable {
    var id: String
    public var isActive: Bool
    public var received: Double
  }

  /// How far some parts are.
  public struct Progress: Sendable, Equatable {
    public var received = 0.0
    public var total = 0.0
    public var isActive = false
    public var missing: [String] = []
    public var share: Double { total > 0 ? min(1, received / total) : 0 }
  }

  public private(set) var parts: [String: Part] = [:]
  /// The person paused. The files that are there stay, and the next start goes on from them.
  public private(set) var isPaused = false
  public private(set) var problem: String?
  public var isActive: Bool { parts.values.contains(where: \.isActive) }

  @ObservationIgnored private var channel: (any HostChannel)?
  @ObservationIgnored private var changed: () -> Void = {}
  /// A start that began before the last pause asks for no more parts.
  @ObservationIgnored private var pauses = 0

  func connect(_ channel: any HostChannel, changed: @escaping () -> Void) {
    self.channel = channel
    self.changed = changed
    (parts, isPaused, problem) = ([:], false, nil)
  }

  public func progress(_ list: [ImagePart]) -> Progress {
    var all = Progress()
    for part in list {
      all.total += part.sizeBytes
      if part.isPresent {
        all.received += part.sizeBytes
        continue
      }
      all.missing.append(part.slug)
      guard let download = parts[part.slug] else { continue }
      if download.isActive { all.isActive = true }
      // The host counts what it gets, and the size in its catalog is a round number.
      all.received += min(part.sizeBytes, download.received)
    }
    return all
  }

  func refresh(_ wanted: [ImagePart]) async {
    let slugs = Set(wanted.filter { !$0.isPresent }.map(\.slug)), pauses = pauses
    guard !slugs.isEmpty, let channel, let body = try? await channel.call("GET", "/api/downloads", nil),
      self.channel === channel, self.pauses == pauses
    else { return }
    var next = parts, ended: [String] = [], didEnd = false
    for job in body.jobs.array {
      guard let id = job.id.string, let slug = job.slug.string, slugs.contains(slug) else { continue }
      let isActive = job.state.string == "running" || job.state.string == "committing"
      if !isActive {
        guard let known = next[slug], known.id == id else { continue }
        ended.append(id)
        guard known.isActive else { continue }
        next[slug] = Part(id: id, isActive: false, received: max(known.received, job.receivedBytes.double ?? 0))
        didEnd = true
        if job.state.string == "error" { problem = "The download stopped. Check the connection and the free space." }
        continue
      }
      let received = max(job.receivedBytes.double ?? 0, next[slug]?.received ?? 0)
      next[slug] = Part(id: id, isActive: true, received: received)
      isPaused = false
    }
    // Another app took the finished one out of the host's list.
    let listed = Set(body.jobs.array.compactMap(\.id.string))
    for (slug, part) in next where part.isActive && !listed.contains(part.id) {
      next[slug]?.isActive = false
      didEnd = true
    }
    if next != parts { parts = next }
    if didEnd { changed() }
    // A finished one stays in the host's list until somebody takes it out.
    for id in ended { await cancel(id) }
  }

  public func start(_ slugs: [String]) async {
    (isPaused, problem) = (false, nil)
    let pauses = pauses
    for slug in slugs where parts[slug]?.isActive != true {
      guard let channel, self.pauses == pauses else { return }
      do throws(RemoteError) {
        guard let id = try await channel.call("POST", "/api/downloads", ["slug": .string(slug)]).id.string,
          self.channel === channel
        else { return }
        // Paused while the host made this one.
        if self.pauses != pauses { return await cancel(id) }
        parts[slug] = Part(id: id, isActive: true, received: parts[slug]?.received ?? 0)
      } catch {
        problem = error.message
        return
      }
    }
  }

  /// The last one first, so that none starts in between.
  public func pause(_ list: [ImagePart]) async {
    pauses += 1
    isPaused = true
    for part in list.reversed() {
      guard let download = parts[part.slug], download.isActive else { continue }
      parts[part.slug]?.isActive = false
      await cancel(download.id)
    }
  }

  /// Clears cached download progress for a part that was deleted on the host.
  public func forget(_ slug: String) { parts[slug] = nil }

  private func cancel(_ id: String) async { _ = try? await channel?.call("DELETE", "/api/downloads/\(id)", nil) }
}
