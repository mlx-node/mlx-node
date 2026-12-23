import Foundation
import Observation

/// Whether somebody is at this phone. One that lies on a table with a page open shows that page to nobody.
@MainActor @Observable
public final class Presence {
  public private(set) var isHere = true
  @ObservationIgnored private let limit: Duration
  @ObservationIgnored private var last = ContinuousClock.now
  @ObservationIgnored private var wait: Task<Void, Never>?

  /// `limit` after the last sign nobody is there. The desktop app counts the same.
  public init(limit: Duration = .seconds(120)) { self.limit = limit }

  /// The person opened or touched the page, wrote, or came back to the app.
  public func sign() {
    last = .now
    if !isHere { isHere = true }
    guard wait == nil else { return }
    wait = Task { [weak self] in
      while let left = self?.left, left > .zero { try? await Task.sleep(for: left) }
      self?.isHere = false
      self?.wait = nil
    }
  }

  private var left: Duration { limit - (ContinuousClock.now - last) }
}
