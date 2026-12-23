import Foundation
import Network
import Synchronization

enum LinkRules {
  /// 1 s to 15 s for a host that does not answer, 15 s for a setting on the host, and never when the person must pair
  /// again.
  static func retryDelay(_ problem: LinkProblem, attempt: Int) -> Duration? {
    switch problem {
    case .notPaired, .identityChanged: nil
    case .sharingOff, .controlOff: .seconds(15)
    case .unreachable, .hostOffline: .seconds(min(15, 1 << min(attempt, 4)))
    }
  }
}

/// The state of a channel's reconnect loop.
struct LinkLoop {
  /// `closing`: a pause waits for the answers of open changes.
  enum Phase { case paused, running, closing, stopped }
  var phase = Phase.paused
  var state = LinkState.connecting
  var watchers: [Int: AsyncStream<LinkState>.Continuation] = [:]
  var nextWatcher = 0
  var task: Task<Void, Never>?
  var nap: Task<Void, Never>?
  var attempt = 0
  var skipsNap = false
}

/// A channel that keeps one link up: connect, hold, wait, connect again.
protocol LinkHolder: HostChannel, Actor {
  var loop: LinkLoop { get set }
  nonisolated var clock: any Clock<Duration> { get }
  /// One value per change of this device's network.
  nonisolated var networkChanges: @Sendable () -> AsyncStream<Void> { get }

  /// Opens the link. It must not keep one that came after its task was cancelled.
  func connect() async throws(LinkFailure) -> LinkPath
  /// Returns when the link is down.
  func hold() async -> LinkProblem
  /// False when the link did not answer. It is closed then.
  func check() async -> Bool
  /// Moves an open link to a better way when there is one.
  func improve() async
  /// Stops reading the streams, then waits for the answers of the open changes, but not for long. False when
  /// ``readAgain()`` came first.
  func finishChanges() async -> Bool
  /// Asks for the streams again on the link that stayed open.
  func readAgain()
  func drop()
  func endStreams()
  func networkChanged() async
}

extension LinkHolder {
  func states() -> AsyncStream<LinkState> {
    let (stream, continuation) = AsyncStream<LinkState>.makeStream()
    continuation.yield(loop.state)
    if loop.phase == .stopped {
      continuation.finish()
      return stream
    }
    let id = loop.nextWatcher
    loop.nextWatcher += 1
    loop.watchers[id] = continuation
    continuation.onTermination = { _ in Task { await self.forgetWatcher(id) } }
    return stream
  }

  private func forgetWatcher(_ id: Int) { loop.watchers[id] = nil }

  func start() {
    switch loop.phase {
    case .paused:
      loop.phase = .running
      loop.attempt = 0
      loop.task = Task { await run() }
    case .closing:
      loop.phase = .running
      readAgain()
      // Events were missed, so whoever follows the states reads everything again, as after a reconnect.
      let state = loop.state
      if state.isOnline {
        publish(.connecting)
        publish(state)
      }
    case .running, .stopped: break
    }
  }

  func pause() async {
    guard loop.phase == .running else { return }
    loop.phase = .closing
    guard await finishChanges(), loop.phase == .closing else { return }
    loop.phase = .paused
    halt()
    publish(.connecting)
  }

  func stop() {
    guard loop.phase != .stopped else { return }
    loop.phase = .stopped
    halt()
    endStreams()
    for watcher in loop.watchers.values { watcher.finish() }
    loop.watchers = [:]
  }

  func wake() async {
    guard loop.phase == .running else { return }
    loop.attempt = 0
    if let nap = loop.nap {
      nap.cancel()
    } else if loop.state.isOnline {
      loop.skipsNap = true
      if await check() {
        loop.skipsNap = false
        await improve()
      }
    } else {
      loop.skipsNap = true
    }
  }

  private func halt() {
    loop.task?.cancel()
    loop.task = nil
    loop.nap = nil
    loop.skipsNap = false
    drop()
  }

  private func publish(_ state: LinkState) {
    guard state != loop.state else { return }
    loop.state = state
    for watcher in loop.watchers.values { watcher.yield(state) }
  }

  private func run() async {
    let network = Task {
      for await _ in networkChanges() {
        await networkChanged()
        await wake()
      }
    }
    defer { network.cancel() }
    while !Task.isCancelled {
      publish(.connecting)
      var problem: LinkProblem
      do {
        let path = try await connect()
        loop.attempt = 0
        loop.skipsNap = false
        publish(.online(path))
        problem = await hold()
        if Task.isCancelled { return }
        drop()
      } catch {
        problem = error.problem
        if Task.isCancelled { return }
      }
      let delay = LinkRules.retryDelay(problem, attempt: loop.attempt)
      loop.attempt += 1
      if loop.skipsNap {
        loop.skipsNap = false
        continue
      }
      publish(.offline(problem, retryAt: delay.map { Date.now.addingTimeInterval($0 / .seconds(1)) }))
      await nap(delay)
    }
  }

  private func nap(_ delay: Duration?) async {
    let clock = clock
    let nap = Task {
      // A problem that only a person can fix waits for a wake.
      repeat { try? await clock.sleep(for: delay ?? .seconds(3600)) } while delay == nil && !Task.isCancelled
    }
    loop.nap = nap
    await withTaskCancellationHandler {
      await nap.value
    } onCancel: {
      nap.cancel()
    }
    if loop.nap == nap { loop.nap = nil }
  }
}

enum NetworkWatch {
  /// Follows the path of this device, without the first report.
  static func changes() -> AsyncStream<Void> {
    let (stream, continuation) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
    let monitor = NWPathMonitor()
    let last = LastPath()
    monitor.pathUpdateHandler = { path in if last.changes(to: path) { continuation.yield() } }
    continuation.onTermination = { _ in monitor.cancel() }
    monitor.start(queue: DispatchQueue(label: "portato.network"))
    return stream
  }
}

/// Tells a real change from a repeated report.
private final class LastPath: Sendable {
  private struct Look: Equatable {
    var isUp: Bool
    var interfaces: [String]
    var gateways: [NWEndpoint]
  }
  private let last = Mutex<Look?>(nil)

  func changes(to path: NWPath) -> Bool {
    let look = Look(
      isUp: path.status == .satisfied, interfaces: path.availableInterfaces.map(\.name), gateways: path.gateways)
    return last.withLock { last in
      defer { last = look }
      return last != nil && last != look && look.isUp
    }
  }
}
