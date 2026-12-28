#if os(macOS)
  import Foundation
  import Synchronization

  /// Work that waits for another app, away from the main thread.
  enum Elsewhere {
    // Concurrent, so an app that hangs holds its own thread and not the question to the next app.
    private static let queue = DispatchQueue(label: "legato.elsewhere", qos: .userInitiated, attributes: .concurrent)

    /// `late` when the work needs longer than `limit`. The work itself goes on until the other app lets it go.
    static func run<Value: Sendable>(
      within limit: Duration, late: Value, _ work: @escaping @Sendable () -> Value
    ) async -> Value {
      await withCheckedContinuation { continuation in
        let answer = FirstAnswer(continuation)
        queue.async { answer.give(work()) }
        queue.asyncAfter(deadline: .now() + limit.seconds) { answer.give(late) }
      }
    }

    /// A pause that also a cancelled task makes: the clipboard has to come back in each case.
    static func pause(_ time: Duration) async {
      await withCheckedContinuation { continuation in
        queue.asyncAfter(deadline: .now() + time.seconds) { continuation.resume() }
      }
    }
  }

  private final class FirstAnswer<Value: Sendable>: Sendable {
    private let waiting: Mutex<CheckedContinuation<Value, Never>?>
    init(_ continuation: CheckedContinuation<Value, Never>) { waiting = Mutex(continuation) }

    func give(_ value: Value) {
      let continuation = waiting.withLock { waiting in
        defer { waiting = nil }
        return waiting
      }
      continuation?.resume(returning: value)
    }
  }

  extension Duration {
    var seconds: Double { self / .seconds(1) }
  }
#endif
