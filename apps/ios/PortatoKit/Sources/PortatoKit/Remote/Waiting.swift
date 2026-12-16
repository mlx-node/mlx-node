import Foundation
import Synchronization

/// One result that a callback sets and one task waits for. Only the first result counts. The waiting task gets a
/// `CancellationError` when it is cancelled.
final class Latch<Value: Sendable>: Sendable {
  private enum State {
    case empty
    case waiting(CheckedContinuation<Value, any Error>)
    case done(Result<Value, any Error>)
    case taken
  }
  private let state = Mutex(State.empty)

  func set(_ result: Result<Value, any Error>) {
    let waiting = state.withLock { state -> CheckedContinuation<Value, any Error>? in
      switch state {
      case .empty:
        state = .done(result)
        return nil
      case .waiting(let continuation):
        state = .taken
        return continuation
      case .done, .taken: return nil
      }
    }
    waiting?.resume(with: result)
  }

  var isSet: Bool {
    state.withLock { state in
      switch state {
      case .empty, .waiting: false
      case .done, .taken: true
      }
    }
  }

  func value() async throws -> Value {
    try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { continuation in
        let result = state.withLock { state -> Result<Value, any Error>? in
          if case .done(let result) = state {
            state = .taken
            return result
          }
          state = .waiting(continuation)
          return nil
        }
        if let result { continuation.resume(with: result) }
      }
    } onCancel: {
      set(.failure(CancellationError()))
    }
  }
}

struct DeadlineError: Error {}

/// Runs `work` and cancels it when the time is over. `work` must end soon after it is cancelled.
func within<Value: Sendable>(
  _ limit: Duration, clock: any Clock<Duration> = ContinuousClock(),
  _ work: @escaping @Sendable () async throws -> Value
) async throws -> Value {
  try await withThrowingTaskGroup(of: Value?.self) { group in
    group.addTask { try await work() }
    group.addTask {
      try await clock.sleep(for: limit)
      return nil
    }
    defer { group.cancelAll() }
    guard let first = try await group.next(), let value = first else { throw DeadlineError() }
    return value
  }
}
