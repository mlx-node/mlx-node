import Foundation
import PortatoPush

/// The buttons of a notification that tells one message. The raw value names the action for iOS.
public enum TellButton: String, Sendable, CaseIterable {
  case done, later

  public var name: String {
    switch self {
    case .done: "Done"
    case .later: "Later"
    }
  }

  var answer: MessageAnswer {
    switch self {
    case .done: .done
    case .later: .later(.hour)
    }
  }
}

/// One answer to a message of Personal that a computer did not get yet.
public struct TellAnswer: Sendable, Equatable {
  public var host: String
  public var message: String
  public var answer: MessageAnswer
  public var at: Date

  init(host: String, message: String, answer: MessageAnswer, at: Date) {
    self.host = host
    self.message = message
    self.answer = answer
    self.at = at
  }

  init?(_ json: JSON) {
    guard let host = json.host.string, let message = json.message.string, let answer = MessageAnswer(json.body),
      let at = json.at.date
    else { return nil }
    self.init(host: host, message: message, answer: answer, at: at)
  }

  var json: JSON {
    ["host": .string(host), "message": .string(message), "body": answer.json, "at": at.milliseconds]
  }
}

/// The answers that wait on the phone, from the app and from the buttons of a notification. They go with the next link
/// to their computer. Every read goes to the defaults, so two owners always see the same list.
@MainActor
public struct TellOutbox {
  static let most = 50
  static let life: TimeInterval = 24 * 3600
  private static let key = "personalAnswers"

  private let defaults: UserDefaults
  private let now: () -> Date

  public init(defaults: UserDefaults = .standard, now: @escaping () -> Date = { .now }) {
    self.defaults = defaults
    self.now = now
  }

  private(set) var all: [TellAnswer] {
    get {
      let saved = defaults.data(forKey: Self.key).flatMap { try? JSON(data: $0) } ?? .null
      let oldest = now().addingTimeInterval(-Self.life)
      return saved.array.compactMap(TellAnswer.init).filter { $0.at > oldest }
    }
    nonmutating set {
      defaults.set(JSON.array(newValue.suffix(Self.most).map(\.json)).encodedData(), forKey: Self.key)
    }
  }

  public func waiting(for host: String) -> [TellAnswer] { all.filter { $0.host == host } }

  /// The newest answer to a message is the one that counts. A moment such as "in an hour" counts from now.
  public func add(_ answer: MessageAnswer, to message: String, host: String) {
    let kept = all.filter { $0.host != host || $0.message != message }
    all = kept + [TellAnswer(host: host, message: message, answer: answer.fixed(now: now()), at: now())]
  }

  public func remove(_ answer: TellAnswer) { all.removeAll { $0 == answer } }
  /// Another answer to `message` is on its way.
  func drop(message: String, host: String) { all.removeAll { $0.host == host && $0.message == message } }
  public func forget(host: String) { all.removeAll { $0.host == host } }

  /// Sends what waits for `host`, the oldest first. False when something still waits.
  @discardableResult
  func flush(host: String, over channel: any HostChannel) async -> Bool {
    for answer in waiting(for: host) {
      // A newer answer can have its place now.
      guard waiting(for: host).contains(answer) else { continue }
      do throws(RemoteError) {
        _ = try await channel.call("POST", "/api/personal/messages/\(answer.message)/answer", answer.answer.json)
        remove(answer)
      } catch {
        // The link is gone, or the time for the call is over.
        guard case .refused(_, _, let reason, let status) = error, reason != "aborted" else { return false }
        // The message is gone, or it can never take this answer. Another refusal can end, such as Personal that is off.
        if [400, 404, 422].contains(status) { remove(answer) }
      }
    }
    return waiting(for: host).isEmpty
  }

  /// A button of a notification, also while no window is open. No other computer opens for it.
  public func press(_ button: TellButton, on notice: PushNotice, vault: HostVault) async {
    guard let message = notice.messageId, let host = vault.hosts.first(where: { $0.id == notice.host }),
      let channel = vault.channel(for: host)
    else { return }
    // Kept first: iOS can stop the app at any moment.
    add(button.answer, to: message, host: host.id)
    await deliver(host: host.id, over: channel)
  }

  /// Sends what waits for `host` over a connection of its own, for a button of a notification while no window is open.
  /// The answers that do not go stay.
  @discardableResult
  public func deliver(
    host: String, over channel: any HostChannel, limit: Duration = .seconds(20),
    clock: any Clock<Duration> = ContinuousClock()
  ) async -> Bool {
    let work = Task {
      for await state in await channel.states() {
        switch state {
        case .online: return await flush(host: host, over: channel)
        case .offline(let problem, _) where !problem.canPass: return false
        case .connecting, .offline: continue
        }
      }
      return false
    }
    let end = Task {
      try? await clock.sleep(for: limit)
      work.cancel()
      await channel.stop()
    }
    await channel.start()
    let isSent = await work.value
    end.cancel()
    await channel.stop()
    return isSent
  }
}
