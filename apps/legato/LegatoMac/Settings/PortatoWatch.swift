import AppKit
import LegatoKit
import SwiftUI

/// Portato on this Mac, for a page that shows it. It looks only while the page is open.
@MainActor @Observable
final class PortatoWatch {
  enum State: Equatable {
    /// The app is not on this Mac.
    case missing
    case closed
    /// Portato runs without its engine, or the engine starts now.
    case engineOff
    /// `by`: the engine of this other computer does the work.
    case ready(by: String?)
  }

  private(set) var state: State
  /// After "Open Portato", until the engine takes requests.
  private(set) var isOpening = false

  @ObservationIgnored private let look: () -> State
  @ObservationIgnored private var end: ContinuousClock.Instant?

  /// Both are other ones in a picture or a test.
  init(isOpening: Bool = false, look: @escaping () -> State) {
    self.look = look
    self.isOpening = isOpening
    state = look()
  }

  convenience init(_ portato: LocalPortato) {
    self.init {
      let status = portato.status
      if status.isReady { return .ready(by: status.remoteName) }
      let isOpen = !NSRunningApplication.runningApplications(withBundleIdentifier: LocalPortato.bundleId).isEmpty
      return isOpen ? .engineOff : Self.place == nil ? .missing : .closed
    }
  }

  /// Until the task ends.
  func follow() async {
    while !Task.isCancelled {
      refresh()
      try? await Task.sleep(for: .seconds(1))
    }
  }

  func refresh() {
    let now = look()
    if now != state { state = now }
    if isOpening, isReady || end.map({ ContinuousClock.now > $0 }) == true { isOpening = false }
  }

  var isReady: Bool { if case .ready = state { true } else { false } }

  /// Starts it without taking the front. When it runs already, its window comes up: only there the engine can start.
  func open() {
    guard let place = Self.place else { return }
    let isRunning = state == .engineOff
    isOpening = !isRunning
    // Portato starts its engine by itself, unless the person turned that off.
    end = .now + .seconds(60)
    let how = NSWorkspace.OpenConfiguration()
    how.activates = isRunning
    NSWorkspace.shared.openApplication(at: place, configuration: how)
  }

  private static var place: URL? { NSWorkspace.shared.urlForApplication(withBundleIdentifier: LocalPortato.bundleId) }

  static let website = URL(string: "https://portato.si")
}

extension DeskModel {
  /// Portato on this Mac as the engine sees it.
  func portatoWatch() -> PortatoWatch {
    if let portato = (engine as? LiveWritingEngine)?.localPortato { return PortatoWatch(portato) }
    // Canned answers.
    return PortatoWatch { .closed }
  }
}

extension PortatoWatch {
  var badge: (text: String, tone: Tone) {
    if isOpening { return ("Starting", .warning) }
    return switch state {
    case .missing: ("Not installed", .neutral)
    case .closed: ("Not open", .neutral)
    case .engineOff: ("Engine is off", .warning)
    case .ready: ("Ready", .success)
    }
  }

  /// What it means for the person, or what helps.
  var detail: String {
    if isOpening { return "The engine starts. This can take a minute." }
    return switch state {
    case .missing: "Portato is a free app that runs models on your own Mac."
    case .closed: "Free and private. Nothing leaves this Mac."
    case .engineOff: "Portato is open. Start its engine there."
    case .ready(nil): "Free and private. Nothing leaves this Mac."
    case .ready(let name?): "Portato here uses the engine of \(name), so your texts go there."
    }
  }
}
