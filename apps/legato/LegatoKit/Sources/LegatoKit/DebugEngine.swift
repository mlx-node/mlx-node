#if DEBUG
  import Foundation
  import PortatoKit

  /// The engine of a developer's machine in the place of a paired computer, for the app, the keyboard and the sheets in
  /// the simulator, and for the Mac app. The iPhone app writes ``key`` from its launch argument `-engineURL`. On a Mac
  /// the defaults have the launch arguments by themselves.
  enum DebugEngine {
    static let key = "engineURL"

    @MainActor private static var known: (address: String, connection: HostEngine, engine: PortatoEngine)?

    @MainActor static var isOn: Bool { address.flatMap(HostEngine.onThisMachine) != nil }

    private static var address: String? {
      #if os(macOS)
        UserDefaults.standard.string(forKey: key)
      #else
        UserDefaults(suiteName: LegatoGroup.id)?.string(forKey: key)
      #endif
    }

    @MainActor
    static func model(
      _ choice: ModelChoice, memory: ThinkingMemory, learned: @escaping @Sendable (PortatoEngine.Facts) -> Void
    ) -> PortatoModel? {
      guard let address, let connection = HostEngine.onThisMachine(address) else { return nil }
      if known?.address != address { known = (address, connection, PortatoEngine(learned: learned)) }
      return known.map { own in
        PortatoModel(
          hostId: key, hostName: "This Mac", choice: choice,
          transport: HostTransport(engine: own.connection, name: "This Mac"), engine: own.engine, memory: memory)
      }
    }
  }
#endif
