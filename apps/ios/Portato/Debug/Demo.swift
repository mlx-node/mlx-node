#if DEBUG
  import PortatoKit
  import SwiftUI

  /// `-demo` runs the app on fixed data that looks like a paired computer. `-demoScreen <name>` opens one screen.
  /// The demo that people open with "Try the demo" is in PortatoKit.
  enum Demo {
    static let isOn = ProcessInfo.processInfo.arguments.contains("-demo")
    static let screen: String = {
      let arguments = ProcessInfo.processInfo.arguments
      guard isOn, let index = arguments.firstIndex(of: "-demoScreen"), index + 1 < arguments.count else { return "" }
      return arguments[index + 1]
    }()

    static let host = SavedHost(
      id: "9f3c21d07a5e4b8812ac56e0d4f7b901", name: "Studio Mac", addresses: ["192.168.1.42"],
      port: 8443, fingerprint: "", identityPublicKeyPem: "", deviceKind: "mac", hasRelay: true, pairedAt: .now)

    static func portato() -> Portato {
      let picture = UIImage(named: "Mascot")?.jpegData(compressionQuality: 0.8) ?? Data()
      return Portato(demo: .debug(host: host, picture: picture, screen: screen.isEmpty ? "start" : screen))
    }

    static func route(_ navigator: Navigator, _ session: HostSession) {
      guard isOn else { return }
      switch screen {
      case let name where name.hasPrefix("personal"): navigator.pick(.personal)
      case "engine", "engine-stopped": navigator.pick(.engine)
      case let name where name.hasPrefix("images"):
        navigator.pick(.images)
        if name == "images-picture" { session.images.open("demo-picture-1") }
      case let name where name.hasPrefix("chat-"): navigator.go(to: .conversation(name), in: .chat)
      case "work", "new-work", "folder", "folder-browser", "sidebar-work": navigator.go(to: .new, in: .work)
      case let name where name.hasPrefix("work-"): navigator.go(to: .conversation(name), in: .work)
      default: navigator.go(to: .new, in: .chat)
      }
      navigator.isSettingsOpen = screen == "settings"
      navigator.isSidebarOpen = screen.hasPrefix("sidebar")
    }

    /// The transcript index of the tool call whose sheet opens at once.
    static var openTool: Int? { screen == "work-diff" ? 5 : screen == "work-output" ? 6 : nil }

    static var pairing: String? { screen.hasPrefix("pair") ? screen : nil }
    static var isLegato: Bool { screen.hasPrefix("legato") }
  }

  /// The question of Legato: `legato`, `legato-several`, `legato-working`, `legato-done`, and `legato-` with a problem:
  /// `away`, `off`, `unpaired`, `old`, `keychain`, `refused`. Allow works for a moment and then goes to the last page.
  struct DemoLegatoView: View {
    @State private var stage: LegatoAccess.Stage? = Self.first
    @State private var picked = Demo.host

    private static let spark = SavedHost(
      id: "2b7de4410c9f4f6fa1d35c08e96b7a12", name: "Workshop Spark", addresses: ["192.168.1.43"], port: 8443,
      fingerprint: "", identityPublicKeyPem: "", deviceKind: "dgx-spark", hasRelay: true, pairedAt: .now)

    private static var first: LegatoAccess.Stage {
      switch Demo.screen {
      case "legato-working", "legato-several-working": .working
      case "legato-done": .given
      case "legato-away", "legato-several-away": .failed(.noAnswer)
      case "legato-off": .failed(.sharingOff)
      case "legato-unpaired": .failed(.notPaired)
      case "legato-old": .failed(.outdated)
      case "legato-keychain": .failed(.notStored)
      case "legato-refused": .failed(.refused)
      default: .asking
      }
    }

    var body: some View {
      Theme.background.ignoresSafeArea()
        .sheet(isPresented: Binding(get: { stage != nil }, set: { if !$0 { stage = nil } })) {
          LegatoSheet(
            stage: stage, hosts: Demo.screen.hasPrefix("legato-several") ? [Demo.host, Self.spark] : [Demo.host],
            host: picked, pick: { (picked, stage) = ($0, .asking) },
            allow: {
              stage = .working
              Task {
                try? await Task.sleep(for: .seconds(1.5))
                if stage == .working { stage = .given }
              }
            }, close: { stage = nil })
        }
    }
  }

  /// The pairing screens on fixed stages.
  struct DemoPairView: View {
    let stage: String
    @State private var vault = HostVault()
    @State private var value: PairingFlow.Stage?

    private var hosts: [NearbyHost] {
      if stage == "pair-empty" || stage == "pair-denied" { return [] }
      return [
        NearbyHost(id: "1", name: "Studio Mac", deviceKind: "mac", canPair: true),
        NearbyHost(id: "2", name: "spark-living-room", deviceKind: "dgx-spark", canPair: true),
        NearbyHost(id: "3", name: "Office Mac", deviceKind: "mac", canPair: false),
      ]
    }

    private var fixed: PairingFlow.Stage? {
      let name = "Studio Mac"
      switch stage {
      case "pair-reaching": return .reaching(name: name)
      case "pair-asking": return .asking(name: name, until: .now + 112)
      case "pair-codes", "pair-typed": return .codes(name: name, until: .now + 112, problem: nil)
      case "pair-wrong": return .codes(name: name, until: .now + 18, problem: .wrongPin)
      case "pair-done": return .paired(Demo.host)
      case "pair-failed": return .failed(.denied)
      case "pair-engine-only": return .failed(.engineOnly)
      default: return nil
      }
    }

    var body: some View {
      PairStart(vault: vault, hosts: hosts, isDenied: stage == "pair-denied", isFirstRun: true, tryDemo: {}) {
        _ in
        value = .reaching(name: "Studio Mac")
        Task {
          try? await Task.sleep(for: .seconds(1.2))
          value = .asking(name: "Studio Mac", until: .now + 120)
          try? await Task.sleep(for: .seconds(2))
          value = .codes(name: "Studio Mac", until: .now + 120, problem: nil)
        }
      }
      .onAppear { value = fixed }
      .sheet(isPresented: Binding(get: { value != nil }, set: { if !$0 { value = nil } })) {
        PairStages(
          stage: value ?? .idle, asked: "Studio Mac", foundCode: stage == "pair-typed" ? nil : "4F7A-09C2",
          submit: { _, pin in
            value = .checking(name: "Studio Mac")
            Task {
              try? await Task.sleep(for: .seconds(1))
              value =
                pin == "123456"
                ? .paired(Demo.host) : .codes(name: "Studio Mac", until: .now + 60, problem: .wrongPin)
            }
          }, again: { value = .reaching(name: "Studio Mac") }, close: { value = nil }, start: { _ in value = nil })
      }
    }
  }
#endif
