#if os(macOS)
  import AppKit
  import Carbon
  import LegatoKit
  import Testing

  @testable import LegatoDesk

  @MainActor
  struct AccessTests {
    /// The answers of the system, and what it was asked to show.
    @MainActor private final class Answers {
      var trusted: [MacAccess.Target] = []
      var asked: [MacAccess.Target] = []
      var opened: [String] = []
      var screenQuestions = 0
      var hasAsked = false

      func access(hasAppList: Bool) -> MacAccess {
        MacAccess(
          system: .init(
            hasAppList: hasAppList, isTrusted: { self.trusted.contains($0) }, ask: { self.asked.append($0) },
            mayReadScreen: { false },
            askForScreen: {
              self.screenQuestions += 1
              return false
            }, open: { self.opened.append($0.query() ?? "") }, askedForScreen: { self.hasAsked },
            rememberScreen: { self.hasAsked = true }))
      }
    }
    private let answers = Answers()

    @Test func beforeTheListOneAnswerIsForAllApps() {
      let access = answers.access(hasAppList: false)
      #expect(access.control == .none && !access.mayControl("com.example.notes"))
      answers.trusted = [.anyApp]
      #expect(access.control == .allApps && access.mayControl("com.example.notes"))
    }

    @Test func withTheListEachAppCounts() {
      let access = answers.access(hasAppList: true)
      answers.trusted = [.anyApp, .app("com.example.notes")]
      #expect(access.control == .someApps)
      #expect(access.mayControl("com.example.notes") && !access.mayControl("com.example.mail"))
      #expect(!access.mayControl(""))
      answers.trusted = [.anyApp, .allApps]
      #expect(access.control == .allApps)
    }

    @Test func legatoNeverAsksForTheOverrideOfAllApps() {
      let access = answers.access(hasAppList: true)
      access.askForControl()
      #expect(answers.asked.isEmpty && answers.opened == ["Privacy_Accessibility"])
      access.askForControl(of: "com.example.notes")
      #expect(answers.asked == [.app("com.example.notes")])
    }

    @Test func theSecondTimeThePageOpens() {
      let access = answers.access(hasAppList: false)
      access.askForControl()
      #expect(answers.asked == [.anyApp] && answers.opened.isEmpty)
      access.askForControl(of: "com.example.notes")
      #expect(answers.asked.count == 1 && answers.opened == ["Privacy_Accessibility"])
    }

    @Test func anAppThatIsAllowedGetsNoQuestionSoThePageOpens() {
      let access = answers.access(hasAppList: false)
      answers.trusted = [.anyApp]
      access.askForControl()
      #expect(answers.asked.isEmpty && answers.opened == ["Privacy_Accessibility"])
    }

    @Test func theScreenIsAskedForOnce() {
      #expect(answers.access(hasAppList: true).askForScreen())
      // Also after a restart.
      #expect(!answers.access(hasAppList: true).askForScreen())
      #expect(answers.screenQuestions == 1)
    }
  }

  @MainActor
  struct HotkeyTests {
    private let open = KeyShortcut(keyCode: UInt32(kVK_ANSI_L), modifiers: UInt32(controlKey | optionKey))
    private let other = KeyShortcut(keyCode: UInt32(kVK_ANSI_O), modifiers: UInt32(controlKey | optionKey))

    @MainActor private final class Keys {
      var registered: [KeyShortcut] = []
      var refused: [KeyShortcut] = []
      func hotkeys(taken: [KeyShortcut] = []) -> Hotkeys {
        Hotkeys(
          system: .init(taken: { taken }) { keys, _, _ in
            if self.refused.contains(keys) { return nil }
            self.registered.append(keys)
            return { self.registered.removeAll { $0 == keys } }
          })
      }
    }
    private let keys = Keys()

    private func problem(_ hotkeys: Hotkeys, _ keys: KeyShortcut, _ name: ShortcutName) -> ShortcutProblem? {
      do throws(ShortcutProblem) {
        try hotkeys.set(keys, for: name) {}
        return nil
      } catch { return error }
    }

    @Test func theRulesOfAShortcut() {
      let system = KeyShortcut(keyCode: UInt32(kVK_Space), modifiers: UInt32(cmdKey))
      let hotkeys = keys.hotkeys(taken: [system])
      #expect(problem(hotkeys, KeyShortcut(keyCode: 0, modifiers: UInt32(shiftKey)), .open) == .needsModifier)
      #expect(problem(hotkeys, KeyShortcut(keyCode: UInt32(kVK_F5), modifiers: 0), .open) == nil)
      #expect(problem(hotkeys, system, .open) == .usedBySystem)
      #expect(problem(hotkeys, open, .open) == nil)
      #expect(problem(hotkeys, open, .open) == nil)
      #expect(problem(hotkeys, open, .screenText) == .usedByLegato(.open))
      #expect(keys.registered == [open])
    }

    @Test func aShortcutThatFailsLeavesTheOldOne() throws {
      let hotkeys = keys.hotkeys()
      try hotkeys.set(open, for: .open) {}
      keys.refused = [other]
      #expect(problem(hotkeys, other, .open) == .failed)
      #expect(keys.registered == [open])
      try hotkeys.set(nil, for: .open) {}
      #expect(keys.registered.isEmpty)
    }

    @Test func aGlobeShortcutOfTheSystemIsAnotherOne() {
      func entry(_ modifiers: Int, _ isOn: Bool = true) -> [String: Any] {
        [kHISymbolicHotKeyCode: 3, kHISymbolicHotKeyModifiers: modifiers, kHISymbolicHotKeyEnabled: isOn]
      }
      #expect(Hotkeys.System.shortcut(of: entry(controlKey)) == KeyShortcut(keyCode: 3, modifiers: UInt32(controlKey)))
      #expect(Hotkeys.System.shortcut(of: entry(controlKey | 0x20000)) == nil)
      #expect(Hotkeys.System.shortcut(of: entry(controlKey, false)) == nil)
    }

    @Test func theWordsOfAShortcut() {
      let all = UInt32(controlKey | optionKey | shiftKey | cmdKey)
      #expect(open.words { _ in "l" } == "⌃⌥L")
      #expect(KeyShortcut(keyCode: UInt32(kVK_Space), modifiers: all).words { _ in " " } == "⌃⌥⇧⌘Space")
      #expect(KeyShortcut(keyCode: UInt32(kVK_F12), modifiers: 0).words { _ in "\u{10}" } == "F12")
      #expect(KeyShortcut(keyCode: 27, modifiers: UInt32(cmdKey)).words { _ in "ß" } == "⌘ß")
      #expect(KeyShortcut(keyCode: 90, modifiers: UInt32(cmdKey)).words { _ in nil } == "⌘F20")
      #expect(KeyShortcut(keyCode: 110, modifiers: UInt32(cmdKey)).words { _ in nil } == "⌘Key 110")
    }

    @Test func aPressedKeyBecomesAShortcut() throws {
      let event = try #require(
        NSEvent.keyEvent(
          with: .keyDown, location: .zero, modifierFlags: [.control, .option, .capsLock], timestamp: 0, windowNumber: 0,
          context: nil, characters: "l", charactersIgnoringModifiers: "l", isARepeat: false,
          keyCode: UInt16(kVK_ANSI_L)))
      #expect(KeyShortcut(event) == open)
    }
  }

  @MainActor
  struct ServiceTests {
    @Test func theTextOfTheServicesMenuComesAsItIs() {
      let fake = FakeBoard("Bring a warm coat.")
      var given: [DeskText] = []
      let provider = ServicesProvider(silently: { given.append($0) })
      provider.openInLegato(fake.board, userData: nil, error: nil)
      #expect(given.map(\.text) == ["Bring a warm coat."] && given.first?.way == .service)
      fake.copy("  \n")
      var error: NSString = ""
      provider.openInLegato(fake.board, userData: nil, error: &error)
      #expect(given.count == 1 && error.length > 0)
    }
  }
#endif
