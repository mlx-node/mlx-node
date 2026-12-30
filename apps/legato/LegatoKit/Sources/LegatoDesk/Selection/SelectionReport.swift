#if os(macOS) && DEBUG
  import AppKit

  /// What Legato can read in one app, for the debug argument `-lookAt`. It has roles and lengths, and never a text.
  public enum SelectionReport {
    @MainActor
    public static func run(on bundleId: String, switches: Bool) async {
      let access = MacAccess()
      print("control: \(access.control), may control \(bundleId): \(access.mayControl(bundleId))")
      guard let app = NSRunningApplication.runningApplications(withBundleIdentifier: bundleId).first else {
        return print("not running")
      }
      let pid = app.processIdentifier
      print("process \(pid), Electron: \(ElectronSwitches.App(pid) != nil)")
      if switches {
        let isOn = await Elsewhere.run(within: .seconds(5), late: false) {
          AccessibleElement(app: pid, patience: 1).switchOn("AXManualAccessibility")
        }
        print("took the switch: \(isOn)")
      }
      // The pages need two seconds after the switch, and a person needs a moment to select something.
      for second in 0...6 {
        let lines = await Elsewhere.run(within: .seconds(8), late: ["no answer in 8 s"]) { look(pid) }
        print("— \(second) s, in front: \(NSWorkspace.shared.frontmostApplication?.processIdentifier == pid)")
        lines.forEach { print("  \($0)") }
        try? await Task.sleep(for: .seconds(1))
      }
    }

    private static func look(_ pid: pid_t) -> [String] {
      let app = AccessibleElement(app: pid, patience: 1)
      var lines = ["app: \(short(app, "AXRole")), read: \(words(FieldReader.read(in: app)))"]
      // Up from the element with the keys. An app that is not in front mostly names none.
      var next = (try? app.element("AXFocusedUIElement")) ?? nil
      for _ in 0..<12 {
        guard let element = next else { break }
        let names = ["AXRole", "AXSubrole", "ChromeAXNodeId", "AXSelectedTextRange", "AXSelectedTextMarkerRange"]
        lines.append(names.map { "\($0): \(short(element, $0))" }.joined(separator: ", "))
        next = (try? element.element("AXParent")) ?? nil
      }
      return lines
    }

    private static func short(_ element: any ForeignElement, _ name: String) -> String {
      do {
        return switch try element.value(name) {
        case .text(let text): name.hasSuffix("ole") ? text : "\(text.count) characters"
        case .number(let number): "\(number)"
        case .range(let range): "\(range)"
        case .frame(let frame): "\(frame)"
        case .element: "an element"
        case .marker: "a marker"
        }
      } catch { return "\(error)" }
    }

    private static func words(_ answer: FieldAnswer) -> String {
      guard case .selection(let found) = answer else { return "\(answer)" }
      let frame = found.frame.map { "\($0)" } ?? "none"
      return "\(found.text.count) characters, web \(found.isWeb), editable \(found.isEditable), frame \(frame)"
    }
  }
#endif
