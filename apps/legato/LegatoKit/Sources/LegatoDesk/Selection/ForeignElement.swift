#if os(macOS)
  import ApplicationServices

  /// Why a question to another app has no answer.
  enum ElementProblem: Error, Equatable {
    /// Legato may not control this app.
    case refused
    /// The app did not answer in time, or it is gone.
    case silent
    /// The element does not know the attribute, or has no value for it now.
    case nothing
  }

  /// A value that only the app that made it can read, such as a place in a web page.
  struct Marker: @unchecked Sendable, Hashable {
    // Safe: these values never change.
    let ref: CFTypeRef
    static func == (one: Self, other: Self) -> Bool { CFEqual(one.ref, other.ref) }
    func hash(into hasher: inout Hasher) { hasher.combine(CFHash(ref)) }
  }

  enum ElementValue: Sendable {
    case text(String)
    case number(Int)
    case range(NSRange)
    /// From the top left corner of the first screen.
    case frame(CGRect)
    case element(any ForeignElement)
    case marker(Marker)
  }

  /// One element of another app. Each call waits for that app, so none is made on the main thread.
  protocol ForeignElement: Sendable {
    func value(_ name: String) throws(ElementProblem) -> ElementValue
    func value(_ name: String, for parameter: ElementValue) throws(ElementProblem) -> ElementValue
    func canSet(_ name: String) throws(ElementProblem) -> Bool
    func set(_ name: String, to text: String) throws(ElementProblem)
    /// False: the app did not take it, so it can be tried again.
    func switchOn(_ name: String) -> Bool
    /// Asks nobody.
    func isSame(as other: any ForeignElement) -> Bool
  }

  extension ForeignElement {
    /// Nil when the element has none. Throws only when no other question makes sense either.
    func find(_ name: String) throws(ElementProblem) -> ElementValue? {
      do { return try value(name) } catch {
        if error == .nothing { return nil }
        throw error
      }
    }

    func find(_ name: String, for parameter: ElementValue) throws(ElementProblem) -> ElementValue? {
      do { return try value(name, for: parameter) } catch {
        if error == .nothing { return nil }
        throw error
      }
    }

    func text(_ name: String) throws(ElementProblem) -> String? {
      if case .text(let text)? = try find(name) { text } else { nil }
    }

    func text(_ name: String, for parameter: ElementValue) throws(ElementProblem) -> String? {
      if case .text(let text)? = try find(name, for: parameter) { text } else { nil }
    }

    func frame(_ name: String, for parameter: ElementValue) throws(ElementProblem) -> CGRect? {
      if case .frame(let frame)? = try find(name, for: parameter) { frame } else { nil }
    }

    func element(_ name: String) throws(ElementProblem) -> (any ForeignElement)? {
      if case .element(let element)? = try find(name) { element } else { nil }
    }

    func isSettable(_ name: String) throws(ElementProblem) -> Bool {
      do { return try canSet(name) } catch {
        if error == .nothing { return false }
        throw error
      }
    }
  }

  /// An element through the Accessibility calls of the system.
  struct AccessibleElement: ForeignElement, @unchecked Sendable {
    // Safe: the reference never changes, and the calls can come from any thread.
    private let ref: AXUIElement
    private let patience: Float

    /// The time counts for each call. After it, the call fails and the app keeps its work.
    init(app pid: pid_t, patience: Float) { self.init(AXUIElementCreateApplication(pid), patience: patience) }

    init(_ ref: AXUIElement, patience: Float) {
      self.ref = ref
      self.patience = patience
      // It counts for this reference only, and not for the elements that come from it.
      AXUIElementSetMessagingTimeout(ref, patience)
    }

    func value(_ name: String) throws(ElementProblem) -> ElementValue {
      var value: CFTypeRef?
      try check(AXUIElementCopyAttributeValue(ref, name as CFString, &value))
      return try wrap(value)
    }

    func value(_ name: String, for parameter: ElementValue) throws(ElementProblem) -> ElementValue {
      let asked: CFTypeRef
      switch parameter {
      case .range(let range):
        var range = CFRange(location: range.location, length: range.length)
        guard let value = AXValueCreate(.cfRange, &range) else { throw .nothing }
        asked = value
      case .marker(let marker): asked = marker.ref
      case .text, .number, .frame, .element: throw .nothing
      }
      var value: CFTypeRef?
      try check(AXUIElementCopyParameterizedAttributeValue(ref, name as CFString, asked, &value))
      return try wrap(value)
    }

    func canSet(_ name: String) throws(ElementProblem) -> Bool {
      var can = DarwinBoolean(false)
      try check(AXUIElementIsAttributeSettable(ref, name as CFString, &can))
      return can.boolValue
    }

    func set(_ name: String, to text: String) throws(ElementProblem) {
      try check(AXUIElementSetAttributeValue(ref, name as CFString, text as CFString))
    }

    func switchOn(_ name: String) -> Bool {
      AXUIElementSetAttributeValue(ref, name as CFString, kCFBooleanTrue) == .success
    }

    func isSame(as other: any ForeignElement) -> Bool { (other as? Self).map { CFEqual(ref, $0.ref) } ?? false }

    private func check(_ error: AXError) throws(ElementProblem) {
      switch error {
      case .success: return
      case .apiDisabled: throw .refused
      case .cannotComplete: throw .silent
      default: throw .nothing
      }
    }

    private func wrap(_ value: CFTypeRef?) throws(ElementProblem) -> ElementValue {
      guard let value else { throw .nothing }
      let type = CFGetTypeID(value)
      if type == CFStringGetTypeID(), let text = value as? String { return .text(text) }
      if type == CFNumberGetTypeID(), let number = value as? Int { return .number(number) }
      if type == AXUIElementGetTypeID() {
        return .element(Self(unsafeDowncast(value, to: AXUIElement.self), patience: patience))
      }
      guard type == AXValueGetTypeID() else { return .marker(Marker(ref: value)) }
      let packed = unsafeDowncast(value, to: AXValue.self)
      var range = CFRange()
      if AXValueGetValue(packed, .cfRange, &range), range.location >= 0, range.length >= 0 {
        return .range(NSRange(location: range.location, length: range.length))
      }
      var frame = CGRect.zero
      if AXValueGetValue(packed, .cgRect, &frame) { return .frame(frame) }
      throw .nothing
    }
  }
#endif
