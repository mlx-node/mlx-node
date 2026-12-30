#if os(macOS)
  import Foundation

  /// What is selected in a field of another app.
  struct FieldSelection: Sendable {
    /// Where the text stands, to know the same selection again.
    enum Place: Hashable, Sendable { case range(NSRange), marker(Marker), unknown }

    var text: String
    var place: Place
    /// From the top left corner of the first screen, as Accessibility has it.
    var frame: CGRect?
    var isEditable: Bool
    /// A web page. Chromium says the text without its line breaks, and an editor in a page can say only the begin and
    /// the end of a long one. So `text` is good to know the selection again, and the real one comes from a Copy.
    var isWeb = false
    var field: any ForeignElement

    /// The same words in the same place, and not only the same words.
    func isStill(_ old: Self) -> Bool {
      place != .unknown && place == old.place && text == old.text && field.isSame(as: old.field)
    }
  }

  enum FieldAnswer: Sendable {
    case selection(FieldSelection)
    /// `isSure`: a field that takes part said that nothing is selected. Else the app only does not say it.
    case nothing(isSure: Bool)
    case secure
    case tooLong
    /// Legato may not control the app.
    case refused
    /// The app does not answer.
    case silent
  }

  /// Reads the selection of an app. Each call waits for that app.
  enum FieldReader {
    /// How far up the web page of an element is looked for.
    private static let climb = 8

    static func read(in app: any ForeignElement) -> FieldAnswer {
      answer { () throws(ElementProblem) in
        guard let field = try app.element("AXFocusedUIElement") else { return .nothing(isSure: false) }
        return try read(field)
      }
    }

    static func read(field: any ForeignElement) -> FieldAnswer {
      answer { () throws(ElementProblem) in try read(field) }
    }

    private static func answer(_ work: () throws(ElementProblem) -> FieldAnswer) -> FieldAnswer {
      do { return try work() } catch {
        return switch error {
        case .refused: .refused
        case .silent: .silent
        case .nothing: .nothing(isSure: false)
        }
      }
    }

    private static func read(_ field: any ForeignElement) throws(ElementProblem) -> FieldAnswer {
      // Before any text of the field.
      let secure = "AXSecureTextField"
      if try field.text("AXSubrole") == secure { return .secure }
      if try field.text("AXRole") == secure { return .secure }

      var marker: Marker?
      if case .marker(let known)? = try field.find("AXSelectedTextMarkerRange") { marker = known }
      let isWeb = try marker != nil ? true : field.find("ChromeAXNodeId") != nil
      if let answer = try plain(field, isWeb: isWeb, marker) { return answer }
      if let answer = try page(field) { return answer }

      // A native field that lets its selection be set also knows its selection. An editor in a page draws its own text
      // and keeps the keys in an empty field, so it says "nothing" while something is selected.
      if !isWeb, try field.find("AXSelectedTextRange") != nil, try field.isSettable("AXSelectedText") {
        return .nothing(isSure: true)
      }
      return .nothing(isSure: false)
    }

    /// A field with a text of its own, native or in a page. Nil: nothing is selected, or the element has no text.
    private static func plain(
      _ field: any ForeignElement, isWeb: Bool, _ marker: Marker?
    ) throws(ElementProblem) -> FieldAnswer? {
      var range: NSRange?
      if case .range(let known)? = try field.find("AXSelectedTextRange") { range = known }
      if let range, isHopeless(range.length) { return .tooLong }
      var text = try field.text("AXSelectedText") ?? ""
      if text.isEmpty, let range, range.length > 0 {
        text = try field.text("AXStringForRange", for: .range(range)) ?? ""
      }
      guard text.contains(where: { !$0.isWhitespace }) else { return nil }
      guard text.count <= DeskLimits.characters else { return .tooLong }
      var place = marker.map(FieldSelection.Place.marker) ?? .unknown
      var frame: CGRect?
      if let range, range.length > 0 {
        place = .range(range)
        frame = try field.frame("AXBoundsForRange", for: .range(range))
      }
      // The parts of a page around a text know its range, and give an empty frame for it.
      if frame?.isEmpty != false, let marker {
        frame = try field.frame("AXBoundsForTextMarkerRange", for: .marker(marker)) ?? frame
      }
      // Nobody could say later whether the same words in another place are selected.
      let canChange = try place == .unknown ? false : isEditable(field)
      return .selection(
        FieldSelection(text: text, place: place, frame: frame, isEditable: canChange, isWeb: isWeb, field: field))
    }

    /// Web pages: they give the selection as a range between two markers, and not as numbers.
    private static func page(_ field: any ForeignElement) throws(ElementProblem) -> FieldAnswer? {
      var next: (any ForeignElement)? = field
      for _ in 0..<climb {
        guard let element = next else { return nil }
        guard case .marker(let marker)? = try element.find("AXSelectedTextMarkerRange") else {
          next = try element.element("AXParent")
          continue
        }
        let range = ElementValue.marker(marker)
        if case .number(let length)? = try element.find("AXLengthForTextMarkerRange", for: range), isHopeless(length) {
          return .tooLong
        }
        let text = try element.text("AXStringForTextMarkerRange", for: range) ?? ""
        guard text.contains(where: { !$0.isWhitespace }) else { return nil }
        guard text.count <= DeskLimits.characters else { return .tooLong }
        return .selection(
          FieldSelection(
            text: text, place: .marker(marker), frame: try element.frame("AXBoundsForTextMarkerRange", for: range),
            isEditable: try isEditable(field), isWeb: true, field: field))
      }
      return nil
    }

    /// So long in UTF-16 that nobody has to move the text to count its characters.
    private static func isHopeless(_ length: Int) -> Bool { length > 4 * DeskLimits.characters }

    private static func isEditable(_ field: any ForeignElement) throws(ElementProblem) -> Bool {
      if try field.isSettable("AXSelectedText") { return true }
      if try field.find("AXSelectedTextMarkerRange") != nil {
        // A page never lets the text be set, and its range only where a person can type.
        if try field.element("AXHighestEditableAncestor") != nil { return true }
        return try field.isSettable("AXSelectedTextRange")
      }
      // A native text that can only be read also lets its range be set, so the range says nothing here.
      guard let role = try field.text("AXRole"), role.hasPrefix("AXText") || role == "AXComboBox" else { return false }
      return try field.isSettable("AXValue")
    }
  }
#endif
