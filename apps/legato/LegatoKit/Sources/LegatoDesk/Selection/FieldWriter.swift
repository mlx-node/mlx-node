#if os(macOS)
  import Foundation

  /// Puts a text in the place of a selection, in a field that lets it be set. Each call waits for the other app.
  enum FieldWriter {
    enum Result: Equatable {
      case replaced
      /// Something was sent, and nobody can say what came of it.
      case unsure
      /// Nothing was written: the field takes a text only as a paste.
      case needsPaste
      /// Nothing was written: another text is selected now, or the same words in another place.
      case changed
      case refused
    }

    static func write(
      _ new: String, over old: FieldSelection, tries: Int = 15, wait: Duration = .milliseconds(20)
    ) -> Result {
      let field = old.field
      switch FieldReader.read(field: field) {
      case .selection(let now):
        guard now.isStill(old) else { return .changed }
        guard now.isEditable else { return .refused }
        // An editor in a page keeps its text elsewhere, and Chromium says yes to a write and does nothing.
        if now.isWeb { return .needsPaste }
        do {
          guard try field.isSettable("AXSelectedText") else { return .needsPaste }
          try field.set("AXSelectedText", to: new)
        } catch {
          return switch error {
          case .refused: .refused
          case .silent: .unsure
          case .nothing: .needsPaste
          }
        }
        var last = Look.unknown
        for turn in 0..<tries {
          if turn > 0 { Thread.sleep(forTimeInterval: wait.seconds) }
          last = look(for: new, over: now)
          if last == .new { return .replaced }
        }
        // The app said yes and did nothing. The old text still stands there, selected, so a paste cannot write twice.
        return last == .old ? .needsPaste : .unsure
      case .nothing, .tooLong: return .changed
      case .secure, .refused, .silent: return .refused
      }
    }

    enum Look: Equatable {
      case new, old, unknown
      /// The app does not answer now, so it is busy.
      case silent
    }

    /// What stands in the place of `before` now.
    static func look(for new: String, over before: FieldSelection) -> Look {
      switch FieldReader.read(field: before.field) {
      case .selection(let now) where now.isStill(before): return .old
      case .silent: return .silent
      default: break
      }
      guard case .range(let place) = before.place else { return .unknown }
      do {
        let there = NSRange(location: place.location, length: new.utf16.count)
        guard let text = try before.field.text("AXStringForRange", for: .range(there)) else { return .unknown }
        return lines(text) == lines(new) ? .new : .unknown
      } catch { return error == .silent ? .silent : .unknown }
    }

    /// Some apps keep another sign for the end of a line than the one that they got.
    private static func lines(_ text: String) -> String {
      text.replacing("\r\n", with: "\n").replacing("\r", with: "\n").replacing("\u{2028}", with: "\n")
    }

    /// `new` with the spaces and line ends that stood around the old text. Three clicks on a paragraph also select the
    /// end of its line, and an answer has none, so the next paragraph would move up.
    static func keepingEdges(of old: String, in new: String) -> String {
      let head = old.prefix { $0.isWhitespace }
      guard head.count < old.count else { return new }
      let tail = String(old.reversed().prefix { $0.isWhitespace }.reversed())
      let middle = new.drop { $0.isWhitespace }.reversed().drop { $0.isWhitespace }.reversed()
      return middle.isEmpty ? new : head + String(middle) + tail
    }
  }
#endif
