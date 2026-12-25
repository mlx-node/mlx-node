import LegatoKeys
import UIKit

/// The text field of the app behind the keyboard.
final class ProxyDocument: TextDocument {
  private weak var controller: UIInputViewController?
  /// Without a controller nothing changes, and each read has the same id.
  private let none = UUID()
  private(set) var states = 0

  init(_ controller: UIInputViewController) { self.controller = controller }

  /// UIKit calls the controller only when the app told its text, and not for the guess of the proxy.
  func hear() { states += 1 }

  private var proxy: (any UITextDocumentProxy)? { controller?.textDocumentProxy }

  /// UIKit says that there is always one, but between two fields it is nil, and reading the property ends the process.
  var id: UUID {
    proxy?.perform(#selector(getter: UITextDocumentProxy.documentIdentifier))?.takeUnretainedValue() as? UUID ?? none
  }
  var before: String? { proxy?.documentContextBeforeInput }
  var selected: String? { proxy?.selectedText }
  var after: String? { proxy?.documentContextAfterInput }
  func moveCursor(by offset: Int) { proxy?.adjustTextPosition(byCharacterOffset: offset) }
  func insert(_ text: String) { proxy?.insertText(text) }
  func deleteBackward() { proxy?.deleteBackward() }
}

/// The line "Tell it what to do" in the bar. The keys type into it as into any text field.
@Observable final class PromptDocument: TextDocument {
  let id = UUID()
  /// Nobody else changes it.
  let states = 0
  private(set) var text = ""
  /// In characters from the end.
  private(set) var distance = 0

  var head: String { String(text.dropLast(distance)) }
  var tail: String { String(text.suffix(distance)) }

  var before: String? { head }
  var selected: String? { nil }
  var after: String? { tail }

  func moveCursor(by offset: Int) {
    let way = offset > 0 ? String(decoding: Array(tail.utf16).prefix(offset), as: UTF16.self).count
      : -String(decoding: Array(head.utf16).suffix(-offset), as: UTF16.self).count
    distance = min(max(0, distance - way), text.count)
  }

  func insert(_ new: String) { text = head + new + tail }
  func deleteBackward() { text = head.dropLast() + tail }
}

extension Field {
  init(_ proxy: any UITextDocumentProxy) {
    let type = proxy.keyboardType ?? .default
    let kind: Kind =
      switch type {
      case .emailAddress: .email
      case .URL: .url
      case .twitter: .social
      case .webSearch: .search
      case .numberPad, .asciiCapableNumberPad: .number
      case .decimalPad: .decimal
      case .phonePad: .phone
      default: .text
      }
    let returnKey: Return =
      switch proxy.returnKeyType ?? .default {
      case .go: .go
      case .google, .search, .yahoo: .search
      case .send: .send
      case .next: .next
      case .done: .done
      case .join: .join
      case .route: .route
      case .continue: .continue
      case .emergencyCall: .call
      default: .enter
      }
    let content = (proxy.textContentType ?? nil)?.rawValue
    self.init(
      kind: kind, returnKey: returnKey, startsWithNumbers: type == .numbersAndPunctuation,
      isPrivate: proxy.isSecureTextEntry == true || type == .namePhonePad || type == .numbersAndPunctuation
        || Self.isPrivate(contentType: content),
      refusesCorrection: proxy.autocorrectionType == .no, refusesSpelling: proxy.spellCheckingType == .no)
  }
}

extension Capitalization {
  init(_ type: UITextAutocapitalizationType?) {
    self =
      switch type ?? .sentences {
      case .none: .none
      case .words: .words
      case .allCharacters: .all
      default: .sentences
      }
  }
}
