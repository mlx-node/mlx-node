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
