import LegatoKit

/// What a company says about a key, before Legato stores it or later.
nonisolated enum KeyAnswer: Equatable {
  /// It works. The note says what is still wrong with the account.
  case good(note: String?)
  case refused(String)

  /// `isSaved`: Legato has the key already, and keeps it.
  init(_ problem: WritingProblem?, of provider: Provider, isSaved: Bool = false) {
    let end = isSaved ? "" : " The key was not saved."
    self =
      switch problem {
      case nil: .good(note: nil)
      // The company knows the key, so it is worth keeping.
      case .noCredit: .good(note: "The key works, and the account has no credit. Add some at \(provider.company).")
      case .rateLimited, .overloaded:
        .good(note: "The key is saved. \(provider.name) is busy now, so try it in a minute.")
      case .wrongKey: .refused("\(provider.name) refused this key. Copy the whole key again, or make a new one.")
      case .offline: .refused("There is no internet connection, so the key could not be checked.\(end)")
      case .other(let message): .refused(message + end)
      case let other?: .refused("\(other.title).\(end)")
      }
  }

  var note: String? { if case .good(let note) = self { note } else { nil } }

  @MainActor
  static func ask(
    _ engine: any WritingEngine, about key: String, of provider: Provider, isSaved: Bool = false
  ) async -> KeyAnswer {
    do {
      try await engine.test(key: key, for: provider)
      return KeyAnswer(nil, of: provider)
    } catch {
      return KeyAnswer(WritingProblem(error), of: provider, isSaved: isSaved)
    }
  }
}
