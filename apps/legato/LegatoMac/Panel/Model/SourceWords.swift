import LegatoDesk
import LegatoKit

extension AnswerSource {
  /// The person's own computer did the work, and no company got the text.
  var isOwn: Bool { provider == .portato }

  var symbol: String { isOwn ? "desktopcomputer" : "cloud" }

  /// The model, and where it is.
  var words: String {
    let name = model.flatMap { $0.isEmpty ? nil : $0 } ?? provider.name
    guard isOwn else { return "\(name), \(provider.company)" }
    guard let computer else { return "\(name), this Mac" }
    return isByWayOfThisMac ? "\(name), by way of \(computer)" : "\(name), \(computer)"
  }

  /// For VoiceOver and the help tag.
  var sentence: String {
    guard isOwn else { return "\(provider.company) got your text" }
    return computer.map { "Your text went to \($0)" } ?? "Your text stayed on this Mac"
  }
}

extension WritingProblem {
  /// Nobody got the text.
  var isBeforeSending: Bool {
    switch self {
    case .notSetUp, .needsConsent, .offline, .hostAway, .engineOff, .noModel, .notPaired, .sharingOff, .textTooLong:
      true
    default: false
    }
  }
}

extension SelectionProblem {
  /// Why Legato did not touch the clipboard, for a selection and for Replace.
  static let clipboardWords =
    "What you copied last is a secret or too big to put back, so Legato did not use the clipboard."
}

extension ReplaceOutcome {
  /// What the panel says after Replace. `app` is the name of the other app.
  func words(in app: String?) -> (text: String, tone: Tone) {
    let place = app.map { " in \($0)" } ?? ""
    return switch self {
    case .replaced: ("Replaced\(place)", .success)
    case .pasted: ("Pasted\(place). Have a look there: the app does not say what it did with it.", .warning)
    case .changed: ("Another text is selected\(place) now, so nothing was replaced. You can copy the answer.", .warning)
    case .refused:
      ("Legato cannot change the text\(place), so nothing was replaced. You can copy the answer.", .warning)
    case .clipboardNotSaved:
      (
        "Nothing was replaced. \(SelectionProblem.clipboardWords) Copy something else and try again. You can also copy "
          + "the answer.", .warning
      )
    }
  }
}
