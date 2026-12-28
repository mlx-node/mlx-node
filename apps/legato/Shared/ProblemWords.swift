import LegatoKit

nonisolated extension Provider {
  var name: String {
    switch self {
    case .portato: "Portato"
    case .claude: "Claude"
    case .openAI: "OpenAI"
    case .gemini: "Gemini"
    }
  }
  /// Who gets the text.
  var company: String {
    switch self {
    case .portato: "your own computer"
    case .claude: "Anthropic"
    case .openAI: "OpenAI"
    case .gemini: "Google"
    }
  }
}

nonisolated extension WritingProblem {
  /// Short enough for the bar of the keyboard.
  var title: String {
    #if os(macOS)
      if isPortatoClosed { return "Portato is not open" }
      if case .noModel = self, isOnThisMac { return "This Mac has no model" }
    #endif
    return switch self {
    case .notSetUp: "Pick a model first"
    case .needsConsent(let provider): "Allow \(provider.company) to get your text"
    case .offline: "No internet connection"
    case .timeout: "The model took too long"
    case .wrongKey(let provider): "\(provider.name) refused the key"
    case .noCredit(let provider): "No credit left at \(provider.name)"
    case .rateLimited(let provider, _): "\(provider.name) asks for a pause"
    case .overloaded(let provider): "\(provider.name) is busy"
    case .modelNotFound(_, let model): "\(model) is not available"
    case .regionNotSupported(let provider): "\(provider.name) does not work in your region"
    case .textTooLong: "The text is too long"
    case .declined: "The model did not want to do this"
    case .badAnswer: "The answer was no use"
    case .hostAway(let name): "\(name) does not answer"
    case .engineOff(let name): "The engine on \(name) is off"
    case .engineStarting(let name): "The engine on \(name) is starting"
    case .noModel(let name): "\(name) has no model"
    case .notPaired(let name): "\(name) does not know this device"
    case .sharingOff(let name): "Sharing is off on \(name)"
    case .other: "That did not work"
    }
  }

  /// What the person can do about it.
  var advice: String {
    #if os(macOS)
      if let words = adviceInApp { return words }
    #endif
    return switch self {
    case .notSetUp: "Open Legato, and connect your computer or add an API key."
    case .needsConsent: "Open Legato, and allow it in Settings."
    case .offline: "Check the connection. Spelling and your own words still work."
    case .timeout, .overloaded: "Try again in a moment."
    case .wrongKey: "Open Legato, and enter the key again in Settings."
    case .noCredit(let provider): "Add credit to your \(provider.company) account, or pick another model in Legato."
    case .rateLimited: "You sent many requests. Wait a minute, then try again."
    case .modelNotFound: "Open Legato, and pick another model in Settings."
    case .regionNotSupported: "Pick another model in Legato."
    case .textTooLong: "Select a part of the text."
    case .declined: "Try other words, or another action."
    case .badAnswer: "Try again. When it happens often, pick a larger model."
    case .hostAway: "Check that the computer is on and that Portato runs there."
    case .engineOff: "Start the engine in Portato on that computer."
    case .engineStarting: "This can take a minute."
    case .noModel: "Download a model in Portato on that computer."
    case .notPaired: "Open Legato, and connect the computer again."
    case .sharingOff: "In Portato on that computer, open Settings › Remote and turn on sharing."
    case .other(let message): message
    }
  }

  #if os(macOS)
    /// The settings are a click away, and the engine can be on this Mac.
    private var adviceInApp: String? {
      switch self {
      case .notSetUp: "Connect Portato or add an API key in Settings."
      case .needsConsent: "Allow it in Settings."
      case .offline: "Check the connection, then try again."
      case .wrongKey: "Enter the key again in Settings."
      case .noCredit(let provider): "Add credit to your \(provider.company) account, or pick another model."
      case .modelNotFound, .regionNotSupported: "Pick another model in Settings."
      case .notPaired: "Pair the computer again in Settings."
      case .hostAway where isPortatoClosed: "Open it, and try again."
      case .engineOff where isOnThisMac: "Start the engine in Portato."
      case .noModel where isOnThisMac: "Download a model in Portato."
      default: nil
      }
    }
  #endif

  /// The app has the page that fixes it.
  var isFixedInApp: Bool {
    switch self {
    case .notSetUp, .needsConsent, .wrongKey, .noCredit, .modelNotFound, .regionNotSupported, .notPaired: true
    default: false
    }
  }
}
