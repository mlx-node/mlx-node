import Foundation

/// Why the model gave no answer. The views have the words for each one.
public enum WritingProblem: Error, Sendable, Equatable {
  /// No provider picked yet, or its key or its computer is gone.
  case notSetUp
  /// The person did not allow this provider to get their text yet.
  case needsConsent(Provider)
  case offline
  case timeout
  case wrongKey(Provider)
  case noCredit(Provider)
  case rateLimited(Provider, retryAfter: Duration?)
  case overloaded(Provider)
  case modelNotFound(Provider, model: String)
  case regionNotSupported(Provider)
  case textTooLong
  /// The model did not want to do it.
  case declined
  /// The model gave an answer that is no use, such as an empty one.
  case badAnswer
  /// The paired computer does not answer.
  case hostAway(name: String)
  /// The computer answers, and its engine is off, is starting, or has no model.
  case engineOff(name: String)
  case engineStarting(name: String)
  case noModel(name: String)
  /// The computer does not know this device any more.
  case notPaired(name: String)
  case sharingOff(name: String)
  case other(String)
}
