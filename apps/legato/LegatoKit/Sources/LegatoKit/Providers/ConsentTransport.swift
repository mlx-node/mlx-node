/// The way to a company. A long text goes there in many requests, and the person can take the permission back before the
/// last one.
struct ConsentTransport: ModelTransport {
  let web: any ModelTransport
  let company: Provider
  let settings: SettingsStore

  func send(_ request: ModelRequest) async throws -> ModelReply {
    // The list of the models has no text in it.
    if request.method == "POST", await !isAllowed() { throw WritingProblem.needsConsent(company) }
    return try await web.send(request)
  }

  /// An extension learns only from the file what the person changed in the app.
  @MainActor private func isAllowed() -> Bool {
    settings.reload()
    return settings.settings.consents[company.rawValue] != nil
  }

  func told(_ error: any Error) -> any Error { web.told(error) }
}
