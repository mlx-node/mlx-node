import LegatoKeys
import LegatoKit
import UIKit

/// The actions.
extension KeyboardModel {
  var actions: [WritingAction] { settings.actions.filter(\.isOfferedForWriting) }

  func refreshOffer(_ before: String) {
    var new: WritingAction?
    if prompt == nil, field.isWriting {
      let actions = actions
      new = KeywordTrigger.match(actions.map(\.keyword), before: before).map { actions[$0] }
    }
    if new != offer { offer = new }
  }

  func openActions() {
    if panel == .actions { return close() }
    guard hasFullAccess else { return open(.access) }
    run.clear()
    showActions()
    guard !proof.isConfirmed else { return }
    Task {
      // The person can be in another field than the one that the keyboard knows.
      _ = await prove()
      if panel == .actions || panel == .review { showActions() }
    }
  }

  private func showActions() {
    readSource()
    open(field.isWriting ? .actions : .review)
  }

  private func readSource() { source = ActionText(document.snapshot, start: textStart) }

  /// Each way to an action comes here, and the field can be another one than when the panel opened.
  func start(_ action: WritingAction) {
    Task {
      guard await prove(isAsked: true) else { return }
      guard field.isWriting else { return open(.review) }
      readSource()
      guard let source else { return open(.actions) }
      run.start(action, on: source.text)
      panel = .answer
    }
  }

  /// A tap on the action that a keyword offers. The keyword is no part of the text.
  func startOffer() {
    guard let action = offer, let keyword = action.keyword else { return }
    guard hasFullAccess else { return open(.access) }
    offer = nil
    Task {
      await document.waitForStep()
      let now = document.snapshot
      let end = now.before.utf16.count
      let start = now.before.dropLast(KeywordTrigger.length(of: keyword, before: now.before)).utf16.count
      let original = String(decoding: Array(now.before.utf16)[start..<end], as: UTF16.self)
      let edit = DocumentEdit(range: start..<end, original: original, replacement: "")
      let failure = await change { (editor) async throws(DocumentError) in
        try await editor.apply([edit], to: now.visible)
      }
      if let failure { return say(failure.words) }
      if document.snapshot.text.allSatisfy(\.isWhitespace) {
        readSource()
        open(.actions)
      } else {
        self.start(action)
      }
    }
  }

  /// Puts the answer into the text.
  func replace() {
    guard let source, source.canBeReplaced, run.phase == .done, !isReplacing else { return }
    let answer = run.answer
    isReplacing = true
    Task {
      defer { isReplacing = false }
      let failure = await change { (editor) async throws(DocumentError) in
        try await editor.replace(source.snapshot, with: answer)
      }
      if let failure {
        return say(failure == .changed ? "The text has changed. You can copy the answer." : failure.words)
      }
      // The same words as before are no step.
      if document.canUndo { showUndo() } else { canUndo = false }
      feel(.success)
      // The model wrote it, so it needs no check.
      gate.started(checkText.text)
      (review, problem) = (nil, nil)
      phase = .quiet
      close()
      run.clear()
    }
  }

  func backToActions() {
    run.clear()
    readSource()
    panel = .actions
  }

  // MARK: Tell it what to do

  func openPrompt() {
    let line = PromptDocument()
    prompt = line
    promptEditor = DocumentEditor(line, countsUnits: true)
    panel = .keys
    show(.letters)
    shift.reset()
    forgetKeys()
    followText("")
  }

  func closePrompt() {
    guard prompt != nil else { return }
    prompt = nil
    promptEditor = nil
    words = WordSuggestions()
    forgetKeys()
    shift.reset()
  }

  func cancelPrompt() {
    closePrompt()
    backToActions()
  }

  func sendPrompt() {
    guard let text = prompt?.text, !text.allSatisfy(\.isWhitespace) else { return }
    closePrompt()
    start(WritingAction(name: text, instruction: text))
  }
}
