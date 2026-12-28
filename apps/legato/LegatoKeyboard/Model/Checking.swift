import Foundation
import LegatoKeys
import LegatoKit
import UIKit

/// The corrections.
extension KeyboardModel {
  var corrections: [Correction] { review?.corrections ?? [] }

  var checkText: CheckText { CheckText(document.snapshot, start: textStart) }

  // MARK: Where the cursor is

  /// No text leaves the keyboard before the app said where the cursor is, and in which field: see ``TextProof``.
  /// `isAsked`: the person waits for it.
  func prove(isAsked: Bool = false) async -> Bool {
    if proof.isConfirmed { return true }
    let old = document.snapshot
    // Nothing brings a selection back, and the app told it.
    if old.hasSelection || old.visible.isEmpty { return isAsked }
    guard prompt == nil, proofWork != nil || !document.isBusy else { return false }
    if await !ask(orGiveUp: true), isAsked { say("Tap in the text, then try again") }
    // A key makes it a guess again, and the next pause brings the check.
    waitingKeys.run()
    return proof.isConfirmed
  }

  /// Makes the app tell its text. False: it told nothing, as an empty field does. `orGiveUp`: then no check comes any
  /// more by itself.
  func ask(orGiveUp: Bool = false) async -> Bool {
    let old = document.snapshot
    // During the step the text looks like that of another place.
    let isFirst = proofWork == nil
    // A task of its own: the pauses in a cancelled one are no pauses.
    let work = proofWork ?? Task { [document] in await document.prove() }
    proofWork = work
    let isTold = await work.value
    proofWork = nil
    let now = document.snapshot
    if isTold {
      proof.confirm(now)
      trail.warm(at: .now)
      // The keys wait for this text, so another one before the cursor is that of another field.
      if !now.before.hasSuffix(ownWord) || isFirst && !now.isAtPlace(of: old) { forgetKeys() }
    } else if orGiveUp {
      proof.giveUp()
    }
    if now != old { documentChanged() }
    return isTold
  }

  // MARK: The check

  /// Who has Review open wants to know it of each sentence.
  private var asksForChecks: Bool { settings.checksWhileTyping || panel == .review }

  /// Review marks nothing in the text of the app, so it also reads a field that wants no marked words.
  var checkedField: Field {
    var field = field
    if panel == .review { field.refusesSpelling = false }
    return field
  }

  /// In a private field, too: the person can be in another one by now.
  private var isCheckWorthIt: Bool {
    guard field.isWriting else { return !proof.isConfirmed }
    return asksForChecks && gate.wants(checkText.text, in: checkedField)
  }

  /// After the pause, when the settings allow it.
  func scheduleCheck() {
    checkWait?.cancel()
    guard isCheckWorthIt else { return }
    checkWait = Task { [weak self] in
      while let wait = self?.gate.wait(at: .now), wait > .zero {
        try? await Task.sleep(for: wait)
        if Task.isCancelled { return }
      }
      await self?.checkAfterPause()
    }
  }

  private func checkAfterPause() async {
    // Without Review nobody asked for it, so the step of the cursor must not close a menu of the app, or make VoiceOver
    // read a letter.
    let canStep = panel == .review || proof.canStep && !UIAccessibility.isVoiceOverRunning
    guard isCheckWorthIt, proof.isConfirmed || canStep else { return }
    if await prove(), asksForChecks { check() }
  }

  /// The person wants it now, also when the text was checked before.
  func askForCheck() {
    if asksModel, field.isWriting, !isSelectionCut { phase = .working }
    Task {
      let isRunning = await prove(isAsked: true) && check(isAsked: true)
      if !isRunning, phase == .working { phase = .quiet }
    }
  }

  /// Only after ``prove(isAsked:)``. False: there is nothing to check.
  @discardableResult private func check(isAsked: Bool = false) -> Bool {
    guard prompt == nil, !document.isBusy, field.isWriting else { return false }
    guard !document.snapshot.isCut else { return false }
    let check = checkText
    let text = check.text
    if isAsked { gate.forget() }
    guard CheckGate.isEnough(text) else {
      if review != nil || problem != nil { (review, problem, phase) = (nil, nil, .quiet) }
      return false
    }
    guard isAsked || gate.wants(text, in: checkedField) else { return false }
    gate.started(text)
    checkWork?.cancel()
    cleanWait?.cancel()
    problem = nil
    if asksModel { phase = .working }
    checkWork = Task { [weak self] in await self?.runCheck(check) }
    return true
  }

  /// Without Full Access there is no network, and the device still finds spelling and the own words.
  private var asksModel: Bool { hasFullAccess && engine.problem == nil }

  private func runCheck(_ check: CheckText) async {
    let asksModel = asksModel
    do {
      for try await result in engine.check(check.text) {
        guard !Task.isCancelled else { return }
        let corrections = check.startsSentence
          ? result.corrections : result.corrections.compactMap { $0.withoutStart(of: check.text) }
        review = Review(text: result.text, corrections: corrections, isByModel: asksModel && result.isComplete)
        dropLostCorrections()
        if result.isComplete { showResult() }
      }
    } catch {
      guard !Task.isCancelled else { return }
      // Without a network that is no surprise, and the mark says what Full Access adds.
      if hasFullAccess { problem = WritingProblem(error) }
      gate.forget()
      showResult()
    }
  }

  func showResult() {
    if !corrections.isEmpty || problem != nil {
      showRest()
    } else if review?.isByModel == true {
      phase = .clean
      cleanWait?.cancel()
      cleanWait = Task { [weak self] in
        try? await Task.sleep(for: .seconds(2.4))
        if !Task.isCancelled, self?.phase == .clean { self?.phase = .quiet }
      }
    } else {
      phase = .quiet
    }
  }

  /// What is still open: corrections, or the reason why the model gave no answer.
  private func showRest() {
    if corrections.isEmpty {
      phase = problem == nil ? .quiet : .trouble
    } else {
      phase = .found(corrections.count, isPart: problem != nil)
    }
  }

  /// The person fixed a sentence by hand, or it is not visible any more. The next check brings the rest.
  func dropLostCorrections() {
    guard let review, !review.corrections.isEmpty, fixing == nil, !document.isBusy else { return }
    let now = document.snapshot
    let left = review.corrections.filter { now.has($0.original) }
    guard left.count != review.corrections.count else { return }
    self.review?.corrections = left
    if phase != .working { showRest() }
  }

  // MARK: Fix and skip

  func fix(_ correction: Correction) {
    guard fixing == nil else { return }
    fixing = correction.place
    Task {
      let isDone = await apply([correction])
      // The green goes over the card once.
      if isDone, panel == .review, !UIAccessibility.isReduceMotionEnabled {
        try? await Task.sleep(for: .milliseconds(380))
      }
      fixing = nil
      if isDone { remove([correction]) }
    }
  }

  func fixAll() {
    guard fixing == nil, !corrections.isEmpty else { return }
    let all = corrections
    fixing = "all"
    Task {
      let isDone = await apply(all)
      if isDone, panel == .review, !UIAccessibility.isReduceMotionEnabled {
        try? await Task.sleep(for: .milliseconds(380))
      }
      fixing = nil
      if isDone { remove(all) }
    }
  }

  func skip(_ correction: Correction) {
    engine.dismiss(correction)
    review?.corrections.removeAll { $0.place == correction.place }
    showRest()
  }

  private func apply(_ list: [Correction]) async -> Bool {
    guard let text = review?.text else { return false }
    let edits = list.flatMap(\.documentEdits)
    var failure = await change { (editor) async throws(DocumentError) in try await editor.apply(edits, to: text) }
    // The person wrote on in another sentence, and this one is still there. When it stood or stands there twice, nobody
    // knows which one it was.
    if failure == .changed, document.lostText == nil, list.count == 1, let only = list.first,
      [text, document.snapshot.visible].allSatisfy({ $0.ranges(of: only.original).count == 1 })
    {
      failure = await change { (editor) async throws(DocumentError) in
        try await editor.apply(only.ownEdits, to: only.original)
      }
    }
    if let failure {
      if failure != .putBack { gate.forget() }
      scheduleCheck()
      say(failure.words)
    } else {
      showUndo()
      feel(.success)
    }
    return failure == nil
  }

  /// The other corrections move with the text.
  private func remove(_ list: [Correction]) {
    guard let old = review else { return }
    let edits = list.flatMap(\.documentEdits)
    let gone = Set(list.map(\.place))
    let left = old.corrections.filter { !gone.contains($0.place) }.compactMap { $0.moved(by: edits) }
    guard let text = edits.applied(to: old.text) else { return }
    review = Review(text: text, corrections: left, isByModel: old.isByModel)
    // The model did not see it yet, or its answer for the old text is on the way.
    if !old.isByModel { return askForCheck() }
    // The model wrote it, so it is right. But it did not see what the person wrote after the check.
    let isOld = left.isEmpty && !gate.finished(text, now: checkText.text, in: checkedField)
    if isOld { phase = .quiet } else { showResult() }
    // The check that waited can have come while the change ran.
    scheduleCheck()
  }

  // MARK: The mark

  func tapMark() {
    if panel == .review || panel == .access { return close() }
    if !hasFullAccess, corrections.isEmpty { return open(.access) }
    open(.review)
    // With a problem the panel says why, and has a button for the next check.
    if corrections.isEmpty, problem == nil, phase != .working { askForCheck() }
  }

  func open(_ panel: Panel) {
    if prompt != nil { closePrompt() }
    self.panel = panel
  }

  func close() {
    run.stop()
    panel = .keys
    if corrections.isEmpty, phase == .clean { phase = .quiet }
    followText(document.snapshot.before)
  }

  func feel(_ type: UINotificationFeedbackGenerator.FeedbackType) {
    guard hasFullAccess, settings.keyboard.haptics else { return }
    UINotificationFeedbackGenerator().notificationOccurred(type)
  }
}

extension Correction {
  var documentEdits: [DocumentEdit] {
    edits.map { DocumentEdit(range: Range($0.range) ?? 0..<0, original: $0.original, replacement: $0.replacement) }
  }

  /// The edits in the sentence alone.
  var ownEdits: [DocumentEdit] {
    documentEdits.map {
      DocumentEdit(
        range: $0.range.lowerBound - range.location..<$0.range.upperBound - range.location, original: $0.original,
        replacement: $0.replacement)
    }
  }

  /// The correction without a capital that only the cut text asks for. Nil: it had nothing else.
  func withoutStart(of text: String) -> Correction? {
    guard range.location == 0, let index = documentEdits.firstIndex(where: { $0.isCapitalAtStart(of: text) }) else {
      return self
    }
    var new = self
    new.edits.remove(at: index)
    guard !new.edits.isEmpty, let corrected = new.ownEdits.applied(to: original) else { return nil }
    new.corrected = corrected
    new.pieces = []
    var place = 0
    let units = Array(original.utf16)
    for edit in new.ownEdits {
      let parts: [(Piece.Change, String)] = [
        (.same, String(decoding: units[place..<edit.range.lowerBound], as: UTF16.self)),
        (.removed, edit.original), (.added, edit.replacement),
      ]
      new.pieces += parts.filter { !$0.1.isEmpty }.map { Piece($0.0, $0.1) }
      place = edit.range.upperBound
    }
    if place < units.count { new.pieces.append(Piece(.same, String(decoding: units[place...], as: UTF16.self))) }
    return new
  }

  func moved(by done: [DocumentEdit]) -> Correction? {
    guard let place = Range(range).flatMap({ done.moved($0) }) else { return nil }
    let shift = place.lowerBound - range.location
    var new = self
    new.range.location += shift
    for index in new.edits.indices { new.edits[index].range.location += shift }
    return new
  }
}
