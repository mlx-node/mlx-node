import LegatoKeys
import LegatoKit
import UIKit

/// The keys.
extension KeyboardModel {
  /// `isExact`: the person picked this very sign, so shift does not change it.
  func type(_ text: String, isExact: Bool = false) {
    let again = { [weak self] in self?.type(text, isExact: isExact) ?? () }
    if waitingKeys.holds(document.isBusy, again) { return }
    let isLetter = text.count == 1 && text.first?.isLetter == true
    let sign = isLetter && !isExact && shift.isUpper ? text.uppercased() : text
    var before = editor.snapshot.before
    let isRare = followsPickedWord || followsSpaceKey
    if asksFirst(changesOlderText(sign, after: before), isRare: isRare, again) { return }
    if let undo = lastCorrection?.undo(for: sign, in: before) {
      editor.type(undo)
      before = before.dropLast(undo.delete) + undo.insert
    }
    if WordScanner.endsWord(sign) { correct(&before, ending: sign) } else { lastCorrection = nil }
    let change = rules.change(
      for: sign, after: before, followsSpaceKey: followsSpaceKey, followsPickedWord: followsPickedWord)
    if var last = lastCorrection, change.delete == 0 {
      last.ending = change.insert
      lastCorrection = last
    }
    editor.type(change)
    before = before.dropLast(change.delete) + change.insert

    // Not from the text: a slow app shows an older one for a moment, and a right word would lose a letter.
    let isNewWord = ownWord.isEmpty
    ownWord = WordScanner.endsWord(sign) ? "" : WordScanner.current(in: ownWord + change.insert)
    if isNewWord, !ownWord.isEmpty { trail.warm(at: .now) }
    followsSpaceKey = sign == " " && change.delete == 0
    (followsPickedWord, followsDelete) = (false, false)
    if isLetter {
      if isShiftHeld { hasTypedWithShift = true } else { shift.typed() }
    }
    goBackToLetters(after: sign)
    typed(before)
  }

  /// After a pause the person can be in another field of a web page, see ``KeyTrail``. So a key that changes older text
  /// waits until the app told its text. In another field, or when nobody can know, it leaves that text alone.
  /// The step of the cursor makes VoiceOver read a letter, so with it only an `isRare` key makes one.
  private func asksFirst(
    _ changesOlderText: @autoclosure () -> Bool, isRare: Bool = false, _ key: @escaping () -> Void
  ) -> Bool {
    guard prompt == nil else { return false }
    trail.key(at: .now)
    guard trail.isCold, changesOlderText() else { return false }
    guard !proof.isSilent, isRare || !UIAccessibility.isVoiceOverRunning else {
      forgetOlder()
      return false
    }
    _ = waitingKeys.holds(true, key)
    Task {
      if await !ask() { forgetOlder() }
      waitingKeys.run()
    }
    return true
  }

  /// Nobody knows which field it is. The space behind a picked word still counts: a field that tells nothing is the
  /// same one, or an empty one.
  private func forgetOlder() {
    let isPicked = followsPickedWord
    forgetKeys()
    followsPickedWord = isPicked
  }

  private func changesOlderText(_ sign: String, after before: String) -> Bool {
    let change = rules.change(
      for: sign, after: before, followsSpaceKey: followsSpaceKey, followsPickedWord: followsPickedWord)
    // A space that writes nothing counts on an older one, too.
    return change.delete > 0 || change.insert.isEmpty || lastCorrection?.undo(for: sign, in: before) != nil
      || correction(of: before, ending: sign) != nil
  }

  /// A sign is typed for one time, and then a person writes on.
  private func goBackToLetters(after sign: String) {
    guard page != .letters, !typingField.isPad else { return }
    if sign == "'" || sign == " " && hasTypedOnPage && !field.startsWithNumbers {
      show(.letters)
    } else {
      hasTypedOnPage = true
    }
  }

  private func typed(_ before: String) {
    if notice != nil { notice = nil }
    keepWords()
    followText(before)
    guard prompt == nil else { return }
    let now = document.snapshot
    proof.change(now)
    restAtKey = now.after
    hasText = hasText || !before.isEmpty
    if phase == .clean { phase = .quiet }
    gate.touched(at: .now)
    scheduleCheck()
  }

  func enter() {
    if waitingKeys.holds(document.isBusy, { [weak self] in self?.enter() }) { return }
    if prompt != nil { return sendPrompt() }
    type("\n", isExact: true)
  }

  func delete(byWord: Bool = false) {
    let again = { [weak self] in self?.delete(byWord: byWord) ?? () }
    if waitingKeys.holds(document.isBusy, again) { return }
    let now = editor.snapshot
    if asksFirst(!now.hasSelection && lastCorrection?.undo(in: now.before) != nil, again) { return }
    (followsSpaceKey, followsPickedWord, followsDelete) = (false, false, true)
    if !now.hasSelection, let last = lastCorrection, let change = last.undo(in: now.before) {
      editor.type(change)
      leave(last.typed)
      lastCorrection = nil
      return typed(now.before.dropLast(change.delete) + change.insert)
    }
    lastCorrection = nil
    let count = byWord && !now.hasSelection ? max(1, WordScanner.lengthOfLastWord(in: now.before)) : 1
    editor.type(TypingRules.Change(delete: count, insert: ""))
    let before = now.hasSelection ? now.before : String(now.before.dropLast(count))
    ownWord = String(ownWord.dropLast(count))
    typed(before)
  }

  var hasTextToDelete: Bool {
    let now = editor.snapshot
    return now.hasSelection || !now.before.isEmpty
  }

  func slide(by count: Int) {
    if waitingKeys.holds(document.isBusy, { [weak self] in self?.slide(by: count) }) { return }
    lastCorrection = nil
    if editor.moveCursor(by: count) { return }
    Task { _ = await change { (editor) async throws(DocumentError) in try await editor.learnStep(by: count) } }
  }

  func endSlide() {
    (followsSpaceKey, followsPickedWord, ownWord) = (false, false, "")
    shift.reset()
    followText(editor.snapshot.before)
  }

  // MARK: Shift and pages

  func tapShift(at time: TimeInterval) {
    shift.tap(at: time)
    (isShiftHeld, hasTypedWithShift) = (true, false)
  }

  /// Letters that were typed while shift was down are capitals, and the ones after it are not.
  func releaseShift() {
    if hasTypedWithShift {
      shift.typed()
      shift.follow(wantsCapital: capitals.wantsCapital(after: editor.snapshot.before))
    }
    (isShiftHeld, hasTypedWithShift) = (false, false)
  }

  func show(_ page: KeyPage) {
    self.page = page
    hasTypedOnPage = false
  }

  // MARK: Words

  private func correct(_ before: inout String, ending: String) {
    lastCorrection = nil
    let word = ownWord
    guard let new = correction(of: before, ending: ending), editor.replaceWord(word, with: new) else { return }
    before = before.dropLast(word.count) + new
    lastCorrection = LastCorrection(typed: word, replacement: new, ending: ending)
  }

  /// What `ending` makes of the word that the person typed.
  private func correction(of before: String, ending: String) -> String? {
    guard WordScanner.endsWord(ending), !ownWord.isEmpty, typingField.corrects, settings.keyboard.correctsWords,
      !editor.snapshot.hasSelection
    else { return nil }
    let word = WordScanner.current(in: before)
    // A slow app sends its text back when the next letter is typed already, and "it" is "i" again for a moment.
    guard word == ownWord else { return nil }
    return (words.typed == word ? words : suggestions(before)).replacement(before: ending)
  }

  /// From the first letter until a pause.
  private func keepWords() {
    guard typingField.corrects, keepsWords || !ownWord.isEmpty else { return }
    if !keepsWords { keepsWords = true }
    keepWait?.cancel()
    keepWait = Task { [weak self] in
      try? await Task.sleep(for: .seconds(1.2))
      if !Task.isCancelled { self?.keepsWords = false }
    }
  }

  private func quoted(_ word: String) -> String { rules.smartQuotes ? word.replacing("'", with: "’") : word }

  /// The lists of iOS take some milliseconds, so the letter shows first.
  func refreshWords(_ before: String) {
    wordsWork?.cancel()
    guard typingField.corrects, !ownWord.isEmpty else {
      if words != WordSuggestions() { words = WordSuggestions() }
      return
    }
    wordsWork = Task { [weak self] in
      await Task.yield()
      guard !Task.isCancelled, let self else { return }
      let new = suggestions(before)
      if new != words { words = new }
    }
  }

  private func suggestions(_ before: String) -> WordSuggestions {
    let now = editor.snapshot
    guard !now.hasSelection, now.after.first?.isLetter != true else { return WordSuggestions() }
    let word = WordScanner.current(in: before)
    guard !word.isEmpty, offer == nil else { return WordSuggestions() }
    let rest = WordScanner.text(before: word, in: before)
    if word.count == 2 { spelling.follow(rest) }
    autocorrect.language = spelling.language
    let isNameLike = word.first?.isUppercase == true && !Capitalization.sentences.wantsCapital(after: rest)
      && capitals != .words
    var found = autocorrect.suggestions(for: word, isNameLike: isNameLike, spelling: spelling)
    found.replacement = settings.keyboard.correctsWords ? found.replacement.map(quoted) : nil
    for index in found.candidates.indices where found.candidates[index].kind != .typed {
      found.candidates[index].text = quoted(found.candidates[index].text)
    }
    return found
  }

  /// A tap on a word of the bar.
  func pick(_ candidate: WordSuggestions.Candidate) {
    let again = { [weak self] in self?.pick(candidate) ?? () }
    if waitingKeys.holds(document.isBusy, again) { return }
    // A key that waited before it can have ended the word.
    guard words.candidates.contains(candidate) else { return }
    if asksFirst(true, isRare: true, again) { return }
    let now = editor.snapshot
    // A comma or a period needs no space before it.
    let hasSpace = now.after.first.map { !$0.isLetter && !$0.isNumber } ?? false
    if candidate.kind == .typed { leave(words.typed) }
    // Without an own word the app told nothing, so nobody knows if the typed letters stand there.
    let isDone = editor.replaceWord(
      words.typed, with: quoted(candidate.text), ending: hasSpace ? "" : " ", isWhole: ownWord.isEmpty)
    guard isDone else { return }
    lastCorrection = nil
    followsSpaceKey = false
    (followsPickedWord, ownWord) = (!hasSpace, "")
    if shift.mode == .on { shift.typed() }
    typed(now.before.dropLast(words.typed.count) + candidate.text + (hasSpace ? "" : " "))
  }

  /// Never corrects this word again.
  private func leave(_ word: String) {
    putBack.insert(word)
    autocorrect.remember(word)
  }
}
