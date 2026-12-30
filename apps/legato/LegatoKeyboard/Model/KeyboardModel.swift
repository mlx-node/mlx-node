import LegatoKeys
import LegatoKit
import UIKit

/// What the keyboard shows and does. It ties the keys, the text of the app and the engine together.
@Observable final class KeyboardModel {
  enum Panel: Equatable { case keys, review, actions, answer, access }

  /// The corrections of one text.
  struct Review {
    var text: String
    var corrections: [Correction]
    /// The model was asked, too, and not only the device.
    var isByModel: Bool
  }

  // MARK: What the views show

  var panel = Panel.keys
  var phase = AssistantMark.Phase.quiet
  var shift = ShiftState()
  var page = KeyPage.letters
  var field = Field()
  var hasGlobe = false
  var words = WordSuggestions()
  /// The place of the words stays between two words, so that the bar does not change with each space.
  var keepsWords = false
  var review: Review?
  var problem: WritingProblem?
  /// The card that is just fixed, by ``Correction/place``.
  var fixing: String?
  var offer: WritingAction?
  var canUndo = false
  /// A short line in the bar, such as "The text has changed".
  var notice: String?
  /// The text from before a change that the app did not take as it was. The bar offers a copy of it.
  var oldText: String?
  var prompt: PromptDocument?
  /// What an action works on. Nil: the app shows only a piece of a sentence.
  var source: ActionText?
  /// iOS shows only the ends of the selection.
  var isSelectionCut = false
  var hasFullAccess = false
  let run: ActionRun

  // MARK: What it works with

  @ObservationIgnored let engine: any WritingEngine
  @ObservationIgnored let store: SettingsStore
  @ObservationIgnored let document: DocumentEditor
  @ObservationIgnored var promptEditor: DocumentEditor?
  @ObservationIgnored var capitalization = Capitalization.sentences
  @ObservationIgnored var rules = TypingRules()
  @ObservationIgnored var spelling = DeviceSpelling(.qwerty, english: .any)
  @ObservationIgnored var autocorrect = Autocorrect()
  /// The names of the contacts and the text replacements of iOS Settings.
  @ObservationIgnored var lexiconNames: [String] = []
  @ObservationIgnored var lexicon: [(from: String, to: String)] = []
  /// Words that stay as they are until the keyboard ends.
  @ObservationIgnored var putBack: Set<String> = []
  @ObservationIgnored var lastCorrection: LastCorrection?
  @ObservationIgnored var followsSpaceKey = false
  @ObservationIgnored var followsPickedWord = false
  @ObservationIgnored var hasTypedOnPage = false
  /// The word that the person types now. A word that was there before is not the keyboard's to change.
  @ObservationIgnored var ownWord = ""
  @ObservationIgnored var isShiftHeld = false
  @ObservationIgnored var hasTypedWithShift = false
  /// Keys that a person pressed while the editor works.
  @ObservationIgnored let waitingKeys = KeyQueue()
  @ObservationIgnored var trail = KeyTrail()
  @ObservationIgnored var gate = CheckGate()
  @ObservationIgnored var documentID: UUID?
  @ObservationIgnored var textStart = TextStart()
  @ObservationIgnored var proof = TextProof()
  @ObservationIgnored var proofWork: Task<Bool, Never>?
  /// The text after the cursor at the last key. Typing never changes it, so another one means another place.
  @ObservationIgnored var restAtKey = ""
  @ObservationIgnored var hasText = false
  /// The answer goes into the text now.
  @ObservationIgnored var isReplacing = false
  @ObservationIgnored var followsDelete = false
  @ObservationIgnored var checkWait: Task<Void, Never>?
  @ObservationIgnored var checkWork: Task<Void, Never>?
  @ObservationIgnored var wordsWork: Task<Void, Never>?
  @ObservationIgnored var keepWait: Task<Void, Never>?
  @ObservationIgnored var undoWait: Task<Void, Never>?
  @ObservationIgnored var noticeWait: Task<Void, Never>?
  @ObservationIgnored var oldTextWait: Task<Void, Never>?
  @ObservationIgnored var cleanWait: Task<Void, Never>?

  init(document: any TextDocument, engine: any WritingEngine, store: SettingsStore) {
    self.document = DocumentEditor(document)
    self.engine = engine
    self.store = store
    run = ActionRun(engine: engine)
  }

  var settings: WritingSettings { store.settings }
  /// The keys write here.
  var editor: DocumentEditor { promptEditor ?? document }
  /// The field that the keys type into: the one of the app, or the line of the prompt.
  var typingField: Field { prompt == nil ? field : Field(returnKey: .go) }
  var letters: LegatoKeys.Letters { LegatoKeys.Letters(rawValue: settings.keyboard.layout.rawValue) ?? .qwerty }

  // MARK: Coming and going

  /// The keyboard is on the screen. The field and the settings can be other ones than the last time.
  func appear(_ field: Field, _ capitalization: Capitalization, asksForQuotes: Bool, hasFullAccess: Bool) {
    store.reload()
    self.hasFullAccess = hasFullAccess
    follow(field, capitalization, asksForQuotes: asksForQuotes)
    learnWords()
    startDocument()
  }

  /// Heavy work for after the first frame.
  func settle() {
    spelling.warmUp()
    if hasFullAccess {
      KeyboardNote.write()
      // It reads the model and the keys again, and the first check needs them.
      engine.warmUp()
    }
    scheduleCheck()
  }

  func disappear() {
    let work = [checkWait, checkWork, wordsWork, keepWait, undoWait, noticeWait, oldTextWait, cleanWait]
    work.forEach { $0?.cancel() }
    run.clear()
    waitingKeys.clear()
    closePrompt()
    (panel, phase, words, keepsWords, review, problem) = (.keys, .quiet, WordSuggestions(), false, nil, nil)
    (offer, canUndo, notice, oldText, source, fixing) = (nil, false, nil, nil, nil, nil)
    gate.forget()
    (documentID, proof) = (nil, TextProof())
  }

  /// The traits of the field changed.
  func follow(_ field: Field, _ capitalization: Capitalization, asksForQuotes: Bool) {
    let keyboard = settings.keyboard
    if field != self.field { page = field.startsWithNumbers ? .numbers : .letters }
    self.field = field
    self.capitalization = keyboard.capitalizes && !field.isPad ? capitalization : .none
    rules = TypingRules(
      doubleSpaceIsPeriod: keyboard.doubleSpaceIsPeriod && field.isWriting, smartQuotes: asksForQuotes,
      keepsSpaceBeforeMarks: letters == .azerty)
  }

  func learnWords(names: [String] = [], shortcuts: [(from: String, to: String)] = []) {
    if !names.isEmpty || !shortcuts.isEmpty { (lexiconNames, lexicon) = (names, shortcuts) }
    spelling = DeviceSpelling(letters, english: settings.english)
    let own = settings.words
    autocorrect = Autocorrect(
      letters: letters, language: spelling.language, keep: own.keep,
      replacements: own.replacements.map { ($0.from, $0.to) }, names: lexiconNames, shortcuts: lexicon)
    for word in putBack { autocorrect.remember(word) }
  }

  /// Another text field, or another message in the same one.
  private func startDocument() {
    let now = document.snapshot
    documentID = now.id
    // The keyboard comes up with the right kind of the field. A native app gives each field an id of its own, and tells
    // the kind together with the text.
    proof.confirm(now)
    if prompt != nil { closePrompt() }
    run.clear()
    checkWork?.cancel()
    (panel, phase, review, problem, canUndo) = (.keys, .quiet, nil, nil, false)
    forgetKeys()
    (gate, textStart) = (CheckGate(), TextStart())
    textStart.look(at: now.before)
    (isSelectionCut, hasText, followsDelete) = (now.isCut, !now.visible.isEmpty, false)
    shift.reset()
    show(field.startsWithNumbers ? .numbers : .letters)
    followText(now.before)
  }

  /// The app or the person changed the text or the cursor.
  func documentChanged() {
    guard !document.isBusy else { return }
    let now = document.snapshot
    guard now.id == documentID else {
      startDocument()
      return scheduleCheck()
    }
    proof.hear(now)
    textStart.look(at: now.before)
    if panel == .actions { source = ActionText(now, start: textStart) }
    guard prompt == nil else { return }
    trail.warm(at: .now)
    if now.hasSelection || now.after != restAtKey { forgetKeys() }
    isSelectionCut = now.isCut
    if now.visible.isEmpty { startEmpty() }
    hasText = !now.visible.isEmpty
    followText(now.before)
    if now.isCut { return dropReview() }
    guard !field.isWriting || gate.wants(checkText.text, in: checkedField) else {
      // No check comes for two words, and Review would show the result of the last sentence.
      if panel == .review, !CheckGate.isEnough(checkText.text) { dropReview() }
      return
    }
    // A slide or a selection has many steps, and only the last one counts.
    gate.touched(at: .now)
    scheduleCheck()
  }

  /// The next key changes nothing of what the last ones did.
  func forgetKeys() {
    (lastCorrection, followsSpaceKey, followsPickedWord, ownWord) = (nil, false, false, "")
    trail.warm(at: .now)
  }

  /// The message was sent or deleted.
  private func startEmpty() {
    dropReview()
    (canUndo, lastCorrection, ownWord) = (false, nil, "")
    // Who deletes a digit types another one.
    if hasText, !followsDelete { show(field.startsWithNumbers ? .numbers : .letters) }
  }

  private func dropReview() {
    checkWait?.cancel()
    checkWork?.cancel()
    gate.forget()
    (review, problem, phase) = (nil, nil, .quiet)
  }

  /// Everything that depends on the text before the cursor.
  func followText(_ before: String) {
    // A slow app tells its text after Return when the next letters are typed already, and they are not in it.
    let isInWord = !ownWord.isEmpty && capitals != .all
    shift.follow(wantsCapital: !isInWord && capitals.wantsCapital(after: before))
    refreshWords(before)
    refreshOffer(before)
    dropLostCorrections()
  }

  var capitals: Capitalization { prompt == nil ? capitalization : settings.keyboard.capitalizes ? .sentences : .none }

  // MARK: Changes of the text

  /// Runs a change of the document. The keys wait for it. Nil: it is done.
  func change(_ work: (DocumentEditor) async throws(DocumentError) -> Void) async -> DocumentError? {
    defer {
      proof.change(document.snapshot)
      waitingKeys.run()
    }
    do throws(DocumentError) {
      try await work(document)
      let before = document.snapshot.before
      // The last word is not one that the person types now, so Undo has the bar.
      (lastCorrection, ownWord) = (nil, "")
      textStart.look(at: before)
      followText(before)
      return nil
    } catch {
      if let lost = document.lostText { keep(lost) }
      return error
    }
  }

  /// Without Full Access there is no pasteboard.
  private func keep(_ text: String) {
    guard hasFullAccess else { return }
    oldText = text
    oldTextWait?.cancel()
    oldTextWait = Task { [weak self] in
      try? await Task.sleep(for: .seconds(30))
      if !Task.isCancelled { self?.oldText = nil }
    }
  }

  func copyOldText() {
    UIPasteboard.general.string = oldText
    oldText = nil
    say("Copied")
  }

  func showUndo() {
    (canUndo, keepsWords) = (true, false)
    undoWait?.cancel()
    undoWait = Task { [weak self] in
      try? await Task.sleep(for: .seconds(6))
      if !Task.isCancelled { self?.canUndo = false }
    }
  }

  func undo() {
    canUndo = false
    Task {
      let failure = await change { (editor) async throws(DocumentError) in try await editor.undo() }
      if let failure { return say(failure.words) }
      gate.forget()
      scheduleCheck()
    }
  }

  func say(_ text: String) {
    notice = text
    AccessibilityNotification.Announcement(text).post()
    noticeWait?.cancel()
    noticeWait = Task { [weak self] in
      try? await Task.sleep(for: .seconds(3))
      if !Task.isCancelled { self?.notice = nil }
    }
  }
}

extension DocumentError {
  var words: String {
    switch self {
    case .changed: "The text has changed"
    case .refused: "The field did not take all of it"
    case .putBack: "The field did not take it. Your text is back."
    }
  }
}
