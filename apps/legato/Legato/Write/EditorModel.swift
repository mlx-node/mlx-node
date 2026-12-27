import LegatoKit
import SwiftUI

/// One text and its suggestions while the person writes. The text view has the text; this follows it.
@MainActor @Observable
final class EditorModel {
  let draft: Draft.ID
  private(set) var text: String
  private(set) var open = OpenCorrections()
  /// The correction whose card is open.
  private(set) var picked: OpenCorrection.ID?
  private(set) var isChecking = false
  /// The text as it is now was checked to the end.
  private(set) var isChecked = false
  /// The check just ended without a mistake.
  private(set) var isFresh = false
  private(set) var problem: WritingProblem?
  private(set) var selection = NSRange()
  private(set) var isFocused = false
  private(set) var canUndo = false
  private(set) var canRedo = false
  private(set) var fixes = 0

  @ObservationIgnored let app: AppModel
  @ObservationIgnored weak var view: MarkedTextView?
  @ObservationIgnored private var work: Task<Void, Never>?
  @ObservationIgnored private var calm: Task<Void, Never>?
  /// ``open`` is what this text has. Until then the number in the list of drafts is the better one.
  @ObservationIgnored private var isCounted = false
  /// The text of the last check.
  @ObservationIgnored private var asked: String?
  @ObservationIgnored private var waiting: (range: NSRange, answer: String)?

  private static let pause = Duration.milliseconds(900)
  /// A shorter text is no sentence yet.
  private static let fewestWords = 3

  init(draft: Draft, app: AppModel) {
    self.draft = draft.id
    self.app = app
    text = draft.text
  }

  var isEmpty: Bool { text.allSatisfy(\.isWhitespace) }
  var hasSelection: Bool { selection.length > 0 }
  var phase: AssistantMark.Phase {
    if !open.isEmpty { return .found(open.count, isPart: problem != nil) }
    if isChecking { return .working }
    if problem != nil { return .trouble }
    return isFresh ? .clean : .quiet
  }
  var card: OpenCorrection? { picked.flatMap { open[$0] } }
  var words: Int { WordCount.words(text) }

  /// What an action works on: the selection, or everything. Without the spaces and line breaks at its ends: an answer
  /// comes without them, and would run into the words around it.
  var target: (range: NSRange, text: String) {
    let all = text as NSString
    let isPart = selection.length > 0 && NSMaxRange(selection) <= all.length
    let picked = isPart ? selection : NSRange(location: 0, length: all.length)
    let letters = CharacterSet.whitespacesAndNewlines.inverted
    let first = all.rangeOfCharacter(from: letters, range: picked)
    guard first.length > 0 else { return (picked, all.substring(with: picked)) }
    let end = NSMaxRange(all.rangeOfCharacter(from: letters, options: .backwards, range: picked))
    let range = NSRange(location: first.location, length: end - first.location)
    return (range, all.substring(with: range))
  }

  // MARK: The text view

  func attach(_ view: MarkedTextView) {
    self.view = view
    show()
  }

  private func show() {
    if let picked, open[picked] == nil { self.picked = nil }
    view?.marks = marks
    view?.picked = picked
  }

  /// The text changed: `old` got `length` units in its place.
  func follow(_ old: NSRange, length: Int, text new: String) {
    guard text != new else { return }
    text = new
    isCounted = true
    open.follow(old, length: length)
    isChecked = false
    isFresh = false
    app.drafts.change(draft, text: new)
    show()
    checkSoon()
  }

  func select(_ range: NSRange, isFocused: Bool) {
    if selection != range { selection = range }
    if self.isFocused != isFocused { self.isFocused = isFocused }
    canUndo = view?.undoManager?.canUndo ?? false
    canRedo = view?.undoManager?.canRedo ?? false
  }

  var marks: [MarkedTextView.Mark] {
    open.all.flatMap { correction in
      correction.marks.map {
        MarkedTextView.Mark(id: $0.id, correction: correction.id, kind: correction.kind, range: $0.edit.range)
      }
    }
  }

  func undo() { step { $0.undo() } }
  func redo() { step { $0.redo() } }

  private func step(_ work: (UndoManager) -> Void) {
    guard let view else { return }
    view.step(work)
    // The text view tells of its selection in the middle of the step, when the step still counts as open.
    select(view.selectedRange, isFocused: view.isFirstResponder)
  }

  // MARK: Check

  func checkSoon() {
    work?.cancel()
    isChecking = false
    guard app.settings.checksWhileTyping else { return }
    work = Task { [weak self] in
      try? await Task.sleep(for: Self.pause)
      guard !Task.isCancelled else { return }
      // The letters that Pinyin still composes are no text yet.
      while self?.view?.markedTextRange != nil {
        try? await Task.sleep(for: .milliseconds(300))
        if Task.isCancelled { return }
      }
      await self?.check(fewest: Self.fewestWords)
    }
  }

  /// At the start and after a change of the settings: only when the person wants checks without a tap.
  func checkUnasked() {
    if app.settings.checksWhileTyping { start(fewest: Self.fewestWords) }
  }

  /// The person asked for it, so one word is enough.
  func checkNow() { start(fewest: 1) }

  /// iOS cuts the connections of an app that sleeps. A check from before then ends in a problem that is not there, or
  /// it did already. A text that changed since then goes out only when the person wants checks without a tap.
  func comeBack() {
    guard !isChecked else { return }
    if isChecking || problem != nil, asked == text { checkNow() } else { checkUnasked() }
  }

  private func start(fewest: Int) {
    work?.cancel()
    work = Task { [weak self] in await self?.check(fewest: fewest) }
  }

  func stop() {
    work?.cancel()
    calm?.cancel()
    isChecking = false
    note()
    // Another tab hides the page too, and then the text must be there for the way back.
    if app.writePath.contains(draft) { app.drafts.saveAll() } else { app.drafts.close(draft) }
  }

  private func check(fewest: Int) async {
    guard WordCount.words(text) >= fewest else {
      problem = nil
      // The check that this one took the place of leaves it on.
      isChecking = false
      return
    }
    let checked = text
    asked = text
    isChecking = true
    defer { if !Task.isCancelled { isChecking = false } }
    do {
      for try await result in app.engine.check(checked) {
        guard !Task.isCancelled, result.text == text else { return }
        open.take(result)
        show()
        if result.isComplete { finish() }
      }
    } catch {
      guard !Task.isCancelled else { return }
      problem = WritingProblem(error)
      isCounted = true
    }
    note()
  }

  private func note() {
    if isCounted { app.drafts.note(draft, openCount: open.count) }
  }

  private func finish() {
    isCounted = true
    problem = nil
    isChecked = true
    guard open.isEmpty else { return }
    isFresh = true
    calm?.cancel()
    calm = Task { [weak self] in
      try? await Task.sleep(for: .seconds(2.4))
      if !Task.isCancelled { self?.isFresh = false }
    }
  }

  // MARK: Suggestions

  /// Opens the card of `id` and brings its words into view.
  func pick(_ id: OpenCorrection.ID?) {
    picked = id
    view?.picked = id
    if let id, let words = open[id]?.marks.first?.edit.range { view?.reveal(words) }
  }

  /// Puts the correction in, and opens the card of the next one when this one had its card open.
  func fix(_ id: OpenCorrection.ID) {
    guard let correction = open[id] else { return }
    let next = picked == id ? open.next(after: id)?.id : picked
    open.remove(id)
    view?.apply(correction.edits)
    fixes += 1
    pick(next.flatMap { open[$0]?.id })
  }

  func fixAll() {
    let edits = open.all.flatMap(\.edits)
    pick(nil)
    for id in open.all.map(\.id) { open.remove(id) }
    view?.apply(edits)
    fixes += 1
  }

  func skip(_ id: OpenCorrection.ID) {
    guard let correction = open[id] else { return }
    let next = picked == id ? open.next(after: id)?.id : picked
    app.engine.dismiss(correction.correction)
    open.remove(id)
    pick(next)
    show()
    if open.isEmpty, isChecked { finish() }
  }

  /// The word goes to the person's list, and the text is checked again with it.
  func keep(_ word: String, of id: OpenCorrection.ID) {
    app.keep(word)
    skip(id)
    checkNow()
  }

  /// The answer of an action, until its sheet is gone: the person must see the text change.
  func replaceLater(_ range: NSRange, with answer: String) { waiting = (range, answer) }

  func replaceNow() {
    guard let (range, answer) = waiting else { return }
    waiting = nil
    replace(range, with: answer)
  }

  /// The answer takes the place of `range`.
  private func replace(_ range: NSRange, with answer: String) {
    let all = text as NSString
    guard NSMaxRange(range) <= all.length else { return }
    pick(nil)
    view?.apply([TextEdit(range: range, original: all.substring(with: range), replacement: answer)])
    fixes += 1
  }

  /// Only for an empty text.
  func paste(_ text: String) {
    guard isEmpty else { return }
    replace(NSRange(location: 0, length: self.text.utf16.count), with: text)
  }
}

nonisolated enum WordCount {
  static func words(_ text: String) -> Int {
    var count = 0
    text.enumerateSubstrings(in: text.startIndex..., options: [.byWords, .substringNotRequired]) { _, _, _, _ in
      count += 1
    }
    return count
  }
}
