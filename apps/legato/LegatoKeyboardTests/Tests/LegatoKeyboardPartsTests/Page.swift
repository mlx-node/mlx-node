import Foundation
import LegatoKeys

/// The text fields of an app, behind the proxy of iOS. The proxy shows its own guess at once. The app does the changes
/// of one moment together, some ms later.
final class Page: TextDocument {
  enum Habit: CaseIterable {
    /// It tells each change and each tap.
    case native
    /// It tells its text only after a step of the cursor. Nobody hears of a key, "Select All" or a tap into another
    /// field.
    case web
    /// It never tells anything.
    case silent
  }

  private enum Change { case move(Int), insert(String), delete }

  private struct Box: Equatable {
    var text: String
    /// In characters. The texts of the tests have no emoji.
    var selection: Range<Int>

    init(_ text: String) { (self.text, selection) = (text, text.count..<text.count) }

    var before: String { String(text.prefix(selection.lowerBound)) }
    var selected: String { String(text.dropFirst(selection.lowerBound).prefix(selection.count)) }
    var after: String { String(text.dropFirst(selection.upperBound)) }

    mutating func write(_ new: String, in range: Range<Int>) {
      text = text.prefix(range.lowerBound) + new + text.dropFirst(range.upperBound)
      selection = range.lowerBound + new.count..<range.lowerBound + new.count
    }

    mutating func take(_ change: Change, leavesAtTheStart: Bool) {
      switch change {
      case .move(let offset):
        let end = leavesAtTheStart ? selection.lowerBound : selection.upperBound
        let goal = min(max(0, end + offset), text.count)
        selection = goal..<goal
      case .insert(let new): write(new, in: selection)
      case .delete:
        write("", in: selection.isEmpty ? max(0, selection.lowerBound - 1)..<selection.lowerBound : selection)
      }
    }
  }

  private(set) var id = UUID()
  private(set) var states = 0
  /// How often the keyboard moved the cursor.
  private(set) var steps = 0
  /// The first step of the cursor goes from the start of a selection, and not from its end.
  var leavesAtTheStart = false
  /// The app does nothing before ``answer()``.
  var isHeld = false
  /// iOS calls the keyboard when the app tells its text.
  var onNews: () -> Void = {}

  private let habit: Habit
  private var boxes: [Box]
  private var place = 0
  private var guess: Box
  private var moments: [[Change]] = []
  private var isMomentOpen = false
  /// The app told a text without the keys that were on their way.
  private var isGuessOld = false

  init(_ fields: [String], _ habit: Habit) {
    (boxes, guess, self.habit) = (fields.map(Box.init), Box(fields[0]), habit)
  }

  /// What the app has, with a mark at the cursor or around the selection.
  var texts: [String] {
    boxes.map { $0.before + "|" + ($0.selected.isEmpty ? "" : $0.selected + "|") + $0.after }
  }
  var text: String { texts[place] }

  /// The app did all that the keyboard sent.
  var isResting: Bool { moments.isEmpty && !isMomentOpen }
  /// What the keyboard sends next is one more moment.
  var isMomentOver: Bool { !isMomentOpen }

  // MARK: What the person does

  /// A tap into another field.
  func tap(_ index: Int) {
    place = index
    guard habit == .native else { return }
    id = UUID()
    tell()
  }

  /// A tap in another sentence, or a change that is not from the keyboard. iOS shows only the sentence at the cursor.
  func show(_ sentence: String) {
    boxes[place] = Box(sentence)
    tell()
  }

  /// In a web page nobody hears of it.
  func selectAll() {
    boxes[place].selection = 0..<boxes[place].text.count
    if habit == .native { tell() }
  }

  // MARK: What the app does

  private func tell() {
    guard habit != .silent else { return }
    (guess, isGuessOld) = (boxes[place], !moments.isEmpty)
    states += 1
    onNews()
  }

  /// The app does the changes of the oldest moment.
  func answer() {
    guard !moments.isEmpty else { return }
    var (hasStep, hasChange) = (false, false)
    for change in moments.removeFirst() {
      let old = boxes[place]
      boxes[place].take(change, leavesAtTheStart: leavesAtTheStart)
      guard boxes[place] != old else { continue }
      if case .move = change { hasStep = true }
      hasChange = true
    }
    if habit == .native ? hasChange : hasStep {
      tell()
    } else if isGuessOld, moments.isEmpty {
      (guess, isGuessOld) = (boxes[place], false)
    }
  }

  private func send(_ change: Change) {
    guess.take(change, leavesAtTheStart: leavesAtTheStart)
    if !isMomentOpen {
      isMomentOpen = true
      moments.append([])
      Task {
        isMomentOpen = false
        try? await Task.sleep(for: .milliseconds(5))
        if !isHeld { answer() }
      }
    }
    moments[moments.count - 1].append(change)
  }

  // MARK: The proxy

  var before: String? { guess.before.isEmpty ? nil : guess.before }
  var selected: String? { guess.selected.isEmpty ? nil : guess.selected }
  var after: String? { guess.after.isEmpty ? nil : guess.after }

  func moveCursor(by offset: Int) {
    steps += 1
    send(.move(offset))
  }
  func insert(_ text: String) { send(.insert(text)) }
  func deleteBackward() { send(.delete) }
}
