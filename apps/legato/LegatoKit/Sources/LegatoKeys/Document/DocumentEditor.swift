import Foundation

/// The only part that changes the text of an app. It reads the text before each change, changes the smallest part, and
/// looks at the result after each step. When the text is not the one it knows, it stops.
@MainActor public final class DocumentEditor {
  /// How an app counts the steps of the cursor.
  enum Counting: CaseIterable {
    case units, characters, scalars
    func count(_ units: some Collection<UInt16>) -> Int {
      let text = String(decoding: units, as: UTF16.self)
      return switch self {
      case .units: units.count
      case .characters: text.count
      case .scalars: text.unicodeScalars.count
      }
    }
  }

  private struct UndoStep {
    var text: String
    var edits: [DocumentEdit]
    var document: UUID
    /// What the change was made for.
    var old: String
    /// The cursor after the change, and where the person had it.
    var cursor: (now: Int, old: Int)?
  }

  private let document: any TextDocument
  /// Gives the app a moment to follow. The text can be old right after a change.
  private let pause: () async -> Void
  /// How often it looks again before it believes what it sees.
  private let patience: Int
  private(set) var counting = Counting.units
  /// Seen in this app, and not only the usual way.
  private var isCountingSure: Bool
  private var lastStep: UndoStep?
  /// The keys wait while a change runs.
  public private(set) var isBusy = false
  /// The step of ``prove()`` runs.
  private var isProving = false
  /// The text from before the last change, when the app did not take all of the change. The person can copy it.
  public private(set) var lostText: String?
  /// The running change deleted or wrote something.
  private var isTouched = false
  /// The app told where the cursor is, or showed a selection.
  private var isPlaceSure = false
  /// ``TextDocument/states`` at the last step that went to the app.
  private var statesAtStep = 0

  /// `countsUnits`: the document is one of the keyboard itself, so nothing is to learn.
  public init(
    _ document: any TextDocument, countsUnits: Bool = false, patience: Int = 12,
    pause: @escaping () async -> Void = { try? await Task.sleep(for: .milliseconds(20)) }
  ) {
    self.document = document
    self.patience = patience
    self.pause = pause
    isCountingSure = countsUnits
  }

  public var snapshot: DocumentSnapshot {
    DocumentSnapshot(
      id: document.id, before: document.before ?? "", selection: document.selected ?? "", after: document.after ?? "")
  }

  // MARK: Typing

  /// What the keys do. It does not wait, because the next key comes soon.
  public func type(_ change: TypingRules.Change) {
    for _ in 0..<change.delete { document.deleteBackward() }
    // iOS joins the texts of one moment, and "he\n" is no return key for an app: Send would send nothing. A step there
    // and back parts them, and the app does not see it. iOS leaves out a step of 0.
    if change.insert == "\n", case let now = snapshot, !now.hasSelection, !now.before.isEmpty {
      for step in [-1, 1] { document.moveCursor(by: step) }
    }
    if !change.insert.isEmpty { document.insert(change.insert) }
  }

  /// Changes the word before the cursor. False: another text is there. `isWhole`: writes all of the word, because the
  /// cursor can be in an empty field that tells nothing, and no letter of `typed` stays there.
  @discardableResult public func replaceWord(
    _ typed: String, with word: String, ending: String = "", isWhole: Bool = false
  ) -> Bool {
    let before = document.before ?? ""
    guard before.hasSuffix(typed) else { return false }
    let same = isWhole ? 0 : zip(typed, word).prefix { $0 == $1 }.count
    type(TypingRules.Change(delete: typed.count - same, insert: word.dropFirst(same) + ending))
    return true
  }

  /// The slide on the space bar. `count` is in characters, as a person counts them. False: it goes over an emoji, and
  /// nobody knows yet how this app counts one. Then ``learnStep(by:)`` does it.
  @discardableResult public func moveCursor(by count: Int) -> Bool {
    let now = snapshot
    let way = Self.way(count, in: now)
    guard !way.isEmpty else {
      // The visible part ends here, and the text can go on.
      document.moveCursor(by: count.signum())
      return true
    }
    let units = Array(way.utf16)
    guard isCountingSure || now.hasSelection || units.count == way.count else { return false }
    document.moveCursor(by: counting.count(units) * count.signum())
    return true
  }

  /// A step over an emoji that waits for the app, and corrects itself. The proxy's own guess always counts characters.
  public func learnStep(by count: Int) async throws(DocumentError) {
    try await exclusively { () async throws(DocumentError) in
      let now = self.snapshot
      let place = now.before.utf16.count
      var known = Known(units: Array(now.visible.utf16), cursor: place)
      try await self.move(to: place + Self.way(count, in: now).utf16.count * count.signum(), &known)
      // At an end of the text a step that is too long looks right, too.
      if known.cursor > 0, known.cursor < known.units.count { self.isCountingSure = true }
    }
  }

  private static func way(_ count: Int, in now: DocumentSnapshot) -> String {
    count > 0 ? String(now.after.prefix(count)) : String(now.before.suffix(-count))
  }

  /// One step of the cursor and back, so that the app tells where it really is, and in which field. After it
  /// ``snapshot`` is the text of the app and no guess. False: the app told nothing, and nobody knows.
  public func prove() async -> Bool {
    let now = snapshot
    guard !now.hasSelection, !now.visible.isEmpty else { return false }
    let states = document.states
    let cursor = now.before.utf16.count
    // Another text is no error here. Then ``move(to:_:)`` already took its step back.
    try? await exclusively { () async throws(DocumentError) in
      self.isProving = true
      defer { self.isProving = false }
      var known = Known(units: Array(now.visible.utf16), cursor: cursor)
      do throws(DocumentError) {
        try await self.findCursor(&known)
        try await self.move(to: cursor, &known)
      } catch {}
      // The app tells the step back some ms later. A key before that would be gone again for a moment.
      if self.document.states != states { await self.waitForNews() }
    }
    return document.states != states
  }

  /// The step of ``prove()`` changes no text, so what the person wants in that moment only waits for its end.
  public func waitForStep() async { while isProving { await pause() } }

  // MARK: Changes of a text that was read before

  /// Changes `text`, which was all or a part of what the keyboard saw.
  public func apply(_ edits: [DocumentEdit], to text: String) async throws(DocumentError) {
    try await apply(edits, to: text, old: text)
  }

  /// `old`: what the person gets back when it goes wrong. `selected`: `text` is all that was visible around it.
  private func apply(
    _ edits: [DocumentEdit], to text: String, old: String, selected: DocumentSnapshot? = nil
  ) async throws(DocumentError) {
    guard !edits.isEmpty else { return }
    try await exclusively { () async throws(DocumentError) in
      do throws(DocumentError) {
        var step = try await self.change(edits, of: text, selected: selected)
        step.old = old
        self.lastStep = step.edits.isEmpty ? nil : step
      } catch {
        if self.isTouched { self.lastStep = nil }
        if self.isTouched, error != .putBack { self.lostText = old }
        throw error
      }
    }
  }

  /// Puts `new` in the place of what `old` showed: its selection, or all of the visible text. The space around stays.
  public func replace(_ old: DocumentSnapshot, with new: String) async throws(DocumentError) {
    let units = Array(old.text.utf16)
    let isSpace: (UInt16) -> Bool = { Unicode.Scalar($0).map { $0.properties.isWhitespace } ?? false }
    let start = units.prefix(while: isSpace).count
    let end = max(start, units.count - units.reversed().prefix(while: isSpace).count)
    let original = String(decoding: units[start..<end], as: UTF16.self)
    // An older step must not look like the one of this answer.
    guard original != new else { return lastStep = nil }
    guard old.hasSelection else {
      return try await apply([DocumentEdit(range: start..<end, original: original, replacement: new)], to: old.text)
    }
    // The same words can stand in another sentence, so the text around them says which ones it were.
    let place = old.before.utf16.count
    let edit = DocumentEdit(range: place + start..<place + end, original: original, replacement: new)
    try await apply([edit], to: old.visible, old: old.text, selected: old)
  }

  public var canUndo: Bool { lastStep?.document == document.id }

  /// Takes the last ``apply(_:to:)`` or ``replace(_:with:)`` back, also when the person typed after it.
  public func undo() async throws(DocumentError) {
    guard let step = lastStep, step.document == document.id else { throw .changed }
    try await exclusively { () async throws(DocumentError) in
      do throws(DocumentError) {
        let known = Array(step.text.utf16)
        let isVisible = Self.shift(of: known, in: Array(self.snapshot.visible.utf16), for: step.edits) != nil
        if !isVisible, let edit = Self.joined(step.edits, in: known) {
          try await self.putBack(edit, in: known, cursor: step.cursor)
        } else {
          _ = try await self.change(step.edits, of: step.text, cursor: step.cursor)
        }
        self.lastStep = nil
      } catch {
        self.lostText = step.old
        // What is back here is the new text.
        throw error == .putBack ? .refused : error
      }
    }
  }

  private func exclusively(_ work: () async throws(DocumentError) -> Void) async throws(DocumentError) {
    await waitForStep()
    guard !isBusy else { throw .changed }
    (isBusy, isTouched, isPlaceSure, lostText) = (true, false, false, nil)
    defer { isBusy = false }
    try await work()
  }

  /// The app shows only a part of the new text. Deletes what is visible, looks again, and goes on up to the start.
  private func putBack(
    _ edit: DocumentEdit, in known: [UInt16], cursor last: (now: Int, old: Int)?
  ) async throws(DocumentError) {
    let now = snapshot
    let (visible, before) = (Array(now.visible.utf16), Array(now.before.utf16))
    let places = (0...known.count).filter { place in
      guard Self.matches(now, known, place), let left = Self.shared(known[..<place], before) else { return false }
      // When these words stand in the visible text twice, the cursor can be behind the other ones.
      let right = min(known.count - place, visible.count - before.count)
      return Self.isOnce(known[place - left..<place + right], in: visible)
    }
    // Often the cursor is some letters behind the edit, because both texts end with them.
    let behind = places.filter { $0 >= edit.range.upperBound }
    let isLast = last.map { places.contains($0.now) } ?? false
    let cursor = isLast ? last?.now : [behind, places].first { $0.count == 1 }?.first
    guard let cursor else { throw .changed }
    var place = Known(units: known, cursor: cursor)
    try await findCursor(&place)
    let end = max(cursor, edit.range.upperBound)
    try await move(to: end, &place)
    place = try await overwrite(edit, in: known, from: end, now.id)
    if isLast, let last { try? await move(to: last.old, &place) }
  }

  /// Deletes from the cursor back to the start of `edit`, and writes its replacement and what stood after it.
  private func overwrite(
    _ edit: DocumentEdit, in known: [UInt16], from cursor: Int, _ id: UUID
  ) async throws(DocumentError) -> Known {
    var end = cursor
    while end > edit.range.lowerBound {
      let shown = await shownLength(of: known[..<end], from: edit.range.lowerBound)
      guard let length = shown, document.id == id else {
        // The person can be in another field by now, and nothing of this text belongs there.
        if document.id == id { write(String(decoding: known[end..<cursor], as: UTF16.self)) }
        throw .refused
      }
      deleteBackward(known[end - length..<end])
      end -= length
    }
    let new = edit.replacement + String(decoding: known[edit.range.upperBound..<cursor], as: UTF16.self)
    write(new)
    let units = known[..<edit.range.lowerBound] + Array(new.utf16) + known[cursor...]
    let place = Known(units: Array(units), cursor: edit.range.lowerBound + new.utf16.count)
    guard await isWritten(place) else { throw .refused }
    return place
  }

  /// How much of the end of `known` the app shows before the cursor, in whole characters and not before `start`, with
  /// the space in front of it. The app needs a moment for the next piece. Nil: another text stands there.
  private func shownLength(of known: ArraySlice<UInt16>, from start: Int) async -> Int? {
    let signs = String(decoding: known[start...], as: UTF16.self).reversed()
    var isAtBreak = false
    for turn in 0..<2 * patience {
      if turn > 0 { await pause() }
      guard let shown = Self.shared(known, Array((document.before ?? "").utf16)) else { continue }
      isAtBreak = shown == 0
      var length = 0
      for sign in signs {
        // After this space the app would show nothing, see below.
        guard length + sign.utf16.count <= shown || length > 0 && sign.isWhitespace else { break }
        length += sign.utf16.count
      }
      if length > 0 { return length }
    }
    // Many apps show nothing at the start of a sentence or of a paragraph.
    return isAtBreak ? signs.first?.utf16.count : nil
  }

  // MARK: The steps

  /// The visible text and the place of the cursor in it, in UTF-16 units.
  private struct Known {
    var units: [UInt16]
    var cursor: Int
  }

  private func change(
    _ edits: [DocumentEdit], of text: String, cursor last: (now: Int, old: Int)? = nil,
    selected: DocumentSnapshot? = nil
  ) async throws(DocumentError) -> UndoStep {
    let now = snapshot
    let visible = Array(now.visible.utf16)
    guard !now.isCut, edits.applied(to: text) != nil,
      let shift = Self.shift(from: selected, to: now, in: text)
        ?? Self.shift(of: Array(text.utf16), in: visible, for: edits)
    else { throw .changed }
    let moved = edits.map {
      DocumentEdit(
        range: $0.range.lowerBound + shift..<$0.range.upperBound + shift, original: $0.original,
        replacement: $0.replacement)
    }.sorted { $0.range.lowerBound < $1.range.lowerBound }
    let steps = moved.compactMap { Self.smallest($0, in: visible) }
    guard !steps.isEmpty else { return UndoStep(text: text, edits: [], document: now.id, old: text) }
    let place = now.before.utf16.count
    var known = Known(units: visible, cursor: place + now.selection.utf16.count)
    let start = known.cursor
    // The end of the whole edit: the end of its smallest part can be inside a word.
    // The old place of the cursor can be out of sight.
    let goal =
      if let last, last.now + shift == start { max(0, last.old + shift) } else { Self.follow(start, through: moved) }

    isPlaceSure = now.hasSelection
    if now.hasSelection {
      let selected = place..<known.cursor
      let isInside = { (step: DocumentEdit) in
        selected.lowerBound <= step.range.lowerBound && step.range.upperBound <= selected.upperBound
      }
      if steps.allSatisfy(isInside) {
        try await replaceSelection(selected, steps, &known)
        try await confirm(known.units, at: known.cursor)
        return Self.undoStep(steps, result: known.units, now.id, old: text)
      }
      try await collapse(&known)
    }
    if known.cursor == steps.last?.range.upperBound { try await findCursor(&known) }
    // From the end, so that the places of the others stay right.
    for (index, step) in steps.enumerated().reversed() {
      try await move(to: step.range.upperBound, &known)
      try await delete(step, &known)
      do throws(DocumentError) { try await insert(step, &known) } catch {
        guard error == .putBack else { throw error }
        try await takeBack(steps[(index + 1)...], start, &known, now.id)
        throw error
      }
    }
    var cursor: Int? = goal
    // The text is right already, so a cursor at another place is no error.
    do throws(DocumentError) { try await move(to: goal, &known) } catch { cursor = nil }
    try await confirm(known.units, at: cursor)
    var step = Self.undoStep(steps, result: known.units, now.id, old: text)
    if !now.hasSelection { step.cursor = cursor.map { ($0, start) } }
    return step
  }

  /// Waits until the app tells its own text. Until then the proxy shows what it expects, also when a field with a limit
  /// took only a part. An app that tells nothing is believed.
  private func confirm(_ units: [UInt16], at cursor: Int?) async throws(DocumentError) {
    for _ in 0..<2 * patience {
      if document.states != statesAtStep {
        let now = snapshot
        let isThere = { Self.matches(now, units, $0) && Self.showsEnough(now, units[..<$0]) }
        if cursor.map(isThere) ?? (0...units.count).contains(where: isThere) { return }
      }
      await pause()
    }
    guard document.states == statesAtStep else { throw .refused }
  }

  /// An app shows only a part of a long text. But when a field took nothing of the new text, one letter that is left
  /// can be the same as its last one. Safari shows ten words, and in Chinese these can be only 14 units.
  private static func showsEnough(_ now: DocumentSnapshot, _ known: ArraySlice<UInt16>) -> Bool {
    let length = now.before.utf16.count
    if length >= min(10, known.count) { return true }
    // The start of a paragraph or of a sentence.
    return Capitalization.sentences.wantsCapital(after: String(decoding: known.dropLast(length), as: UTF16.self))
  }

  // MARK: What goes to the app

  private func write(_ text: String) {
    guard !text.isEmpty else { return }
    (isTouched, statesAtStep) = (true, document.states)
    document.insert(text)
  }

  private func go(_ offset: Int) {
    statesAtStep = document.states
    document.moveCursor(by: offset)
  }

  /// One delete takes a whole emoji, but only one sign of a Thai or Hindi letter. The visible text follows each delete
  /// at once, so it says how many it takes.
  private func deleteBackward(_ part: ArraySlice<UInt16>) {
    guard !part.isEmpty else { return }
    (isTouched, statesAtStep) = (true, document.states)
    let start = Array((document.before ?? "").utf16)
    var left = part
    while !left.isEmpty {
      document.deleteBackward()
      let now = Array((document.before ?? "").utf16)
      let gone = start.count - now.count
      // It does not follow, or the app shows more of the text in the place of what is gone.
      guard gone > part.count - left.count, start.starts(with: now) else {
        for _ in 1..<max(1, Counting.characters.count(left)) { document.deleteBackward() }
        return
      }
      left = part.dropLast(gone)
    }
  }

  private func replaceSelection(
    _ selected: Range<Int>, _ steps: [DocumentEdit], _ known: inout Known
  ) async throws(DocumentError) {
    var units = known.units
    for step in steps.reversed() { units.replaceSubrange(step.range, with: step.replacement.utf16) }
    let end = selected.upperBound + units.count - known.units.count
    let new = String(decoding: units[selected.lowerBound..<end], as: UTF16.self)
    let original = String(decoding: known.units[selected], as: UTF16.self)
    known.units.removeSubrange(selected)
    known.cursor = selected.lowerBound
    guard new.isEmpty else { return try await put(new, for: original, &known) }
    (isTouched, statesAtStep) = (true, document.states)
    document.deleteBackward()
    guard await settle(known.units, at: known.cursor) == known.cursor else { throw .refused }
  }

  /// Safari does not tell of a "Select All", and the first delete would take all of it. A step of the cursor ends a
  /// selection, and then the app tells the real place.
  private func findCursor(_ known: inout Known) async throws(DocumentError) {
    guard !isPlaceSure else { return }
    let cursor = known.cursor
    if let last = String(decoding: known.units[..<cursor], as: UTF16.self).last {
      try await move(to: cursor - last.utf16.count, &known)
    } else if let first = String(decoding: known.units[cursor...], as: UTF16.self).first {
      try await move(to: cursor + first.utf16.count, &known)
    }
  }

  /// Nobody says at which end the cursor comes out of a selection, so look. The step goes to the left: to the right it
  /// can go over the end of the line, and the guess of the proxy stays there.
  private func collapse(_ known: inout Known) async throws(DocumentError) {
    guard let last = String(decoding: known.units[..<known.cursor], as: UTF16.self).last else { throw .refused }
    go(-counting.count(last.utf16))
    for turn in 0..<2 * patience {
      await pause()
      guard document.states != statesAtStep || turn >= patience else { continue }
      let now = snapshot
      if !now.hasSelection, let place = Self.place(of: now, in: known.units, near: known.cursor) {
        known.cursor = place
        return
      }
    }
    throw .refused
  }

  private func move(to goal: Int, _ known: inout Known) async throws(DocumentError) {
    for _ in 0..<5 {
      guard known.cursor != goal else { return }
      let from = known.cursor
      let way = Array(known.units[min(from, goal)..<max(from, goal)])
      let offset = counting.count(way) * (goal - from).signum()
      let isPlain = way.count == Counting.characters.count(way)
      // The guess of the proxy stops at the end of the line, and then the app can be in the next one.
      if !isCountingSure, !isPlain { isPlaceSure = false }
      go(offset)
      guard let found = await settle(known.units, at: goal) else {
        // It went out of the known text, because this app counts an emoji as one step. Without an emoji it is another
        // text. The step can have ended at the end of the text, and then the same way back is too long.
        go(-offset)
        guard !isPlain, counting == .units, let back = await settle(known.units, at: from) else { throw .changed }
        (known.cursor, counting) = (back, .characters)
        continue
      }
      // A web page can change its text and tell nothing until the first step. The keyboard can also miss a key right
      // after a step. Then the text has some letters more or less, and the step seems to be none, or a longer one.
      guard found == goal || found != from && !(isProving && isPlain) else {
        go(-offset)
        throw isPlaceSure ? .refused : .changed
      }
      (known.cursor, isPlaceSure) = (found, true)
      if found == goal { return }
      learn(way: way, from: from, goal: goal, found: found, in: known.units)
    }
    guard known.cursor == goal else { throw .refused }
  }

  /// The cursor came out at another place, so this app counts another way.
  private func learn(way: [UInt16], from: Int, goal: Int, found: Int, in units: [UInt16]) {
    let sent = counting.count(way)
    let passed = Array(units[min(from, found)..<max(from, found)])
    // At an end of the text the last steps did nothing, so their number says nothing.
    let isAtEnd = found == 0 || found == units.count
    let exact = isAtEnd ? nil : Counting.allCases.first { $0 != counting && $0.count(passed) == sent }
    counting = exact ?? (passed.count > way.count ? .characters : .units)
    if exact != nil { isCountingSure = true }
  }

  private func delete(_ step: DocumentEdit, _ known: inout Known) async throws(DocumentError) {
    let (start, end) = (step.range.lowerBound, step.range.upperBound)
    guard start < end else { return }
    let old = known.units
    var left = end
    for _ in 0..<4 {
      deleteBackward(old[start..<left])
      guard let found = await settleDelete(old, from: start, to: end) else { throw .changed }
      if found == start {
        known.units.removeSubrange(start..<end)
        known.cursor = start
        return
      }
      if found < start {
        // The app took more than was asked. Put it back with the new text.
        write(String(decoding: old[found..<start], as: UTF16.self))
        known.units.removeSubrange(start..<end)
        guard await settle(known.units, at: start) == start else { throw .refused }
        known.cursor = start
        return
      }
      guard found < left else { throw .refused }
      left = found
    }
    throw .refused
  }

  private func insert(_ step: DocumentEdit, _ known: inout Known) async throws(DocumentError) {
    guard !step.replacement.isEmpty else { return }
    try await put(step.replacement, for: step.original, &known)
  }

  /// Writes `new` at the cursor, where `original` was.
  private func put(_ new: String, for original: String, _ known: inout Known) async throws(DocumentError) {
    let signs = Array(new.utf16)
    let end = known.cursor + signs.count
    var units = known.units
    units.insert(contentsOf: signs, at: known.cursor)
    write(new)
    var wasTaken = await settle(units, at: end) == end
    // A field can cut a longer text, and one with a single line changes the breaks.
    if wasTaken, signs.count > original.utf16.count || new.contains(where: \.isNewline) {
      wasTaken = await isWritten(Known(units: units, cursor: end))
    }
    if wasTaken { return known = Known(units: units, cursor: end) }
    guard await putBack(original, for: signs, &known) else { throw .refused }
    throw .putBack
  }

  /// Until the next step of the cursor the proxy shows all of the new text, also when the field took only a part of it.
  private func isWritten(_ known: Known) async -> Bool {
    let (units, cursor) = (known.units, known.cursor)
    guard let last = String(decoding: units[..<cursor], as: UTF16.self).last else { return true }
    let way = Array(last.utf16)
    let step = counting.count(way)
    let place = cursor - way.count
    isPlaceSure = false
    go(-step)
    let found = await settle(units, at: place)
    var back = step
    // The text can start before the last step, and then the way back is shorter.
    if let found, found < place { back = min(step, Counting.characters.count(units[found..<cursor])) }
    // Also when it is another text: then the app shows what it really has.
    go(back)
    let isBack = await settle(units, at: cursor) == cursor
    isPlaceSure = true
    guard isBack, found != place else { return isBack }
    // The text is right, but this app counts an emoji another way, so the step went too far.
    guard way.count > 1, !isCountingSure else { return false }
    if let found { learn(way: way, from: cursor, goal: place, found: found, in: units) } else { counting = .characters }
    return true
  }

  /// A field with a limit took only a beginning of the new text, or nothing. The old one did fit, so it comes back.
  /// False: nobody can be sure what the field has now, or the old text did not come back.
  private func putBack(_ original: String, for new: [UInt16], _ known: inout Known) async -> Bool {
    guard document.states != statesAtStep else { return false }
    let now = snapshot
    let left = now.before.isEmpty ? await lookLeft() : nil
    let (start, old, shown) = (known.cursor, known.units, now.before.utf16.count)
    let with = { (part: ArraySlice<UInt16>) in Array(old[..<start]) + part + Array(old[start...]) }
    let fits = { (units: [UInt16], place: Int) in
      guard Self.matches(now, units, place) else { return false }
      guard shown == 0 else { return Self.showsEnough(now, units[..<place]) }
      guard let left, place > 0 else { return left == nil && place == 0 }
      return Self.matches(left, units, place - 1) && Self.showsEnough(left, units[..<(place - 1)])
    }
    let lengths = (0...new.count).filter { fits(with(new[..<$0]), start + $0) }
    // UIKit asks a field once for the deletes and the new text together. When it says no, the old text never went away.
    // The cursor can stand behind it, or before some of it, and then the app shows more after the cursor.
    let (there, end) = (with(Array(original.utf16)[...]), start + original.utf16.count)
    if let place = Self.place(of: now, in: there, near: end), fits(there, place),
      place >= end || now.after.utf16.count > old.count - start,
      !lengths.contains(where: { min(start + $0, shown) > min(end, shown) })
    {
      known = Known(units: there, cursor: place)
      try? await move(to: end, &known)
      return true
    }
    // One letter can fit at many places, so a beginning that explains all that is visible comes first.
    let whole = lengths.filter { start + $0 >= shown }
    let places = whole.isEmpty ? lengths : whole
    guard places.count == 1, let length = places.first else { return false }
    // The field has the answer in a form of its own, such as "- Bread - Milk" on one line.
    let (seen, own) = (Self.letters(now.before.utf16).suffix(12), Self.letters(new))
    if start + length < shown, seen.count >= max(1, min(12, own.count)), own.hasSuffix(seen) { return false }
    let units = with(new[..<length])
    let part = String(decoding: new[..<length], as: UTF16.self)
    let edit = DocumentEdit(range: start..<start + length, original: part, replacement: original)
    do throws(DocumentError) { known = try await overwrite(edit, in: units, from: start + length, now.id) } catch {
      return false
    }
    return true
  }

  private static func letters(_ units: some Collection<UInt16>) -> String {
    String(decoding: units, as: UTF16.self).lowercased().filter { $0.isLetter || $0.isNumber }
  }

  /// iOS shows nothing before the cursor at the start of a sentence, so this looks from one sign further left. Nil: the
  /// text begins here.
  private func lookLeft() async -> DocumentSnapshot? {
    let now = snapshot
    go(-1)
    await waitForNews()
    let left = snapshot
    guard left != now else { return nil }
    go(1)
    await waitForNews()
    return left
  }

  private func waitForNews() async {
    for _ in 0..<patience where document.states == statesAtStep { await pause() }
    // The text can come some ms after the first news, see ``settle(_:at:)``.
    await pause()
  }

  /// The steps after the one that did not fit are done already.
  private func takeBack(
    _ done: ArraySlice<DocumentEdit>, _ cursor: Int, _ known: inout Known, _ id: UUID
  ) async throws(DocumentError) {
    let text = String(decoding: known.units, as: UTF16.self)
    if !done.isEmpty {
      let back = Self.undoStep(Array(done), result: known.units, id, old: text)
      let place = (now: known.cursor, old: cursor)
      do throws(DocumentError) { _ = try await change(back.edits, of: text, cursor: place) } catch { throw .refused }
      return
    }
    // The text is right already.
    try? await move(to: cursor, &known)
  }

  /// Looks until the cursor is where it must be, or the app had enough time. Then the place where it really is.
  private func settle(_ units: [UInt16], at goal: Int) async -> Int? {
    var wasThere = false
    for turn in 0..<2 * patience {
      if turn > 0 { await pause() }
      let (isTold, isLate) = (document.states != statesAtStep, turn >= patience - 1)
      if isPlaceSure || isTold || isLate, Self.matches(snapshot, units, goal) {
        // An app that tells nothing is believed. But a page tells the kind of its field some ms before the text, and
        // in between the guess is still here. So one look is not enough.
        if isPlaceSure || isLate || wasThere { return goal }
        wasThere = true
      }
      // The guess of the proxy is no proof, so a slow app gets more time.
      if isLate, isTold { break }
    }
    return Self.place(of: snapshot, in: units, near: goal)
  }

  /// Where the text ends after a delete that should go from `end` back to `start`.
  private func settleDelete(_ units: [UInt16], from start: Int, to end: Int) async -> Int? {
    let matches = { (now: DocumentSnapshot, place: Int) in
      !now.hasSelection && Self.ends(units[..<place], with: Array(now.before.utf16))
        && Self.starts(units[end...], with: Array(now.after.utf16))
    }
    for turn in 0..<patience {
      if turn > 0 { await pause() }
      if matches(snapshot, start) { return start }
    }
    let now = snapshot
    if let less = (start + 1..<end + 1).first(where: { matches(now, $0) }) { return less }
    return stride(from: start - 1, through: max(0, start - 16), by: -1).first { matches(now, $0) }
  }

  // MARK: Where things are

  /// The selected words can stand in the text more than once, so the text around them must fit, too. Nil: look for the
  /// place without them.
  private static func shift(from old: DocumentSnapshot?, to now: DocumentSnapshot, in text: String) -> Int? {
    if let old {
      let (before, after) = (Array(old.before.utf16), Array(old.after.utf16))
      let (newBefore, newAfter) = (Array(now.before.utf16), Array(now.after.utf16))
      // Each of the two can show more of the text than the other.
      let isBefore = before.count > newBefore.count
        ? ends(before[...], with: newBefore) : ends(newBefore[...], with: before)
      let isAfter = after.count > newAfter.count
        ? starts(after[...], with: newAfter) : starts(newAfter[...], with: after)
      guard now.selection == old.selection, isBefore, isAfter else { return nil }
      return newBefore.count - before.count
    }
    return now.hasSelection && now.selection == text ? now.before.utf16.count : nil
  }

  /// How far `old` is from its place in `visible`. The part that both have must be the same, and there must be only one
  /// such place. When it is not all of `old`, the same words can stand a second time in one of the two, and then nobody
  /// knows which ones they are.
  static func shift(of old: [UInt16], in visible: [UInt16], for edits: [DocumentEdit]) -> Int? {
    guard let first = edits.map(\.range.lowerBound).min(), let last = edits.map(\.range.upperBound).max() else {
      return nil
    }
    let fits = { (shift: Int, isWhole: Bool) -> Bool in
      let start = max(0, -shift)
      let end = min(old.count, visible.count - shift)
      if isWhole, start > 0 || end < old.count { return false }
      // A short piece that is the same proves nothing.
      guard start <= first, last <= end, end - start >= min(old.count, 12) else { return false }
      return old[start..<end] == visible[start + shift..<end + shift]
    }
    for isWhole in [true, false] {
      let all = (-old.count...visible.count).lazy.filter { fits($0, isWhole) }
      let places = fits(0, isWhole) ? [0] : Array(all.prefix(2))
      guard let place = places.first else { continue }
      guard places.count == 1 else { return nil }
      let part = old[max(0, -place)..<min(old.count, visible.count - place)]
      return isWhole || isOnce(part, in: old) && isOnce(part, in: visible) ? place : nil
    }
    return nil
  }

  /// Nothing cannot be there twice.
  private static func isOnce(_ part: ArraySlice<UInt16>, in units: [UInt16]) -> Bool {
    part.isEmpty || (0...units.count - part.count).lazy.filter { units[$0...].starts(with: part) }.prefix(2).count == 1
  }

  /// The place of the cursor in a text that is known. The app shows a part of the text at each side, so the ends that
  /// both have must be the same.
  static func place(of now: DocumentSnapshot, in units: [UInt16], near: Int) -> Int? {
    if matches(now, units, near) { return near }
    // One letter that is the same proves nothing: the app can show another field.
    let (before, after) = (now.before.utf16.count, now.after.utf16.count)
    let enough = min(units.count, before + after, 12)
    let places = (0...units.count).lazy.filter {
      min($0, before) + min(units.count - $0, after) >= enough && matches(now, units, $0)
    }.prefix(2)
    return places.count == 1 ? places.first : nil
  }

  static func matches(_ now: DocumentSnapshot, _ units: [UInt16], _ place: Int) -> Bool {
    guard !now.hasSelection, 0...units.count ~= place else { return false }
    return ends(units[..<place], with: Array(now.before.utf16)) && starts(units[place...], with: Array(now.after.utf16))
  }

  private static let newlines: Set<UInt16> = [10, 13, 0x2028, 0x2029]

  private static func ends(_ known: ArraySlice<UInt16>, with seen: [UInt16]) -> Bool { shared(known, seen) != nil }

  /// How many units both have at the end. Nil: `seen` is another text.
  private static func shared(_ known: ArraySlice<UInt16>, _ seen: [UInt16]) -> Int? {
    if seen.isEmpty { return Sentences.canBegin(after: String(decoding: known, as: UTF16.self)) ? 0 : nil }
    let length = min(known.count, seen.count)
    if known.suffix(length).elementsEqual(seen.suffix(length)) { return length }
    // WebKit can put a line break and a space before the first word of a paragraph.
    let rest = seen.dropFirst(2)
    guard seen.starts(with: [10, 32]), known.suffix(rest.count).elementsEqual(rest),
      known.dropLast(rest.count).last.map(newlines.contains) ?? true
    else { return nil }
    return rest.count
  }

  private static func starts(_ known: ArraySlice<UInt16>, with seen: [UInt16]) -> Bool {
    if seen.isEmpty { return known.first.map(newlines.contains) ?? true }
    let length = min(known.count, seen.count)
    return known.prefix(length).elementsEqual(seen.prefix(length))
  }

  // MARK: Edits

  /// The edits and the text between them as one.
  private static func joined(_ edits: [DocumentEdit], in units: [UInt16]) -> DocumentEdit? {
    guard let start = edits.first?.range.lowerBound, let end = edits.last?.range.upperBound,
      let new = edits.applied(to: String(decoding: units, as: UTF16.self))
    else { return nil }
    return DocumentEdit(
      range: start..<end, original: String(decoding: units[start..<end], as: UTF16.self),
      replacement: String(decoding: Array(new.utf16)[start...].dropLast(units.count - end), as: UTF16.self))
  }

  /// The edit without the characters that both texts have at the ends. Its ends are never inside a character, because a
  /// delete always takes a whole one.
  static func smallest(_ edit: DocumentEdit, in units: [UInt16]) -> DocumentEdit? {
    let text = String(decoding: units, as: UTF16.self)
    var start = edit.range.lowerBound
    var end = edit.range.upperBound
    var new = edit.replacement
    var place = 0
    for sign in text {
      let next = place + sign.utf16.count
      if place < start, start < next {
        new = String(decoding: units[place..<start], as: UTF16.self) + new
        start = place
      }
      if place < end, end < next {
        new += String(decoding: units[end..<next], as: UTF16.self)
        end = next
      }
      place = next
      if place >= edit.range.upperBound { break }
    }
    var old = Array(String(decoding: units[start..<end], as: UTF16.self))
    var signs = Array(new)
    let same = { (a: Character, b: Character) in a.utf16.elementsEqual(b.utf16) }
    while let a = old.first, let b = signs.first, same(a, b) {
      old.removeFirst()
      signs.removeFirst()
      start += a.utf16.count
    }
    while let a = old.last, let b = signs.last, same(a, b) {
      old.removeLast()
      signs.removeLast()
      end -= a.utf16.count
    }
    guard !old.isEmpty || !signs.isEmpty else { return nil }
    return DocumentEdit(range: start..<end, original: String(old), replacement: String(signs))
  }

  /// Where the cursor of the person is after the steps, relative to the text around it.
  private static func follow(_ cursor: Int, through steps: [DocumentEdit]) -> Int {
    var shift = 0
    for step in steps where step.range.lowerBound < cursor || step.range.isEmpty && step.range.lowerBound <= cursor {
      let new = step.replacement.utf16.count
      if step.range.upperBound <= cursor { shift += new - step.range.count } else {
        return step.range.lowerBound + shift + new
      }
    }
    return cursor + shift
  }

  private static func undoStep(_ steps: [DocumentEdit], result: [UInt16], _ id: UUID, old: String) -> UndoStep {
    var shift = 0
    let back = steps.map { step in
      let start = step.range.lowerBound + shift
      let new = step.replacement.utf16.count
      shift += new - step.range.count
      return DocumentEdit(range: start..<start + new, original: step.replacement, replacement: step.original)
    }
    return UndoStep(text: String(decoding: result, as: UTF16.self), edits: back, document: id, old: old)
  }
}
