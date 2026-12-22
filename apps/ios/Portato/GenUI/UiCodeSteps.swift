import CoreText
import PortatoKit
import SwiftUI

/// Code that moves from version to version: words that stay glide to their new place, words that go lift away, and new
/// ones are typed behind a caret. The arrows, the dots, a sideways drag and Play go through the steps.
struct UiCodeSteps: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.uiCardTitle) private var card
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Environment(\.dynamicTypeSize) private var typeSize
  @Environment(\.displayScale) private var scale
  @Environment(\.scenePhase) private var phase
  @Environment(\.uiIsCovered) private var isCovered
  @State private var board = CodeBoard()
  @State private var isSeen = true
  /// Counts what the person did.
  @State private var acts = 0

  var body: some View {
    let all = part.kids.filter { $0.node.tag == "CodeStep" }.map { CodeStep($0.node) }
    let ready = all.filter { !$0.isPartial }
    // Until a step is ready, the first one shows as it grows.
    let steps = ready.isEmpty ? Array(all.prefix(1)) : ready
    let broken = part.kids.filter { $0.node.tag == "Broken" }
    if !steps.isEmpty {
      let language = CodeLanguage(fence: part.node.string("language") ?? "")
      let asked =
        UiCode.shown(steps.map(\.id), picked: scope.opened.steps[part.id], streamed: scope.arrivals.isStreamed) ?? 0
      let sheet = board.sheet(asked, of: steps, language)
      // What the code goes to follows what was asked in the same frame, so new captions and dots come in at rest.
      let shown = steps.firstIndex { $0.id == board.shown } ?? asked
      let rest = CodeRest(
        step: steps[shown].id, isRunning: board.isPlaying && board.isAtRest && isSeen && phase == .active)
      panel(steps, shown, sheet, language)
        .onChange(of: CodeGoal(sheet), initial: true) { board.go(to: sheet, animated: !reduce && isSeen) }
        .onScrollVisibilityChange(threshold: 0.01) {
          isSeen = $0
          // Nothing moves where nobody sees it.
          if !$0 { board.settle(at: .greatestFiniteMagnitude) }
        }
        .onChange(of: rest) { board.rest($0, $1) }
        // The page has the same step: only one of the two may walk on.
        .onChange(of: isCovered) { if isCovered { board.stop() } }
        .task(id: rest) {
          guard rest.isRunning else { return }
          try? await Task.sleep(for: .seconds(board.restLeft))
          if !Task.isCancelled { walk(steps, shown) }
        }
        .sensoryFeedback(.selection, trigger: acts)
    }
    if !broken.isEmpty { UiKids(parts: broken, scope: scope) }
  }

  private func panel(_ steps: [CodeStep], _ shown: Int, _ sheet: UiCodeSheet, _ language: CodeLanguage?) -> some View {
    let step = steps[shown], isMany = steps.count > 1
    let counts = shown > 0 ? board.counts(steps[shown - 1], step) : nil
    let spoken = UiCode.spoken(step: shown, of: steps.count, title: step.title, counts: counts)
    let edge: CGFloat = card == nil ? 16 : 12
    return VStack(alignment: .leading, spacing: 0) {
      HStack(spacing: 0) {
        CodeName(name: name(step, language))
        Spacer(minLength: 8)
        if isMany {
          CodeCounts(counts: counts)
          IconButton(board.isPlaying ? "Pause" : "Play the steps", icon: board.isPlaying ? "pause" : "play") {
            play(steps, shown)
          }
          .font(.ui(.footnote))
          .foregroundStyle(Theme.secondary)
          .contentTransition(.symbolEffect(.replace))
          .motion(Motion.snappy, value: board.isPlaying)
          .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        }
        CopyButton(text: step.source, label: "Copy code")
          .dynamicTypeSize(...DynamicTypeSize.accessibility1)
          .simultaneousGesture(TapGesture().onEnded { board.stop() })
      }
      .padding(.leading, edge)
      .padding(.trailing, 2)
      .frame(minHeight: 48)
      Theme.borderSubtle.frame(height: 1)
      CodeArea(
        board: board, sheet: sheet, ruler: CodeRuler(typeSize: typeSize, scale: scale), edge: edge, canDrag: isMany,
        sheetAt: { steps.indices.contains($0) ? board.sheet($0, of: steps, language) : nil },
        touched: { touch(step.id) },
        landed: { id in
          if id != step.id { acts += 1 }
          scope.opened.steps[part.id] = id
        }
      )
      .accessibilityRepresentation {
        CodeSpoken(code: step.code, value: isMany ? spoken : nil) { isUp in
          let next = shown + (isUp ? 1 : -1)
          if steps.indices.contains(next) { turn(to: steps[next].id) }
        }
      }
      if isMany || !step.title.isEmpty || !step.note.isEmpty {
        Theme.borderSubtle.frame(height: 1)
        CodeFooter(steps: steps, shown: shown, board: board, edge: edge) { next in
          guard next != shown else { return touch(step.id) }
          turn(to: steps[next].id)
          let counts = next > 0 ? board.counts(steps[next - 1], steps[next]) : nil
          AccessibilityNotification.Announcement(
            UiCode.spoken(step: next, of: steps.count, title: steps[next].title, counts: counts)
          ).post()
        }
      }
    }
    .frame(idealWidth: UiPlotFrame.ideal, maxWidth: .infinity, alignment: .leading)
    .card(radius: card == nil ? Theme.cardRadius : Theme.wellRadius)
  }

  private func name(_ step: CodeStep, _ language: CodeLanguage?) -> String {
    let named = part.node.string("language") ?? ""
    return [step.file, part.node.string("file") ?? "", language?.name ?? named].first { !$0.isEmpty } ?? "Code"
  }

  // MARK: Steps

  /// The person holds on to a step: Play stops, and no later step takes its place.
  private func touch(_ id: String) {
    board.stop()
    scope.opened.steps[part.id] = id
  }

  private func turn(to id: String) {
    acts += 1
    touch(id)
  }

  /// Walks once to the last step. From there it starts at the first.
  private func play(_ steps: [CodeStep], _ shown: Int) {
    if board.isPlaying { return board.stop() }
    board.isPlaying = true
    scope.opened.steps[part.id] = steps[shown == steps.count - 1 ? 0 : shown].id
  }

  private func walk(_ steps: [CodeStep], _ shown: Int) {
    let next = min(shown + 1, steps.count - 1)
    scope.opened.steps[part.id] = steps[next].id
    if next == steps.count - 1 { board.stop() }
  }
}

private struct CodeStep: Identifiable, Equatable {
  let id: String
  /// What is copied.
  let source: String
  let code: String
  let title: String
  let note: String
  let file: String
  /// Its end did not come yet.
  let isPartial: Bool

  init(_ node: UiNode) {
    id = node.id
    source = node.string("code") ?? ""
    code = UiSigns.text(source)
    title = node.string("title") ?? ""
    note = node.string("note") ?? ""
    file = node.string("file") ?? ""
    isPartial = node.flag("partial")
  }
}

/// What makes the code go on.
private struct CodeGoal: Equatable {
  let step: String
  let code: String
  let extent: UiCodeSheet.Extent
  let bands: [UiCode.Band]

  init(_ sheet: UiCodeSheet) {
    (step, code, extent, bands) = (sheet.step, sheet.code, sheet.extent, sheet.bands)
  }
}

/// Play rests on a step.
private struct CodeRest: Equatable {
  let step: String
  let isRunning: Bool
}

/// The code as VoiceOver has it: read as it is, and a swipe up or down goes to another step.
private struct CodeSpoken: View {
  let code: String
  /// Nil: there is only one step.
  let value: String?
  let adjust: (_ isUp: Bool) -> Void

  var body: some View {
    if let value {
      Text(code).accessibilityValue(value).accessibilityAdjustableAction { adjust($0 == .increment) }
    } else {
      Text(code)
    }
  }
}

// MARK: Board

/// The moving code of one view, Play, and what was worked out for each step.
@Observable
private final class CodeBoard {
  private(set) var track: UiCodeTrack?
  /// The step the code is at or goes to, and whether it is there. Not read from the track: that changes under a finger.
  private(set) var shown: String?
  private(set) var isAtRest = true
  /// How far the finger pulls the code where no step is.
  private(set) var pull: CGFloat = 0
  var isPlaying = false
  /// The rest on the step so far, and since when it goes on.
  private(set) var rested = 0.0
  private(set) var restsSince: Date?

  private static var now: Double { Date.now.timeIntervalSinceReferenceDate }

  private func keep(_ track: UiCodeTrack) {
    self.track = track
    if shown != track.target.step { shown = track.target.step }
    if isAtRest != track.isAtRest { isAtRest = track.isAtRest }
  }

  func go(to sheet: UiCodeSheet, animated: Bool) {
    var track = track ?? UiCodeTrack(sheet, timing: Motion.code)
    track.go(to: sheet, at: Self.now, animated: animated)
    keep(track)
  }

  func settle(at now: Double) {
    guard var track, !track.isStill else { return }
    track.settle(at: now)
    if track.isStill { keep(track) }
  }

  // MARK: Play

  func stop() { if isPlaying { isPlaying = false } }

  var restLeft: Double { max(0, Motion.codeRest - rested) }

  func rest(_ old: CodeRest, _ new: CodeRest) {
    rested = isPlaying && old.step == new.step ? rested + (restsSince.map { -$0.timeIntervalSinceNow } ?? 0) : 0
    restsSince = new.isRunning ? .now : nil
  }

  // MARK: Finger

  private struct Finger {
    let start: CGFloat
    var points: [(x: CGFloat, at: Double)] = []

    /// In points for a second. A finger that lay still has none.
    var speed: CGFloat {
      let recent = points.filter { CodeBoard.now - $0.at < 0.1 }
      guard let first = recent.first, let last = recent.last, last.at > first.at else { return 0 }
      return (last.x - first.x) / (last.at - first.at)
    }
  }
  @ObservationIgnored private var finger: Finger?
  var isHeld: Bool { finger != nil }

  /// The way of the finger for a whole move.
  private func reach(_ width: CGFloat) -> CGFloat { min(380, max(160, width * 0.55)) }

  func drag(to x: CGFloat, width: CGFloat, moves: Bool, sheet: (_ place: Int) -> UiCodeSheet?) {
    if finger == nil { finger = Finger(start: x) }
    finger?.points.append((x, Self.now))
    guard moves, let finger, var track else { return }
    let reach = reach(width)
    let far = track.drag(to: (finger.start - x) / reach, at: Self.now, sheet: sheet) * reach
    // The step that shows is the one the finger leaves it at.
    self.track = track
    if isAtRest != track.isAtRest { isAtRest = track.isAtRest }
    // Like rubber: 40 points at most.
    let pulled = far == 0 ? 0 : (far < 0 ? 40 : -40) * (1 - 1 / (1 + abs(far) * 0.012))
    if pulled != pull { pull = pulled }
  }

  /// The step that the finger leaves the code at. With `moves` off, nothing moved under it.
  func release(moves: Bool, sheet: (_ place: Int) -> UiCodeSheet?) -> String? {
    guard let finger else { return nil }
    self.finger = nil
    let speed = finger.speed
    guard moves else {
      let way = (finger.points.last?.x ?? finger.start) - finger.start
      guard abs(way) > 48, let place = track?.target.place else { return nil }
      return sheet(place + (way < 0 ? 1 : -1))?.step
    }
    pull = 0
    guard var track else { return nil }
    let step = track.release(flick: abs(speed) > 450 ? (speed < 0 ? 1 : -1) : 0, at: Self.now)
    keep(track)
    return step
  }

  // MARK: What was worked out

  private struct Parts {
    let code: String
    let language: CodeLanguage?
    let words: [UiCode.Word]
    let starts: [Double]
    let widest: Double
    let lines: Int
    var painted: (text: AttributedString, paints: [Int])?
  }
  private struct Pair: Hashable {
    let before: String
    let after: String
  }
  @ObservationIgnored private var parts: [String: Parts] = [:]
  @ObservationIgnored private var painters: [String: CodePainter] = [:]
  @ObservationIgnored private var bands: [Pair: [UiCode.Band]] = [:]
  @ObservationIgnored private var changes: [Pair: UiCode.Counts] = [:]

  func counts(_ before: CodeStep, _ step: CodeStep) -> UiCode.Counts {
    let pair = Pair(before: before.code, after: step.code)
    if let known = changes[pair] { return known }
    let counts = UiCode.counts(before.code, step.code)
    changes[pair] = counts
    return counts
  }

  func sheet(_ index: Int, of steps: [CodeStep], _ language: CodeLanguage?) -> UiCodeSheet {
    let all = steps.map { measured($0, language) }, step = steps[index]
    var own = all[index]
    if own.painted == nil {
      let painter = painters[step.id] ?? CodePainter()
      painters[step.id] = painter
      let text = painter.paint(step.code, language)
      own.painted = (text, CodeRuler.paints(text, own.words, step.code))
      parts[step.id] = own
    }
    let lines = all.map(\.lines).max() ?? 1
    return UiCodeSheet(
      step: step.id, place: index, code: step.code, text: own.painted?.text ?? "", words: own.words,
      starts: own.starts, paints: own.painted?.paints ?? [], lines: own.lines,
      bands: index > 0 ? bands(steps[index - 1], step, all[index - 1].words, own.words) : [],
      // Room for two digits, or a later step with ten lines moves the code of this one.
      extent: UiCodeSheet.Extent(widest: all.map(\.widest).max() ?? 0, digits: max(2, String(lines).count)))
  }

  private func measured(_ step: CodeStep, _ language: CodeLanguage?) -> Parts {
    if let known = parts[step.id], known.code == step.code, known.language == language { return known }
    let words = UiCode.words(step.code), size = CodeRuler.measure(step.code, words)
    let new = Parts(
      code: step.code, language: language, words: words, starts: size.starts, widest: size.widest, lines: size.lines)
    parts[step.id] = new
    return new
  }

  private func bands(
    _ before: CodeStep, _ step: CodeStep, _ old: [UiCode.Word], _ new: [UiCode.Word]
  ) -> [UiCode.Band] {
    let pair = Pair(before: before.code, after: step.code)
    if let known = bands[pair] { return known }
    let lines = UiCode.bands(new, UiCode.pairs(old, new))
    bands[pair] = lines
    return lines
  }
}

// MARK: Sizes

/// The sizes of code for one width. All of them can be mixed, on the way from one font size to another.
nonisolated private struct CodeFit: Equatable {
  var size = 0.0
  /// The height of a line, and in it the way down to the text and to its baseline.
  var line = 0.0
  var top = 0.0
  var base = 0.0
  /// The end of the line numbers and the start of the code.
  var numbers = 0.0
  var start = 0.0
  /// The width of everything.
  var width = 0.0

  mutating func add(_ other: CodeFit, _ share: Double) {
    size += other.size * share
    line += other.line * share
    top += other.top * share
    base += other.base * share
    numbers += other.numbers * share
    start += other.start * share
    width += other.width * share
  }
}

/// Geist Mono: how wide code is, and which size fits.
nonisolated private struct CodeRuler: Equatable {
  /// The size of a code block in an answer, with the person's text size.
  private let base: CGFloat
  private let scale: CGFloat

  static let font = "GeistMono-Regular"
  /// In font sizes: a character, the space between the numbers and the code, a line, and the font over and under its
  /// baseline.
  private static let cell = 0.6, gap = 2.4 * cell, leading = 1.7
  static let ascent = 1.005, descent = 0.295

  init(typeSize: DynamicTypeSize, scale: CGFloat) {
    base = UIFontMetrics(forTextStyle: .footnote).scaledValue(
      for: 13, compatibleWith: UITraitCollection(preferredContentSizeCategory: UIContentSizeCategory(typeSize)))
    self.scale = scale
  }

  /// The largest size with which the widest line fits, from the size of the answer down to 11 (more for a person with a
  /// larger text size). What does not fit then scrolls sideways.
  func fit(_ extent: UiCodeSheet.Extent, _ width: CGFloat, edge: CGFloat) -> CodeFit {
    let numbers = Double(extent.digits) * Self.cell, code = numbers + Self.gap + extent.widest
    let least = min(base, max(11, base * 11 / 13))
    let size = min(base, max(least, (width - edge * 2) / code * 0.999))
    let line = pixels(size * Self.leading), top = pixels((line - size * (Self.ascent + Self.descent)) / 2)
    return CodeFit(
      size: size, line: line, top: top, base: top + size * Self.ascent, numbers: edge + pixels(numbers * size),
      start: edge + pixels((numbers + Self.gap) * size), width: edge * 2 + code * size)
  }

  /// Whole pixels: a text that stands between them is drawn at another place when it starts to move.
  private func pixels(_ value: Double) -> Double { (value * scale).rounded() / scale }

  func fit(_ extents: UiCodeTrack.Extents, _ width: CGFloat, edge: CGFloat) -> CodeFit {
    if let first = extents.first, extents.allSatisfy({ $0.extent == first.extent }) {
      return fit(first.extent, width, edge: edge)
    }
    return extents.reduce(into: CodeFit()) { $0.add(fit($1.extent, width, edge: edge), $1.share) }
  }

  /// Where the words start and how wide the widest line is, in font sizes. A Chinese character is not two of the others
  /// wide, so CoreText says it.
  static func measure(_ code: String, _ words: [UiCode.Word]) -> (starts: [Double], widest: Double, lines: Int) {
    let look = [NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName(font as CFString, 13, nil)]
    let lines = code.split(separator: "\n", omittingEmptySubsequences: false)
    var starts: [Double] = [], widest = 0.0, next = 0
    for (number, line) in lines.enumerated() {
      let isPlain = line.utf8.allSatisfy { $0 < 0x80 }
      let text = isPlain
        ? nil : CTLineCreateWithAttributedString(NSAttributedString(string: String(line), attributes: look))
      while next < words.count, words[next].line == number {
        let start = words[next].start
        starts.append(text.map { CTLineGetOffsetForStringIndex($0, start, nil) / 13 } ?? Double(start) * cell)
        next += 1
      }
      widest = max(
        widest, text.map { CTLineGetTypographicBounds($0, nil, nil, nil) / 13 } ?? Double(line.utf8.count) * cell)
    }
    return (starts, widest, lines.count)
  }

  /// For each word a number for its colors.
  static func paints(_ text: AttributedString, _ words: [UiCode.Word], _ code: String) -> [Int] {
    var units: [Int] = [], starts = [0]
    for run in text.runs {
      units += repeatElement(run.swiftUI.foregroundColor?.hashValue ?? 0, count: text[run.range].utf16.count)
    }
    for (index, unit) in code.utf16.enumerated() where unit == 0x0A { starts.append(index + 1) }
    return words.map { word in
      let start = starts[word.line] + word.start, own = units[start..<start + word.length]
      return own.allSatisfy { $0 == own.first } ? own.first ?? 0 : Array(own).hashValue
    }
  }
}

// MARK: Header and footer

private struct CodeName: View {
  let name: String

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      Image(systemName: "doc.text").foregroundStyle(Theme.tertiary).accessibilityHidden(true)
      Text(name).foregroundStyle(Theme.foreground).fixedSize(horizontal: false, vertical: true)
    }
    .font(.ui(.subheadline, .medium))
    .padding(.vertical, 6)
  }
}

/// "+2 −1", the lines that the step changed. The first step has none.
private struct CodeCounts: View {
  let counts: UiCode.Counts?
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let isShown = counts.map { $0.added + $0.removed > 0 } ?? false
    ZStack {
      if let counts, isShown {
        HStack(spacing: 6) {
          UiNumber(text: "+\(counts.added)", value: Double(counts.added)).foregroundStyle(Theme.success)
          UiNumber(text: "\u{2212}\(counts.removed)", value: Double(counts.removed)).foregroundStyle(Theme.danger)
        }
        .font(.code(.caption))
        .fixedSize()
        .accessibilityElement()
        .accessibilityLabel(UiCode.spoken(counts))
        .transition(.opacity)
      }
    }
    .animation(reduce ? nil : Motion.fast, value: isShown)
  }
}

/// What the step does, and the way to the others.
private struct CodeFooter: View {
  let steps: [CodeStep]
  let shown: Int
  let board: CodeBoard
  let edge: CGFloat
  let turn: (Int) -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    // A width decides, not the words: the ideal width of the first form is the least one it takes.
    ViewThatFits(in: .horizontal) {
      HStack(spacing: 12) {
        captions.frame(maxWidth: .infinity, alignment: .leading)
        if steps.count > 1 { controls.fixedSize() }
      }
      .padding(EdgeInsets(top: 10, leading: edge, bottom: 10, trailing: steps.count > 1 ? 4 : edge))
      .frame(minWidth: 520, idealWidth: 520, maxWidth: .infinity)
      VStack(spacing: 0) {
        captions.frame(maxWidth: .infinity, alignment: .leading).padding(.horizontal, edge)
        if steps.count > 1 { controls.padding(.horizontal, 4) }
      }
      .padding(.top, 12)
      .padding(.bottom, steps.count > 1 ? 2 : 12)
      .frame(minWidth: 0, idealWidth: UiPlotFrame.ideal, maxWidth: .infinity)
    }
  }

  private var captions: some View {
    CaptionHeight(shares: UiVector(steps.indices.map { $0 == shown ? 1 : 0 })) {
      ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
        let title = step.title.isEmpty ? "Step \(index + 1)" : step.title
        CodeCaption(title: title, note: step.note, isShown: index == shown)
      }
    }
    // With Reduce Motion `.motion` is a short fade, which would still move the parts of the footer.
    .animation(reduce ? nil : Motion.smooth, value: shown)
    // A longer note does not stand on the dots while the place for it grows.
    .clipped()
  }

  private var controls: some View {
    HStack(spacing: 0) {
      arrow("Previous step", "chevron.left", to: shown - 1)
      HStack(spacing: 0) {
        ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
          Button { turn(index) } label: {
            CodeDot(board: board, isShown: index == shown)
              .frame(minWidth: index == shown ? 28 : 10, maxWidth: 44, minHeight: 44)
              .contentShape(.rect)
          }
          .buttonStyle(.row)
          .transition(.opacity)
        }
      }
      .animation(reduce ? nil : Motion.morph, value: steps.count)
      // The arrows do the same, and the code has the step as its value.
      .accessibilityHidden(true)
      arrow("Next step", "chevron.right", to: shown + 1)
    }
    .dynamicTypeSize(...DynamicTypeSize.accessibility1)
  }

  private func arrow(_ name: String, _ icon: String, to next: Int) -> some View {
    let isOn = steps.indices.contains(next)
    return IconButton(name, icon: icon) { turn(next) }
      .font(.ui(.footnote))
      .foregroundStyle(isOn ? Theme.secondary : Theme.borderStrong)
      .disabled(!isOn)
      .animation(reduce ? nil : Motion.fast, value: isOn)
  }
}

/// Titles and notes in one place. It is as high as the one that shows, also on the way from one to another.
@Animatable
private struct CaptionHeight: Layout {
  var shares: UiVector

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let sizes = subviews.map { $0.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil)) }
    return CGSize(
      width: sizes.map(\.width).max() ?? 0,
      height: sizes.enumerated().reduce(0) { $0 + $1.element.height * shares[$1.offset] })
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews { view.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: nil)) }
  }
}

private struct CodeCaption: View {
  let title: String
  let note: String
  let isShown: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(title).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
      if !note.isEmpty { Text(note).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
    }
    .multilineTextAlignment(.leading)
    .fixedSize(horizontal: false, vertical: true)
    .animation(reduce ? nil : isShown ? Motion.reveal : Motion.exit) {
      $0.opacity(isShown ? 1 : 0).blur(radius: isShown || reduce ? 0 : 2)
    }
    // It comes from below, and goes where it is.
    .animation(reduce ? nil : isShown ? Motion.reveal : Motion.reveal.delay(0.2)) {
      $0.offset(y: isShown || reduce ? 0 : 6)
    }
    .accessibilityElement(children: .combine)
    .accessibilityHidden(!isShown)
  }
}

/// The dot of a step. The one that shows is a pill, which fills up while Play rests on it.
private struct CodeDot: View {
  let board: CodeBoard
  let isShown: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    Capsule().fill(Theme.borderStrong)
      .overlay {
        Capsule().fill(Theme.accent.opacity(0.24)).background(Theme.surface, in: .capsule).opacity(isShown ? 1 : 0)
      }
      .overlay(alignment: .leading) {
        let isStill = !isShown || board.restsSince == nil || reduce
        TimelineView(.animation(minimumInterval: 1 / 30, paused: isStill)) { time in
          GeometryReader { proxy in
            Capsule().fill(Theme.accent).offset(x: (fill(time.date) - 1) * proxy.size.width)
          }
        }
        .opacity(isShown ? 1 : 0)
      }
      .clipShape(.capsule)
      .frame(width: isShown ? 24 : 6, height: 6)
      .animation(reduce ? nil : Motion.morph, value: isShown)
  }

  private func fill(_ now: Date) -> CGFloat {
    guard board.isPlaying, !reduce else { return 1 }
    let rested = board.rested + (board.restsSince.map { max(0, now.timeIntervalSince($0)) } ?? 0)
    return min(1, rested / Motion.codeRest)
  }
}

// MARK: Code

/// The code with its line numbers and bands. While it moves, its height follows the lines.
private struct CodeArea: View {
  let board: CodeBoard
  /// What shows until the board has its own.
  let sheet: UiCodeSheet
  let ruler: CodeRuler
  let edge: CGFloat
  let canDrag: Bool
  let sheetAt: (_ place: Int) -> UiCodeSheet?
  let touched: () -> Void
  let landed: (_ step: String) -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let track = board.track ?? UiCodeTrack(sheet, timing: Motion.code)
    TimelineView(.animation(paused: track.isStill)) { time in
      let scene = track.scene(at: time.date.timeIntervalSinceReferenceDate)
      let lines = scene.lines, extents = scene.extents, ruler = ruler, edge = edge
      UiPlotFrame(height: { edge * 2 + lines * ruler.fit(extents, $0, edge: edge).line }) {
        GeometryReader { proxy in
          CodeScroll(
            scene: scene, board: board, ruler: ruler, edge: edge, size: proxy.size, gesture: pan(proxy.size.width)
          ) { board.stop() }
        }
      }
      .onChange(of: time.date) { board.settle(at: $1.timeIntervalSinceReferenceDate) }
    }
    .transaction { $0.animation = nil }
  }

  private func pan(_ width: CGFloat) -> (Bool) -> SidewaysPan {
    { fits in
      SidewaysPan(
        isOn: canDrag && fits,
        moved: { point in
          if !board.isHeld { touched() }
          board.drag(to: point.x, width: width, moves: !reduce, sheet: sheetAt)
        }, ended: { if let step = board.release(moves: !reduce, sheet: sheetAt) { landed(step) } })
    }
  }
}

private struct CodeScroll: View {
  let scene: UiCodeTrack.Scene
  let board: CodeBoard
  let ruler: CodeRuler
  let edge: CGFloat
  let size: CGSize
  let gesture: (_ fits: Bool) -> SidewaysPan
  let scrolled: () -> Void
  @State private var position = ScrollPosition()
  @State private var offset = Offset()

  private final class Offset {
    var now: CGFloat = 0
    /// At the start of the move.
    var from: CGFloat = 0
  }

  /// What the scroll follows.
  private struct Stand: Equatable {
    let layer: Int
    let step: String
    let way: UiCodeTrack.Way?
  }

  /// A move brings the code back to the start of its lines, and a move that runs back returns it to where it was.
  private func follow(_ old: Stand, _ new: Stand) {
    if let way = new.way {
      if old.way?.layer != way.layer { offset.from = offset.now }
      if offset.from > 0 { position.scrollTo(x: offset.from * (1 - way.share)) }
    } else if let way = old.way {
      if offset.from > 0 { position.scrollTo(x: new.layer == way.layer ? 0 : offset.from) }
      offset.from = 0
    } else if old.step != new.step, offset.now > 0 {
      position.scrollTo(x: 0)
    }
  }

  var body: some View {
    let look = ruler.fit(scene.extents, size.width, edge: edge), width = max(size.width, look.width)
    let fits = look.width <= size.width
    ScrollView(.horizontal) {
      ZStack(alignment: .topLeading) {
        CodeBands(bands: scene.bands, line: look.line, edge: edge)
        if let newest = scene.extents.last {
          CodeNumbers(
            count: scene.layers.map(\.sheet.lines).max() ?? 1, lines: scene.lines, edge: edge,
            fit: ruler.fit(newest.extent, size.width, edge: edge), look: look)
        }
        ZStack(alignment: .topLeading) {
          ForEach(scene.layers) { layer in
            CodeLayer(layer: layer, edge: edge, fit: ruler.fit(layer.sheet.extent, size.width, edge: edge), look: look)
          }
        }
        .modifier(CodePull(board: board))
      }
      .frame(width: width, height: size.height, alignment: .topLeading)
      .contentShape(.rect)
      .gesture(gesture(fits))
    }
    .scrollDisabled(fits)
    .scrollIndicators(.hidden)
    .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
    .onScrollPhaseChange { if $1 == .interacting { scrolled() } }
    .scrollPosition($position)
    .onScrollGeometryChange(for: CGFloat.self, of: \.contentOffset.x) { offset.now = $1 }
    .onChange(of: scene.layers.last.map { Stand(layer: $0.id, step: $0.sheet.step, way: scene.way) }) { old, new in
      if let old, let new { follow(old, new) }
    }
  }
}

/// The code follows a finger that pulls where no step is, and springs back without it. It reads the pull by itself: a
/// change that comes through the `TimelineView` has no animation.
private struct CodePull: ViewModifier {
  let board: CodeBoard

  func body(content: Content) -> some View {
    content.offset(x: board.pull).animation(board.pull == 0 ? Motion.press : nil, value: board.pull)
  }
}

/// The lines that the step changed.
private struct CodeBands: View {
  let bands: UiCodeTrack.Bands
  let line: Double
  let edge: CGFloat
  @Environment(\.colorScheme) private var scheme

  var body: some View {
    Canvas { context, size in
      for (band, opacity) in bands where opacity > 0 {
        let place = CGRect(
          x: 0, y: edge + Double(band.line) * line, width: size.width, height: Double(band.count) * line)
        context.fill(Path(place), with: .color(Theme.accent.opacity((scheme == .dark ? 0.11 : 0.07) * opacity)))
      }
    }
    .allowsHitTesting(false)
  }
}

private struct CodeNumbers: View {
  let count: Int
  let lines: Double
  let edge: CGFloat
  let fit: CodeFit
  let look: CodeFit

  var body: some View {
    let numbers = NumbersRenderer(
      lines: lines, size: look.size / fit.size, line: look.line - fit.line, base: look.base - fit.base)
    let text = (1...max(1, count)).map(String.init).joined(separator: "\n")
    CodeText(id: count, text: AttributedString(text), size: fit.size, line: fit.line)
      .equatable()
      .textRenderer(numbers)
      .multilineTextAlignment(.trailing)
      .foregroundStyle(Theme.tertiary)
      .fixedSize()
      .frame(width: 0, alignment: .trailing)
      .offset(x: look.numbers, y: edge + fit.top)
  }
}

/// The words of one sheet: the plain text at rest, each word in its pose on the way.
private struct CodeLayer: View {
  let layer: UiCodeTrack.Layer
  let edge: CGFloat
  /// The sizes that the text is laid out with, and those it has now.
  let fit: CodeFit
  let look: CodeFit
  @Environment(\.displayScale) private var scale

  var body: some View {
    CodeText(id: layer.id, text: layer.sheet.text, size: fit.size, line: fit.line)
      .equatable()
      .textRenderer(renderer)
      .foregroundStyle(Theme.foreground)
      .fixedSize()
      .offset(x: fit.start, y: edge + fit.top)
  }

  private var renderer: WordsRenderer {
    guard let poses = layer.words else {
      return WordsRenderer(words: [], marks: nil, caret: nil, room: EdgeInsets(), scale: scale)
    }
    let sheet = layer.sheet, size = look.size / fit.size
    var room = EdgeInsets(top: 2, leading: 2, bottom: 2, trailing: 2)
    let marks = poses.enumerated().map { index, pose -> WordsRenderer.Mark? in
      guard let pose, pose.opacity > 0, pose.typed > 0 else { return nil }
      let word = sheet.words[index]
      let mark = WordsRenderer.Mark(
        x: look.start + pose.x * look.size - fit.start - sheet.starts[index] * fit.size,
        y: pose.y * look.line + look.base - Double(word.line) * fit.line - fit.base, size: size, opacity: pose.opacity,
        units: pose.typed < 1 ? word.units(typed: pose.typed) : .max)
      room.top = max(room.top, -mark.y + fit.line)
      room.bottom = max(room.bottom, mark.y + fit.line)
      room.leading = max(room.leading, -mark.x + fit.size)
      room.trailing = max(room.trailing, mark.x + fit.size * 2)
      return mark
    }
    // Whole points, or the glyphs move by a part of a pixel.
    room = EdgeInsets(
      top: room.top.rounded(.up), leading: room.leading.rounded(.up), bottom: room.bottom.rounded(.up),
      trailing: room.trailing.rounded(.up))
    let caret = layer.caret.map { WordsRenderer.Caret(word: $0.word, opacity: $0.opacity, size: fit.size) }
    return WordsRenderer(words: sheet.words, marks: marks, caret: caret, room: room, scale: scale)
  }
}

extension UiCode.Word {
  /// The length of its first characters, at least one, that are `typed` of all.
  fileprivate func units(typed: Double) -> Int {
    let count = max(1, Int((typed * Double(text.count)).rounded(.up)))
    return text.prefix(count).utf16.count
  }
}

/// Text that is laid out once for a sheet and a size, and drawn by a renderer over it.
private struct CodeText: View, Equatable {
  let id: Int
  let text: AttributedString
  let size: Double
  let line: Double

  static func == (a: CodeText, b: CodeText) -> Bool { a.id == b.id && a.size == b.size && a.line == b.line }

  var body: some View {
    Text(text).font(.custom(CodeRuler.font, fixedSize: size)).lineHeight(.exact(points: line))
  }
}

/// Line numbers in their size and place. The last one fades with the height of the block.
nonisolated private struct NumbersRenderer: TextRenderer {
  let lines: Double
  let size: Double
  /// How much more a line and its baseline have.
  let line: Double
  let base: Double

  func draw(layout: Text.Layout, in context: inout GraphicsContext) {
    for (index, number) in layout.enumerated() where Double(index) < lines {
      var context = context
      context.opacity = min(1, lines - Double(index))
      if size != 1 || line != 0 {
        let end = number.typographicBounds.rect.maxX, y = number.origin.y
        context.translateBy(x: end, y: y + Double(index) * line + base)
        context.scaleBy(x: size, y: size)
        context.translateBy(x: -end, y: -y)
      }
      context.draw(number)
    }
  }
}

/// Draws the words of a text where they are now. All words stand on the glyphs of the same layout as the text at rest,
/// so a move begins and ends on the same pixels.
nonisolated private struct WordsRenderer: TextRenderer {
  struct Mark {
    /// How far the word is from its place in the text.
    let x: Double
    let y: Double
    let size: Double
    let opacity: Double
    /// How much of it is typed.
    let units: Int

  }
  struct Caret {
    let word: Int
    let opacity: Double
    let size: Double
  }

  let words: [UiCode.Word]
  /// Nil at rest. A word without a mark is not drawn.
  let marks: [Mark?]?
  let caret: Caret?
  /// How far the words are out of the text.
  let room: EdgeInsets
  /// The pixels of a point.
  let scale: Double

  var displayPadding: EdgeInsets { room }

  func draw(layout: Text.Layout, in context: inout GraphicsContext) {
    guard let marks else {
      for line in layout { context.draw(line) }
      return
    }
    var caretPoint: CGPoint?
    var next = 0
    /// Where the word under way starts: it can have pieces in several colors.
    var anchor = (word: -1, x: CGFloat.zero)
    for (number, line) in layout.enumerated() {
      let first = next
      while next < words.count, words[next].line == number { next += 1 }
      guard first < next, let start = line.lazy.compactMap({ $0.characterIndices.min() }).min() else { continue }
      for run in line {
        let places = run.characterIndices.map { start.distance(to: $0) }
        var from = 0
        while from < places.count {
          guard let word = word(at: places[from], first..<next) else {
            from += 1
            continue
          }
          let range = words[word].start..<words[word].start + min(words[word].length, marks[word]?.units ?? 0)
          var end = from
          while end < places.count, range.contains(places[end]) { end += 1 }
          if end > from, let mark = marks[word] {
            let slice = run[from..<end]
            if anchor.word != word { anchor = (word, slice.typographicBounds.rect.minX) }
            draw(slice, mark, at: CGPoint(x: anchor.x, y: line.origin.y), in: context)
            if word == caret?.word {
              caretPoint = CGPoint(x: slice.typographicBounds.rect.maxX + mark.x, y: line.origin.y + mark.y)
            }
          }
          from = max(end, from + 1)
        }
      }
    }
    if let caret, let point = caretPoint {
      let bar = CGRect(
        x: point.x, y: point.y - CodeRuler.ascent * caret.size, width: 2,
        height: (CodeRuler.ascent + CodeRuler.descent) * caret.size)
      context.fill(Path(roundedRect: bar, cornerRadius: 1), with: .color(Theme.accent.opacity(caret.opacity)))
    }
  }

  private func draw(_ slice: Text.Layout.RunSlice, _ mark: Mark, at start: CGPoint, in context: GraphicsContext) {
    var context = context
    context.opacity = mark.opacity
    // The text at rest has each glyph on whole pixels. A word that only goes up or down keeps them there, so it does
    // not shift sideways when it starts and lands.
    if mark.size == 1, abs(mark.x) * scale < 0.5 {
      context.translateBy(x: 0, y: (mark.y * scale).rounded() / scale)
      return context.draw(slice)
    }
    context.translateBy(x: start.x + mark.x, y: start.y + mark.y)
    context.scaleBy(x: mark.size, y: mark.size)
    context.translateBy(x: -start.x, y: -start.y)
    context.draw(slice, options: .disablesSubpixelQuantization)
  }

  /// The word of a line that holds a character.
  private func word(at place: Int, _ range: Range<Int>) -> Int? {
    var low = range.lowerBound, high = range.upperBound
    while low < high {
      let middle = (low + high) / 2
      if words[middle].start <= place { low = middle + 1 } else { high = middle }
    }
    guard low > range.lowerBound else { return nil }
    let word = low - 1
    return place < words[word].start + words[word].length ? word : nil
  }
}
