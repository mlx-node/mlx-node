import Foundation

/// The seconds of a move from one version of the code to another. The app has the numbers (`Motion.code`).
public struct UiCodeTiming: Sendable, Equatable {
  /// What stays glides to its new place, and the block gets its new height.
  public var glide: Double
  /// What goes lifts by a part of a line and fades.
  public var leave: Double
  public var lift: Double
  /// The new words start here when something moves or goes, each character takes `character`, and all of them together
  /// take from `shortest` to `longest`.
  public var typing: Double
  public var character: Double
  public var shortest: Double
  public var longest: Double
  /// The band of a changed line.
  public var band: Double
  /// The caret after the last character.
  public var caret: Double
  /// A move that goes back runs this much faster.
  public var back: Double

  public init(
    glide: Double, leave: Double, lift: Double, typing: Double, character: Double, shortest: Double, longest: Double,
    band: Double, caret: Double, back: Double
  ) {
    (self.glide, self.leave, self.lift) = (glide, leave, lift)
    (self.typing, self.character, self.shortest, self.longest) = (typing, character, shortest, longest)
    (self.band, self.caret, self.back) = (band, caret, back)
  }
}

/// How a word looks at one moment.
public struct UiCodePose: Sendable, Equatable {
  /// From the start of the line, in font sizes.
  public var x: Double
  /// The line it stands on.
  public var y: Double
  public var opacity = 1.0
  /// How much of it is typed.
  public var typed = 1.0

  public init(x: Double, y: Double, opacity: Double = 1, typed: Double = 1) {
    (self.x, self.y, self.opacity, self.typed) = (x, y, opacity, typed)
  }
}

extension UiCodePose {
  /// On its way out: `gone` goes from 0 to 1.
  fileprivate func left(_ gone: Double, lift: Double) -> UiCodePose {
    UiCodePose(x: x, y: y - lift * gone, opacity: opacity * (1 - gone), typed: typed)
  }
}

/// A version of the code with the places of its words.
public struct UiCodeSheet: Sendable {
  /// What the font has to fit: the widest line of all steps in font sizes, and the digits of the longest one's last
  /// line number.
  public struct Extent: Sendable, Equatable {
    public var widest: Double
    public var digits: Int
    public init(widest: Double, digits: Int) { (self.widest, self.digits) = (widest, digits) }
  }

  public let step: String
  /// The place of the step in the list.
  public let place: Int
  public let code: String
  public let text: AttributedString
  public let words: [UiCode.Word]
  /// Where each word starts on its line, in font sizes.
  public let starts: [Double]
  /// Two words with the same number have the same colors.
  public let paints: [Int]
  public let lines: Int
  public let bands: [UiCode.Band]
  public let extent: Extent

  public init(
    step: String, place: Int, code: String, text: AttributedString, words: [UiCode.Word], starts: [Double],
    paints: [Int], lines: Int, bands: [UiCode.Band], extent: Extent
  ) {
    (self.step, self.place, self.code, self.text, self.words) = (step, place, code, text, words)
    (self.starts, self.paints, self.lines, self.bands, self.extent) = (starts, paints, lines, bands, extent)
  }

  /// Nothing to draw anew.
  func isSame(as other: UiCodeSheet) -> Bool {
    step == other.step && extent == other.extent && bands == other.bands && code == other.code
  }

  var rest: [UiCodePose] { zip(words, starts).map { UiCodePose(x: $1, y: Double($0.line)) } }
}

/// The way from the words on the screen to the words of a sheet.
struct UiCodeMove: Sendable {
  /// A second of the move, with what all words need of it.
  struct Moment {
    let t: Double
    /// How far the words that stay are on their way.
    let share: Double
    /// How far the words that go are gone.
    let gone: Double
    /// How strong the new and the old colors of a word are that changes them. The new ones come in over the old ones,
    /// which then go: the word is never lighter than its colors.
    let paint: (new: Double, old: Double)
  }

  let timing: UiCodeTiming
  /// For each new word its old one, or -1, and the other way round.
  let pairs: [Int]
  let partners: [Int]
  private let from: [UiCodePose]
  private let to: [UiCodePose]
  /// The new words that stay and change their color.
  private let recolored: [Bool]
  /// The new words in reading order, when each one starts and how long it takes.
  private let typed: [(word: Int, start: Double, length: Double)]
  /// For each new word its place in `typed`, or -1.
  private let typedAt: [Int]
  let typeStart: Double
  let typeEnd: Double
  /// 0 when all that stays is in its place.
  let glides: Double
  private let linesFrom: Double
  private let linesTo: Double
  let bandStarts: [Double]
  let length: Double

  init(
    _ from: [UiCodePose], _ old: UiCodeSheet, _ new: UiCodeSheet, lines: Double, resizes: Bool, hasBands: Bool,
    _ timing: UiCodeTiming
  ) {
    let to = new.rest, pairs = UiCode.pairs(old.words, new.words)
    var partners = Array(repeating: -1, count: from.count)
    for (new, old) in pairs.enumerated() where old >= 0 { partners[old] = new }
    let recolored = pairs.enumerated().map { $1 >= 0 && old.paints[$1] != new.paints[$0] }
    let isMoved = resizes || lines != Double(new.lines) || pairs.enumerated().contains { $1 >= 0 && from[$1] != to[$0] }
    let hasLeavers = partners.contains(-1), glides = isMoved ? timing.glide : 0

    let fresh = pairs.indices.filter { pairs[$0] < 0 }
    let characters = Double(fresh.map { new.words[$0].text.count }.reduce(0, +))
    let typeStart = fresh.isEmpty || !isMoved && !hasLeavers ? 0 : timing.typing
    let typing = fresh.isEmpty ? 0 : min(timing.longest, max(timing.shortest, characters * timing.character))
    var typed: [(word: Int, start: Double, length: Double)] = [], typedAt = pairs.map { _ in -1 }, before = 0.0
    for word in fresh {
      let count = Double(new.words[word].text.count)
      typedAt[word] = typed.count
      typed.append((word, typeStart + typing * before / characters, typing * count / characters))
      before += count
    }
    let bandStarts = new.bands.map { band in
      let lines = band.line..<band.line + band.count
      return typed.first { lines.contains(new.words[$0.word].line) }?.start ?? (isMoved ? timing.typing : 0)
    }

    (self.timing, self.pairs, self.partners, self.from, self.to) = (timing, pairs, partners, from, to)
    (self.recolored, self.typed, self.typedAt, self.bandStarts) = (recolored, typed, typedAt, bandStarts)
    (self.typeStart, typeEnd, self.glides) = (typeStart, typeStart + typing, glides)
    (linesFrom, linesTo) = (lines, Double(new.lines))
    length = max(
      glides, recolored.contains(true) ? timing.glide : 0, hasBands || hasLeavers ? timing.leave : 0,
      fresh.isEmpty ? 0 : typeStart + typing + timing.caret, bandStarts.map { $0 + timing.band }.max() ?? 0)
  }

  func moment(_ t: Double) -> Moment {
    let color = Self.glide(t / timing.glide)
    return Moment(
      t: t, share: glides > 0 ? Self.glide(t / glides) : 1, gone: Self.fade(t / timing.leave),
      paint: (min(1, color * 2), min(1, (1 - color) * 2)))
  }

  func lines(_ now: Moment) -> Double { linesFrom + (linesTo - linesFrom) * now.share }

  /// A new word, or an old one that stays.
  func pose(new word: Int, _ now: Moment) -> UiCodePose {
    let end = to[word]
    guard typedAt[word] < 0 else {
      let item = typed[typedAt[word]], since = now.t - item.start
      guard since > 0 else { return UiCodePose(x: end.x, y: end.y, opacity: 0, typed: 0) }
      return UiCodePose(x: end.x, y: end.y, opacity: min(1, since / 0.05), typed: min(1, since / item.length))
    }
    let start = from[pairs[word]]
    func mix(_ a: Double, _ b: Double) -> Double { a + (b - a) * now.share }
    return UiCodePose(
      x: mix(start.x, end.x), y: mix(start.y, end.y), opacity: mix(start.opacity, 1), typed: mix(start.typed, 1))
  }

  /// An old word, where it goes or stays.
  func pose(old word: Int, _ now: Moment) -> UiCodePose {
    partners[word] >= 0 ? pose(new: partners[word], now) : from[word].left(now.gone, lift: timing.lift)
  }

  /// How strong a word is in the colors of its new and of its old sheet.
  func paint(new word: Int, _ now: Moment) -> (new: Double, old: Double) { recolored[word] ? now.paint : (1, 0) }

  /// The word that is typed last, and how strong the caret after it is.
  func caret(_ now: Moment) -> (word: Int, opacity: Double)? {
    guard now.t > typeStart, let last = typed.last(where: { $0.start <= now.t }) else { return nil }
    let opacity = 1 - max(0, now.t - typeEnd) / timing.caret
    return opacity > 0 ? (last.word, opacity) : nil
  }

  func band(new index: Int, _ now: Moment) -> Double { min(1, max(0, (now.t - bandStarts[index]) / timing.band)) }

  // MARK: Curves

  /// Arc's `ease.inOut` and `ease.standard`.
  static func glide(_ x: Double) -> Double { bezier(x, 0.65, 0, 0.35, 1) }
  static func fade(_ x: Double) -> Double { bezier(x, 0.22, 1, 0.36, 1) }

  private static func bezier(_ x: Double, _ x1: Double, _ y1: Double, _ x2: Double, _ y2: Double) -> Double {
    if x <= 0 { return 0 }
    if x >= 1 { return 1 }
    func at(_ t: Double, _ a: Double, _ b: Double) -> Double {
      3 * (1 - t) * (1 - t) * t * a + 3 * (1 - t) * t * t * b + t * t * t
    }
    var low = 0.0, high = 1.0
    for _ in 0..<24 {
      let middle = (low + high) / 2
      if at(middle, x1, x2) < x { low = middle } else { high = middle }
    }
    return at((low + high) / 2, y1, y2)
  }
}

/// The sheet on the screen and its move to the next one: forward, back on its own way, or under a finger. It has no
/// clock: every question names the second.
public struct UiCodeTrack: Sendable {
  public typealias Bands = [(band: UiCode.Band, opacity: Double)]
  /// The font fits these extents, each with its share.
  public typealias Extents = [(extent: UiCodeSheet.Extent, share: Double)]

  private struct Page: Sendable {
    let id: Int
    let sheet: UiCodeSheet
  }

  private struct Running: Sendable {
    let to: Page
    let move: UiCodeMove
    let bands: Bands
    let extents: Extents
    /// It started at rest, so its way back ends at rest.
    let isWhole: Bool
    /// How far it was at `since`, and its speed from there: 0 under a finger.
    var at = 0.0
    var since: Double
    var speed: Double

    var share: Double { at / max(move.length, .leastNonzeroMagnitude) }
    func time(_ now: Double) -> Double { min(move.length, max(0, at + max(0, now - since) * speed)) }
    mutating func run(_ speed: Double, _ now: Double) { (at, since, self.speed) = (time(now), now, speed) }

    func bands(_ now: UiCodeMove.Moment) -> Bands {
      to.sheet.bands.enumerated().map { ($1, move.band(new: $0, now)) }
    }
    func extents(_ now: UiCodeMove.Moment) -> Extents {
      extents.map { ($0.extent, $0.share * (1 - now.share)) } + [(to.sheet.extent, now.share)]
    }
  }

  /// What still goes from a move that another one took over.
  private struct Ghost: Sendable {
    let page: Page
    let words: [UiCodePose?]
    let bands: Bands
    let since: Double
  }

  private let timing: UiCodeTiming
  private var page: Page
  private var newest = 0
  private var running: Running?
  private var ghosts: [Ghost] = []
  /// Where the finger was at the start of the move it holds.
  private var grip: Double?

  public init(_ sheet: UiCodeSheet, timing: UiCodeTiming) { (page, self.timing) = (Page(id: 0, sheet: sheet), timing) }

  /// The sheet that the code is at or goes to.
  public var target: UiCodeSheet { (running.map { $0.speed > 0 ? $0.to : page } ?? page).sheet }
  public var isAtRest: Bool { running == nil }
  /// Nothing moves by itself.
  public var isStill: Bool { (running?.speed ?? 0) == 0 && ghosts.isEmpty }

  /// Goes to a sheet from wherever the words are.
  public mutating func go(to next: UiCodeSheet, at now: Double, animated: Bool = true) {
    let target = target, back = -timing.back
    if next.isSame(as: target), running?.speed != 0 { return }
    grip = nil
    // The same step with other code is a step that still grows.
    guard animated, next.step != target.step || next.code == target.code else {
      newest += 1
      (page, running, ghosts) = (Page(id: newest, sheet: next), nil, [])
      return
    }
    if let move = running, next.isSame(as: move.to.sheet) {
      running?.run(1, now)
    } else if let move = running, move.isWhole, next.isSame(as: page.sheet) {
      running?.run(back, now)
    } else {
      begin(next, at: now, speed: 1)
    }
  }

  /// Ends what is over.
  public mutating func settle(at now: Double) {
    let leave = timing.leave
    ghosts.removeAll { now - $0.since >= leave }
    guard let move = running, move.speed != 0 else { return }
    let t = move.time(now)
    if move.speed > 0, t >= move.move.length {
      (page, running) = (move.to, nil)
    } else if move.speed < 0, t <= 0 {
      running = nil
    }
  }

  private mutating func begin(_ next: UiCodeSheet, at now: Double, speed: Double) {
    let isWhole = running == nil
    var poses = page.sheet.rest, lines = Double(page.sheet.lines)
    var bands: Bands = page.sheet.bands.map { ($0, 1) }, extents: Extents = [(page.sheet.extent, 1)]
    if let old = running {
      let move = old.move, moment = move.moment(old.time(now)), isForward = old.speed >= 0
      let newBands = old.bands(moment), oldBands = Self.leaving(old.bands, moment.gone)
      // The words that this move brings nowhere go on by themselves.
      let gone = isForward ? page : old.to
      ghosts.append(
        Ghost(
          page: gone,
          words: gone.sheet.words.indices.map { word in
            if isForward { return move.partners[word] < 0 ? move.pose(old: word, moment) : nil }
            return move.pairs[word] < 0 ? move.pose(new: word, moment) : nil
          }, bands: isForward ? oldBands : newBands, since: now))
      if isForward {
        poses = old.to.sheet.words.indices.map { word in
          var pose = move.pose(new: word, moment)
          pose.opacity *= move.paint(new: word, moment).new
          return pose
        }
        page = old.to
      } else {
        poses = page.sheet.words.indices.map { word in
          var pose = move.pose(old: word, moment)
          if move.partners[word] >= 0, move.paint(new: move.partners[word], moment).old > 0 {
            pose.opacity *= moment.paint.old
          }
          return pose
        }
      }
      (bands, lines, extents) = (isForward ? newBands : oldBands, move.lines(moment), old.extents(moment))
    }
    newest += 1
    running = Running(
      to: Page(id: newest, sheet: next),
      move: UiCodeMove(
        poses, page.sheet, next, lines: lines,
        resizes: extents.contains { $0.extent != next.extent && $0.share > 0 }, hasBands: !bands.isEmpty, timing),
      bands: bands, extents: extents, isWhole: isWhole, since: now, speed: speed)
  }

  private static func leaving(_ bands: Bands, _ gone: Double) -> Bands {
    bands.map { ($0.band, $0.opacity * (1 - gone)) }
  }

  // MARK: Finger

  /// Moves the code with the finger. `way` counts in whole moves from where the finger came down, to later steps up.
  /// The answer is how far the finger pulls where no step is.
  public mutating func drag(to way: Double, at now: Double, sheet: (_ place: Int) -> UiCodeSheet?) -> Double {
    if grip == nil {
      running?.run(0, now)
      grip = way - (running.map { side($0) * $0.share } ?? 0)
    }
    let far = way - (grip ?? way)
    if let move = running {
      let share = far * side(move)
      if share >= 0 || !move.isWhole {
        running?.at = min(1, max(0, share)) * move.move.length
        return 0
      }
      running = nil
    }
    guard far != 0 else { return 0 }
    guard let next = sheet(page.sheet.place + (far > 0 ? 1 : -1)) else { return far }
    begin(next, at: now, speed: 0)
    if let length = running?.move.length { running?.at = min(1, abs(far)) * length }
    return 0
  }

  /// The finger is gone: past about a third of the way, or with a flick (1 to later steps, -1 to earlier ones), the
  /// move goes on, else it goes back. The answer is the step where it ends, nil when the finger held no move.
  public mutating func release(flick: Double, at now: Double) -> String? {
    defer { grip = nil }
    guard let move = running, move.speed == 0 else { return nil }
    let back = -timing.back
    if move.share > 0.36 || flick * side(move) > 0 && move.share > 0.04 {
      running?.run(1, now)
    } else if move.isWhole {
      running?.run(back, now)
    } else {
      begin(page.sheet, at: now, speed: 1)
    }
    return target.step
  }

  private func side(_ move: Running) -> Double { move.to.sheet.place >= page.sheet.place ? 1 : -1 }

  // MARK: What to draw

  public struct Layer: Sendable, Identifiable {
    public let id: Int
    public let sheet: UiCodeSheet
    /// Nil at rest: the plain text. A word without a pose is not drawn.
    public let words: [UiCodePose?]?
    public var caret: (word: Int, opacity: Double)?
  }

  /// A move under way: the id of the layer it brings, and how far the words that stay are.
  public struct Way: Sendable, Equatable {
    public let layer: Int
    public let share: Double
  }

  public struct Scene: Sendable {
    /// The last one is what shows, or what the move brings.
    public var layers: [Layer]
    /// Nil at rest.
    public var way: Way?
    public var lines: Double
    public var bands: Bands
    public var extents: Extents
  }

  public func scene(at now: Double) -> Scene {
    let old = page.sheet
    var scene = Scene(
      layers: [], lines: Double(old.lines), bands: old.bands.map { ($0, 1) }, extents: [(old.extent, 1)])
    if let running {
      let move = running.move, moment = move.moment(running.time(now)), new = running.to.sheet
      scene.way = Way(layer: running.to.id, share: moment.share)
      scene.layers = [
        Layer(
          id: page.id, sheet: old,
          words: old.words.indices.map { word in
            let partner = move.partners[word]
            guard partner >= 0 else { return move.pose(old: word, moment) }
            let paint = move.paint(new: partner, moment).old
            guard paint > 0 else { return nil }
            var pose = move.pose(new: partner, moment)
            pose.opacity *= paint
            return pose
          }),
        Layer(
          id: running.to.id, sheet: new,
          words: new.words.indices.map { word in
            var pose = move.pose(new: word, moment)
            pose.opacity *= move.paint(new: word, moment).new
            return pose
          }, caret: move.caret(moment)),
      ]
      (scene.lines, scene.extents) = (move.lines(moment), running.extents(moment))
      scene.bands = Self.leaving(running.bands, moment.gone) + running.bands(moment)
    } else {
      scene.layers = [Layer(id: page.id, sheet: old, words: nil)]
    }
    let gone = ghosts.map { ghost in
      let gone = UiCodeMove.fade((now - ghost.since) / timing.leave)
      scene.bands += Self.leaving(ghost.bands, gone)
      return Layer(
        id: ghost.page.id, sheet: ghost.page.sheet, words: ghost.words.map { $0?.left(gone, lift: timing.lift) })
    }
    scene.layers = gone + scene.layers
    return scene
  }
}
