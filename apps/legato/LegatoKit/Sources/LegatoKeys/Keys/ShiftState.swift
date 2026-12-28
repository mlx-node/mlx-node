import Foundation

/// The shift key: a person sets it, or the start of a sentence does.
public struct ShiftState: Sendable, Equatable {
  public enum Mode: Sendable { case off, on, locked }

  public private(set) var mode = Mode.off
  /// The person decided, so the text does not change it before the next letter.
  private var isByHand = false
  private var lastTap: TimeInterval?

  /// Two taps in this time lock the capitals.
  public static let doubleTap: TimeInterval = 0.35

  public init() {}

  public var isUpper: Bool { mode != .off }

  public mutating func tap(at time: TimeInterval) {
    defer { isByHand = true }
    if mode == .locked {
      mode = .off
      lastTap = nil
    } else if let lastTap, time - lastTap <= Self.doubleTap {
      mode = .locked
      self.lastTap = nil
    } else {
      mode = mode == .on ? .off : .on
      lastTap = time
    }
  }

  /// A letter went into the text.
  public mutating func typed() {
    if mode == .on { mode = .off }
    isByHand = false
    lastTap = nil
  }

  /// `wantsCapital`: the text before the cursor asks for one.
  public mutating func follow(wantsCapital: Bool) {
    guard mode != .locked, !isByHand else { return }
    mode = wantsCapital ? .on : .off
  }

  /// The cursor went to another place, so what the person set for the old one is over.
  public mutating func reset() {
    isByHand = false
    lastTap = nil
    if mode == .on { mode = .off }
  }
}

/// When a letter is a capital without shift.
public enum Capitalization: Sendable {
  case none, words, sentences, all

  public func wantsCapital(after before: String) -> Bool {
    switch self {
    case .none: false
    case .all: true
    case .words: before.last.map { $0.isWhitespace || Self.openers.contains($0) } ?? true
    case .sentences: Self.startsSentence(after: before)
    }
  }

  private static let openers: Set<Character> = ["\"", "'", "“", "‘", "„", "«", "(", "[", "¿", "¡"]
  private static let closers: Set<Character> = ["\"", "'", "”", "’", "»", ")", "]"]
  private static let ends: Set<Character> = [".", "!", "?", "…", "。", "！", "？"]
  /// A period after one of these is not the end of a sentence.
  private static let short: Set<String> = [
    "e.g", "i.e", "vs", "mr", "mrs", "ms", "dr", "a.m", "p.m", "etc", "approx",
    "z.b", "d.h", "bzw", "evtl", "inkl", "exkl", "ca", "usw", "ggf", "bspw", "nr", "tel",
    "p.ex", "qqch", "sr", "sra",
  ]

  private static func startsSentence(after before: String) -> Bool {
    var rest = before[...]
    while let last = rest.last, openers.contains(last) { rest.removeLast() }
    guard let last = rest.last else { return true }
    guard last.isWhitespace else { return false }
    while let last = rest.last, last.isWhitespace {
      if last.isNewline { return true }
      rest.removeLast()
    }
    while let last = rest.last, closers.contains(last) { rest.removeLast() }
    guard let end = rest.last else { return true }
    guard ends.contains(end) else { return false }
    guard end == "." else { return true }
    let word = rest.dropLast().reversed().prefix { !$0.isWhitespace && !openers.contains($0) }
    return !short.contains(String(word.reversed()).lowercased())
  }
}
