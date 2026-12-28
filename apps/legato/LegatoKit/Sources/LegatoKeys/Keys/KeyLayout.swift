import CoreGraphics

public enum KeyPage: Sendable, Hashable { case letters, numbers, symbols }

/// The order of the letters.
public enum Letters: String, Sendable, Hashable, CaseIterable {
  case qwerty, qwertz, azerty, spanish

  public var rows: [[String]] {
    switch self {
    case .qwerty: Self.split("qwertyuiop", "asdfghjkl", "zxcvbnm")
    case .qwertz: Self.split("qwertzuiopü", "asdfghjklöä", "yxcvbnm")
    case .azerty: Self.split("azertyuiop", "qsdfghjklm", "wxcvbn'")
    case .spanish: Self.split("qwertyuiop", "asdfghjklñ", "zxcvbnm")
    }
  }

  /// The money sign on the first page of signs.
  var currency: String { self == .qwerty ? "$" : "€" }

  static func split(_ rows: String...) -> [[String]] { rows.map { $0.map(String.init) } }
}

/// One key and its share of the row.
public struct Key: Sendable, Hashable {
  public enum Action: Sendable, Hashable {
    case text(String)
    case shift, delete, space, enter, globe, dismiss
    case page(KeyPage)
  }

  public var action: Action
  /// The touch area, in widths of one letter key. The areas of a row leave no hole.
  public var width: Double
  /// The parts of the touch area at both ends that show nothing.
  public var before: Double
  public var after: Double
  /// The number of the key on its page, from ``KeyLayout/frames(in:metrics:)``. Two keys of a page can do the same.
  public var place = 0

  public init(_ action: Action, width: Double = 1, before: Double = 0, after: Double = 0) {
    self.action = action
    self.width = width
    self.before = before
    self.after = after
  }

  public var text: String? { if case .text(let text) = action { text } else { nil } }
  public var isLetter: Bool { text?.first?.isLetter == true && text?.count == 1 }
}

/// The keys of one page, row by row.
public struct KeyLayout: Sendable, Hashable {
  public enum Shape: Sendable, Hashable { case phone, pad }

  public var rows: [[Key]]
  /// The widths of a row, together.
  public var columns: Double

  public init(
    letters: Letters = .qwerty, page: KeyPage = .letters, field: Field = Field(), shape: Shape = .phone,
    hasGlobe: Bool = false, decimalSeparator: String = "."
  ) {
    if field.isPad {
      rows = Self.pad(field.kind, hasGlobe: hasGlobe, decimalSeparator: decimalSeparator)
      columns = 3
      return
    }
    let signs = page == .letters ? letters.rows : Self.signs(page, shape, letters.currency)
    switch shape {
    case .phone:
      columns = Double(max(10, signs[0].count))
      rows = Self.phone(signs, page, field, columns, hasGlobe)
    case .pad:
      columns = Double(max(10, signs[0].count) + 1)
      rows = Self.tablet(signs, page, field, columns, hasGlobe)
    }
  }

  // MARK: The rows

  /// The space between a wide key and the letters beside it.
  private static let gap = 0.2
  private static let wide = 2.5
  private static let narrow = 1.25

  private static func phone(
    _ signs: [[String]], _ page: KeyPage, _ field: Field, _ columns: Double, _ hasGlobe: Bool
  ) -> [[Key]] {
    let side = 1.5 + (columns - 10) / 2
    let inner = columns - side * 2
    let middle = signs[2].map { Key(.text($0), width: inner / Double(signs[2].count)) }
    let left: Key.Action = page == .letters ? .shift : .page(page == .numbers ? .symbols : .numbers)
    return [
      centered(signs[0], in: columns), centered(signs[1], in: columns),
      [Key(left, width: side, after: gap)] + middle + [Key(.delete, width: side, before: gap)],
      phoneBottom(page, field, columns, hasGlobe),
    ]
  }

  private static func phoneBottom(_ page: KeyPage, _ field: Field, _ columns: Double, _ hasGlobe: Bool) -> [Key] {
    let other = Key.Action.page(page == .letters ? .numbers : .letters)
    var start = [Key(other, width: hasGlobe ? narrow : wide)]
    if hasGlobe { start.append(Key(.globe, width: narrow)) }
    let middle = columns - wide * 2
    return start + between(field.kind, width: middle) + [Key(.enter, width: wide)]
  }

  /// The space bar and the signs that a field needs beside it.
  private static func between(_ kind: Field.Kind, width: Double) -> [Key] {
    switch kind {
    case .email: [Key(.space, width: width - 2), Key(.text("@")), Key(.text("."))]
    case .social: [Key(.space, width: width - 2), Key(.text("@")), Key(.text("#"))]
    case .search: [Key(.space, width: width - 1), Key(.text("."))]
    case .url:
      [Key(.text("."), width: width * 0.3), Key(.text("/"), width: width * 0.3), Key(.text(".com"), width: width * 0.4)]
    case .text, .number, .decimal, .phone: [Key(.space, width: width)]
    }
  }

  private static func tablet(
    _ signs: [[String]], _ page: KeyPage, _ field: Field, _ columns: Double, _ hasGlobe: Bool
  ) -> [[Key]] {
    let enter = max(1, min(1.5, columns - Double(signs[1].count)))
    var second = signs[1].map { Key(.text($0)) }
    let pad = columns - Double(second.count) - enter
    second[0].before = pad
    second[0].width += pad

    let left: Key.Action = page == .letters ? .shift : .page(page == .numbers ? .symbols : .numbers)
    var third = signs[2].map { Key(.text($0)) }
    if page == .letters { third += [Key(.text(",")), Key(.text("."))] }
    let other = Key.Action.page(page == .letters ? .numbers : .letters)
    let start = [Key(other, width: 1.5)] + (hasGlobe ? [Key(.globe, width: 1)] : [])
    let end = [Key(other, width: 1.5), Key(.dismiss, width: 1)]
    let taken = (start + end).reduce(0) { $0 + $1.width }
    return [
      signs[0].map { Key(.text($0), width: (columns - 1) / Double(signs[0].count)) } + [Key(.delete)],
      second + [Key(.enter, width: enter)],
      [Key(left)] + third + [Key(left, width: columns - 1 - Double(third.count))],
      start + between(field.kind, width: columns - taken) + end,
    ]
  }

  private static func pad(_ kind: Field.Kind, hasGlobe: Bool, decimalSeparator: String) -> [[Key]] {
    let digits = ["123", "456", "789"].map { $0.map { Key(.text(String($0))) } }
    var corner: [Key] =
      switch kind {
      case .decimal: [Key(.text(decimalSeparator))]
      case .phone: [Key(.text("+"))]
      default: []
      }
    if hasGlobe { corner.append(Key(.globe)) }
    for index in corner.indices { corner[index].width = 1 / Double(corner.count) }
    // Nothing stands there, and a touch still goes to the zero.
    let zero = corner.isEmpty ? Key(.text("0"), width: 2, before: 1) : Key(.text("0"))
    return digits + [corner + [zero, Key(.delete)]]
  }

  /// A short row stands in the middle, and its first and last key take the touches at the ends.
  private static func centered(_ row: [String], in columns: Double) -> [Key] {
    var keys = row.map { Key(.text($0)) }
    let pad = (columns - Double(row.count)) / 2
    keys[0].before = pad
    keys[0].width += pad
    keys[keys.count - 1].after = pad
    keys[keys.count - 1].width += pad
    return keys
  }

  private static func signs(_ page: KeyPage, _ shape: Shape, _ currency: String) -> [[String]] {
    let other = currency == "$" ? "€" : "$"
    return switch (shape, page) {
    case (.phone, .symbols): Letters.split("[]{}#%^*+=", "_\\|~<>\(other)£¥•", ".,?!'")
    case (.phone, _): Letters.split("1234567890", "-/:;()\(currency)&@\"", ".,?!'")
    case (.pad, .symbols): Letters.split("1234567890", "\(other)£¥_^[]{}", "§|~…\\<>=%")
    case (.pad, _): Letters.split("1234567890", "@#\(currency)&*()'\"", "!?-+/;:,.")
    }
  }
}

/// The free space around the keys, in points.
public struct KeyMetrics: Sendable, Hashable {
  /// Outside the first and the last key of a row.
  public var margin: Double
  /// Between the edge of a touch area and what a person sees.
  public var inset: CGSize
  public init(margin: Double, inset: CGSize) {
    self.margin = margin
    self.inset = inset
  }
  /// The numbers of the system keyboard of iOS 27.
  public static let phone = KeyMetrics(margin: 3.7, inset: CGSize(width: 3, height: 5.5))
  public static let phoneLandscape = KeyMetrics(margin: 2, inset: CGSize(width: 3, height: 3.5))
  public static let pad = KeyMetrics(margin: 4, inset: CGSize(width: 5, height: 5))
}

/// Where a key is.
public struct KeyFrame: Sendable, Hashable {
  public var key: Key
  public var touch: CGRect
  /// What a person sees.
  public var face: CGRect
}

extension KeyLayout {
  public func frames(in size: CGSize, metrics: KeyMetrics) -> [KeyFrame] {
    let unit = max(0, size.width - metrics.margin * 2) / columns
    let height = size.height / Double(rows.count)
    var count = 0
    return rows.enumerated().flatMap { index, row in
      var x = metrics.margin
      return row.enumerated().map { place, key in
        var key = key
        (key.place, count) = (count, count + 1)
        var touch = CGRect(x: x, y: height * Double(index), width: key.width * unit, height: height)
        x = touch.maxX
        var face = touch.insetBy(dx: metrics.inset.width, dy: metrics.inset.height)
        face.origin.x += key.before * unit
        face.size.width -= (key.before + key.after) * unit
        // A thumb at the edge of the screen still hits the first and the last key.
        if place == 0 { touch = touch.union(CGRect(x: 0, y: touch.minY, width: 1, height: height)) }
        if place == row.count - 1 {
          touch = touch.union(CGRect(x: size.width - 1, y: touch.minY, width: 1, height: height))
        }
        return KeyFrame(key: key, touch: touch, face: face)
      }
    }
  }
}

extension [KeyFrame] {
  /// The key under a finger. A finger outside gets the nearest one, so no touch is lost.
  public func index(at point: CGPoint) -> Int? {
    if let hit = firstIndex(where: { $0.touch.contains(point) }) { return hit }
    return indices.min { self[$0].touch.distance(to: point) < self[$1].touch.distance(to: point) }
  }
}

extension CGRect {
  func distance(to point: CGPoint) -> Double {
    let x = Swift.max(minX - point.x, 0, point.x - maxX)
    let y = Swift.max(minY - point.y, 0, point.y - maxY)
    return (x * x + y * y).squareRoot()
  }
}
