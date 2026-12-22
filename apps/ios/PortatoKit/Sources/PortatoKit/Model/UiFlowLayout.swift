import Foundation

/// The names and links of a `Flow`, and where its bars and ribbons stand. The desktop runs the same steps
/// (`arc-x/flow-chart/flow-layout.ts`), so both draw one picture.
public struct UiFlowLayout: Sendable, Equatable {
  public struct Name: Sendable, Equatable, Identifiable {
    /// No two are the same: the second `Rent` is `Rent (2)`.
    public let text: String
    /// The longest way from a name with nothing before it.
    public let column: Int
    public var id: String { text }
  }

  public struct Link: Sendable, Equatable, Identifiable {
    public let id: String
    /// Places in ``UiFlowLayout/names``.
    public let from: Int
    public let to: Int
    public let value: Double
  }

  public let names: [Name]
  public let links: [Link]
  /// The value of each name: the larger of what comes in and what goes out.
  public let values: [Double]
  /// The places of the names of each column, in the order of the names.
  public let columns: [[Int]]

  public init(names: [(text: String, column: Int)], links: [(from: Int, to: Int, value: Double)]) {
    var used: Set<String> = []
    let places = names.map { name -> Name in
      var text = name.text, copy = 2
      while !used.insert(text).inserted {
        text = "\(name.text) (\(copy))"
        copy += 1
      }
      return Name(text: text, column: min(63, max(0, name.column)))
    }
    let good = links.filter { link in
      places.indices.contains(link.from) && places.indices.contains(link.to) && link.value > 0 && link.value.isFinite
        && places[link.from].column < places[link.to].column
    }
    var into = places.map { _ in 0.0 }, out = into
    for link in good {
      out[link.from] += link.value
      into[link.to] += link.value
    }
    self.names = places
    self.links = good.enumerated().map { index, link in
      let ends = "\(places[link.from].id)\n\(places[link.to].id)"
      let isAgain = good[..<index].contains { $0.from == link.from && $0.to == link.to }
      return Link(id: isAgain ? "\(ends)\n\(index)" : ends, from: link.from, to: link.to, value: link.value)
    }
    values = zip(into, out).map(max)
    var columns: [[Int]] = Array(repeating: [], count: (places.map(\.column).max() ?? -1) + 1)
    for (index, name) in places.enumerated() { columns[name.column].append(index) }
    self.columns = columns
  }

  public init(_ node: UiNode) {
    self.init(
      names: (node.props["nodes"]?.array ?? []).prefix(200).map { ($0.name.string ?? "", $0.column.int ?? 0) },
      links: (node.props["links"]?.array ?? []).prefix(400).map {
        ($0.from.int ?? -1, $0.to.int ?? -1, $0.value.double ?? 0)
      })
  }

  /// What the names with nothing before them add up to.
  public var total: Double { (columns.first ?? []).map { values[$0] }.reduce(0, +) }

  // MARK: Sizes

  public static let bar = 10.0
  /// From a bar to its label.
  public static let labelGap = 7.0
  /// Free ribbon after the widest label of a column.
  private static let free = 16.0
  /// The free room of a slot: around its bar, and between two labels.
  private static let barRoom = 10.0, slotGap = 4.0
  private static let leastHeight = 220.0
  /// More names than this in one column put every label on one line.
  private static let twoLineNames = 8
  private static let thinnestBar = 2.0, thinnestRibbon = 1.0
  private static let rounds = 30, passes = 6

  public var isDense: Bool { columns.contains { $0.count > Self.twoLineNames } }

  /// The height of the plot. The labels alone decide it, so no value ever moves it.
  public func height(labelHeights: [Double]) -> Double {
    let most = columns.map { $0.map { labelHeights[$0] + Self.slotGap }.reduce(0, +) }.max() ?? 0
    return max(Self.leastHeight, (most * 1.25).rounded(.up))
  }

  /// The start of each column's bars, and the width of the plot: `width`, or more when the columns need it.
  public func across(labelWidths: [Double], width: Double) -> (starts: [Double], width: Double) {
    let wide = columns.map { Self.bar + Self.labelGap + ($0.map { labelWidths[$0].rounded(.up) }.max() ?? 0) }
    let gaps = Double(wide.count - 1), need = wide.reduce(0, +) + Self.free * max(0, gaps)
    let plot = max(width, need), free = gaps > 0 ? Self.free + (plot - need) / gaps : 0
    var at = 0.0
    let starts = wide.map { one in
      defer { at += one + free }
      return at
    }
    return (starts, plot)
  }

  // MARK: Places

  public struct Slot: Sendable, Equatable {
    public var top: Double
    public let height: Double
    public var middle: Double { top + height / 2 }
  }

  public struct Bar: Sendable, Equatable {
    public let top: Double
    public let height: Double
  }

  public struct Ribbon: Sendable, Equatable {
    /// Its top at the bar it leaves and at the bar it comes to.
    public var from: Double
    public var to: Double
    public let height: Double
  }

  /// The slot of each name and the scale (points for 1 of the value). A slot holds the bar and the label; slots of a
  /// column touch, and the gap is inside them. The scale is the largest one with which every column fits `height`.
  public func slots(labelHeights: [Double], height: Double) -> (scale: Double, slots: [Slot]) {
    func size(_ i: Int, _ scale: Double) -> Double {
      max(values[i] * scale + Self.barRoom, labelHeights[i]) + Self.slotGap
    }
    func sum(_ column: [Int], _ scale: Double) -> Double { column.map { size($0, scale) }.reduce(0, +) }
    let most = columns.map { $0.map { values[$0] }.reduce(0, +) }.max() ?? 0
    var scale = 0.0, over = most > 0 ? height / most : 0
    for _ in 0..<Self.rounds {
      let middle = (scale + over) / 2
      if columns.allSatisfy({ sum($0, middle) <= height }) { scale = middle } else { over = middle }
    }

    var slots = names.indices.map { Slot(top: 0, height: size($0, scale)) }
    for column in columns {
      var at = (height - sum(column, scale)) / 2
      for i in column {
        slots[i].top = at
        at += slots[i].height
      }
    }

    func pull(_ column: [Int], forward: Bool, _ strength: Double) {
      for i in column {
        var weight = 0.0, sum = 0.0
        for link in links where (forward ? link.to : link.from) == i {
          weight += link.value
          sum += slots[forward ? link.from : link.to].middle * link.value
        }
        if weight > 0 { slots[i].top += (sum / weight - slots[i].middle) * strength }
      }
      var free = 0.0
      for i in column {
        slots[i].top = max(slots[i].top, free)
        free = slots[i].top + slots[i].height
      }
      var bottom = height
      for i in column.reversed() {
        slots[i].top = min(slots[i].top, bottom - slots[i].height)
        bottom = slots[i].top
      }
    }
    var strength = 0.9
    for _ in 0..<Self.passes {
      for column in columns.dropFirst() { pull(column, forward: true, strength) }
      for column in columns.dropLast().reversed() { pull(column, forward: false, strength) }
      strength *= 0.7
    }
    return (scale, slots)
  }

  /// The bars in the middle of their slots, and the ribbons on them in the order of the names at their other end.
  public func marks(_ slots: [Slot], scale: Double) -> (bars: [Bar], ribbons: [Ribbon]) {
    let bars = values.indices.map { i in
      let height = max(Self.thinnestBar, values[i] * scale)
      return Bar(top: slots[i].middle - height / 2, height: height)
    }
    var ribbons = links.map { Ribbon(from: 0, to: 0, height: max(Self.thinnestRibbon, $0.value * scale)) }
    func place(_ end: KeyPath<Link, Int>, _ other: KeyPath<Link, Int>, _ top: WritableKeyPath<Ribbon, Double>) {
      // The last tie is written out: `sorted` does not promise to keep the order of equal items.
      let order = links.indices.sorted { a, b in
        let x = slots[links[a][keyPath: other]].middle, y = slots[links[b][keyPath: other]].middle
        return x == y ? a < b : x < y
      }
      var used = values.indices.map { slots[$0].middle - values[$0] * scale / 2 }
      for i in order {
        let at = links[i][keyPath: end], drawn = links[i].value * scale
        ribbons[i][keyPath: top] = used[at] + drawn / 2 - ribbons[i].height / 2
        used[at] += drawn
      }
    }
    place(\.from, \.to, \.from)
    place(\.to, \.from, \.to)
    return (bars, ribbons)
  }

  // MARK: The way of a picked mark

  public enum Pick: Sendable, Hashable { case name(Int), link(Int) }

  /// How much of each link and each name goes through the picked mark, 0 to 1: every name mixes what comes into it.
  /// Before the mark it is the part that goes on to it, after the mark the part that came through it.
  public func trace(_ pick: Pick?) -> (links: [Double], names: [Double]) {
    var lit = (links: links.map { _ in 0.0 }, names: names.map { _ in 0.0 })
    guard let pick else { return lit }
    func total(_ end: KeyPath<Link, Int>, _ i: Int) -> Double {
      links.reduce(0) { $0 + ($1[keyPath: end] == i ? $1.value : 0) }
    }
    func light(_ i: Int, _ value: Double) {
      lit.names[i] = max(lit.names[i], values[i] > 0 ? min(1, value / values[i]) : 0)
    }
    var down = names.map { _ in 0.0 }, up = down
    var seed = -1, start = -1
    switch pick {
    case .link(let index):
      guard links.indices.contains(index) else { return lit }
      seed = index
      lit.links[index] = 1
      light(links[index].from, links[index].value)
      light(links[index].to, links[index].value)
    case .name(let index):
      guard names.indices.contains(index) else { return lit }
      start = index
      down[index] = 1
      up[index] = 1
      lit.names[index] = 1
    }
    func walk(_ i: Int, _ share: inout [Double], _ end: KeyPath<Link, Int>, _ other: KeyPath<Link, Int>) {
      guard i != start else { return }
      var sum = 0.0
      for (at, link) in links.enumerated() where link[keyPath: end] == i {
        let part = at == seed ? 1 : share[link[keyPath: other]]
        guard part > 0 else { continue }
        lit.links[at] = max(lit.links[at], part)
        sum += link.value * part
      }
      guard sum > 0 else { return }
      let into = total(\.to, i)
      share[i] = min(1, sum / (into > 0 ? into : total(\.from, i)))
      light(i, sum)
    }
    let order = columns.flatMap { $0 }
    for i in order { walk(i, &down, \.to, \.from) }
    for i in order.reversed() { walk(i, &up, \.from, \.to) }
    return lit
  }

  /// The links that go out of a name, or those that come in when it is an end, the largest first.
  public func ways(of name: Int) -> (isOut: Bool, links: [Link]) {
    let out = links.filter { $0.from == name }, isOut = !out.isEmpty
    let ways = (isOut ? out : links.filter { $0.to == name }).enumerated()
      .sorted { $0.element.value == $1.element.value ? $0.offset < $1.offset : $0.element.value > $1.element.value }
    return (isOut, ways.map(\.element))
  }
}
