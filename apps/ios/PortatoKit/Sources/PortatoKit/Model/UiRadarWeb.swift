import Foundation

/// The web of a radar chart in a plot of one width. The desktop runs the same steps (`arc-x/radar-chart/radar.ts`).
public struct UiRadarWeb: Sendable, Equatable {
  /// Where the label of an axis stands: centered over or under the web, or beside it, toward the edge.
  public enum Side: Sendable, Equatable { case middle, start, end }

  public let count: Int
  public let radius: Double

  /// `longestWord`: the width of the longest word of the side labels.
  public init(count: Int, width: Double, longestWord: Double) {
    self.count = max(1, count)
    let room = Self.room(longestWord: longestWord)
    radius = min(240, max(140, width - room * 2)) / 2
  }

  /// The label past the end of its axis: sideways, and up or down.
  private static let labelX = 10.0, labelY = 12.0
  /// Room over the top point and under the lowest point: two lines of a label and its distance.
  private static let band = 40.0

  /// The room beside the web for the longest word of the side labels.
  static func room(longestWord: Double) -> Double { min(84, max(46, longestWord + labelX)) }

  /// Where an axis goes from the center: the first one up, then clockwise.
  public static func way(_ axis: Int, of count: Int) -> (x: Double, y: Double) {
    let angle = Double(axis) / Double(max(1, count)) * .pi * 2
    return (sin(angle), -cos(angle))
  }

  public static func side(_ axis: Int, of count: Int) -> Side {
    let x = way(axis, of: count).x
    return abs(x) < 0.2 ? .middle : x > 0 ? .start : .end
  }

  /// The point of an axis where its label starts, from the center: `x` is the near edge of a side label.
  public func labelPoint(_ axis: Int) -> (x: Double, y: Double) {
    let way = Self.way(axis, of: count)
    return (way.x * (radius + Self.labelX), way.y * (radius + Self.labelY))
  }

  /// The top of a label of `height`, from the center of the web.
  public func labelTop(_ axis: Int, height: Double) -> Double {
    let y = labelPoint(axis).y, way = Self.way(axis, of: count).y
    return way < -0.8 ? y - height : way > 0.8 ? y : y - height / 2
  }

  /// The center and the height of the plot, for labels of these heights.
  public func box(heights: [Double]) -> (center: Double, height: Double) {
    var over = radius + Self.band
    var under = (0..<count).map { Self.way($0, of: count).y }.reduce(0, max) * radius + Self.band
    for (axis, height) in heights.enumerated() {
      let top = labelTop(axis, height: height)
      over = max(over, -top)
      under = max(under, top + height)
    }
    return (over.rounded(.up), over.rounded(.up) + under.rounded(.up))
  }

  /// The value of each axis as a share of the way to the edge, held in 0 to 1.
  public static func shares(_ values: [Double?], max top: Double) -> [Double] {
    values.map { value in top > 0 ? min(1, max(0, (value ?? 0) / top)) : 0 }
  }

  /// The axis nearest to the angle of a point from the center; nil within 12% of the radius, where no axis is near.
  public func nearest(x: Double, y: Double) -> Int? {
    guard hypot(x, y) >= radius * 0.12 else { return nil }
    let turn = (atan2(x, -y) + .pi * 2).truncatingRemainder(dividingBy: .pi * 2)
    return Int((turn / (.pi * 2 / Double(count))).rounded()) % count
  }
}
