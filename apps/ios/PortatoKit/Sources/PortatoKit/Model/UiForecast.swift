import Foundation

/// The scale that the days of a `Forecast` have in common.
public enum UiForecast {
  /// The two ends of a bar, as shares of the scale.
  public struct Span: Sendable, Equatable {
    public let from: Double
    public let to: Double

    public init(from: Double, to: Double) { (self.from, self.to) = (from, to) }
  }

  /// Where the bar of each day stands. One value gives a point. No bar for a day with no value, and none at all when
  /// every value is the same: there is no scale then.
  public static func spans(_ days: [(low: Double?, high: Double?)]) -> [Span?] {
    let values = days.flatMap { [$0.low, $0.high].compactMap(\.self) }
    guard let least = values.min(), let most = values.max(), most > least else { return days.map { _ in nil } }
    return days.map { day in
      guard let one = day.low ?? day.high else { return nil }
      let ends = [one, day.high ?? one].map { ($0 - least) / (most - least) }
      return Span(from: min(ends[0], ends[1]), to: max(ends[0], ends[1]))
    }
  }
}
