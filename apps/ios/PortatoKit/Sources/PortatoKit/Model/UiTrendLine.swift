import Foundation

/// The small line of a `Stat`: a curve through every value that does not swing past one (`monotoneTail` in the
/// desktop's `arc-x/chart/paths.ts`).
public enum UiTrendLine {
  /// So many heights that a line of 60 values keeps its points. Lines of any length have the same count, so one can
  /// change into the other.
  public static let count = 241

  /// The heights of the curve from its start to its end, in even steps: 0 is the lowest value, 1 the highest. Equal
  /// values are a line in the middle.
  public static func heights(_ values: [Double], count: Int = count) -> [Double] {
    guard let low = values.min(), let high = values.max(), high > low, values.count > 1, count > 1 else {
      return Array(repeating: 0.5, count: max(0, count))
    }
    let ys = values.map { ($0 - low) / (high - low) }
    let slopes = zip(ys.dropFirst(), ys).map { $0 - $1 }
    let tangents = ys.indices.map { index -> Double in
      if index == 0 { return slopes[0] }
      if index == ys.count - 1 { return slopes[index - 1] }
      let a = slopes[index - 1], b = slopes[index]
      return a * b <= 0 ? 0 : 2 * a * b / (a + b)
    }
    return (0..<count).map { step in
      let at = Double(step) * Double(ys.count - 1) / Double(count - 1)
      let index = min(ys.count - 2, Int(at)), t = at - Double(index), u = 1 - t
      let p = ys[index], q = ys[index + 1]
      let c = p + tangents[index] / 3, d = q - tangents[index + 1] / 3
      return u * u * u * p + 3 * u * u * t * c + 3 * u * t * t * d + t * t * t * q
    }
  }
}
