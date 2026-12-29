import SwiftUI

/// Where a menu stands beside what opened it. In the coordinates of AppKit: y goes up.
struct MenuPlace: Equatable {
  static let gap: CGFloat = 4

  var frame: CGRect
  /// The edge at the trigger. The menu keeps it when it gets another height.
  var edge: VerticalEdge

  /// Under `trigger` when all of it fits there, else over it, else on the side that has more room. The left edges stand
  /// on one line, or the right ones, as far as `area` has the room.
  static func beside(_ trigger: CGRect, size: CGSize, in area: CGRect, isFromRight: Bool = false) -> MenuPlace {
    let (under, over) = (trigger.minY - gap - area.minY, area.maxY - trigger.maxY - gap)
    let isUnder = size.height <= under || (size.height > over && under >= over)
    let height = min(size.height, max(isUnder ? under : over, 0))
    let start = isFromRight ? trigger.maxX - size.width : trigger.minX
    let x = max(area.minX, min(start, area.maxX - size.width))
    let y = isUnder ? trigger.minY - gap - height : trigger.maxY + gap
    return MenuPlace(
      frame: CGRect(x: x, y: y, width: size.width, height: height), edge: isUnder ? .top : .bottom)
  }

  /// The most height that the menu can have at its place.
  func most(in area: CGRect) -> CGFloat { edge == .top ? frame.maxY - area.minY : area.maxY - frame.minY }
}
