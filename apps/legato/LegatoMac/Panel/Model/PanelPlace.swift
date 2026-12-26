import CoreGraphics
import SwiftUI

/// Where the panel opens, and how far it can grow from there. In the coordinates of AppKit: y goes up.
struct PanelPlace: Equatable {
  /// Less is no use for an answer. Then the panel covers a part of the text beside it.
  static let useful: CGFloat = 340
  static let gap: CGFloat = 8

  /// The edge that stays where it is.
  var edge: VerticalEdge
  var x: CGFloat
  /// Where that edge is.
  var y: CGFloat
  /// The most height that the panel can have.
  var most: CGFloat

  func frame(of size: CGSize) -> CGRect {
    let height = min(size.height, most)
    return CGRect(x: x, y: edge == .top ? y - height : y, width: size.width, height: height)
  }

  /// Under `anchor`, or over it when more room is there.
  static func beside(_ anchor: CGRect, width: CGFloat, in area: CGRect, gap: CGFloat = Self.gap) -> PanelPlace {
    let limit = limit(in: area)
    let (under, over) = (anchor.minY - gap - area.minY, area.maxY - anchor.maxY - gap)
    let isUnder = under >= min(limit, useful) || under >= over
    let most = min(limit, max(isUnder ? under : over, useful))
    return PanelPlace(
      edge: isUnder ? .top : .bottom, x: fit(anchor.minX, width, in: area),
      y: isUnder
        ? min(max(anchor.minY - gap, area.minY + most), area.maxY)
        : max(min(anchor.maxY + gap, area.maxY - most), area.minY), most: most)
  }

  /// In the place of the pill, and growing away from the selection.
  static func over(pill: CGRect, selection: CGRect?, width: CGFloat, in area: CGRect) -> PanelPlace {
    guard let selection else { return beside(pill, width: width, in: area, gap: -pill.height) }
    let isUnder = pill.midY < selection.midY
    let room = isUnder ? pill.maxY - area.minY : area.maxY - pill.minY
    guard room >= min(limit(in: area), useful) else {
      var place = beside(selection, width: width, in: area)
      place.x = fit(pill.minX, width, in: area)
      return place
    }
    return PanelPlace(
      edge: isUnder ? .top : .bottom, x: fit(pill.minX, width, in: area), y: isUnder ? pill.maxY : pill.minY,
      most: min(limit(in: area), room))
  }

  /// Under a mark in the menu bar.
  static func under(mark: CGRect, width: CGFloat, in area: CGRect) -> PanelPlace {
    PanelPlace(
      edge: .top, x: fit(mark.midX - width / 2, width, in: area), y: min(mark.minY, area.maxY) - 6,
      most: limit(in: area))
  }

  static func middle(width: CGFloat, in area: CGRect) -> PanelPlace {
    PanelPlace(
      edge: .top, x: fit(area.midX - width / 2, width, in: area), y: area.maxY - area.height / 6, most: limit(in: area))
  }

  /// Where a person moved it to.
  static func moved(to frame: CGRect, in area: CGRect) -> PanelPlace {
    let limit = limit(in: area)
    let (under, over) = (frame.maxY - area.minY, area.maxY - frame.minY)
    let isUnder = under >= min(limit, useful) || under >= over
    return PanelPlace(
      edge: isUnder ? .top : .bottom, x: frame.minX, y: isUnder ? frame.maxY : frame.minY,
      most: max(min(limit, isUnder ? under : over), min(frame.height, area.height)))
  }

  /// Two thirds of the screen.
  static func limit(in area: CGRect) -> CGFloat { (area.height * 2 / 3).rounded() }

  private static func fit(_ x: CGFloat, _ width: CGFloat, in area: CGRect) -> CGFloat {
    max(area.minX, min(x, area.maxX - width))
  }
}

enum PillPlace {
  /// Under the end of the selection, or over it when there is no room. `selection` nil: the app does not say where it
  /// is, and the pointer stands near its end.
  static func frame(of size: CGSize, selection: CGRect?, pointer: CGPoint, in area: CGRect) -> CGRect {
    let seen = selection.map { $0.intersection(area) } ?? .null
    // A line of text around the pointer.
    let line = CGRect(x: pointer.x, y: pointer.y - 12, width: 0, height: 24)
    let isSeen = !seen.isNull && !seen.isEmpty
    let places = (isSeen ? [seen, line] : [line]).flatMap { [under($0, size), over($0, size)] }
    let y = places.first { $0 >= area.minY && $0 + size.height <= area.maxY } ?? area.minY
    // Of several lines the frame has the width of the longest one, and not the end of the last one.
    let isLong = isSeen && seen.height > 40
    let isNear = pointer.x >= seen.minX && pointer.x <= seen.maxX
    let end = !isSeen || isLong && isNear ? pointer.x : seen.maxX
    let x = max(area.minX, min(end - size.width / 2, area.maxX - size.width))
    return CGRect(x: x, y: y, width: size.width, height: size.height)
  }

  private static func under(_ text: CGRect, _ size: CGSize) -> CGFloat { text.minY - PanelPlace.gap - size.height }
  private static func over(_ text: CGRect, _ size: CGSize) -> CGFloat { text.maxY + PanelPlace.gap }
}

/// The frame that a person drags on the picture of a screen. The view counts from the top, and the screen from below.
enum DraggedFrame {
  /// Less is a click.
  static let least: CGFloat = 6

  static func between(_ one: CGPoint, _ other: CGPoint, in size: CGSize) -> CGRect? {
    let frame = CGRect(
      x: min(one.x, other.x), y: min(one.y, other.y), width: abs(one.x - other.x), height: abs(one.y - other.y)
    ).intersection(CGRect(origin: .zero, size: size))
    return frame.isNull || frame.width < least || frame.height < least ? nil : frame
  }

  static func pixels(of frame: CGRect, on screen: CGSize, image: CGSize) -> CGRect {
    let (x, y) = (image.width / screen.width, image.height / screen.height)
    return CGRect(x: frame.minX * x, y: frame.minY * y, width: frame.width * x, height: frame.height * y).integral
      .intersection(CGRect(origin: .zero, size: image))
  }

  static func place(of frame: CGRect, on screen: CGRect) -> CGRect {
    CGRect(x: screen.minX + frame.minX, y: screen.maxY - frame.maxY, width: frame.width, height: frame.height)
  }
}
