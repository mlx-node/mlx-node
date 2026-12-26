import CoreGraphics
import Testing

@testable import LegatoMacParts

struct PlaceTests {
  private let screen = CGRect(x: 0, y: 0, width: 1440, height: 870)

  // MARK: Panel

  @Test func panelHangsUnderASelectionThatHasRoom() {
    let place = PanelPlace.beside(CGRect(x: 300, y: 600, width: 200, height: 20), width: 440, in: screen)
    #expect(place == PanelPlace(edge: .top, x: 300, y: 592, most: 580))
    let frame = place.frame(of: CGSize(width: 440, height: 200))
    #expect(frame == CGRect(x: 300, y: 392, width: 440, height: 200))
  }

  @Test func panelStandsOverALowSelectionAndGrowsUpward() {
    let place = PanelPlace.beside(CGRect(x: 1300, y: 200, width: 100, height: 20), width: 440, in: screen)
    #expect(place == PanelPlace(edge: .bottom, x: 1000, y: 228, most: 580))
    #expect(place.frame(of: CGSize(width: 440, height: 300)).minY == 228)
  }

  @Test func panelNeverGetsUselessOrLeavesTheScreen() {
    // A selection over nearly the whole screen.
    let place = PanelPlace.beside(CGRect(x: 0, y: 60, width: 900, height: 760), width: 440, in: screen)
    let full = place.frame(of: CGSize(width: 440, height: 2000))
    #expect(full.height == PanelPlace.useful)
    #expect(screen.contains(full))
  }

  @Test func panelTakesThePlaceOfThePillAndLeavesTheSelectionFree() {
    let selection = CGRect(x: 400, y: 500, width: 300, height: 20)
    let under = PanelPlace.over(
      pill: CGRect(x: 420, y: 452, width: 280, height: 40), selection: selection, width: 440, in: screen)
    #expect(under == PanelPlace(edge: .top, x: 420, y: 492, most: 492))
    let over = PanelPlace.over(
      pill: CGRect(x: 420, y: 528, width: 280, height: 40), selection: selection, width: 440, in: screen)
    #expect(over == PanelPlace(edge: .bottom, x: 420, y: 528, most: 342))
    // Under this one is no room for an answer, so the panel goes over the text.
    let low = PanelPlace.over(
      pill: CGRect(x: 420, y: 52, width: 280, height: 40), selection: CGRect(x: 400, y: 100, width: 300, height: 20),
      width: 440, in: screen)
    #expect(low == PanelPlace(edge: .bottom, x: 420, y: 128, most: 580))
  }

  @Test func movedPanelGrowsWhereTheRoomIs() {
    #expect(PanelPlace.moved(to: CGRect(x: 10, y: 500, width: 440, height: 200), in: screen).edge == .top)
    let low = PanelPlace.moved(to: CGRect(x: 10, y: 20, width: 440, height: 200), in: screen)
    #expect(low == PanelPlace(edge: .bottom, x: 10, y: 20, most: 580))
  }

  // MARK: Pill

  @Test func pillStandsUnderTheEndOfTheSelection() {
    let frame = PillPlace.frame(
      of: CGSize(width: 280, height: 36), selection: CGRect(x: 400, y: 500, width: 200, height: 20),
      pointer: CGPoint(x: 410, y: 510), in: screen)
    #expect(frame == CGRect(x: 460, y: 456, width: 280, height: 36))
  }

  @Test func pillGoesOverTheLowestLine() {
    let frame = PillPlace.frame(
      of: CGSize(width: 280, height: 36), selection: CGRect(x: 0, y: 10, width: 50, height: 20),
      pointer: CGPoint(x: 40, y: 20), in: screen)
    #expect(frame == CGRect(x: 0, y: 38, width: 280, height: 36))
  }

  @Test func pillOfAWholePageStandsUnderThePointer() {
    let frame = PillPlace.frame(
      of: CGSize(width: 280, height: 36), selection: CGRect(x: 100, y: -4000, width: 900, height: 5000),
      pointer: CGPoint(x: 500, y: 300), in: screen)
    #expect(frame == CGRect(x: 360, y: 244, width: 280, height: 36))
    let unknown = PillPlace.frame(
      of: CGSize(width: 280, height: 36), selection: nil, pointer: CGPoint(x: 500, y: 300), in: screen)
    #expect(unknown == frame)
  }

  // MARK: Screen

  @Test func draggedFrameBecomesPixelsAndAPlaceOnTheScreen() throws {
    let size = CGSize(width: 1000, height: 500)
    let frame = try #require(DraggedFrame.between(CGPoint(x: 300, y: 200), CGPoint(x: 100, y: 50), in: size))
    #expect(frame == CGRect(x: 100, y: 50, width: 200, height: 150))
    #expect(
      DraggedFrame.pixels(of: frame, on: size, image: CGSize(width: 2000, height: 1000))
        == CGRect(x: 200, y: 100, width: 400, height: 300))
    #expect(
      DraggedFrame.place(of: frame, on: CGRect(x: -1000, y: 100, width: 1000, height: 500))
        == CGRect(x: -900, y: 400, width: 200, height: 150))
  }

  @Test func draggedFrameStaysInThePictureAndAClickIsNone() {
    let size = CGSize(width: 1000, height: 500)
    #expect(
      DraggedFrame.between(CGPoint(x: 900, y: 400), CGPoint(x: 1200, y: 700), in: size)
        == CGRect(x: 900, y: 400, width: 100, height: 100))
    #expect(DraggedFrame.between(CGPoint(x: 10, y: 10), CGPoint(x: 13, y: 200), in: size) == nil)
  }
}
