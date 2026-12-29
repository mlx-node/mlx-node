import AppKit
import Carbon
import SwiftUI
import Testing

@testable import LegatoMacParts

struct MenuTests {
  private let screen = CGRect(x: 0, y: 0, width: 1440, height: 870)

  private func row(_ title: String, also: String = "", isPicked: Bool = false, isOn: Bool = true) -> MenuRow {
    MenuRow(id: title, title: title, isPicked: isPicked, isOn: isOn, also: also) {}
  }

  private func titles(_ groups: [MenuGroup]) -> [String] { groups.flatMap(\.rows).map(\.title) }

  // MARK: Place

  @Test func menuHangsUnderItsTriggerWhenAllOfItFits() {
    let place = MenuPlace.beside(
      CGRect(x: 300, y: 600, width: 90, height: 30), size: CGSize(width: 220, height: 400), in: screen)
    #expect(place == MenuPlace(frame: CGRect(x: 300, y: 196, width: 220, height: 400), edge: .top))
    #expect(place.most(in: screen) == 596)
  }

  @Test func menuStandsOverALowTriggerAndKeepsThatEdge() {
    let place = MenuPlace.beside(
      CGRect(x: 300, y: 100, width: 90, height: 30), size: CGSize(width: 220, height: 400), in: screen)
    #expect(place == MenuPlace(frame: CGRect(x: 300, y: 134, width: 220, height: 400), edge: .bottom))
    #expect(place.most(in: screen) == 736)
  }

  @Test(arguments: [CGFloat(300), 600]) func aLongMenuTakesTheSideWithMoreRoomAndNeverLeavesTheScreen(_ y: CGFloat) {
    let trigger = CGRect(x: 300, y: y, width: 90, height: 30)
    let place = MenuPlace.beside(trigger, size: CGSize(width: 220, height: 2000), in: screen)
    #expect(place.edge == (y == 600 ? .top : .bottom))
    #expect(screen.contains(place.frame) && !place.frame.intersects(trigger))
    #expect(place.frame.height == place.most(in: screen))
  }

  @Test func menuStaysBetweenTheSidesOfTheScreen() {
    let size = CGSize(width: 220, height: 100)
    let right = MenuPlace.beside(CGRect(x: 1400, y: 600, width: 30, height: 30), size: size, in: screen)
    #expect(right.frame.maxX == screen.maxX)
    let trigger = CGRect(x: 500, y: 600, width: 90, height: 30)
    #expect(MenuPlace.beside(trigger, size: size, in: screen, isFromRight: true).frame.maxX == trigger.maxX)
    let left = CGRect(x: 10, y: 600, width: 90, height: 30)
    #expect(MenuPlace.beside(left, size: size, in: screen, isFromRight: true).frame.minX == screen.minX)
  }

  // MARK: Keys

  @Test func arrowsBeginAtThePickedRowPassTheOnesThatAreOffAndGoAround() {
    let model = MenuModel(
      title: "Action",
      groups: [MenuGroup([row("One"), row("Two", isPicked: true)]), MenuGroup([row("Three", isOn: false), row("Four")])])
    #expect(model.row == nil)
    model.move(by: 1)
    #expect(model.row?.title == "Two" && model.isByKey)
    model.move(by: 1)
    #expect(model.row?.title == "Four")
    model.move(by: 1)
    #expect(model.row?.title == "One")
    model.move(by: -1)
    #expect(model.row?.title == "Four")
    model.moveToEnd(.top)
    #expect(model.row?.title == "One")
  }

  @Test func withoutAPickedRowTheArrowsBeginAtTheirEnd() {
    let groups = [MenuGroup([row("One"), row("Two"), row("Three")])]
    let (down, up, none) = (
      MenuModel(title: "", groups: groups), MenuModel(title: "", groups: groups), MenuModel(title: "", groups: [])
    )
    down.move(by: 1)
    up.move(by: -1)
    none.move(by: 1)
    #expect(down.row?.title == "One" && up.row?.title == "Three" && none.row == nil)
  }

  @Test func theListShowsTheNextRowOnTheWayOfTheKeys() {
    let model = MenuModel(title: "", groups: [MenuGroup([row("One"), row("Two", isPicked: true), row("Three")])])
    #expect(model.start == AnyHashable("Two") && model.beyond == nil)
    model.move(by: 1)
    #expect(model.row?.title == "Two" && model.beyond == AnyHashable("Three"))
    model.move(by: 1)
    #expect(model.beyond == AnyHashable("Three"))
    model.move(by: -1)
    #expect(model.beyond == AnyHashable("One"))
    // The pointer is on a row that it can see.
    model.point(at: "Three")
    #expect(model.beyond == nil)
  }

  @Test func aPointFindsTheRowThatIsSeenThereAndCanBePicked() {
    let model = MenuModel(title: "", groups: [MenuGroup([row("One"), row("Two", isOn: false), row("Three")])])
    model.frames = [
      "One": CGRect(x: 5, y: 20, width: 100, height: 30), "Two": CGRect(x: 5, y: 50, width: 100, height: 30),
      "Three": CGRect(x: 5, y: 80, width: 100, height: 30),
    ]
    model.top = 38
    // The upper part of the first row is under the search field.
    #expect(model.row(at: CGPoint(x: 50, y: 30)) == nil)
    #expect(model.row(at: CGPoint(x: 50, y: 45))?.title == "One")
    #expect(model.row(at: CGPoint(x: 50, y: 60)) == nil)
    #expect(model.row(at: CGPoint(x: 50, y: 95))?.title == "Three")
    #expect(model.row(at: CGPoint(x: 200, y: 95)) == nil)
  }

  // MARK: Who has the keys

  @Test func aMenuTakesTheKeysFromAnAppUnderThePill() {
    let ofPill = MenuKeyboard(hasField: false, parentHasKeys: false)
    #expect(ofPill.isTaken && ofPill.hears(.menu) && !ofPill.hears(.parent) && !ofPill.hears(.other))
    // They are for the app again, and not for the pill.
    #expect(!ofPill.goesBackToParent)
  }

  @Test func aWindowThatHasTheKeysKeepsThemWithoutAField() {
    let plain = MenuKeyboard(hasField: false, parentHasKeys: true)
    #expect(!plain.isTaken && plain.hears(.parent) && !plain.hears(.other) && !plain.goesBackToParent)
    let search = MenuKeyboard(hasField: true, parentHasKeys: true)
    #expect(search.isTaken && search.hears(.menu) && !search.hears(.parent) && search.goesBackToParent)
    #expect(!MenuKeyboard(hasField: true, parentHasKeys: false).goesBackToParent)
  }

  @Test func aMenuEndsWhenAnotherWindowGetsTheKeys() {
    for hasField in [true, false] {
      for parentHasKeys in [true, false] {
        var keyboard = MenuKeyboard(hasField: hasField, parentHasKeys: parentHasKeys)
        #expect(keyboard.moved(to: .menu) == .stays)
        #expect(keyboard.moved(to: .other) == .ends && keyboard.moved(to: nil) == .ends)
      }
    }
  }

  @Test func theClickThatOpensAMenuCanBringItsWindowToTheFront() {
    var plain = MenuKeyboard(hasField: false, parentHasKeys: false)
    #expect(plain.moved(to: .parent) == .stays && plain.hears(.parent))
    var search = MenuKeyboard(hasField: true, parentHasKeys: false)
    #expect(search.moved(to: .parent) == .takesAgain && search.hears(.menu) && search.goesBackToParent)
  }

  // MARK: Rows that come later

  @Test func laterRowsStandAfterTheOnesThatAreThere() {
    let model = MenuModel(
      title: "", groups: [MenuGroup("Open now", [row("Mail"), row("Notes")])], prompt: "Find", looking: "Looking")
    // The field is there from the start, because it would push the rows down.
    #expect(model.prompt == "Find" && model.looking == "Looking" && model.keepsRoom)
    model.point(at: "Notes")
    model.add([
      MenuGroup("Open now", [row("Mail"), row("Notes")]), MenuGroup("On this Mac", [row("Calendar"), row("Mail")]),
    ])
    #expect(titles(model.shown) == ["Mail", "Notes", "Calendar"])
    #expect(model.shown.map(\.title) == ["Open now", "On this Mac"])
    #expect(model.row?.title == "Notes" && model.looking == nil && model.keepsRoom)
  }

  @Test func laterRowsJoinASearchAndLeaveWhatReturnWouldPick() {
    let model = MenuModel(title: "", groups: [MenuGroup([row("Mail")])], prompt: "Find", looking: "Looking")
    model.query = "cal"
    #expect(model.row == nil)
    model.add([MenuGroup("On this Mac", [row("Calendar"), row("Calculator")])])
    #expect(model.row?.title == "Calendar")

    let found = MenuModel(title: "", groups: [MenuGroup([row("Local mail")])], prompt: "Find", looking: "Looking")
    found.query = "mail"
    found.add([MenuGroup("On this Mac", [row("Mail")])])
    #expect(titles(found.shown) == ["Mail", "Local mail"] && found.row?.title == "Local mail")
  }

  @Test func keysOfTheMenu() {
    let key = { MenuKey(key: $0, letters: $1, held: $2) }
    #expect(key(kVK_DownArrow, "\u{F701}", [.function, .numericPad]) == .down)
    #expect(key(kVK_Return, "\r", []) == .pick && key(kVK_Space, " ", []) == .pick)
    #expect(key(kVK_Escape, "\u{1B}", []) == .close && key(kVK_Tab, "\t", [.shift]) == .tab)
    #expect(key(kVK_ANSI_G, "G", [.shift]) == .letters("G"))
    #expect(key(kVK_ANSI_C, "c", [.command]) == nil && key(kVK_LeftArrow, "\u{F702}", []) == nil)
  }

  // MARK: Type to find

  @Test func lettersFindTheRowThatBeginsWithThem() {
    let rows = ["Check", "Shorten", "Simplify", "Settings", "Écrire"].map { row($0) }
    let model = MenuModel(title: "", groups: [MenuGroup(rows)])
    model.find("s", at: 10)
    #expect(model.row?.title == "Shorten")
    model.find("i", at: 10.3)
    #expect(model.row?.title == "Simplify")
    // After a pause a new word begins.
    model.find("e", at: 12)
    #expect(model.row?.title == "Écrire")
    model.find("x", at: 14)
    #expect(model.row?.title == "Écrire")
  }

  @Test func theSameLetterGoesFromOneToTheNext() {
    let titles = ["Shorten", "Check", "Simplify", "Settings"]
    #expect(MenuFinder.next("s", in: titles, after: nil) == 0)
    #expect(MenuFinder.next("s", in: titles, after: 0) == 2)
    #expect(MenuFinder.next("ss", in: titles, after: 2) == 3)
    #expect(MenuFinder.next("sss", in: titles, after: 3) == 0)
    // A longer word can still mean the row that has the highlight.
    #expect(MenuFinder.next("si", in: titles, after: 2) == 2)
    #expect(MenuFinder.next("s", in: [], after: nil) == nil)
  }

  // MARK: Search

  @Test func searchPutsTheBeginningOfANameFirst() {
    let groups = [
      MenuGroup("Last used", [row("Mandarin"), row("Norwegian Bokmål")]),
      MenuGroup([row("Bokhara"), row("German", also: "Deutsch"), row("Danish"), row("English")]),
    ]
    #expect(titles(MenuFinder.filter(groups, by: "bok")) == ["Bokhara", "Norwegian Bokmål"])
    #expect(titles(MenuFinder.filter(groups, by: "D")) == ["Danish", "German", "Mandarin"])
    #expect(titles(MenuFinder.filter(groups, by: " bokmal ")) == ["Norwegian Bokmål"])
    #expect(titles(MenuFinder.filter(groups, by: "deut")) == ["German"])
    #expect(titles(MenuFinder.filter(groups, by: "xyz")).isEmpty)
    #expect(MenuFinder.filter(groups, by: " ").first?.title == "Last used")
  }

  @Test func searchHighlightsItsFirstRowAndOnlyLongMenusHaveIt() {
    let rows = (1...MenuModel.manyRows).map { row("Row \($0)") }
    let model = MenuModel(title: "", groups: [MenuGroup(rows)], prompt: "Find")
    #expect(model.prompt == "Find")
    #expect(MenuModel(title: "", groups: [MenuGroup(Array(rows.dropLast()))], prompt: "Find").prompt == nil)
    model.query = "row 3"
    #expect(model.row?.title == "Row 3")
    model.query = "xyz"
    #expect(model.row == nil)
    model.query = ""
    #expect(model.row == nil && model.shown.flatMap(\.rows).count == rows.count)
  }
}
