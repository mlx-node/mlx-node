/// Who has the keys while a menu is open. Like a menu of the system it gets all of them: a key that goes past it would
/// write in the app under it, over the selection.
struct MenuKeyboard: Equatable {
  /// A window of Legato, as the menu sees it.
  enum Window { case menu, parent, other }

  /// The menu has a field for a search.
  let hasField: Bool
  /// The window of the trigger has the keys. The pill never does.
  var parentHasKeys: Bool

  /// The window of the menu takes them.
  var isTaken: Bool { hasField || !parentHasKeys }

  /// A key in another window is not for the menu.
  func hears(_ window: Window) -> Bool { window == (isTaken ? .menu : .parent) }

  /// After the menu the window of the trigger has the keys, and not the app under it.
  var goesBackToParent: Bool { isTaken && parentHasKeys }

  enum Move: Equatable { case stays, takesAgain, ends }

  /// The keys are in `window` now. Nil: in another app.
  mutating func moved(to window: Window?) -> Move {
    switch window {
    case .menu: return .stays
    case .parent:
      // The click that opened the menu can also bring its app to the front, and that comes a moment later.
      parentHasKeys = true
      return hasField ? .takesAgain : .stays
    case .other, nil: return .ends
    }
  }
}
