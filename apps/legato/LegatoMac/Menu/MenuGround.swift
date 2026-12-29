import AppKit

/// The ground of a menu. For VoiceOver it is a menu with its items, which SwiftUI has no words for.
final class MenuGround: DeskGround {
  private let model: MenuModel
  private let pick: (MenuRow) -> Void
  private var items: [AnyHashable: Item] = [:]

  init(model: MenuModel, pick: @escaping (MenuRow) -> Void) {
    (self.model, self.pick) = (model, pick)
    super.init(radius: MenuList.radius)
  }

  /// VoiceOver goes into it, and follows the highlight of the keys.
  func tellOpened() {
    NSAccessibility.post(element: self, notification: .init(rawValue: "AXMenuOpened"))
    model.onMove = { [weak self] in self?.tellMoved() }
    tellMoved()
  }

  private func tellMoved() {
    guard let item = accessibilityItems.first(where: { $0.id == model.highlighted }) else { return }
    NSAccessibility.post(element: item, notification: .init(rawValue: "AXMenuItemSelected"))
    NSAccessibility.post(element: item, notification: .focusedUIElementChanged)
  }

  /// The place of a row on the screen.
  private func place(of row: MenuRow) -> CGRect {
    guard let window, let frame = model.frames[row.id] else { return .zero }
    let flipped = CGRect(x: frame.minX, y: bounds.height - frame.maxY, width: frame.width, height: frame.height)
    return window.convertToScreen(convert(flipped, to: nil))
  }

  override func isAccessibilityElement() -> Bool { true }
  override func accessibilityRole() -> NSAccessibility.Role? { .menu }
  override func accessibilityLabel() -> String? { model.title }
  override func accessibilityValue() -> Any? { model.looking }

  override func accessibilityChildren() -> [Any]? {
    // The search field stays a field of its own.
    let field = model.prompt == nil ? [] : super.accessibilityChildren() ?? []
    return field + accessibilityItems
  }

  override func accessibilitySelectedChildren() -> [Any]? {
    accessibilityItems.filter { $0.id == model.highlighted }
  }

  /// As they are now. VoiceOver asks for them again when something changes.
  private var accessibilityItems: [Item] {
    model.shown.flatMap(\.rows).map { row in
      let item = items[row.id] ?? Item(id: row.id) { [weak self] in self?.press(row.id) ?? false }
      items[row.id] = item
      item.setAccessibilityRole(.menuItem)
      item.setAccessibilityParent(self)
      item.setAccessibilityLabel([row.title, row.note].compactMap { $0 }.joined(separator: ", "))
      item.setAccessibilityValue(row.isPicked ? "Picked" : nil)
      item.setAccessibilityEnabled(row.isOn)
      item.setAccessibilitySelected(model.highlighted == row.id)
      item.setAccessibilityFrame(place(of: row))
      return item
    }
  }

  private func press(_ id: AnyHashable) -> Bool {
    guard let row = model.shown.flatMap(\.rows).first(where: { $0.id == id }), row.isOn else { return false }
    pick(row)
    return true
  }

  private nonisolated final class Item: NSAccessibilityElement {
    let id: AnyHashable
    private let press: @MainActor @Sendable () -> Bool

    init(id: AnyHashable, press: @escaping @MainActor @Sendable () -> Bool) {
      (self.id, self.press) = (id, press)
      super.init()
    }

    override func accessibilityPerformPress() -> Bool {
      let press = press
      return MainActor.assumeIsolated { press() }
    }
  }
}
