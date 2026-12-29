import SwiftUI

/// The place of a trigger on the screen.
final class MenuAnchor {
  fileprivate(set) weak var view: NSView?
  /// The right edge of the menu is at the right edge of the trigger.
  fileprivate(set) var isFromRight = false
  fileprivate(set) var isRightToLeft = false
  /// The most height of the menu.
  fileprivate(set) var most = CGFloat.infinity
  /// The place of a right click, for a menu without a trigger.
  fileprivate var spot: CGPoint?

  var frame: CGRect? {
    if let spot { return CGRect(origin: spot, size: .zero) }
    guard let view, let window = view.window else { return nil }
    return window.convertToScreen(view.convert(view.bounds, to: nil))
  }
}

/// Stands over a trigger, so that its ``MenuAnchor`` knows where that is, and takes the press of the mouse. A button of
/// SwiftUI acts when the mouse goes up, and a menu opens when it goes down. The keys and VoiceOver use the button.
struct MenuAnchorView: NSViewRepresentable {
  enum Press { case left, right }

  let anchor: MenuAnchor
  /// Nil: it is off.
  let press: Press?
  var isAtEnd = false
  var most = CGFloat.infinity
  let open: () -> Void

  func makeNSView(context: Context) -> MenuPad { MenuPad() }

  func updateNSView(_ view: MenuPad, context: Context) {
    anchor.view = view
    anchor.isRightToLeft = context.environment.layoutDirection == .rightToLeft
    anchor.isFromRight = anchor.isRightToLeft != isAtEnd
    anchor.most = most
    (view.anchor, view.press, view.open) = (anchor, press, open)
  }
}

final class MenuPad: NSView {
  fileprivate var anchor: MenuAnchor?
  fileprivate var press: MenuAnchorView.Press?
  fileprivate var open: () -> Void = {}
  /// Where the button went down.
  private var start: CGPoint?
  private var isDragging = false

  override var mouseDownCanMoveWindow: Bool { false }
  override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

  /// Only for the press: the pointer, the wheel and a drop belong to what is under it.
  override func hitTest(_ point: NSPoint) -> NSView? {
    guard let event = NSApp.currentEvent else { return nil }
    let isLeft = event.type == .leftMouseDown
    let isRight = event.type == .rightMouseDown || isLeft && event.modifierFlags.contains(.control)
    let isMine = press == .right ? isRight : press == .left && isLeft
    return isMine ? super.hitTest(point) : nil
  }

  override func mouseDown(with event: NSEvent) { begin(event) }
  override func mouseDragged(with event: NSEvent) { drag(event) }
  override func mouseUp(with event: NSEvent) { end(event) }
  override func rightMouseDown(with event: NSEvent) { begin(event) }
  override func rightMouseDragged(with event: NSEvent) { drag(event) }
  override func rightMouseUp(with event: NSEvent) { end(event) }

  private func begin(_ event: NSEvent) {
    let place = place(event)
    (start, isDragging) = (place, false)
    if press == .right { anchor?.spot = place }
    open()
  }

  /// This view gets the way of the mouse until the button is up, also over the window of the menu.
  private func drag(_ event: NSEvent) {
    guard let start, MenuCenter.shared.owner === anchor else { return }
    let place = place(event)
    // A hand that only clicks moves a little too.
    if hypot(place.x - start.x, place.y - start.y) > 4 { isDragging = true }
    if isDragging { MenuCenter.shared.drag(to: place) }
  }

  private func end(_ event: NSEvent) {
    if isDragging, MenuCenter.shared.owner === anchor { MenuCenter.shared.drop(at: place(event)) }
    (start, isDragging) = (nil, false)
  }

  private func place(_ event: NSEvent) -> CGPoint {
    window?.convertPoint(toScreen: event.locationInWindow) ?? NSEvent.mouseLocation
  }
}
