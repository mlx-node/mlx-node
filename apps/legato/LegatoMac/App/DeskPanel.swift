import AppKit
import SwiftUI

/// The window of the pill, the panel and the overlay: over every app and in every space. The app under it stays the one
/// in front.
final class DeskPanel: NSPanel {
  /// False for the pill: the keys stay with the app under it.
  var takesKeys: Bool
  /// The edge that stays where it is when the content gets another height.
  var fixedEdge: VerticalEdge {
    get { side.edge }
    set { side.edge = newValue }
  }
  /// What a person drops on it. Nil: nothing.
  var drops: PanelDrops? { didSet { registerForDraggedTypes(drops == nil ? [] : GivenText.types) } }
  /// The size that the content wants. The glass around it does not know it.
  var wantedSize: CGSize { host?.fittingSize ?? .zero }
  private weak var host: NSView?
  private let side = FixedSide()
  /// The window follows its content now, so it was not moved by the person.
  private(set) var isFitting = false

  /// `glass`: the corners of the glass under `content`. Nil: no glass. `fits`: its height follows the content.
  init(takesKeys: Bool, glass: CGFloat? = nil, fits: Bool = true, content: some View) {
    self.takesKeys = takesKeys
    // `nonactivatingPanel` must be there from the start. A later change needs a private call.
    super.init(
      contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
    isOpaque = false
    backgroundColor = .clear
    hasShadow = true
    hidesOnDeactivate = false
    isReleasedWhenClosed = false
    animationBehavior = .none
    // Legato is never the app in front while its panel is used.
    allowsToolTipsWhenApplicationIsInactive = true
    level = .popUpMenu
    collectionBehavior = [
      .canJoinAllSpaces, .canJoinAllApplications, .fullScreenAuxiliary, .transient, .ignoresCycle,
    ]
    let host: NSView
    if fits {
      let view = FirstClickView(
        rootView: FittedContent(content: content, side: side) { [weak self] in self?.fit($0) })
      view.sizingOptions = [.intrinsicContentSize]
      host = view
    } else {
      let view = FirstClickView(rootView: content)
      view.sizingOptions = []
      host = view
    }
    self.host = host
    if let glass {
      let ground = NSGlassEffectView()
      ground.cornerRadius = glass
      ground.contentView = host
      contentView = ground
    } else {
      contentView = host
    }
  }

  private func fit(_ size: CGSize) {
    guard frame.height > 0, frame.height != size.height else { return }
    var y = fixedEdge == .top ? frame.maxY - size.height : frame.minY
    // A person can have moved it to a place without room for more.
    if let area = screen?.visibleFrame, size.height <= area.height {
      y = min(max(y, min(area.minY, frame.minY)), max(area.maxY, frame.maxY) - size.height)
    }
    isFitting = true
    setFrame(CGRect(x: frame.minX, y: y, width: frame.width, height: size.height), display: true)
    isFitting = false
  }

  override var canBecomeKey: Bool { takesKeys }
  override var canBecomeMain: Bool { false }
}

// MARK: Motion

extension DeskPanel {
  private static var isCalm: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }

  /// Fades in and rises.
  func rise(to frame: CGRect, by distance: CGFloat = 4) {
    let isCalm = Self.isCalm
    setFrame(isCalm ? frame : frame.offsetBy(dx: 0, dy: -distance), display: true)
    alphaValue = 0
    orderFrontRegardless()
    NSAnimationContext.runAnimationGroup { context in
      context.duration = 0.16
      context.timingFunction = CAMediaTimingFunction(controlPoints: 0.22, 1, 0.36, 1)
      animator().alphaValue = 1
      if !isCalm { animator().setFrame(frame, display: true) }
    }
  }

  /// Fades in and grows out of `point` of the screen.
  func reveal(from point: CGPoint) {
    alphaValue = 0
    orderFrontRegardless()
    let curve = CAMediaTimingFunction(controlPoints: 0.16, 1, 0.3, 1)
    NSAnimationContext.runAnimationGroup { context in
      context.duration = Self.isCalm ? 0.15 : 0.24
      context.timingFunction = curve
      animator().alphaValue = 1
    }
    guard !Self.isCalm, let view = contentView else { return }
    view.wantsLayer = true
    guard let layer = view.layer else { return }
    let place = view.convert(convertPoint(fromScreen: point), from: nil)
    // The transform works around the anchor of the layer. AppKit owns that anchor, so it stays where it is.
    let anchor = CGPoint(
      x: layer.bounds.width * layer.anchorPoint.x, y: layer.bounds.height * layer.anchorPoint.y)
    let (x, y) = (place.x - anchor.x, place.y - anchor.y)
    let start = CATransform3DTranslate(
      CATransform3DScale(CATransform3DMakeTranslation(x, y, 0), 0.97, 0.97, 1), -x, -y, 0)
    let motion = CABasicAnimation(keyPath: "transform")
    motion.fromValue = start
    motion.toValue = CATransform3DIdentity
    motion.duration = 0.24
    motion.timingFunction = curve
    layer.add(motion, forKey: "reveal")
  }

  /// Fades out. Nothing in it works from now on.
  func leave() {
    ignoresMouseEvents = true
    takesKeys = false
    NSAnimationContext.runAnimationGroup { context in
      context.duration = 0.12
      animator().alphaValue = 0
    } completionHandler: { [self] in
      MainActor.assumeIsolated { orderOut(nil) }
    }
  }
}

// MARK: Drops

/// What a ``DeskPanel`` does with something that is dragged on it.
struct PanelDrops {
  /// Something that Legato can read is over the window.
  var isOver: (Bool) -> Void
  var take: (NSPasteboard) -> Bool
}

extension DeskPanel: NSDraggingDestination {
  func draggingEntered(_ sender: any NSDraggingInfo) -> NSDragOperation {
    // Only what comes from another app has no source. A marked word of the panel itself is no new text.
    guard let drops, sender.draggingSource == nil,
      sender.draggingPasteboard.availableType(from: GivenText.types) != nil
    else { return [] }
    drops.isOver(true)
    return .copy
  }

  func draggingExited(_ sender: (any NSDraggingInfo)?) { drops?.isOver(false) }
  func draggingEnded(_ sender: any NSDraggingInfo) { drops?.isOver(false) }
  func performDragOperation(_ sender: any NSDraggingInfo) -> Bool { drops?.take(sender.draggingPasteboard) ?? false }
}

// MARK: Content

@Observable
private final class FixedSide {
  var edge = VerticalEdge.top
}

/// The first click works, also while another window has the keys.
private final class FirstClickView<Content: View>: NSHostingView<Content> {
  override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
}

/// The height comes from the content alone, and the window follows it.
private struct FittedContent<Content: View>: View {
  let content: Content
  let side: FixedSide
  let fit: (CGSize) -> Void

  var body: some View {
    content
      .fixedSize(horizontal: false, vertical: true)
      .onGeometryChange(for: CGSize.self) { $0.size } action: { fit($0) }
      .frame(maxHeight: .infinity, alignment: side.edge == .top ? .top : .bottom)
  }
}

extension NSScreen {
  /// The one that has the most of `frame`, else the one with the menu bar in front.
  static func with(_ frame: CGRect?) -> NSScreen? {
    guard let frame else { return main }
    let size = { (screen: NSScreen) in
      let part = screen.frame.intersection(frame)
      return part.isNull ? 0 : max(1, part.width) * max(1, part.height)
    }
    return screens.filter { size($0) > 0 }.max { size($0) < size($1) } ?? main
  }
}
