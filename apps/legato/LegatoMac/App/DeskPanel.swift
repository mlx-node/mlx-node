import AppKit
import SwiftUI

/// The window of the pill, the panel, a menu and the overlay: over every app and in every space. The app under it stays
/// the one in front.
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
  /// The size that the content wants.
  var wantedSize: CGSize { host.fittingSize }
  private let host: NSView
  private let ground: DeskGround?
  private let side = FixedSide()
  /// The window follows its content now, or comes, so it was not moved by the person.
  private(set) var isFitting = false
  private var arrival: PanelArrival?
  /// Where it stands after its ``arrival``.
  private var target = CGRect.zero
  private var clock: FrameClock?

  /// `ground` nil: only the content. `fits`: its height follows the content.
  init(takesKeys: Bool, ground: DeskGround? = nil, fits: Bool = true, content: some View) {
    self.takesKeys = takesKeys
    self.ground = ground
    var fit: (CGSize) -> Void = { _ in }
    if fits {
      let view = FirstClickView(rootView: FittedContent(content: content, side: side) { fit($0) })
      view.sizingOptions = [.intrinsicContentSize]
      host = view
    } else {
      let view = FirstClickView(rootView: content)
      view.sizingOptions = []
      host = view
    }
    // `nonactivatingPanel` must be there from the start. A later change needs a private call.
    super.init(
      contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
    fit = { [weak self] in self?.fit($0) }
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
    if let ground {
      let holder = NSView()
      for (view, owner) in [(ground as NSView, holder), (host, ground)] {
        view.frame = owner.bounds
        view.autoresizingMask = [.width, .height]
        owner.addSubview(view)
      }
      contentView = holder
    } else {
      contentView = host
    }
  }

  private func fit(_ size: CGSize) {
    let old = arrival == nil ? frame : target
    guard old.height > 0, old.height != size.height else { return }
    var y = fixedEdge == .top ? old.maxY - size.height : old.minY
    // A person can have moved it to a place without room for more.
    if let area = screen?.visibleFrame, size.height <= area.height {
      y = min(max(y, min(area.minY, old.minY)), max(area.maxY, old.maxY) - size.height)
    }
    stand(at: CGRect(x: old.minX, y: y, width: old.width, height: size.height))
  }

  /// While it comes, the next step of the motion goes there.
  func stand(at frame: CGRect) {
    if arrival != nil { target = frame } else if frame != self.frame { move(to: frame) }
  }

  private func move(to frame: CGRect) {
    isFitting = true
    setFrame(frame, display: true)
    isFitting = false
  }

  override var canBecomeKey: Bool { takesKeys }
  override var canBecomeMain: Bool { false }

  #if DEBUG
    /// For the pictures of ``ShotMaker``: no window comes to the screen or takes the keys.
    static var staysHidden = false
    override func orderFrontRegardless() { if !Self.staysHidden { super.orderFrontRegardless() } }
    override func makeKey() { if !Self.staysHidden { super.makeKey() } }
  #endif

  /// AppKit gives the focus to the first control. Only a text field may have it before the person takes a key.
  override func becomeKey() {
    let isNew = firstResponder === self
    super.becomeKey()
    if isNew, !(firstResponder is NSText) { makeFirstResponder(nil) }
  }
}

// MARK: Motion

/// How a ``DeskPanel`` comes.
enum PanelArrival {
  /// It fades in and rises.
  case rise
  /// It comes out of the thing that opened it, near this point of the screen.
  case open(from: CGPoint)
  /// It grows out of another window with this frame and this corner. `step` gets the part of the way that it went, and
  /// how much of its content is there.
  case grow(from: CGRect, radius: CGFloat, step: (_ moved: CGFloat, _ shown: CGFloat) -> Void)

  var duration: Double {
    switch self {
    case .rise, .open: 0.16
    case .grow: 0.6
    }
  }
}

extension DeskPanel {
  private static let ease = UnitCurve.bezier(
    startControlPoint: UnitPoint(x: 0.22, y: 1), endControlPoint: UnitPoint(x: 0.36, y: 1))
  private static let spring = Spring(duration: Motion.morphTime, bounce: 0)
  private static let leaving = 0.12

  /// Comes to `frame`. It takes the keys and the clicks at once.
  func come(to frame: CGRect, _ arrival: PanelArrival) {
    begin(to: frame, arrival)
    orderFrontRegardless()
    run(for: arrival.duration) { [weak self] in self?.pose(at: $0) } then: { [weak self] in self?.settle() }
  }

  /// The first moment of ``come(to:_:)``.
  func begin(to frame: CGRect, _ arrival: PanelArrival) {
    let isCalm = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
    (self.arrival, target) = (isCalm ? .open(from: .zero) : arrival, frame)
    if isCalm, case .grow(_, _, let step) = arrival { step(1, 1) }
    pose(at: 0, isCalm: isCalm)
  }

  /// `time` after the start.
  func pose(at time: Double, isCalm: Bool = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion) {
    guard let arrival else { return }
    let part = Self.ease.value(at: min(1, time / 0.16))
    switch arrival {
    case .rise:
      alphaValue = part
      move(to: target.offsetBy(dx: 0, dy: -4 * (1 - part)))
    case .open(let point):
      alphaValue = part
      move(to: isCalm ? target : target.offsetBy(dx: 0, dy: Self.way(from: fixedEdge) * (1 - part)))
      if !isCalm { ground?.scale(to: 0.97 + 0.03 * part, around: convertPoint(fromScreen: point)) }
    case .grow(let old, let radius, let step):
      let moved = CGFloat(Self.spring.value(target: 1.0, time: time))
      let between = { (from: CGFloat, to: CGFloat) in from + (to - from) * moved }
      let now = CGRect(
        x: between(old.minX, target.minX), y: between(old.minY, target.minY),
        width: between(old.width, target.width), height: between(old.height, target.height))
      alphaValue = 1
      // The content has its last size from the start and stands at the top, and the window shows more and more of it.
      host.autoresizingMask = []
      host.frame = CGRect(origin: CGPoint(x: 0, y: now.height - target.height), size: target.size)
      move(to: now)
      ground?.corner = between(radius, ground?.radius ?? radius)
      step(moved, Self.ease.value(at: min(1, max(0, time - 0.06) / 0.16)))
    }
    // The system keeps the shadow of the shape that it saw first.
    invalidateShadow()
  }

  /// The end of the way.
  func settle() {
    guard let arrival else { return }
    self.arrival = nil
    alphaValue = 1
    move(to: target)
    ground?.scale(to: 1, around: .zero)
    if case .grow(_, _, let step) = arrival {
      host.frame = ground?.bounds ?? host.frame
      host.autoresizingMask = [.width, .height]
      ground?.corner = ground?.radius ?? 0
      step(1, 1)
    }
    invalidateShadow()
  }

  /// Fades out. Nothing in it works from now on. `goesBack`: half the way to what opened it.
  func leave(goesBack: Bool = false) {
    ignoresMouseEvents = true
    takesKeys = false
    arrival = nil
    let (start, alpha) = (frame, alphaValue)
    let way = goesBack && !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion ? Self.way(from: fixedEdge) / 2 : 0
    run(for: Self.leaving) { [weak self] in
      guard let self else { return }
      let part = Self.ease.value(at: min(1, $0 / Self.leaving))
      alphaValue = alpha * (1 - part)
      if way != 0 { move(to: start.offsetBy(dx: 0, dy: way * part)) }
    } then: { [self] in
      orderOut(nil)
    }
  }

  /// Out of the thing over it, or under it.
  private static func way(from edge: VerticalEdge) -> CGFloat { edge == .top ? 5 : -5 }

  private func run(for duration: Double, _ step: @escaping (Double) -> Void, then end: @escaping () -> Void) {
    clock?.stop()
    guard let contentView else { return end() }
    clock = FrameClock(on: contentView, for: duration, step, then: end)
  }
}

/// Calls `step` for each picture that the screen draws, with the seconds since the first one, until its time is over.
final class FrameClock: NSObject {
  private var link: CADisplayLink?
  private var start: CFTimeInterval?
  private let duration: Double
  private let step: (Double) -> Void
  private var end: (() -> Void)?

  init(on view: NSView, for duration: Double, _ step: @escaping (Double) -> Void, then end: @escaping () -> Void) {
    self.duration = duration
    self.step = step
    self.end = end
    super.init()
    link = view.displayLink(target: self, selector: #selector(tick))
    link?.add(to: .main, forMode: .common)
    // A display that sleeps draws nothing, and the end must come all the same.
    Task { [weak self] in
      try? await Task.sleep(for: .seconds(duration + 0.3))
      self?.finish()
    }
  }

  func stop() {
    link?.invalidate()
    (link, end) = (nil, nil)
  }

  @objc private func tick(_ link: CADisplayLink) {
    let start = start ?? link.timestamp
    self.start = start
    let time = link.timestamp - start
    if time < duration { step(time) } else { finish() }
  }

  private func finish() {
    let end = end
    stop()
    end?()
  }
}

/// The solid ground of a ``DeskPanel``: one color, a line around it, and the content inside of its corners.
class DeskGround: NSView {
  let radius: CGFloat
  /// Another one than ``radius`` while the window grows.
  var corner: CGFloat { didSet { layer?.cornerRadius = corner } }

  init(radius: CGFloat) {
    (self.radius, corner) = (radius, radius)
    super.init(frame: .zero)
    wantsLayer = true
  }

  @available(*, unavailable)
  required init?(coder: NSCoder) { nil }

  override var wantsUpdateLayer: Bool { true }

  override func updateLayer() {
    layer?.cornerRadius = corner
    layer?.cornerCurve = .continuous
    layer?.masksToBounds = true
    layer?.backgroundColor = NSColor(Theme.raised).cgColor
    layer?.borderColor = NSColor(Theme.raisedBorder).cgColor
    layer?.borderWidth = 1
  }

  override func viewDidChangeEffectiveAppearance() {
    super.viewDidChangeEffectiveAppearance()
    needsDisplay = true
  }

  /// `point` is one of the window, and stays where it is.
  func scale(to scale: CGFloat, around point: CGPoint) {
    guard let layer else { return }
    // The transform works around the anchor of the layer. AppKit owns that anchor, so it stays where it is.
    let anchor = CGPoint(x: bounds.width * layer.anchorPoint.x, y: bounds.height * layer.anchorPoint.y)
    let (x, y) = (min(max(point.x, 0), bounds.width) - anchor.x, min(max(point.y, 0), bounds.height) - anchor.y)
    CATransaction.begin()
    CATransaction.setDisableActions(true)
    layer.transform =
      scale == 1
      ? CATransform3DIdentity
      : CATransform3DTranslate(
        CATransform3DScale(CATransform3DMakeTranslation(x, y, 0), scale, scale, 1), -x, -y, 0)
    CATransaction.commit()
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
