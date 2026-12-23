import PortatoKit
import SwiftUI

/// The open host: one page, and the sidebar that switches it.
struct MainView: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(\.horizontalSizeClass) private var width
  @Environment(\.accessibilityReduceMotion) private var reduce
  @Bindable var navigator: Navigator
  /// How far the sidebar is open, from 0 to 1.
  @State private var opening: CGFloat = 0
  @State private var seen = Seen()
  /// How far the sidebar was open when the finger took it.
  @State private var grip: CGFloat = 0
  @State private var room = Room()
  @Namespace private var pageSpace

  /// With enough room the sidebar stays beside the page.
  private var isWide: Bool { width == .regular }
  private var open: CGFloat { isWide ? 0 : opening }
  /// On the page of a picture a drag to the right goes back.
  private var isPictureOpen: Bool { navigator.area == .images && session.images.openId != nil }
  /// A part of the page stays in sight, for the tap that goes back to it.
  private var drawerWidth: CGFloat { min(320, max(0, room.width - 56)) }
  /// In landscape the sidebar starts beside the camera, and its color goes to the edge of the screen.
  private var travel: CGFloat { drawerWidth + room.edge }

  var body: some View {
    HStack(spacing: 0) {
      if isWide {
        Sidebar(session: session).frame(width: 320).background(Theme.muted)
        Theme.border.frame(width: 1).ignoresSafeArea()
      }
      page
        .allowsHitTesting(open == 0)
        .accessibilityHidden(open > 0)
        .overlay { if !isWide { veil } }
        .modifier(part(.page))
    }
    .overlay(alignment: .leading) { if !isWide { drawer } }
    .onGeometryChange(for: Room.self) {
      Room(width: $0.size.width, edge: $0.safeAreaInsets.leading)
    } action: {
      room = $0
    }
    .gesture(
      SidebarPan(isOn: !isWide && !isPictureOpen, isOpen: navigator.isSidebarOpen) {
        Keyboard.hide()
        grip = seen.open
        hold(grip)
      } moved: { way in
        hold(grip + way / travel)
      } ended: { speed in
        let isOpen = opening + speed * 0.2 / travel > 0.5
        settle(isOpen, speed: speed / travel)
        navigator.isSidebarOpen = isOpen
      }
    )
    .onChange(of: navigator.isSidebarOpen, initial: true) { _, isOpen in
      if isOpen { Keyboard.hide() }
      settle(isOpen)
    }
    // The sidebar beside the page covers nothing.
    .onChange(of: isWide, initial: true) { if isWide { navigator.isSidebarOpen = false } }
    .sensoryFeedback(.impact(weight: .light), trigger: navigator.isSidebarOpen)
    .environment(navigator)
    .environment(\.pageSpace, pageSpace)
    .fullScreenCover(item: $navigator.openView) { view in
      UiPageView(view: view, session: session) { navigator.openView = nil }
        .navigationTransition(.zoom(sourceID: view.id, in: pageSpace))
    }
    .sheet(isPresented: $navigator.isPairing) {
      PairView(vault: portato.vault, isFirstRun: false) { host in
        navigator.isPairing = false
        portato.open(host)
      }
    }
    .sheet(isPresented: $navigator.isSettingsOpen) { SettingsView(session: session) }
    #if DEBUG
      .onAppear { Demo.route(navigator, session) }
    #endif
  }

  private func part(_ part: Opening.Part) -> Opening {
    Opening(open: open, part: part, travel: travel, reduce: reduce, seen: seen)
  }

  /// Puts the sidebar where the finger is, and stops an animation that runs.
  private func hold(_ open: CGFloat) {
    var still = Transaction()
    still.disablesAnimations = true
    withTransaction(still) { opening = min(1, max(0, open)) }
  }

  /// The sidebar keeps the speed of the finger that let it go.
  private func settle(_ isOpen: Bool, speed: CGFloat = 0) {
    let end: CGFloat = isOpen ? 1 : 0
    guard opening != end else { return }
    let glide = speed == 0 ? Motion.glide : Motion.glide(speed: speed / (end - opening))
    withAnimation(Motion.pick(glide, reduce: reduce)) { opening = end }
  }

  private var veil: some View {
    Theme.background.opacity(0.6)
      .ignoresSafeArea()
      .contentShape(.rect)
      .onTapGesture { navigator.isSidebarOpen = false }
      .allowsHitTesting(navigator.isSidebarOpen)
      .accessibilityHidden(true)
      .modifier(part(.veil))
  }

  private var drawer: some View {
    Sidebar(session: session)
      .frame(width: drawerWidth)
      .background { Theme.muted.ignoresSafeArea() }
      .overlay(alignment: .trailing) { Theme.border.frame(width: 1).ignoresSafeArea() }
      .modifier(part(.sidebar))
      .allowsHitTesting(navigator.isSidebarOpen)
      .accessibilityHidden(!navigator.isSidebarOpen)
      .accessibilityElement(children: .contain)
      .accessibilityAddTraits(navigator.isSidebarOpen ? .isModal : [])
      .accessibilityAction(.escape) { navigator.isSidebarOpen = false }
  }

  private var page: some View {
    NavigationStack {
      content
        .background(Theme.background)
        .toolbar {
          if !isWide { ToolbarItem(placement: .topBarLeading) { MenuButton(session: session) } }
        }
    }
    .environment(navigator)
  }

  @ViewBuilder private var content: some View {
    switch navigator.area {
    case .personal: PersonalView(session: session)
    case .images: ImagesView(session: session)
    case .engine: EngineView(session: session)
    case .mode(let mode):
      switch navigator.page(mode) {
      case .new: NewConversationView(session: session, mode: mode).id(mode)
      // A copy opens in the place of its original. Without the id it would keep the state of the original.
      case .conversation(let id): ConversationView(session: session, id: id, mode: mode).id(id)
      }
    }
  }
}

private nonisolated struct Room: Equatable {
  var width: CGFloat = 0
  var edge: CGFloat = 0
}

/// Where the sidebar is on the screen, also in the middle of an animation. A finger takes it from there.
private final class Seen {
  var open: CGFloat = 0
}

/// The sidebar and the page are one piece, as on the desktop: the sidebar comes in from the edge and pushes the page.
/// With Reduce Motion nothing travels and the sidebar fades in over the page.
private struct Opening: ViewModifier, Animatable {
  enum Part { case page, veil, sidebar }
  var open: CGFloat
  let part: Part
  let travel: CGFloat
  let reduce: Bool
  let seen: Seen

  nonisolated var animatableData: CGFloat {
    get { open }
    set { open = newValue }
  }

  func body(content: Content) -> some View {
    // Two quick taps can take a spring past its end.
    let open = min(1, max(0, open))
    switch part {
    case .page:
      let _ = seen.open = open
      content.modifier(Shift(x: reduce ? 0 : travel * open).ignoredByLayout())
    case .veil: content.opacity(open)
    case .sidebar:
      content.opacity(reduce ? open : 1).modifier(Shift(x: reduce ? 0 : travel * (open - 1)).ignoredByLayout())
    }
  }
}

/// A move that only the drawing sees. With `offset`, the bars of the page end before its edge in landscape.
private nonisolated struct Shift: GeometryEffect {
  let x: CGFloat
  func effectValue(size: CGSize) -> ProjectionTransform { ProjectionTransform(CGAffineTransform(translationX: x, y: 0)) }
}

/// Opens the sidebar. Its dot says that another conversation or Personal waits for the person.
private struct MenuButton: View {
  let session: HostSession
  @Environment(Navigator.self) private var navigator

  private var isWaiting: Bool {
    let shown: Page? = if case .mode(let mode) = navigator.area { navigator.page(mode) } else { nil }
    let isWaiting = session.state?.active.values.contains { $0.waiting && shown != .conversation($0.id) } ?? false
    return isWaiting || (session.personal.needs > 0 && navigator.area != .personal)
  }

  var body: some View {
    Button {
      navigator.isSidebarOpen = true
    } label: {
      Self.lines
        .overlay(alignment: .topTrailing) {
          if isWaiting { Circle().fill(Theme.warning).frame(width: 8, height: 8).offset(x: 5, y: -2) }
        }
    }
    .accessibilityLabel("Menu")
    .accessibilityValue(isWaiting ? "Something needs you" : "")
    .motion(Motion.snappy, value: isWaiting)
  }

  /// Two lines, the second one shorter. The system has no such symbol.
  private static let lines = Image(size: CGSize(width: 22, height: 22)) { context in
    for (y, length) in [(7.5, 18.0), (14.5, 11.0)] {
      context.fill(
        Path(roundedRect: CGRect(x: 2, y: y - 1, width: length, height: 2), cornerRadius: 1), with: .foreground)
    }
  }
  .renderingMode(.template)
}

/// A drag to the right opens the sidebar from anywhere on the page, and a drag to the left closes it.
private struct SidebarPan: UIGestureRecognizerRepresentable {
  let isOn: Bool
  let isOpen: Bool
  let began: () -> Void
  let moved: (_ way: CGFloat) -> Void
  let ended: (_ speed: CGFloat) -> Void

  final class Coordinator: NSObject, UIGestureRecognizerDelegate {
    var isOn = false
    var isOpen = false

    func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
      guard isOn, let pan = recognizer as? UIPanGestureRecognizer, let root = pan.view else { return false }
      let speed = pan.velocity(in: root)
      guard abs(speed.x) > abs(speed.y) * 1.5, (speed.x < 0) == isOpen else { return false }
      // Code and tables that can still move to the left keep the finger, and so does text with a cursor.
      var view = root.hitTest(pan.location(in: root), with: nil)
      while let now = view, now !== root {
        if now is any UITextInput, now.isFirstResponder { return false }
        if let scroll = now as? UIScrollView, scroll.contentSize.width > scroll.bounds.width + 1,
          scroll.contentOffset.x > 1
        {
          return false
        }
        view = now.superview
      }
      return true
    }
  }

  func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator { Coordinator() }

  func makeUIGestureRecognizer(context: Context) -> UIPanGestureRecognizer {
    let pan = UIPanGestureRecognizer()
    pan.maximumNumberOfTouches = 1
    pan.delegate = context.coordinator
    update(context)
    return pan
  }

  func updateUIGestureRecognizer(_ pan: UIPanGestureRecognizer, context: Context) { update(context) }

  private func update(_ context: Context) {
    context.coordinator.isOn = isOn
    context.coordinator.isOpen = isOpen
  }

  func handleUIGestureRecognizerAction(_ pan: UIPanGestureRecognizer, context: Context) {
    switch pan.state {
    case .began:
      // Without the way that the finger went before the drag began, the sidebar does not jump to it.
      pan.setTranslation(.zero, in: pan.view)
      began()
    case .changed: moved(pan.translation(in: pan.view).x)
    case .ended: ended(pan.velocity(in: pan.view).x)
    case .cancelled, .failed: ended(0)
    default: break
    }
  }
}
