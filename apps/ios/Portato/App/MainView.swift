import PortatoKit
import SwiftUI

/// The open host: one page, and the sidebar that switches it.
struct MainView: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(\.horizontalSizeClass) private var width
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var navigator: Navigator
  /// How far the sidebar is open while a finger moves it.
  @State private var drag: CGFloat?

  init(session: HostSession) {
    self.session = session
    _navigator = State(initialValue: Navigator(host: session.host.id))
  }

  /// With enough room the sidebar stays beside the page.
  private var isWide: Bool { width == .regular }
  private var open: CGFloat { isWide ? 0 : drag ?? (navigator.isSidebarOpen ? 1 : 0) }

  var body: some View {
    HStack(spacing: 0) {
      if isWide {
        Sidebar(session: session).frame(width: 320).background(Theme.muted)
        Theme.border.frame(width: 1).ignoresSafeArea()
      }
      page
        .modifier(Opening(open: open, part: .page))
        .allowsHitTesting(open == 0)
        .accessibilityHidden(open > 0)
    }
    .overlay { if !isWide { drawer } }
    .animation(drag == nil ? Motion.pick(Motion.smooth, reduce: reduce) : nil, value: open)
    .gesture(
      SidebarPan(isOn: !isWide, isOpen: navigator.isSidebarOpen) { way in
        if drag == nil { endEditing() }
        drag = min(1, max(0, (navigator.isSidebarOpen ? 1 : 0) + way / 280))
      } ended: { way, speed in
        let end = (navigator.isSidebarOpen ? 1 : 0) + (way + speed * 0.2) / 280
        drag = nil
        navigator.isSidebarOpen = end > 0.5
      }
    )
    .onChange(of: navigator.isSidebarOpen) { _, isOpen in if isOpen { endEditing() } }
    .sensoryFeedback(.impact(weight: .light), trigger: navigator.isSidebarOpen)
    .environment(navigator)
    .sheet(isPresented: $navigator.isPairing) {
      PairView(vault: portato.vault, isFirstRun: false) { host in
        navigator.isPairing = false
        portato.open(host)
      }
    }
    .sheet(isPresented: $navigator.isSettingsOpen) { SettingsView(session: session) }
    #if DEBUG
      .onAppear { Demo.route(navigator) }
    #endif
  }

  private var drawer: some View {
    ZStack {
      ZStack {
        Theme.background.opacity(0.72)
        LinearGradient(
          stops: [.init(color: Theme.shade, location: 0), .init(color: Theme.shade.opacity(0), location: 0.7)],
          startPoint: .leading, endPoint: .trailing)
      }
      .ignoresSafeArea()
      .contentShape(.rect)
      .onTapGesture { navigator.isSidebarOpen = false }
      .accessibilityHidden(true)
      .modifier(Opening(open: open, part: .veil))
      Sidebar(session: session).modifier(Opening(open: open, part: .sidebar(travel: reduce ? 0 : 24)))
    }
    .allowsHitTesting(navigator.isSidebarOpen)
    .accessibilityHidden(!navigator.isSidebarOpen)
    .accessibilityElement(children: .contain)
    .accessibilityAddTraits(.isModal)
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
    case .engine: EngineView(session: session)
    case .mode(let mode):
      switch navigator.page(mode) {
      case .new: NewConversationView(session: session, mode: mode).id(mode)
      // A copy opens in the place of its original. Without the id it would keep the state of the original.
      case .conversation(let id): ConversationView(session: session, id: id, mode: mode).id(id)
      }
    }
  }

  private func endEditing() {
    UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder), to: nil, from: nil, for: nil)
  }
}

/// The page blurs first and the sidebar comes after it, so that nobody reads two texts at once.
private struct Opening: ViewModifier, Animatable {
  enum Part { case page, veil, sidebar(travel: CGFloat) }
  var open: CGFloat
  let part: Part

  nonisolated var animatableData: CGFloat {
    get { open }
    set { open = newValue }
  }

  func body(content: Content) -> some View {
    let early = min(1, max(0, open * 1.6))
    let late = min(1, max(0, (open - 0.35) / 0.65))
    switch part {
    case .page: content.blur(radius: 24 * early)
    case .veil: content.opacity(early)
    case .sidebar(let travel): content.opacity(late).offset(x: -travel * (1 - open))
    }
  }
}

/// Opens the sidebar. Its dot says that another conversation waits for the person.
private struct MenuButton: View {
  let session: HostSession
  @Environment(Navigator.self) private var navigator

  private var isWaiting: Bool {
    let shown: Page? = if case .mode(let mode) = navigator.area { navigator.page(mode) } else { nil }
    return session.state?.active.values.contains { $0.waiting && shown != .conversation($0.id) } ?? false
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
    .accessibilityValue(isWaiting ? "A conversation needs you" : "")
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
  let moved: (CGFloat) -> Void
  let ended: (_ way: CGFloat, _ speed: CGFloat) -> Void

  final class Coordinator: NSObject, UIGestureRecognizerDelegate {
    var isOn = false
    var isOpen = false

    func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
      guard isOn, let pan = recognizer as? UIPanGestureRecognizer, let root = pan.view else { return false }
      let speed = pan.velocity(in: root)
      guard abs(speed.x) > abs(speed.y) * 1.5, (speed.x < 0) == isOpen else { return false }
      // Code and tables that can still move to the left keep the finger.
      var view = root.hitTest(pan.location(in: root), with: nil)
      while let now = view, now !== root {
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
    let way = pan.translation(in: pan.view).x
    switch pan.state {
    case .began, .changed: moved(way)
    case .ended: ended(way, pan.velocity(in: pan.view).x)
    case .cancelled, .failed: ended(0, 0)
    default: break
    }
  }
}
