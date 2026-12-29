import AppKit
import Carbon
import LegatoDesk
import SwiftUI

/// The pictures of the screens, on which the person drags a frame around a text. The pictures are taken first, so an
/// open menu is in them, and the overlay never is.
final class ScreenOverlay {
  private let app: DeskModel
  /// One for each display, and what reads all of it.
  private var windows: [(window: DeskPanel, readAll: () -> Void)] = []
  private var isStarting = false
  private var keys: Any?

  init(app: DeskModel) { self.app = app }

  var isOpen: Bool { isStarting || !windows.isEmpty }

  /// `done` gets the part of the picture and its place on the screen. The person can also stop it, and then nothing
  /// comes.
  func start(
    done: @escaping (CGImage, CGRect) -> Void, failed: @escaping (PictureProblem) -> Void
  ) {
    guard !isOpen else { return }
    isStarting = true
    Task {
      defer { isStarting = false }
      do throws(PictureProblem) {
        show(try await app.desk.pictures.displays(), done, failed)
      } catch { failed(error) }
    }
  }

  private func show(
    _ pictures: [DisplayPicture], _ done: @escaping (CGImage, CGRect) -> Void, _ failed: (PictureProblem) -> Void
  ) {
    let number = NSDeviceDescriptionKey("NSScreenNumber")
    let mouse = NSEvent.mouseLocation
    for picture in pictures {
      guard
        let screen = NSScreen.screens.first(where: {
          ($0.deviceDescription[number] as? NSNumber)?.uint32Value == picture.screenId
        })
      else { continue }
      let finish = { [weak self] (frame: CGRect?) in
        self?.close()
        guard let frame else { return }
        let size = CGSize(width: picture.image.width, height: picture.image.height)
        let pixels = DraggedFrame.pixels(of: frame, on: screen.frame.size, image: size)
        guard let part = picture.image.cropping(to: pixels) else { return }
        done(part, DraggedFrame.place(of: frame, on: screen.frame))
      }
      let view = OverlayView(image: picture.image, done: finish)
      let window = DeskPanel(takesKeys: true, fits: false, content: view.desk(app))
      window.level = .screenSaver
      window.hasShadow = false
      window.setFrame(screen.frame, display: true)
      window.orderFrontRegardless()
      if screen.frame.contains(mouse) { window.makeKey() }
      windows.append((window, { finish(CGRect(origin: .zero, size: screen.frame.size)) }))
    }
    guard !windows.isEmpty else { return failed(.failed) }
    if !windows.contains(where: \.window.isKeyWindow) { windows[0].window.makeKey() }
    // One display has the keys. Escape ends it on all of them, and Return means the one with the pointer.
    keys = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
      guard let self else { return event }
      if PanelCommand(event) == .close {
        close()
        return nil
      }
      guard [kVK_Return, kVK_ANSI_KeypadEnter].contains(Int(event.keyCode)),
        let under = windows.first(where: { $0.window.frame.contains(NSEvent.mouseLocation) })
      else { return event }
      under.readAll()
      return nil
    }
  }

  func close() {
    if let keys { NSEvent.removeMonitor(keys) }
    keys = nil
    for (window, _) in windows { window.orderOut(nil) }
    windows = []
  }
}

/// One screen as it was a moment ago, a little darker. The frame that the person drags is as bright as before.
struct OverlayView: View {
  let image: CGImage
  @State var frame: CGRect?
  /// Nil: the person stopped.
  let done: (CGRect?) -> Void
  @State private var isDark = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    GeometryReader { proxy in
      let size = proxy.size
      ZStack(alignment: .top) {
        Image(decorative: image, scale: 1).resizable().frame(width: size.width, height: size.height)
        Shade(hole: frame).fill(.black.opacity(isDark ? 0.36 : 0), style: FillStyle(eoFill: true))
        if let frame {
          Rectangle().strokeBorder(.white, lineWidth: 1).shadow(color: .black.opacity(0.5), radius: 1)
            .frame(width: frame.width + 2, height: frame.height + 2)
            .position(x: frame.midX, y: frame.midY)
        } else {
          OverlayHint { done(CGRect(origin: .zero, size: size)) } stop: { done(nil) }
            .opacity(isDark ? 1 : 0)
            .padding(.top, size.height / 8)
        }
      }
      .contentShape(.rect)
      .gesture(
        DragGesture(minimumDistance: 2, coordinateSpace: .local)
          .onChanged { frame = DraggedFrame.between($0.startLocation, $0.location, in: size) }
          .onEnded {
            frame = DraggedFrame.between($0.startLocation, $0.location, in: size)
            if let frame { done(frame) }
          }
      )
    }
    .pointerStyle(.rectSelection)
    .ignoresSafeArea()
    .onAppear { withAnimation(Motion.pick(Motion.fast, reduce: reduce)) { isDark = true } }
    .accessibilityElement(children: .contain)
    .accessibilityLabel("A picture of the screen")
  }
}

/// What to do, over the picture.
private struct OverlayHint: View {
  let readAll: () -> Void
  let stop: () -> Void

  var body: some View {
    HStack(spacing: 14) {
      HStack(spacing: 8) {
        LegatoIcon("text.viewfinder").foregroundStyle(Theme.secondary)
        Text("Drag a frame around the text").font(.ui(.callout, .medium))
      }
      HStack(spacing: 8) {
        Button(action: readAll) { words("Whole screen", "↩") }.keyboardShortcut(.defaultAction)
          .accessibilityLabel("Read the whole screen")
        Button(action: stop) { words("Stop", "esc") }.accessibilityLabel("Stop")
      }
      .buttonStyle(.portato(.secondary, wide: false, scales: true))
    }
    .padding(.leading, 18)
    .padding(.trailing, 8)
    .padding(.vertical, 8)
    .environment(\.controlRadius, 12)
    .raised(radius: Theme.cardRadius)
    .shadow(color: .black.opacity(0.25), radius: 16, y: 6)
    .fixedSize()
    .pointerStyle(.default)
  }

  private func words(_ name: String, _ keys: String) -> some View {
    HStack(spacing: 8) {
      Text(name)
      QuietKeys(keys).foregroundStyle(Theme.tertiary)
    }
  }
}

private struct Shade: Shape {
  let hole: CGRect?

  nonisolated func path(in rect: CGRect) -> Path {
    var path = Path(rect)
    if let hole { path.addRect(hole) }
    return path
  }
}
