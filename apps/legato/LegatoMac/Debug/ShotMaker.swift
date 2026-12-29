#if DEBUG
  import AppKit
  import SwiftUI

  /// Draws each ``Shot`` in a window that never comes to the screen.
  enum ShotMaker {
    static func run(into folder: URL) {
      NSApp.setActivationPolicy(.prohibited)
      DeskPanel.staysHidden = true
      Task {
        do {
          try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
          for shot in Shot.all where DebugArguments.only.map({ shot.name.contains($0) }) ?? true {
            for scheme in [ColorScheme.light, .dark] {
              let file = folder.appending(path: "\(shot.name)-\(scheme == .dark ? "dark" : "light").png")
              try await draw(shot, scheme).write(to: file)
              print(file.path)
            }
          }
          exit(0)
        } catch {
          print("no picture: \(error)")
          exit(1)
        }
      }
    }

    private static func draw(_ shot: Shot, _ scheme: ColorScheme) async throws -> Data {
      let app = shot.app()
      let frame = ShotFrame(shot: shot, content: shot.view())
      let host = NSHostingView(rootView: frame.desk(app).environment(\.apps, Demo.apps))
      let window = ShotWindow(contentRect: .zero, styleMask: .borderless, backing: .buffered, defer: false)
      window.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
      window.backgroundColor = .clear
      window.isOpaque = false
      window.contentView = host
      window.setContentSize(shot.size ?? host.fittingSize)
      host.layoutSubtreeIfNeeded()
      try await Task.sleep(for: DebugArguments.wait ?? shot.wait)
      // The answer can have made the view higher.
      window.setContentSize(shot.size ?? host.fittingSize)
      host.layoutSubtreeIfNeeded()
      try await Task.sleep(for: .milliseconds(50))
      tellRings(of: host, in: shot.name)
      guard let data = try picture(of: host).representation(using: .png, properties: [:]) else {
        throw CocoaError(.fileWriteUnknown)
      }
      return data
    }

    /// Legato draws its own ring. SwiftUI has a view for the ring of the system around each control that still has it.
    static func tellRings(of view: NSView, in name: String) {
      func count(_ view: NSView) -> Int {
        view.subviews.reduce(String(describing: type(of: view)).contains("FocusRing") ? 1 : 0) { $0 + count($1) }
      }
      let rings = count(view)
      if rings > 0 { print("the system rings \(rings) controls of \(name)") }
    }

    /// The pixels of a Retina screen, also for a window that is on none.
    static func picture(of host: NSView) throws -> NSBitmapImageRep {
      let size = host.bounds.size
      guard
        let rep = NSBitmapImageRep(
          bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2), pixelsHigh: Int(size.height * 2), bitsPerSample: 8,
          samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0,
          bitsPerPixel: 0)?.retagging(with: .sRGB)
      else { throw CocoaError(.fileWriteUnknown) }
      rep.size = size
      host.cacheDisplay(in: host.bounds, to: rep)
      return rep
    }
  }

  /// Controls look as in the window that has the keys, and text has the pixels of a Retina screen.
  final class ShotWindow: NSWindow {
    override var backingScaleFactor: CGFloat { 2 }
    override var isKeyWindow: Bool { true }
    override var isMainWindow: Bool { true }
    override var canBecomeKey: Bool { true }
    // AppKit would bring the window of a menu to the screen.
    override func addChildWindow(_ childWin: NSWindow, ordered place: NSWindow.OrderingMode) {}
  }

  private struct ShotFrame: View {
    let shot: Shot
    let content: AnyView

    var body: some View {
      switch shot.ground {
      case .window: content.background(Theme.background)
      case .none: content
      case .raised(let radius):
        content.raised(radius: radius).padding(40).background {
          ZStack {
            ShotDesktop()
            // The window has the shadow of the system.
            RoundedRectangle(cornerRadius: radius, style: .continuous).padding(40)
              .shadow(color: .black.opacity(0.3), radius: 18, y: 8)
          }
        }
      }
    }
  }

  private struct ShotDesktop: View {
    var body: some View {
      LinearGradient(
        colors: [Theme.series[0].opacity(0.55), Theme.series[2].opacity(0.45)], startPoint: .topLeading,
        endPoint: .bottomTrailing
      )
      .background(Theme.background)
      .overlay(alignment: .topLeading) {
        Text(String(repeating: "The upper deck is windy, so bring a warm coat. ", count: 60))
          .font(.ui(.callout)).foregroundStyle(Theme.foreground.opacity(0.7)).padding(12)
      }
      .clipped()
    }
  }
#endif
