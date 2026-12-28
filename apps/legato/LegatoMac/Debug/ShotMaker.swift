#if DEBUG
  import AppKit
  import SwiftUI

  /// Draws each ``Shot`` in a window that never comes to the screen.
  enum ShotMaker {
    static func run(into folder: URL) {
      NSApp.setActivationPolicy(.prohibited)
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
      let host = NSHostingView(rootView: ShotFrame(shot: shot, content: shot.view()).desk(app))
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
      let size = host.bounds.size
      guard
        let rep = NSBitmapImageRep(
          bitmapDataPlanes: nil, pixelsWide: Int(size.width * 2), pixelsHigh: Int(size.height * 2), bitsPerSample: 8,
          samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0,
          bitsPerPixel: 0)?.retagging(with: .sRGB)
      else { throw CocoaError(.fileWriteUnknown) }
      rep.size = size
      host.cacheDisplay(in: host.bounds, to: rep)
      guard let data = rep.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
      return data
    }
  }

  /// Controls look as in the window that has the keys, and text has the pixels of a Retina screen.
  private final class ShotWindow: NSWindow {
    override var backingScaleFactor: CGFloat { 2 }
    override var isKeyWindow: Bool { true }
    override var isMainWindow: Bool { true }
    override var canBecomeKey: Bool { true }
  }

  private struct ShotFrame: View {
    let shot: Shot
    let content: AnyView

    var body: some View {
      switch shot.ground {
      case .window: content.background(Theme.background)
      case .none: content
      case .glass(let radius):
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        content.padding(40).background {
          // The system draws no glass without a screen. This has its tone.
          ZStack {
            ShotDesktop()
            shape.padding(40).shadow(color: .black.opacity(0.3), radius: 18, y: 8)
            ShotDesktop(hasText: false).overlay(Theme.muted.opacity(0.7)).mask(shape.padding(40))
            shape.strokeBorder(Theme.borderStrong.opacity(0.5)).padding(40)
          }
        }
      }
    }
  }

  private struct ShotDesktop: View {
    var hasText = true

    var body: some View {
      LinearGradient(
        colors: [Theme.series[0].opacity(0.55), Theme.series[2].opacity(0.45)], startPoint: .topLeading,
        endPoint: .bottomTrailing
      )
      .background(Theme.background)
      .overlay(alignment: .topLeading) {
        if hasText {
          Text(String(repeating: "The upper deck is windy, so bring a warm coat. ", count: 60))
            .font(.ui(.callout)).foregroundStyle(Theme.foreground.opacity(0.7)).padding(12)
        }
      }
      .clipped()
    }
  }
#endif
