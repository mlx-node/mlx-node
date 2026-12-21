import PortatoKit
import SwiftUI

/// The picture that is not there yet: noise over the engine's preview, and less of it after each step. A change starts
/// on the picture that it changes. The desktop's `pages/images/noise-painter.ts` in SwiftUI.
struct DrawingView: View {
  let session: HostSession
  /// Nil until the host tells of the run.
  let job: ImageJob?
  /// The picture that the run changes.
  var baseId: String?
  /// The last steps, the newest on top. The old ones stay until the new one covers them.
  @State private var previews: [Preview] = []

  private struct Preview: Identifiable {
    var id: Int
    var image: UIImage
  }

  private var share: Double {
    guard let job, job.totalSteps > 0 else { return 0 }
    return min(1, Double(job.step) / Double(job.totalSteps))
  }

  private var isDrawing: Bool { job?.status == .drawing || job?.status == .finishing }

  private var veil: Double {
    if share == 0 { return baseId == nil ? 1 : isDrawing ? 0.72 : 0.12 }
    let stops = [0.62, 0.52, 0.34, 0.18, 0.06]
    let at = share * Double(stops.count - 1), low = min(stops.count - 2, Int(at))
    return stops[low] + (stops[low + 1] - stops[low]) * (at - Double(low))
  }

  var body: some View {
    ZStack {
      Color(white: 0.42)
      if let baseId { PictureImage(session: session, id: baseId) }
      ForEach(previews) { preview in
        Color.clear.overlay { Image(uiImage: preview.image).resizable().scaledToFill() }.clipped()
          .transition(.asymmetric(insertion: .opacity, removal: .identity))
      }
      Grain().opacity(veil)
        .animation(.easeOut(duration: share == 0 ? 1.6 : 0.5), value: veil)
    }
    .animation(.easeOut(duration: 0.5), value: previews.last?.id)
    .clipped()
    .onChange(of: job?.step, initial: true) {
      guard let job, previews.last?.id != job.step, let image = job.preview.flatMap(UIImage.init) else { return }
      previews = previews.suffix(2) + [Preview(id: job.step, image: image)]
    }
    .accessibilityHidden(true)
  }
}

private struct Grain: View {
  @Environment(\.accessibilityReduceMotion) private var reduce
  private static let side = 160
  private static let tiles = (0..<6).compactMap { _ in tile() }

  var body: some View {
    TimelineView(.animation(minimumInterval: 0.09, paused: reduce)) { context in
      let tick = reduce ? 0 : Int(context.date.timeIntervalSinceReferenceDate / 0.09)
      Canvas { canvas, size in
        guard !Self.tiles.isEmpty else { return }
        let image = Image(decorative: Self.tiles[tick % Self.tiles.count], scale: 1).interpolation(.none)
        let width = size.width
        for row in 0...Int(size.height / max(1, width)) {
          canvas.draw(image, in: CGRect(x: 0, y: CGFloat(row) * width, width: width, height: width))
        }
      }
    }
  }

  private static func tile() -> CGImage? {
    var random = SystemRandomNumberGenerator()
    var bytes = [UInt8](repeating: 255, count: side * side * 4)
    for pixel in stride(from: 0, to: bytes.count, by: 4) {
      let bits = random.next()
      let level = 84 + Int(bits & 0xFF) * 84 / 255
      bytes[pixel] = UInt8(level + Int(bits >> 8 & 0xFF) * 34 / 255 - 17)
      bytes[pixel + 1] = UInt8(level)
      bytes[pixel + 2] = UInt8(level + Int(bits >> 16 & 0xFF) * 34 / 255 - 17)
    }
    guard let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
    return CGImage(
      width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: side * 4,
      space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
      provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
  }
}

/// How far a run is, over its picture.
struct RunPill: View {
  let images: ImagesStore
  let job: ImageJob?
  var isShort = false

  var body: some View {
    Group {
      if let job, job.status != .waiting {
        TimelineView(.animation(minimumInterval: 0.1)) { context in
          HStack(spacing: 8) {
            ring(images.progress(job, now: context.date))
            Text(ImageWords.status(job, isShort: isShort)).font(.ui(.caption, .medium)).monospacedDigit().lineLimit(1)
              .contentTransition(.numericText())
            if !isShort, let elapsed = images.phaseElapsed(job, now: context.date) {
              Text("\(Int(elapsed)) s")
                .font(.ui(.caption)).monospacedDigit().foregroundStyle(Theme.secondary).lineLimit(1)
                .contentTransition(.numericText())
            }
          }
        }
      } else {
        HStack(spacing: 8) {
          Image(systemName: "clock").font(.ui(.caption))
          Text(ImageWords.status(job, isShort: isShort)).font(.ui(.caption, .medium)).monospacedDigit().lineLimit(1)
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .padding(.leading, 8)
    .padding(.trailing, 11)
    .frame(minHeight: 30)
    .background(Theme.surface.opacity(0.94), in: .capsule)
    .motion(Motion.snappy, value: job?.step)
    .accessibilityElement(children: .combine)
  }

  private func ring(_ share: Double) -> some View {
    ZStack {
      Circle().stroke(Theme.foreground.opacity(0.16), lineWidth: 2)
      Circle().trim(from: 0, to: share).stroke(Theme.foreground, style: StrokeStyle(lineWidth: 2, lineCap: .round))
        .rotationEffect(.degrees(-90))
    }
    .frame(width: 14, height: 14)
    .accessibilityHidden(true)
  }
}
