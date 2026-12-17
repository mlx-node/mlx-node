import PortatoKit
import SwiftUI

/// The file itself on the whole screen. Two fingers or a double tap make it bigger.
struct PictureZoom: View {
  let session: HostSession
  let id: String
  @Environment(\.dismiss) private var dismiss
  @State private var image: UIImage?

  var body: some View {
    ZStack {
      Theme.background
      PictureImage(session: session, id: id, isFitted: true).opacity(image == nil ? 1 : 0)
      if let image { ZoomView(image: image) }
    }
    .ignoresSafeArea()
    .overlay(alignment: .topTrailing) {
      Button("Close", systemImage: "xmark") { dismiss() }
        .labelStyle(.iconOnly).font(.ui(.body, .medium)).foregroundStyle(Theme.foreground)
        .frame(width: 44, height: 44).glassEffect(.regular.interactive(), in: .circle)
        .padding(16)
    }
    .task {
      let data = await session.images.picture(id, isFull: true)
      image = await data.flatMap(UIImage.init)?.byPreparingForDisplay()
    }
  }
}

private struct ZoomView: UIViewRepresentable {
  let image: UIImage

  func makeUIView(context: Context) -> ZoomScroll { ZoomScroll(image: image) }
  func updateUIView(_ view: ZoomScroll, context: Context) {}
}

private final class ZoomScroll: UIScrollView, UIScrollViewDelegate {
  private let picture: UIImageView
  private var room = CGSize.zero

  init(image: UIImage) {
    picture = UIImageView(image: image)
    super.init(frame: .zero)
    picture.isAccessibilityElement = true
    picture.accessibilityLabel = "The picture"
    picture.accessibilityTraits = .image
    delegate = self
    maximumZoomScale = 5
    (showsVerticalScrollIndicator, showsHorizontalScrollIndicator) = (false, false)
    contentInsetAdjustmentBehavior = .never
    decelerationRate = .fast
    addSubview(picture)
    let tap = UITapGestureRecognizer(target: self, action: #selector(toggle))
    tap.numberOfTapsRequired = 2
    addGestureRecognizer(tap)
  }

  required init?(coder: NSCoder) { nil }

  override func layoutSubviews() {
    super.layoutSubviews()
    if bounds.size != room, let size = picture.image?.size, size.width > 0, size.height > 0 {
      room = bounds.size
      zoomScale = 1
      let scale = min(room.width / size.width, room.height / size.height)
      picture.frame = CGRect(x: 0, y: 0, width: size.width * scale, height: size.height * scale)
      contentSize = picture.frame.size
    }
    picture.center = CGPoint(
      x: max(contentSize.width, bounds.width) / 2, y: max(contentSize.height, bounds.height) / 2)
  }

  func viewForZooming(in scrollView: UIScrollView) -> UIView? { picture }
  func scrollViewDidZoom(_ scrollView: UIScrollView) { setNeedsLayout() }

  @objc private func toggle(_ tap: UITapGestureRecognizer) {
    guard zoomScale == 1 else { return setZoomScale(1, animated: true) }
    let point = tap.location(in: picture), side = CGSize(width: bounds.width / 2.5, height: bounds.height / 2.5)
    zoom(
      to: CGRect(x: point.x - side.width / 2, y: point.y - side.height / 2, width: side.width, height: side.height),
      animated: true)
  }
}
