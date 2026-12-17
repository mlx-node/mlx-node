import PortatoKit
import SwiftUI

/// The pictures that the host drew, its runs, and the box for the next one.
struct ImagesView: View {
  let session: HostSession
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isModelsOpen = false
  @Namespace private var space

  private var images: ImagesStore { session.images }

  private enum Look: Equatable { case loading, tooOld, failed(String), unsupported, setup, empty, gallery }

  private var look: Look {
    if images.problem == .tooOld { return .tooOld }
    guard let state = images.state else {
      return if case .failed(let message) = images.problem { .failed(message) } else { .loading }
    }
    if !state.isSupported { return .unsupported }
    if state.needsSetup { return .setup }
    let hasPictures = state.images.contains { $0.kind != .given }
    return hasPictures || !state.jobs.isEmpty || !state.failures.isEmpty ? .gallery : .empty
  }

  /// The tile of the open picture, from which its page grows.
  private var openTile: String {
    guard let family = images.openFamilyId, images.state?.versions(family).contains(where: { $0.kind != .given }) == true
    else { return images.openFailure?.id ?? images.openId ?? "" }
    return images.tileIds[family] ?? family
  }

  var body: some View {
    let look = look
    ScrollView {
      content(look)
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .frame(maxWidth: look == .gallery ? 1_100 : Theme.readableWidth)
        .frame(maxWidth: .infinity)
    }
    .defaultScrollAnchor(look == .gallery || look == .loading ? .top : .center, for: .alignment)
    .scrollDismissesKeyboard(.interactively)
    .tapHidesKeyboard()
    .background(Theme.background)
    .safeAreaBar(edge: .bottom, spacing: 0) {
      if look == .gallery || look == .empty { ImageBar(session: session) }
    }
    .linkBanner(session)
    .navigationTitle("Images")
    .navigationBarTitleDisplayMode(.inline)
    .toolbar {
      if images.state?.isSupported == true, look != .setup {
        ToolbarItem(placement: .topBarTrailing) {
          Button("Picture models", systemImage: "square.stack.3d.up") { isModelsOpen = true }
        }
        ToolbarSpacer(.fixed, placement: .topBarTrailing)
      }
      ToolbarItem(placement: .topBarTrailing) { HostMenu(session: session) }
    }
    .navigationDestination(isPresented: Binding(get: { images.openId != nil }, set: { if !$0 { images.open(nil) } })) {
      ImagePage(session: session).navigationTransition(.zoom(sourceID: openTile, in: space))
    }
    .sheet(isPresented: $isModelsOpen) { ImageModelsSheet(session: session) }
    .motion(Motion.smooth, value: look)
    .task { await images.watch() }
    #if DEBUG
      .onAppear { if Demo.screen == "images-models" { isModelsOpen = true } }
    #endif
  }

  @ViewBuilder private func content(_ look: Look) -> some View {
    switch look {
    case .loading: placeholder
    case .tooOld:
      message(
        "arrow.down.circle", "Update Portato on \(session.host.name)",
        "The version on that computer does not have Images yet.", canRetry: true)
    case .failed(let text): message("exclamationmark.triangle", "Your pictures did not load", text, canRetry: true)
    case .unsupported:
      message(
        "photo.badge.exclamationmark", "\(session.host.name) cannot make pictures",
        "Images needs a Mac with Apple silicon and \(images.state?.minMemoryGb ?? 0) GB of memory or more. "
          + "This computer has \(images.state?.memoryGb ?? 0) GB.")
    case .setup: ImageSetup(session: session)
    case .empty: ImageIdeas(images: images)
    case .gallery: ImageGallery(session: session, space: space)
    }
  }

  private func message(_ icon: String, _ title: String, _ text: String, canRetry: Bool = false) -> some View {
    VStack(spacing: 16) {
      IconTile(systemImage: icon)
      VStack(spacing: 6) {
        Text(title).font(.display(.title3)).displayTracking(19).accessibilityAddTraits(.isHeader)
        Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      }
      if canRetry { Button("Try again") { images.reload() }.buttonStyle(.portato(.secondary, wide: false)) }
    }
    .multilineTextAlignment(.center)
    .frame(maxWidth: 380)
    .frame(maxWidth: .infinity)
  }

  private var placeholder: some View {
    VStack(spacing: 8) {
      ForEach(0..<3, id: \.self) { row in
        HStack(spacing: 8) {
          ForEach(0..<2, id: \.self) { column in
            Theme.muted.frame(height: 170).clipShape(.rect(cornerRadius: Theme.panelRadius, style: .continuous))
              .containerRelativeFrame(.horizontal) { width, _ in
                (width - 40) * ((row + column).isMultiple(of: 2) ? 0.58 : 0.42)
              }
          }
        }
      }
    }
    .shimmer()
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Loading your pictures")
  }
}

/// The page before the first picture.
private struct ImageIdeas: View {
  let images: ImagesStore
  @Environment(\.isDemo) private var isDemo

  private static let ideas = [
    ("A paper-cut poster", "A paper-cut poster of a fox in a birch forest, the word \"AUTUMN\" in big letters"),
    ("A tiny city", "Isometric tiny city block at night in the rain, neon shop signs, 3D clay render"),
    ("A product photo", "Product photo of a moss green velvet armchair, plain pale pink studio background"),
    ("A bowl of ramen", "Top view of a bowl of ramen with egg and scallions, dark slate table, soft light"),
  ]

  var body: some View {
    VStack(spacing: 20) {
      VStack(spacing: 8) {
        Text("What do you want to see?").font(.display(.title2)).displayTracking(22).accessibilityAddTraits(.isHeader)
        if isDemo {
          Text("The demo draws a sample. It does not read your words.").foregroundStyle(Theme.secondary)
        }
      }
      VStack(spacing: 4) {
        ForEach(Self.ideas, id: \.0) { name, words in
          Button(name) { images.draft.text = words }
            .buttonStyle(.row).font(.ui(.subheadline)).foregroundStyle(Theme.secondary).frame(minHeight: 40)
            .accessibilityHint("Puts its words in the box")
        }
      }
    }
    .multilineTextAlignment(.center)
    .frame(maxWidth: .infinity)
  }
}
