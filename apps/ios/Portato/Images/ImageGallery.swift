import PortatoKit
import SwiftUI

/// Rows of one height for each day. The runs of now come first.
struct ImageGallery: View {
  let session: HostSession
  let space: Namespace.ID
  @State private var width = 0.0
  private static let gap = 8.0

  var body: some View {
    let days = session.images.state.map { ImageDay.make($0, tileIds: session.images.tileIds) } ?? []
    LazyVStack(alignment: .leading, spacing: Self.gap) {
      ForEach(days) { day in
        Section {
          ForEach(ImageRow.make(day.tiles, width: width, gap: Self.gap)) { row in
            HStack(spacing: Self.gap) {
              ForEach(row.tiles) { tile in
                ImageTileView(session: session, tile: tile)
                  .frame(width: row.height * tile.ratio, height: row.height)
                  .matchedTransitionSource(id: tile.id, in: space) {
                    $0.clipShape(.rect(cornerRadius: Theme.panelRadius, style: .continuous))
                  }
              }
            }
          }
        } header: {
          GroupLabel(title: ImageWords.day(day.id)).padding(.top, day.id == days.first?.id ? 0 : 14)
        }
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .onGeometryChange(for: Double.self) { $0.size.width } action: { width = $0 }
    .motion(Motion.smooth, value: days.flatMap { $0.tiles.map(\.id) })
  }
}

private struct ImageTileView: View {
  let session: HostSession
  let tile: ImageTile
  @State private var deleting: ImageFamily?

  private var images: ImagesStore { session.images }

  var body: some View {
    switch tile.body {
    case .family(let family):
      button(tile.job?.id ?? family.newest.id, "Open: \(ImageWords.title(family.newest.prompt))") {
        ZStack {
          PictureImage(session: session, id: family.newest.id)
          if let job = tile.job, job.status != .waiting {
            DrawingView(session: session, job: job, baseId: job.parentId).transition(.opacity)
          }
        }
        .motion(Motion.smooth, value: tile.job == nil)
      } label: {
        if let job = tile.job {
          RunPill(images: images, job: job, isShort: true)
        } else if family.versions.count > 1 {
          Text("\(family.versions.count)").font(.ui(.caption, .medium)).monospacedDigit()
            .padding(.horizontal, 8).frame(minWidth: 24, minHeight: 24)
            .background(Theme.surface.opacity(0.94), in: .capsule)
            .accessibilityLabel("\(family.versions.count) versions")
        }
      }
      .contextMenu {
        Button("Use in a new picture", systemImage: "plus.square.on.square") { use(family.newest) }
        Button("Delete", systemImage: "trash", role: .destructive) { deleting = family }
      }
      .modifier(DeletePictures(session: session, target: $deleting.map { .family($0) }))
    case .run(let job) where job.status == .waiting:
      button(job.id, "Waiting: \(ImageWords.title(job.prompt))") {
        note("clock", "Waiting", job.prompt, Theme.muted)
      } label: {
      }
      .contextMenu {
        Button("Remove from the line", systemImage: "xmark") {
          Task { await images.stop(job, keepsWords: false) }
        }
      }
    case .run(let job):
      button(job.id, "Drawing: \(ImageWords.title(job.prompt))") {
        DrawingView(session: session, job: job, baseId: job.parentId)
      } label: {
        RunPill(images: images, job: job, isShort: true)
      }
    case .failure(let failure):
      button(failure.job.id, ImageWords.failure(failure).title) {
        note("exclamationmark.triangle", ImageWords.failure(failure).title, failure.job.prompt, Tone.danger.fill)
      } label: {
      }
      .contextMenu {
        Button("Try again", systemImage: "arrow.clockwise") { Task { await images.retry(failure) } }
        Button("Dismiss", systemImage: "xmark") { Task { await images.dismiss(failure) } }
      }
    }
  }

  private func use(_ record: ImageRecord) {
    let draft = images.draft
    guard !draft.isFull, !draft.pictures.contains(where: { $0.id == record.id }) else { return }
    draft.pictures.append(.saved(record.id))
  }

  private func button(
    _ id: String, _ name: String, @ViewBuilder picture: () -> some View, @ViewBuilder label: () -> some View
  ) -> some View {
    Button {
      Keyboard.hide()
      images.open(id)
    } label: {
      picture()
        .overlay(alignment: .bottomLeading) { label().padding(8) }
        .clipShape(.rect(cornerRadius: Theme.panelRadius, style: .continuous))
        .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(name)
  }

  private func note(_ icon: String, _ title: String, _ prompt: String, _ fill: Color) -> some View {
    VStack(alignment: .leading, spacing: 6) {
      Image(systemName: icon).font(.ui(.body)).foregroundStyle(Theme.secondary)
      Spacer(minLength: 0)
      Text(title).font(.ui(.footnote, .medium)).lineLimit(2)
      Text(ImageWords.title(prompt)).font(.ui(.caption)).foregroundStyle(Theme.secondary).lineLimit(2)
    }
    .multilineTextAlignment(.leading)
    .padding(12)
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    .background(fill)
  }
}

/// What a delete takes away.
enum PictureTarget: Equatable {
  case version(ImageRecord)
  case family(ImageFamily)
}

extension Binding {
  /// A binding that only clears the value that it comes from.
  func map<Old, New>(_ make: @escaping (Old) -> New) -> Binding<New?> where Value == Old? {
    Binding<New?>(get: { wrappedValue.map(make) }, set: { if $0 == nil { wrappedValue = nil } })
  }
}

/// Asks before a delete, and says why one did not work.
struct DeletePictures: ViewModifier {
  let session: HostSession
  @Binding var target: PictureTarget?
  @State private var problem: String?

  private var count: Int { if case .family(let family) = target { family.versions.count } else { 1 } }
  private var title: String {
    switch target {
    case .version: "Delete this version?"
    case .family(let family) where family.versions.count > 1: "Delete all \(family.versions.count) versions?"
    default: "Delete this picture?"
    }
  }

  func body(content: Content) -> some View {
    content
      .alert(title, isPresented: Binding(get: { target != nil }, set: { if !$0 { target = nil } }), presenting: target) {
        target in
        Button("Delete", role: .destructive) { Task { await delete(target) } }
        Button("Cancel", role: .cancel) {}
      } message: { _ in
        Text("\(count == 1 ? "It goes" : "They go") to the Trash of \(session.host.name).")
      }
      .alert("It did not work", isPresented: Binding(get: { problem != nil }, set: { if !$0 { problem = nil } })) {
        Button("OK") {}
      } message: {
        Text(problem ?? "")
      }
  }

  private func delete(_ target: PictureTarget) async {
    do throws(RemoteError) {
      switch target {
      case .version(let record): try await session.images.delete(record)
      // A version can be finished while the question is open, and the question named one picture.
      case .family(let family) where family.versions.count == 1: try await session.images.delete(family.newest)
      case .family(let family): try await session.images.deleteFamily(family.id)
      }
    } catch {
      problem = error.message
    }
  }
}
