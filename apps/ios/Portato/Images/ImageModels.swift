import PortatoKit
import SwiftUI

/// The first visit, with no picture model on the host: what to download, then how far it is.
struct ImageSetup: View {
  let session: HostSession
  @State private var wanted: Set<ImageTask> = [.create, .edit]
  @AppStorage(ImageLicenseMemory.key) private var seenLicenses = ""

  private var images: ImagesStore { session.images }
  private var downloads: ImageDownloads { images.downloads }

  var body: some View {
    if let state = images.state {
      let isUnified = state.create.name == state.edit.name
      let required = state.requiredParts
      let all = state.parts(of: ImageTask.allCases)
      let isStarted = downloads.progress(required).isActive || downloads.isPaused || downloads.problem != nil
      // After a new start of the app the ticks are gone, and a model's own parts tell what was asked for.
      let asked = ImageTask.allCases.filter { task in
        required.contains { $0.tasks == [task] && ($0.isPresent || downloads.parts[$0.slug] != nil) }
      }
      let chosen = isStarted && !asked.isEmpty ? asked : ImageTask.allCases.filter(wanted.contains)
      let groups: [(id: String, title: String, parts: [ImagePart])] =
        isUnified
        ? [("unified", "Make and change pictures", required)]
        : state.parts(of: chosen).map { ($0.task.rawValue, $0.task.title, $0.parts) }
      VStack(spacing: 24) {
        SetupArt()
        VStack(spacing: 8) {
          Text("Make pictures on \(session.host.name)").font(.display(.title2)).displayTracking(22)
            .accessibilityAddTraits(.isHeader)
          Text("Say what you want to see, then say what to change. Your words and pictures stay on your own computer.")
            .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        }
        .multilineTextAlignment(.center)
        if isStarted {
          progress(groups)
          ForEach(state.licenses, id: \.urlString) { license in
            ImageLicenseNotice(license: license, isCompact: true)
          }
        } else {
          options(state, all, isUnified: isUnified)
          ForEach(state.licenses, id: \.urlString) { license in
            ImageLicenseNotice(license: license)
          }
          let left = groups.flatMap(\.parts).filter { !$0.isPresent }
          VStack(spacing: 10) {
            AsyncButton("Download \(Formats.bytes(left.reduce(0) { $0 + $1.sizeBytes }))") {
              for license in state.licenses { ImageLicenseMemory.markSeen(license, in: &seenLicenses) }
              await downloads.start(left.map(\.slug))
            }
            .buttonStyle(.portato())
            .disabled(left.isEmpty || !session.link.isOnline)
            Text("It needs about 15 GB of memory while it draws. \(session.host.name) has \(state.memoryGb) GB.")
              .font(.ui(.footnote)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
          }
        }
      }
      .frame(maxWidth: 440)
      .frame(maxWidth: .infinity)
      .motion(Motion.smooth, value: isStarted)
    }
  }

  @ViewBuilder
  private func options(
    _ state: ImagesState, _ all: [(task: ImageTask, parts: [ImagePart])], isUnified: Bool
  ) -> some View {
    if isUnified {
      let left = state.requiredParts.filter { !$0.isPresent }
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 2) {
          Text("Make and change pictures").font(.ui(.body, .medium))
          Text(PlainText.oneLine(state.create.name)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        Spacer(minLength: 8)
        Text(Formats.bytes(left.reduce(0) { $0 + $1.sizeBytes }))
          .font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary)
      }
      .padding(14)
      .card(radius: Theme.panelRadius)
    } else {
      VStack(spacing: 0) {
        ForEach(ImageTask.allCases, id: \.self) { task in
          if task != ImageTask.allCases.first { Divider().overlay(Theme.border) }
          let alone = state.requiredParts.filter { $0.tasks.contains(task) }
          let added = wanted.contains(.create) ? all.first { $0.task == task }?.parts ?? [] : alone
          let size = Formats.bytes(added.reduce(0) { $0 + $1.sizeBytes })
          ChoiceRow(
            title: task.title, detail: PlainText.oneLine(state.model(task).name),
            tag: task == .edit && wanted.contains(.create) ? "+" + size : size, isMulti: true,
            isPicked: wanted.contains(task)
          ) {
            if wanted.contains(task) { wanted.remove(task) } else { wanted.insert(task) }
          }
        }
      }
      .card(radius: Theme.panelRadius)
      .sensoryFeedback(.selection, trigger: wanted)
    }
  }

  private func progress(_ groups: [(id: String, title: String, parts: [ImagePart])]) -> some View {
    let parts = groups.flatMap(\.parts), isActive = downloads.progress(parts).isActive
    return VStack(spacing: 16) {
      VStack(spacing: 14) {
        ForEach(groups, id: \.id) { group in
          DownloadMeter(title: group.title, progress: downloads.progress(group.parts))
        }
      }
      .padding(16)
      .card(radius: Theme.panelRadius)
      if isActive {
        AsyncButton("Pause") { await downloads.pause(parts) }.buttonStyle(.portato(.secondary))
      } else {
        AsyncButton(downloads.problem == nil ? "Resume" : "Try again") {
          await downloads.start(downloads.progress(parts).missing)
        }
        .buttonStyle(.portato())
      }
      if let problem = downloads.problem { ProblemLine(text: problem) }
      Text(
        isActive
          ? "You can close the app. The download goes on."
          : "The files that are there stay. The download goes on from here."
      )
      .font(.ui(.footnote)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
    }
    .disabled(!session.link.isOnline)
  }
}

private struct DownloadMeter: View {
  let title: String
  let progress: ImageDownloads.Progress

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack(alignment: .firstTextBaseline) {
        Text(title).font(.ui(.subheadline, .medium))
        Spacer(minLength: 8)
        Text(
          progress.missing.isEmpty
            ? "Ready" : "\(Formats.bytes(progress.received)) of \(Formats.bytes(progress.total))"
        )
        .font(.ui(.caption)).monospacedDigit().foregroundStyle(Theme.secondary)
      }
      Meter(value: progress.share)
    }
  }
}

/// One picture by day and by night: what the two models do.
private struct SetupArt: View {
  private static let size = ImageSize(16, 9)
  @State private var day: UIImage?
  @State private var night: UIImage?

  var body: some View {
    Theme.muted
      .overlay { if let day { Image(uiImage: day).resizable().scaledToFill() } }
      .overlay {
        if let night {
          Image(uiImage: night).resizable().scaledToFill().mask { Rectangle().scaleEffect(x: 0.5, anchor: .trailing) }
        }
      }
      .overlay { Rectangle().fill(.white).frame(width: 2) }
      .aspectRatio(16 / 9, contentMode: .fit)
      .clipShape(.rect(cornerRadius: Theme.cardRadius, style: .continuous))
      .task {
        day = UIImage(data: DemoPainter.draw(.sunrise, shape: 3, size: Self.size, side: 1_000))
        night = UIImage(data: DemoPainter.draw(.night, shape: 3, size: Self.size, side: 1_000))
      }
      .accessibilityHidden(true)
  }
}

/// The two picture models of the host, and the way to take them out of its memory.
struct ImageModelsSheet: View {
  let session: HostSession
  @Environment(\.dismiss) private var dismiss
  @State private var problem: String?
  @State private var deletingPart: ImagePart?
  @State private var deletingSlug: String?

  private var images: ImagesStore { session.images }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if let state = images.state {
            let isUnified = state.create.name == state.edit.name
            VStack(spacing: 0) {
              if isUnified {
                modelRow(
                  name: state.create.name, subtitle: "Make and change pictures",
                  isReady: state.create.isReady && state.edit.isReady,
                  isLoaded: state.create.isLoaded || state.edit.isLoaded, parts: state.requiredParts)
              } else {
                ForEach(ImageTask.allCases, id: \.self) { task in
                  if task != ImageTask.allCases.first { Divider().overlay(Theme.border) }
                  row(task, state)
                }
              }
            }
            .card(radius: Theme.panelRadius)
            ForEach(state.licenses, id: \.urlString) { license in
              ImageLicenseNotice(license: license, isCompact: true)
            }
            if !isUnified {
              let shared = state.requiredParts.filter { $0.tasks.count > 1 }.reduce(0) { $0 + $1.sizeBytes }
              if shared > 0 {
                Text("Both use the same \(Formats.bytes(shared)) of files.")
                  .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
              }
            }
            if !state.optionalParts.isEmpty {
              VStack(alignment: .leading, spacing: 8) {
                GroupLabel(title: "Prompt rewriters (recommended)")
                VStack(spacing: 0) {
                  ForEach(state.optionalParts) { part in
                    if part.id != state.optionalParts.first?.id { Divider().overlay(Theme.border) }
                    optionalRow(part, canDelete: state.canDeletePart(part), jobsEmpty: state.jobs.isEmpty)
                  }
                }
                .card(radius: Theme.panelRadius)
                Text("Optional. Rewrites short prompts into richer descriptions before drawing.")
                  .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
              }
            }
            if state.create.isLoaded || state.edit.isLoaded {
              VStack(alignment: .leading, spacing: 8) {
                AsyncButton("Free memory") { await free() }.buttonStyle(.portato(.secondary))
                  .disabled(!session.link.isOnline || !state.jobs.isEmpty)
                Text("Takes the model out of the memory of \(session.host.name). The next picture loads it again.")
                  .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
              }
              .transition(.opacity)
            }
          }
          if let problem = problem ?? images.downloads.problem { ProblemLine(text: problem) }
        }
        .padding(20)
        .motion(Motion.smooth, value: images.state?.create)
        .motion(Motion.smooth, value: images.state?.edit)
        .motion(Motion.smooth, value: images.state?.optionalParts)
      }
      .background(Theme.surface)
      .navigationTitle("Picture models")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
      .alert(
        deletingPart.map { "Delete \(PlainText.oneLine($0.label))?" } ?? "",
        isPresented: Binding(get: { deletingPart != nil }, set: { if !$0 { deletingPart = nil } }),
        presenting: deletingPart
      ) { part in
        Button("Delete", role: .destructive) { Task { await remove(part) } }
        Button("Cancel", role: .cancel) {}
      } message: { part in
        Text("Frees \(Formats.bytes(part.sizeBytes)) on \(session.host.name). You can download it again later.")
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
  }

  private func row(_ task: ImageTask, _ state: ImagesState) -> some View {
    let model = state.model(task), parts = state.requiredParts.filter { $0.tasks.contains(task) }
    return modelRow(
      name: model.name, subtitle: task.title, isReady: model.isReady, isLoaded: model.isLoaded, parts: parts)
  }

  private func optionalRow(_ part: ImagePart, canDelete: Bool, jobsEmpty: Bool) -> some View {
    let downloads = images.downloads, progress = downloads.progress([part])
    let isDeleting = deletingSlug == part.slug
    return VStack(alignment: .leading, spacing: 12) {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          Text(PlainText.oneLine(part.label)).font(.ui(.body, .medium))
          if !part.isPresent, progress.isActive || progress.received > 0 {
            Text("\(Formats.bytes(progress.received)) of \(Formats.bytes(progress.total))")
              .font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary)
          } else {
            Text(Formats.bytes(part.sizeBytes))
              .font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary)
          }
          if part.isPresent, !canDelete {
            Text("Shares a folder with another model.")
              .font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          }
        }
        Spacer(minLength: 0)
        if part.isPresent {
          HStack(spacing: 8) {
            StateBadge(text: "Ready", tone: .success)
            if canDelete {
              if isDeleting {
                ProgressView().controlSize(.small).frame(width: 36, height: 36)
              } else {
                IconButton(
                  "Delete \(PlainText.oneLine(part.label))", icon: "trash", area: CGSize(width: 36, height: 36)
                ) {
                  deletingPart = part
                }
                .font(.ui(.footnote))
                .foregroundStyle(Theme.secondary)
                .disabled(!session.link.isOnline || !jobsEmpty)
              }
            }
          }
        } else if progress.isActive {
          AsyncButton("Pause") { await downloads.pause([part]) }.buttonStyle(.portato(.secondary, wide: false))
        } else {
          AsyncButton(downloads.isPaused && progress.received > 0 ? "Resume" : "Download") {
            await downloads.start([part.slug])
          }
          .buttonStyle(.portato(.secondary, wide: false))
          .disabled(!session.link.isOnline)
        }
      }
      if !part.isPresent, progress.isActive || progress.received > 0 { Meter(value: progress.share) }
    }
    .padding(14)
  }

  private func modelRow(
    name: String, subtitle: String, isReady: Bool, isLoaded: Bool, parts: [ImagePart]
  ) -> some View {
    let downloads = images.downloads, progress = downloads.progress(parts)
    return VStack(alignment: .leading, spacing: 12) {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          Text(PlainText.oneLine(name)).font(.ui(.body, .medium))
          Text("\(subtitle) · \(Formats.bytes(progress.total))").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        Spacer(minLength: 0)
        if isReady {
          StateBadge(text: isLoaded ? "In memory" : "Ready", tone: isLoaded ? .info : .success)
        } else if progress.isActive {
          AsyncButton("Pause") { await downloads.pause(parts) }.buttonStyle(.portato(.secondary, wide: false))
        } else {
          AsyncButton(downloads.isPaused && progress.received > 0 ? "Resume" : "Download") {
            await downloads.start(progress.missing)
          }
          .buttonStyle(.portato(.secondary, wide: false))
          .disabled(!session.link.isOnline)
        }
      }
      if !isReady, progress.isActive || downloads.isPaused { Meter(value: progress.share) }
    }
    .padding(14)
  }

  private func free() async {
    do throws(RemoteError) {
      try await images.freeMemory()
      problem = nil
    } catch {
      problem = error.message
    }
  }

  private func remove(_ part: ImagePart) async {
    deletingSlug = part.slug
    defer { deletingSlug = nil }
    do throws(RemoteError) {
      try await images.deletePart(part)
      problem = nil
    } catch {
      problem = error.message
    }
  }
}

/// Calm, warm-tinted notice for picture models with non-commercial terms (e.g. Qwen-Image-2.1).
private struct ImageLicenseNotice: View {
  let license: ImageModelLicense
  var isCompact = false
  @ScaledMetric(relativeTo: .body) private var iconSide: CGFloat = 28

  var body: some View {
    let radius: CGFloat = isCompact ? Theme.controlRadius : Theme.panelRadius
    let side: CGFloat = isCompact ? iconSide * 0.85 : iconSide
    HStack(alignment: .top, spacing: isCompact ? 10 : 12) {
      Image(systemName: "doc.text")
        .font(.ui(isCompact ? .footnote : .subheadline, .medium))
        .foregroundStyle(Tone.warning.ink)
        .frame(width: side, height: side)
        .background(Tone.warning.fill, in: .rect(cornerRadius: 7, style: .continuous))
        .accessibilityHidden(true)
      VStack(alignment: .leading, spacing: isCompact ? 6 : 8) {
        FlowLayout(spacing: 8, lineSpacing: 4) {
          Text(license.title).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
          Badge(tone: .warning) { Text(license.tag) }
        }
        Text(license.summary)
          .font(.ui(.footnote))
          .foregroundStyle(Theme.secondary)
          .fixedSize(horizontal: false, vertical: true)
        if !isCompact {
          Divider().overlay(Theme.warning.opacity(0.18))
          Text(license.footnote)
            .font(.ui(.caption))
            .foregroundStyle(Theme.tertiary)
            .fixedSize(horizontal: false, vertical: true)
        }
        if let url = license.url {
          Link(destination: url) {
            HStack(spacing: 4) {
              Text("Read license").font(.ui(.footnote, .medium))
              Image(systemName: "arrow.up.right").font(.ui(.caption))
            }
            .foregroundStyle(Tone.warning.ink)
            .frame(minHeight: 36, alignment: .leading)
            .padding(.vertical, -4)
            .contentShape(.rect)
          }
          .accessibilityLabel("Read the \(license.title) on Hugging Face")
        }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .padding(isCompact ? 12 : 14)
    .background(Tone.warning.fill.opacity(0.45), in: .rect(cornerRadius: radius, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: radius, style: .continuous)
        .strokeBorder(Theme.warning.opacity(0.24), lineWidth: 1)
    }
    .accessibilityElement(children: .contain)
    .accessibilityLabel("Model license")
  }
}

/// Remembers which model licenses this device has already shown before first use.
enum ImageLicenseMemory {
  static let key = "portato.images.licenseSeen"

  static func isSeen(_ license: ImageModelLicense, in stored: String) -> Bool {
    stored.split(separator: "\n").contains(Substring(license.urlString))
  }

  static func markSeen(_ license: ImageModelLicense, in stored: inout String) {
    guard !isSeen(license, in: stored) else { return }
    stored = stored.isEmpty ? license.urlString : "\(stored)\n\(license.urlString)"
  }
}
