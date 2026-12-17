import PortatoKit
import SwiftUI

/// The first visit, with no picture model on the host: what to download, then how far it is.
struct ImageSetup: View {
  let session: HostSession
  @State private var wanted: Set<ImageTask> = [.create, .edit]

  private var images: ImagesStore { session.images }
  private var downloads: ImageDownloads { images.downloads }

  var body: some View {
    if let state = images.state {
      let all = state.parts(of: ImageTask.allCases)
      let isStarted = downloads.progress(state.parts).isActive || downloads.isPaused || downloads.problem != nil
      // After a new start of the app the ticks are gone, and a model's own parts tell what was asked for.
      let asked = ImageTask.allCases.filter { task in
        state.parts.contains { $0.tasks == [task] && ($0.isPresent || downloads.parts[$0.slug] != nil) }
      }
      let chosen = isStarted && !asked.isEmpty ? asked : ImageTask.allCases.filter(wanted.contains)
      let groups = state.parts(of: chosen)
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
        } else {
          options(state, all)
          let left = groups.flatMap(\.parts).filter { !$0.isPresent }
          VStack(spacing: 10) {
            AsyncButton("Download \(Formats.bytes(left.reduce(0) { $0 + $1.sizeBytes }))") {
              await downloads.start(left.map(\.slug))
            }
            .buttonStyle(.portato())
            .disabled(left.isEmpty || !session.link.isOnline)
            Text("It needs about 26 GB of memory while it draws. \(session.host.name) has \(state.memoryGb) GB.")
              .font(.ui(.footnote)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
          }
        }
      }
      .frame(maxWidth: 440)
      .frame(maxWidth: .infinity)
      .motion(Motion.smooth, value: isStarted)
    }
  }

  private func options(_ state: ImagesState, _ all: [(task: ImageTask, parts: [ImagePart])]) -> some View {
    VStack(spacing: 0) {
      ForEach(ImageTask.allCases, id: \.self) { task in
        if task != ImageTask.allCases.first { Divider().overlay(Theme.border) }
        let alone = state.parts.filter { $0.tasks.contains(task) }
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

  private func progress(_ groups: [(task: ImageTask, parts: [ImagePart])]) -> some View {
    let parts = groups.flatMap(\.parts), isActive = downloads.progress(parts).isActive
    return VStack(spacing: 16) {
      VStack(spacing: 14) {
        ForEach(groups, id: \.task) { group in
          DownloadMeter(title: group.task.title, progress: downloads.progress(group.parts))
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

  private var images: ImagesStore { session.images }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if let state = images.state {
            VStack(spacing: 0) {
              ForEach(ImageTask.allCases, id: \.self) { task in
                if task != ImageTask.allCases.first { Divider().overlay(Theme.border) }
                row(task, state)
              }
            }
            .card(radius: Theme.panelRadius)
            let shared = state.parts.filter { $0.tasks.count > 1 }.reduce(0) { $0 + $1.sizeBytes }
            if shared > 0 {
              Text("Both use the same \(Formats.bytes(shared)) of files.")
                .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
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
      }
      .background(Theme.surface)
      .navigationTitle("Picture models")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
  }

  private func row(_ task: ImageTask, _ state: ImagesState) -> some View {
    let model = state.model(task), parts = state.parts.filter { $0.tasks.contains(task) }
    let downloads = images.downloads, progress = downloads.progress(parts)
    return VStack(alignment: .leading, spacing: 12) {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 3) {
          Text(PlainText.oneLine(model.name)).font(.ui(.body, .medium))
          Text("\(task.title) · \(Formats.bytes(progress.total))").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        Spacer(minLength: 0)
        if model.isReady {
          StateBadge(text: model.isLoaded ? "In memory" : "Ready", tone: model.isLoaded ? .info : .success)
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
      if !model.isReady, progress.isActive || downloads.isPaused { Meter(value: progress.share) }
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
}
