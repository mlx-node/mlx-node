import PhotosUI
import PortatoKit
import SwiftUI

/// The box of the Images page, with one line above it when something is in the way.
struct ImageBar: View {
  let session: HostSession
  var problem: String?
  var onOpenModels: (() -> Void)?
  @State private var readProblem: String?

  var body: some View {
    VStack(spacing: 8) {
      if let text = problem ?? readProblem { ProblemLine(text: text).padding(.horizontal, 12) }
      ImageNotice(session: session)
      ImageBox(session: session, problem: $readProblem, onOpenModels: onOpenModels)
    }
    .padding(.horizontal, 12)
    .padding(.top, 8)
    .padding(.bottom, 12)
    .readableWidth()
    // The system does not draw its soft edge when the page grows by itself, for example at the end of a run.
    .background {
      LinearGradient(
        stops: [.init(color: Theme.background.opacity(0), location: 0), .init(color: Theme.background, location: 0.4)],
        startPoint: .top, endPoint: .bottom
      )
      .ignoresSafeArea()
    }
    .motion(Motion.smooth, value: problem ?? readProblem)
  }
}

/// Why no picture can start now and what helps, or what became of the last one.
private struct ImageNotice: View {
  let session: HostSession
  @State private var problem: String?
  @AppStorage(ImageLicenseMemory.key) private var seenLicenses = ""

  private var images: ImagesStore { session.images }

  var body: some View {
    let task = images.task
    Group {
      if let state = images.state, session.link.isOnline {
        let parts = state.parts(of: [task])[0].parts
        if let problem {
          row { ProblemLine(text: problem) } end: { close { self.problem = nil } }
        } else if !state.isEngineRunning {
          if session.state?.inference == .starting {
            row { words("The engine is starting.") } end: { Spinner() }
          } else {
            row { words("The engine is off.") } end: { AsyncButton("Start") { await start() }.noticeButton() }
          }
        } else if !state.model(task).isReady {
          download(task, state.model(task), images.downloads.progress(parts), parts)
        } else if let notice = images.notice {
          switch notice {
          case .refused(let message): row { ProblemLine(text: message) } end: { close(images.dismissNotice) }
          case .stopped(let step, let hasWords):
            row {
              words(
                (step > 0 ? "Stopped at step \(step)." : "Stopped.")
                  + (hasWords ? " Your words are in the box again." : ""))
            } end: {
              close(images.dismissNotice)
            }
          }
        } else if images.isLineFull, !images.isHolding, images.draft.hasText {
          row { words("The line is full. Wait until a picture is done, or remove one.") } end: {}
        }
        let showsDownload = problem == nil && state.isEngineRunning && !state.model(task).isReady
        let anyModelReady = state.create.isReady || state.edit.isReady
        let licenseModel =
          state.model(task).license != nil
          ? state.model(task)
          : state.create.isReady ? state.create : state.edit
        if !showsDownload, anyModelReady, let license = licenseModel.license,
          !ImageLicenseMemory.isSeen(license, in: seenLicenses)
        {
          row {
            words("\(PlainText.oneLine(licenseModel.name)) is for non-commercial research and evaluation only.")
          } end: {
            HStack(spacing: 8) {
              if let url = license.url {
                Link("License", destination: url)
                  .font(.ui(.footnote, .medium))
                  .foregroundStyle(Tone.warning.ink)
                  .frame(minHeight: 44)
                  .contentShape(.rect)
                  .accessibilityLabel("Read the \(license.title) on Hugging Face")
              }
              close { ImageLicenseMemory.markSeen(license, in: &seenLicenses) }
            }
          }
        }
      }
    }
    .motion(Motion.smooth, value: images.notice)
    .motion(Motion.smooth, value: images.state?.isEngineRunning)
    .motion(Motion.smooth, value: seenLicenses)
    .sensoryFeedback(.error, trigger: images.notice) { _, notice in
      if case .refused = notice { true } else { false }
    }
  }

  private func download(
    _ task: ImageTask, _ model: ImageModel, _ progress: ImageDownloads.Progress, _ parts: [ImagePart]
  ) -> some View {
    let downloads = images.downloads, percent = "\(Int(progress.share * 100))%"
    let license = model.license
    return row {
      if progress.isActive {
        words("Downloading \(PlainText.oneLine(model.name)), \(percent)")
      } else if downloads.isPaused {
        words("The download is paused at \(percent).")
      } else if let problem = downloads.problem {
        ProblemLine(text: problem)
      } else {
        words("\(task.needs) needs one more download, \(Formats.bytes(progress.total - progress.received)).")
      }
    } end: {
      HStack(spacing: 12) {
        if let license, let url = license.url {
          Link("\(license.tag) license", destination: url)
            .font(.ui(.footnote, .medium))
            .foregroundStyle(Tone.warning.ink)
            .frame(minHeight: 44)
            .contentShape(.rect)
            .accessibilityLabel("Read the \(license.title) on Hugging Face")
        }
        if progress.isActive {
          AsyncButton("Pause") { await downloads.pause(parts) }.noticeButton()
        } else {
          AsyncButton(downloads.isPaused ? "Resume" : "Download") { await downloads.start(progress.missing) }.noticeButton()
        }
      }
    }
  }

  private func start() async {
    do throws(RemoteError) { try await session.startEngine() } catch { problem = error.message }
  }

  private func words(_ text: String) -> some View { Text(text).fixedSize(horizontal: false, vertical: true) }

  private func close(_ action: @escaping () -> Void) -> some View {
    IconButton("Dismiss", icon: "xmark", action: action).foregroundStyle(Theme.secondary).padding(.trailing, -12)
  }

  private func row(@ViewBuilder _ text: () -> some View, @ViewBuilder end: () -> some View) -> some View {
    HStack(spacing: 12) {
      text().padding(.vertical, 12)
      Spacer(minLength: 0)
      end()
    }
    .font(.ui(.footnote))
    .padding(.horizontal, 14)
    .frame(minHeight: 44)
    .background(Theme.muted, in: .rect(cornerRadius: Theme.panelRadius, style: .continuous))
    .transition(.opacity)
  }
}

extension View {
  fileprivate func noticeButton() -> some View {
    font(.ui(.footnote, .medium)).foregroundStyle(Theme.foreground).buttonStyle(.row).frame(minHeight: 44)
      .contentShape(.rect)
  }
}

private struct ImageBox: View {
  let session: HostSession
  @Binding var problem: String?
  var onOpenModels: (() -> Void)?
  @State private var picked: [PhotosPickerItem] = []
  @State private var isPicking = false
  @State private var isImporting = false
  @State private var isAdjusting = false
  @State private var openModelsAfterAdjust = false
  @State private var stopping: String?
  @State private var sent = 0
  @AppStorage(ImageLicenseMemory.key) private var seenLicenses = ""
  @Environment(\.dynamicTypeSize) private var typeSize
  @FocusState private var isFocused: Bool

  private var images: ImagesStore { session.images }
  private var draft: ImageDraft { images.draft }
  private var showsStop: Bool { images.openJob != nil && draft.isEmpty }
  private var canSend: Bool {
    draft.hasText && !draft.isSending && draft.reads.isEmpty
      && (images.isHolding ? session.link.isOnline : session.canDraw(images.task))
  }

  private var prompt: String {
    if images.isHolding { return "You can write the next change now" }
    if images.openRecord != nil { return "Say what to change. This version stays." }
    return switch draft.pictures.count {
    case 0: "Describe a picture"
    case 1: "Say what to change"
    default: "Say how to combine them"
    }
  }

  var body: some View {
    @Bindable var draft = draft
    VStack(alignment: .leading, spacing: 8) {
      if !draft.pictures.isEmpty || !draft.reads.isEmpty { pictures }
      TextField("", text: $draft.text, prompt: Text(prompt).foregroundStyle(Theme.tertiary), axis: .vertical)
        .lineLimit(1...6)
        .focused($isFocused)
        .emptiesField(with: $draft.text, when: isFocused)
        .padding(.horizontal, 6)
        .padding(.top, 4)
        .accessibilityLabel(images.task == .create ? "Describe a picture" : "Say what to change")
      HStack(spacing: 6) {
        plus
        PillButton(text: shape, icon: typeSize.isAccessibilitySize ? nil : "aspectratio") { isAdjusting = true }
          .accessibilityLabel("Shape: \(shape)")
        PillButton(text: speed) { isAdjusting = true }.accessibilityLabel("Speed: \(speed)")
        if images.isPromptRewriterReady { rewritePill }
        Spacer(minLength: 0)
        sendButton
      }
    }
    .padding(10)
    .glassEffect(.regular, in: .rect(cornerRadius: 24, style: .continuous))
    .overlay {
      RoundedRectangle(cornerRadius: 24, style: .continuous)
        .strokeBorder(isFocused ? Theme.foreground : Theme.borderStrong, lineWidth: 1).allowsHitTesting(false)
    }
    .contentShape(.rect(cornerRadius: 24, style: .continuous))
    .keepsKeyboard()
    .motion(Motion.exit, value: isFocused)
    .motion(Motion.smooth, value: draft.pictures)
    .photosPicker(
      isPresented: $isPicking, selection: $picked,
      maxSelectionCount: max(1, ImageDraft.maxPictures - draft.pictures.count), matching: .images
    )
    .fileImporter(isPresented: $isImporting, allowedContentTypes: [.image], allowsMultipleSelection: true) { result in
      guard case .success(let urls) = result else { return problem = "The pictures could not be read." }
      add(urls.map { url in { await Self.read(url) } })
    }
    .sheet(
      isPresented: $isAdjusting,
      onDismiss: {
        if openModelsAfterAdjust {
          openModelsAfterAdjust = false
          onOpenModels?()
        }
      }
    ) {
      ImageOptions(session: session, onOpenModels: onOpenModels == nil ? nil : { openModelsAfterAdjust = true })
    }
    .onChange(of: picked) { _, items in
      guard !items.isEmpty else { return }
      picked = []
      add(items.map { item in { try? await item.loadTransferable(type: Data.self) } })
    }
    .onChange(of: draft.text) { problem = nil }
    .sensoryFeedback(.impact(weight: .light), trigger: sent)
    #if DEBUG
      .onAppear { if Demo.screen == "images-options" { isAdjusting = true } }
    #endif
  }

  private var shape: String {
    if images.choices.isAutoShape(images.task, promptRewriterReady: images.isPromptRewriterReady) { return "Auto" }
    if images.task == .edit {
      if case .fixed(let shape) = images.choices.editShape { return shape.id }
      return "Same"
    }
    return (images.choices.shape ?? .square).id
  }

  private var rewritePill: some View {
    let isOn = images.choices.rewritePrompt
    return Button {
      images.choices.rewritePrompt.toggle()
    } label: {
      Image(systemName: "sparkles")
        .font(.ui(.footnote, .medium))
        .foregroundStyle(isOn ? Tone.success.ink : Theme.secondary)
        .frame(width: 34, height: 34)
        .background(isOn ? Tone.success.fill : .clear, in: .circle)
        .overlay { if !isOn { Circle().strokeBorder(Theme.border, lineWidth: 1) } }
        .frame(minHeight: 44)
        .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityLabel("Rewrite prompt")
    .accessibilityValue(isOn ? "On" : "Off")
    .accessibilityHint("Toggles automatic prompt rewriting")
    .accessibilityAddTraits(isOn ? .isSelected : [])
    .motion(Motion.snappy, value: isOn)
    .sensoryFeedback(.selection, trigger: isOn)
  }

  private var speed: String {
    let name = images.choices.speed.name
    if typeSize.isAccessibilitySize { return name }
    return images.estimateMs.map { "\(name) · \(ImageWords.time(ms: $0))" } ?? name
  }

  // MARK: Pictures

  private var pictures: some View {
    ScrollView(.horizontal) {
      HStack(spacing: 8) {
        ForEach(draft.pictures) { picture in
          DraftThumbnail(session: session, picture: picture) { draft.pictures.removeAll { $0.id == picture.id } }
        }
        if !draft.reads.isEmpty { ProgressView().frame(width: 64, height: 64).accessibilityLabel("Reading pictures") }
      }
      .padding(.top, 6)
      .padding(.trailing, 6)
    }
    .scrollIndicators(.hidden)
  }

  private static func read(_ url: URL) async -> Data? {
    let isOpen = url.startAccessingSecurityScopedResource()
    defer { if isOpen { url.stopAccessingSecurityScopedResource() } }
    return await load(url)
  }

  @concurrent
  private nonisolated static func load(_ url: URL) async -> Data? { try? Data(contentsOf: url, options: .mappedIfSafe) }

  /// Reads one after the other, so that the order stays.
  private func add(_ sources: [() async -> Data?]) {
    let read = draft.startRead()
    problem = nil
    Task {
      for source in sources {
        guard !read.draft.isFull else {
          problem = "You can use \(ImageDraft.maxPictures) pictures at most."
          break
        }
        guard let data = await source() else {
          problem = "A picture could not be read."
          continue
        }
        do throws(PreparedImage.Problem) {
          let picture = try await PreparedImage.prepare(data)
          read.draft.pictures.append(.given(picture))
        } catch {
          problem = error.sentence("A picture")
        }
      }
      read.end()
    }
  }

  private var plus: some View {
    Menu {
      Button("Photos", systemImage: "photo.on.rectangle") { isPicking = true }
      Button("Files", systemImage: "doc") { isImporting = true }
    } label: {
      Image(systemName: "plus").font(.ui(.body, .medium)).frame(width: 34, height: 34)
        .overlay { Circle().strokeBorder(Theme.border, lineWidth: 1) }
        .contentShape(.circle)
    }
    .foregroundStyle(Theme.foreground)
    .frame(minWidth: 36, minHeight: 44)
    .disabled(draft.isSending || draft.isFull)
    .accessibilityLabel("Add a picture")
  }

  // MARK: Send

  private var sendButton: some View {
    let isStopping = stopping != nil && stopping == images.openJob?.id, isOn = showsStop || canSend
    return Button {
      if showsStop { stop() } else { submit() }
    } label: {
      ZStack {
        Circle().fill(isOn ? Theme.accentStrong : Theme.border)
        if draft.isSending || (showsStop && isStopping) {
          ProgressView().controlSize(.small).tint(isOn ? Theme.background : Theme.tertiary)
        } else {
          Image(systemName: showsStop ? "stop.fill" : "arrow.up")
            .font(showsStop ? .ui(.footnote) : .ui(.body, .medium))
            .foregroundStyle(isOn ? Theme.background : Theme.tertiary)
            .contentTransition(.symbolEffect(.replace))
        }
      }
      .frame(width: 36, height: 36)
      .frame(minWidth: 44, minHeight: 44)
      .contentShape(.circle)
      .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
      .motion(Motion.snappy, value: showsStop)
    }
    .buttonStyle(.plain)
    .disabled(showsStop ? isStopping || !session.link.isOnline : !canSend)
    .accessibilityLabel(showsStop ? "Stop" : "Make the picture")
  }

  private func submit() {
    guard canSend else { return }
    if let license = images.state?.model(images.task).license {
      ImageLicenseMemory.markSeen(license, in: &seenLicenses)
    }
    sent += 1
    isFocused = false
    Task { await images.send() }
  }

  private func stop() {
    guard let job = images.openJob else { return }
    stopping = job.id
    Task {
      await images.stop(job)
      // The run goes away with the next event. Without one the button works again.
      try? await Task.sleep(for: .seconds(4))
      if stopping == job.id { stopping = nil }
    }
  }
}

private struct DraftThumbnail: View {
  let session: HostSession
  let picture: DraftPicture
  let remove: () -> Void
  @State private var image: UIImage?

  var body: some View {
    ZStack {
      Theme.muted
      if case .saved(let id) = picture { PictureImage(session: session, id: id) }
      if let image { Image(uiImage: image).resizable().scaledToFill() }
    }
    .frame(width: 64, height: 64)
    .clipShape(.rect(cornerRadius: Theme.wellRadius, style: .continuous))
    .overlay(alignment: .topTrailing) {
      Button(action: remove) {
        Image(systemName: "xmark.circle.fill").font(.ui(.body))
          .symbolRenderingMode(.palette).foregroundStyle(Theme.background, Theme.foreground)
          .frame(width: 44, height: 44).contentShape(.rect)
      }
      .buttonStyle(.plain)
      .offset(x: 16, y: -16)
      .accessibilityLabel("Remove picture")
    }
    .task {
      guard case .given(let given) = picture else { return }
      image = await UIImage(data: given.jpeg)?.byPreparingThumbnail(ofSize: CGSize(width: 192, height: 192))
    }
  }
}
