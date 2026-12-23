import PhotosUI
import PortatoKit
import SwiftUI

enum SendKind { case start, queue, now }

/// The message box. It knows nothing of a conversation: the caller gives the state and takes the message.
struct Composer<Pills: View>: View {
  let session: HostSession
  let placeholder: String
  let mode: ChatMode
  @Bindable var draft: Draft
  let takesImages: Bool
  /// The plan mode that the next message has when the person does not change it.
  let isPlanning: Bool
  let isBusy: Bool
  var isStopping = false
  /// A card above waits for an answer first. Stop stays clear.
  var isDimmed = false
  /// Why a message cannot go now; nil when it can.
  let blocked: String?
  /// The app's own commands that work here, and the agent's.
  var appCommands: [Slash.AppCommand] = []
  var agentCommands: [AgentCommand]?
  var run: (Slash.AppCommand) -> Void = { _ in }
  let send: (SendKind) async -> Void
  let stop: () async -> Void
  @ViewBuilder let pills: Pills

  @State private var picked: [PhotosPickerItem] = []
  @State private var isPicking = false
  @State private var isImporting = false
  @State private var isBrowsing = false
  @State private var isWebOpen = false
  @State private var sent = 0
  @FocusState private var isFocused: Bool
  @Environment(Navigator.self) private var navigator

  private var plans: Bool { mode == .work && (draft.plan ?? isPlanning) }
  private var isReading: Bool { draft.reads > 0 }
  private var isSending: Bool { draft.isSending }
  private var showsStop: Bool { isBusy && draft.isEmpty }
  private var fileProblem: String? {
    if let failure = draft.uploads.compactMap(\.failure).first { return failure }
    if !takesImages, let blind = draft.attachments.first(where: \.needsSight) {
      if case .pdf = blind.body { return "This model cannot read PDF pages. Remove the PDF or pick another model." }
      return "This model cannot see images. Remove them or pick another model."
    }
    return Attachment.problem(draft.attachments, text: draft.text)
  }
  private var uploadNote: String? {
    switch draft.uploads.count(where: \.isRunning) {
    case 0: nil
    case 1: "You can send this when the upload is done."
    default: "You can send this when the uploads are done."
    }
  }

  var body: some View {
    VStack(spacing: 8) {
      if let typed {
        SlashList(typed: typed, app: appCommands, agent: agentCommands, mode: mode) { command in
          draft.text = ""
          if command == .plan { draft.plan = true } else { run(command) }
        } insert: { name in
          draft.text = "/\(name) "
          isFocused = true
        }
        .transition(.opacity)
      }
      box
    }
    .keepsKeyboard()
    .motion(Motion.smooth, value: typed == nil)
    .fileImporter(isPresented: $isImporting, allowedContentTypes: [.item], allowsMultipleSelection: true) { result in
      guard case .success(let urls) = result else { return draft.problem = "The files could not be read." }
      add(urls.map { url in { [takesImages] () throws(AttachRefusal) in try await Attachment.read(url, seesImages: takesImages) } })
    }
    .sheet(isPresented: $isBrowsing) {
      FolderBrowser(session: session, start: nil, isAttaching: true, choose: addFolder)
    }
    .sheet(isPresented: $isWebOpen) { WebSheet(session: session) }
    .covers(isPicking || isImporting || isBrowsing || isWebOpen)
    // A tap on a notification goes to its card.
    .onChange(of: navigator.opened) { _, opened in
      if opened != nil { (isPicking, isImporting, isBrowsing, isWebOpen) = (false, false, false, false) }
    }
  }

  /// Personal has no commands.
  private var typed: String? { mode == .personal ? nil : Slash.typed(draft.text) }

  private var prompt: String {
    !draft.attachments.isEmpty ? "Add a message for these files" : placeholder
  }

  private var box: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let text = draft.problem ?? fileProblem { ProblemLine(text: text).padding(.horizontal, 4) }
      if let text = draft.problem(in: mode) {
        ToWorkStrip(text: text, open: openInWork).disabled(isReading || isSending).transition(.opacity)
      }
      if !draft.attachments.isEmpty || isReading { files }
      if let uploadNote { NoteLine(text: uploadNote).padding(.horizontal, 6).transition(.opacity) }
      TextField("", text: $draft.text, prompt: Text(prompt).foregroundStyle(Theme.tertiary), axis: .vertical)
        .lineLimit(1...6)
        .focused($isFocused)
        .emptiesField(with: $draft.text, when: isFocused)
        .padding(.horizontal, 6)
        .padding(.top, 4)
        .accessibilityLabel("Message")
        .opacity(isDimmed ? 0.55 : 1)
      HStack(spacing: 6) {
        plus.opacity(isDimmed ? 0.55 : 1)
        ScrollView(.horizontal) {
          HStack(spacing: 6) {
            pills
            if plans {
              PillButton(text: "Plan", icon: "list.bullet.clipboard", tone: .violet, chevron: false) {
                draft.plan = false
              }
              .accessibilityLabel("Plan first")
              .accessibilityHint("Turns plan mode off")
            }
          }
        }
        .scrollIndicators(.hidden)
        .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
        .mask { EdgeFade() }
        .opacity(isDimmed ? 0.55 : 1)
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
    .motion(Motion.exit, value: isFocused)
    .motion(Motion.smooth, value: draft.attachments)
    .motion(Motion.smooth, value: uploadNote)
    .motion(Motion.snappy, value: plans)
    .motion(Motion.smooth, value: isDimmed)
    .photosPicker(
      isPresented: $isPicking, selection: $picked,
      maxSelectionCount: max(1, Attachment.maxPerMessage - draft.attachments.count), matching: photos,
      // Without this, Photos can make another version of a video first, which takes long.
      preferredItemEncoding: mode == .work ? .current : .automatic
    )
    .onChange(of: picked) { _, items in addPhotos(items) }
    .onChange(of: draft.text) { draft.problem = nil }
    .onChange(of: draft.focusAsks) { isFocused = true }
    .onChange(of: isDimmed) { _, isDimmed in if isDimmed, draft.isEmpty { isFocused = false } }
    .sensoryFeedback(.impact(weight: .light), trigger: sent)
  }

  // MARK: Files

  private var files: some View {
    ScrollView(.horizontal) {
      HStack(spacing: 8) {
        ForEach(draft.attachments) { item in
          if case .image(let image) = item.body {
            Thumbnail(image: image) { remove(item) }
          } else {
            AttachmentChip(attachment: item) { remove(item) }
          }
        }
        if isReading { ProgressView().frame(width: 64, height: 64).accessibilityLabel("Reading files") }
      }
      .padding(.top, 6)
      .padding(.trailing, 6)
    }
    .scrollIndicators(.hidden)
  }

  private func remove(_ item: Attachment) {
    draft.attachments.removeAll { $0.id == item.id }
    if let upload = item.upload { session.uploads.remove(upload) }
  }

  private func openInWork() {
    let work = navigator.newDraft(.work)
    work.takeOver(draft)
    session.uploads.start(work.attachments)
    navigator.go(to: .new, in: .work)
  }

  /// Reads one thing after the other, so that the order stays. Each says by itself why it was not added.
  private func add(_ sources: [() async throws(AttachRefusal) -> Attachment]) {
    guard !sources.isEmpty else { return }
    draft.reads += 1
    draft.problem = nil
    Task {
      var left = sources.count
      for source in sources {
        do throws(AttachRefusal) {
          let item = try await source()
          // Two reads can run at the same time, so only the count after the read is true.
          if draft.isFull { break }
          draft.attachments.append(item)
          if mode == .work { session.uploads.start([item]) }
        } catch {
          draft.problem = error.message
        }
        left -= 1
      }
      if left > 0 { draft.problem = "Up to 4 files or folders per message. \(left) not added." }
      draft.reads -= 1
    }
  }

  private var photos: PHPickerFilter {
    mode != .work ? .images : takesImages ? .any(of: [.images, .videos]) : .videos
  }

  private func addPhotos(_ items: [PhotosPickerItem]) {
    guard !items.isEmpty else { return }
    picked = []
    add(
      items.map { item in
        { () throws(AttachRefusal) in
          if item.isVideo { return Attachment(.upload(Upload(video: item.video))) }
          guard let data = try? await item.loadTransferable(type: Data.self) else {
            throw AttachRefusal(message: "A picture could not be read.")
          }
          do throws(PreparedImage.Problem) {
            return Attachment(.image(try await PreparedImage.prepare(data)))
          } catch {
            throw AttachRefusal(message: error.sentence("A picture"))
          }
        }
      })
  }

  private func addFolder(_ path: String) {
    let name = PlainText.oneLine(PlainText.lastPart(path))
    let isThere = draft.attachments.contains { if case .folder(_, path) = $0.body { true } else { false } }
    guard !isThere else { return draft.problem = "\(name) is already attached." }
    add([
      { [session] () throws(AttachRefusal) in
        do throws(RemoteError) {
          switch try await session.checkFolder(path) {
          case .ok(let path, let name): return Attachment(.folder(name: name, path: path))
          case .refused(let problem): throw RemoteError.refused(message: FolderCheck.sentence(problem, name), code: "", reason: nil, status: 0)
          }
        } catch {
          throw AttachRefusal(message: error.reason == nil ? error.message : "\(name) could not be checked. Try again.")
        }
      }
    ])
  }

  private var plus: some View {
    Menu {
      Button {
        isPicking = true
      } label: {
        Label("Photos", systemImage: "photo.on.rectangle")
        if draft.isFull {
          Text("Up to 4 per message")
        } else if !takesImages {
          Text(mode != .work ? "This model cannot see images" : "Videos only. This model cannot see images.")
        }
      }
      .disabled(draft.isFull || (mode != .work && !takesImages))
      Button {
        isImporting = true
      } label: {
        Label("Files", systemImage: "doc")
        if draft.isFull {
          Text("Up to 4 per message")
        } else if !takesImages {
          Text(mode != .work ? "Text files only" : "This model cannot see images or PDF pages")
        }
      }
      .disabled(draft.isFull)
      if mode == .work {
        Button {
          isBrowsing = true
        } label: {
          Label("Folder on \(session.host.name)", systemImage: "folder")
          if draft.isFull { Text("Up to 4 per message") }
        }
        .disabled(draft.isFull || !session.link.isOnline)
      }
      Divider()
      if mode == .work {
        Toggle(isOn: Binding(get: { plans }, set: { draft.plan = $0 })) {
          Label("Plan first", systemImage: "list.bullet.clipboard")
          Text("The agent writes a plan and waits for your OK. It changes no files.")
        }
      }
      if session.link.isOnline {
        HostToolsMenu(session: session, mode: mode, openWeb: { isWebOpen = true }) { draft.problem = $0 }
      }
      if mode != .personal {
        Button {
          draft.text = "/"
          isFocused = true
        } label: {
          Label("Commands", systemImage: "slash.circle")
          Text("Type / in the message box")
        }
        .disabled(draft.hasText)
      }
    } label: {
      Image(systemName: "plus").font(.ui(.body, .medium)).frame(width: 34, height: 34)
        .overlay { Circle().strokeBorder(Theme.border, lineWidth: 1) }
        .contentShape(.circle)
    }
    .foregroundStyle(Theme.foreground)
    .frame(minWidth: 36, minHeight: 44)
    // A file that is read now would land in the next message.
    .disabled(isSending)
    .accessibilityLabel("Add")
  }

  // MARK: Send

  @ViewBuilder private var sendButton: some View {
    if isBusy, !draft.isEmpty, mode == .work {
      Menu {
        Button("Send now into the answer", systemImage: "arrow.turn.down.right") { submit(.now) }
          .disabled(!draft.attachments.isEmpty || draft.text.hasPrefix("/"))
        Button("Queue", systemImage: "clock") { submit(.queue) }
      } label: {
        sendLabel
      } primaryAction: {
        submit(.queue)
      }
      .disabled(!canSend)
      .accessibilityLabel("Queue message")
      .accessibilityHint("Runs when this answer ends. Hold for more.")
    } else {
      Button {
        if showsStop { press(stop) } else { submit(isBusy ? .queue : .start) }
      } label: {
        sendLabel
      }
      .buttonStyle(.plain)
      .disabled(showsStop ? isStopping || isSending : !canSend)
      .accessibilityLabel(showsStop ? "Stop" : isBusy ? "Queue message" : "Send")
    }
  }

  private var canSend: Bool {
    draft.hasText && blocked == nil && fileProblem == nil && !isSending && !isReading
      && draft.uploads.allSatisfy(\.isDone)
  }

  private var sendLabel: some View {
    let isOn = showsStop || canSend
    return ZStack {
      Circle().fill(isOn ? Theme.accentStrong : Theme.border)
      if isSending || (showsStop && isStopping) {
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

  private func submit(_ kind: SendKind) {
    guard canSend else { return }
    sent += 1
    press { await send(kind) }
  }

  private func press(_ action: @escaping () async -> Void) {
    guard !isSending else { return }
    let draft = draft
    draft.isSending = true
    Task {
      await action()
      draft.isSending = false
    }
  }
}

/// The pills fade out where they leave the box.
private struct EdgeFade: View {
  var body: some View {
    HStack(spacing: 0) {
      Color.black
      LinearGradient(colors: [.black, .clear], startPoint: .leading, endPoint: .trailing).frame(width: 14)
    }
  }
}

private struct Thumbnail: View {
  let image: PreparedImage
  let remove: () -> Void
  @State private var picture: UIImage?

  var body: some View {
    ZStack {
      Theme.muted
      if let picture { Image(uiImage: picture).resizable().scaledToFill() }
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
      picture = await UIImage(data: image.jpeg)?.byPreparingThumbnail(ofSize: CGSize(width: 192, height: 192))
    }
  }
}

struct PillButton: View {
  let text: String
  var icon: String?
  var tone = Tone.neutral
  var chevron = true
  let action: () -> Void

  var body: some View {
    Button(action: action) {
      HStack(spacing: 4) {
        if let icon { Image(systemName: icon).font(.ui(.caption)) }
        Text(text).lineLimit(1)
        if chevron { Image(systemName: "chevron.down").font(.ui(.caption2)).foregroundStyle(Theme.tertiary) }
      }
      .font(.ui(.footnote, .medium))
      .foregroundStyle(tone == .neutral ? Theme.foreground : tone.ink)
      .padding(.horizontal, 11)
      .frame(minHeight: 34)
      .background(tone == .neutral ? AnyShapeStyle(.clear) : AnyShapeStyle(tone.fill), in: .capsule)
      .overlay { if tone == .neutral { Capsule().strokeBorder(Theme.border, lineWidth: 1) } }
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
  }
}

/// The permission mode as a mark alone, so that the model's name has room. The sheet says the rest.
struct ModePill: View {
  let mode: PermissionMode
  let action: () -> Void

  var body: some View {
    Button(action: action) {
      Image(systemName: mode.icon).font(.ui(.footnote, .medium))
        .foregroundStyle(mode.tone == .neutral ? Theme.foreground : mode.tone.ink)
        .frame(width: 34, height: 34)
        .background(mode.tone == .neutral ? .clear : mode.tone.fill, in: .circle)
        .overlay { if mode.tone == .neutral { Circle().strokeBorder(Theme.border, lineWidth: 1) } }
        .contentTransition(.symbolEffect(.replace))
        .frame(minHeight: 44)
        .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityLabel("Permission mode: \(mode.name)")
  }
}

/// The model's mark, its name and the thinking level. It opens the model sheet.
struct ModelPill: View {
  let name: String
  let modelId: String?
  let level: ThinkingLevel?
  let action: () -> Void

  var body: some View {
    Button(action: action) {
      HStack(spacing: 6) {
        if let modelId { ModelMark(modelId, side: 15) }
        Text(name).lineLimit(1)
        if let level { Text(level.name).font(.ui(.caption)).foregroundStyle(Theme.secondary) }
        Image(systemName: "chevron.down").font(.ui(.caption2)).foregroundStyle(Theme.tertiary)
      }
      .font(.ui(.footnote, .medium))
      .foregroundStyle(Theme.foreground)
      .padding(.horizontal, 11)
      .frame(minHeight: 34)
      .overlay { Capsule().strokeBorder(Theme.border, lineWidth: 1) }
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityLabel("Model: \(name)")
    .accessibilityValue(level.map { "Thinking: \($0.name)" } ?? "")
  }
}
