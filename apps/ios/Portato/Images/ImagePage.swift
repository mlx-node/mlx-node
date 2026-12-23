import PortatoKit
import SwiftUI

/// One picture with its versions, or the run that draws it. The box below changes it.
struct ImagePage: View {
  let session: HostSession
  @Environment(\.isDemo) private var isDemo
  /// The run of the page. It stays over its finished picture until that is loaded.
  @State private var run: ImageJob?
  @State private var isComparing = false
  @State private var isZoomed = false
  @State private var room = 600.0
  @State private var deleting: PictureTarget?
  @State private var isModelsOpen = false
  @State private var export = PictureExport()
  @State private var finishes = 0
  @Namespace private var space

  private var images: ImagesStore { session.images }
  private var record: ImageRecord? { images.openRecord }
  private var failure: ImageFailure? { images.openFailure }

  private var ratio: Double {
    let choices = images.choices, base = images.openBase
    // Before the host tells of the run, the choices give its shape.
    let asked =
      base == nil
      ? choices.size(.create, promptRewriterReady: images.isPromptRewriterReady)
      : choices.size(.edit, promptRewriterReady: images.isPromptRewriterReady) ?? base?.size
    let size = record?.size ?? images.openJob?.size ?? failure?.job.size ?? asked
    return min(3, max(0.34, (size ?? ImageSize(1, 1)).ratio))
  }

  /// The picture that the open one was made from.
  private var before: ImageRecord? { images.state?.image(record?.parentId) }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        stage.frame(maxWidth: .infinity)
        PictureVersions(session: session)
        HeldChanges(images: images)
        if let record {
          if record.kind != .given { actions(record) }
          PictureFacts(record: record)
          if isDemo, record.kind != .given {
            Text("A sample. The demo does not read your words.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
        } else if let job = images.openJob ?? failure?.job {
          VStack(alignment: .leading, spacing: 12) {
            Text(PlainText.visible(job.prompt)).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
              .frame(maxWidth: .infinity, alignment: .leading)
            JobFacts(job: job)
          }
        }
      }
      .padding(.horizontal, 16)
      .padding(.vertical, 12)
      .readableWidth()
    }
    .onGeometryChange(for: Double.self) { $0.size.height } action: { room = $0 }
    .scrollDismissesKeyboard(.interactively)
    .background(Theme.background)
    .safeAreaBar(edge: .bottom, spacing: 0) {
      ImageBar(session: session, problem: export.problem) { isModelsOpen = true }
    }
    .linkBanner(session)
    .navigationTitle("")
    .navigationBarTitleDisplayMode(.inline)
    .toolbar { if let record { toolbar(record) } }
    .modifier(DeletePictures(session: session, target: $deleting))
    .sheet(isPresented: $isModelsOpen) { ImageModelsSheet(session: session) }
    .sheet(item: $export.shared) { ShareSheet(file: $0.url).presentationDetents([.medium, .large]) }
    .fullScreenCover(isPresented: $isZoomed) {
      if let record {
        PictureZoom(session: session, id: record.id).navigationTransition(.zoom(sourceID: record.id, in: space))
      }
    }
    // The page of the gallery below does not read the host while this one covers it.
    .task { await images.watch() }
    .motion(Motion.smooth, value: room)
    .motion(Motion.smooth, value: images.held)
    .motion(Motion.smooth, value: images.openId)
    .onChange(of: images.openJob, initial: true) { _, job in
      if let job {
        run = job
      } else if let run, record?.id == run.id {
        finishes += 1
      } else {
        run = nil
      }
    }
    .onChange(of: images.openId) { (isComparing, export.problem) = (false, nil) }
    .sensoryFeedback(.success, trigger: finishes)
    .sensoryFeedback(.success, trigger: export.saves)
    .sensoryFeedback(.error, trigger: failure?.id) { $1 != nil }
  }

  // MARK: The picture

  private var stage: some View {
    ZStack {
      if let failure {
        FailedStage(images: images, failure: failure).transition(.opacity)
      } else if let record {
        if isComparing, let before {
          PictureCompare(session: session, before: before.id, after: record.id).transition(.opacity)
        } else {
          PictureImage(session: session, id: record.id, isFull: session.link == .online(.direct)) {
            withAnimation(.easeOut(duration: 0.56)) { run = nil }
          }
          .onTapGesture { isZoomed = true }
          .accessibilityElement()
          .accessibilityLabel(ImageWords.title(record.prompt))
          .accessibilityAddTraits([.isImage, .isButton])
          .accessibilityHint("Opens it on the whole screen")
        }
      }
      if failure == nil, let job = drawing {
        DrawingView(session: session, job: job.run, baseId: job.run?.parentId ?? images.openBase?.id)
          .overlay(alignment: .bottomLeading) {
            if record == nil { RunPill(images: images, job: images.openJob).padding(10).transition(.opacity) }
          }
          .allowsHitTesting(false)
          // Over the picture that it changes it is there at once. Two layers that fade together would show the page.
          .transition(.asymmetric(insertion: images.openBase == nil ? .opacity : .identity, removal: .opacity))
          .id(job.run?.id ?? images.openId)
      }
    }
    .aspectRatio(failure == nil ? ratio : max(1, ratio), contentMode: .fit)
    .clipShape(.rect(cornerRadius: Theme.cardRadius, style: .continuous))
    .matchedTransitionSource(id: record?.id ?? "", in: space) {
      $0.clipShape(.rect(cornerRadius: Theme.cardRadius, style: .continuous))
    }
    .frame(maxHeight: max(180, room * 0.66))
  }

  private struct Drawing { var run: ImageJob? }

  private var drawing: Drawing? {
    if let job = images.openJob { return Drawing(run: job) }
    if let record { return run?.id == record.id ? Drawing(run: run) : nil }
    return Drawing(run: nil)
  }

  // MARK: Actions

  private func actions(_ record: ImageRecord) -> some View {
    HStack(spacing: 8) {
      AsyncButton(action: { await images.vary(record) }) {
        pill("Vary", "shuffle", isOn: false)
      }
      .disabled(!session.canDraw(record.sourceIds.isEmpty ? .create : .edit))
      .accessibilityHint("Draws the same words again in another way")
      if before != nil {
        Button {
          isComparing.toggle()
          run = nil
        } label: {
          pill("Compare", "square.split.2x1", isOn: isComparing)
        }
        .accessibilityAddTraits(isComparing ? .isSelected : [])
      }
      Spacer(minLength: 0)
    }
    .buttonStyle(.row)
    .motion(Motion.smooth, value: isComparing)
    .sensoryFeedback(.selection, trigger: isComparing)
  }

  private func pill(_ text: String, _ icon: String, isOn: Bool) -> some View {
    HStack(spacing: 6) {
      Image(systemName: icon).font(.ui(.footnote))
      Text(text)
    }
    .font(.ui(.subheadline, .medium))
    .foregroundStyle(isOn ? Theme.background : Theme.foreground)
    .padding(.horizontal, 14)
    .frame(minHeight: 38)
    .background(isOn ? Theme.foreground : .clear, in: .capsule)
    .overlay { if !isOn { Capsule().strokeBorder(Theme.border, lineWidth: 1) } }
    .frame(minHeight: 44)
    .contentShape(.rect)
  }

  @ToolbarContentBuilder private func toolbar(_ record: ImageRecord) -> some ToolbarContent {
    ToolbarItem(placement: .topBarTrailing) {
      Button {
        export.share(record, from: images)
      } label: {
        if export.isReading { ProgressView().controlSize(.small) } else { Image(systemName: "square.and.arrow.up") }
      }
      .disabled(export.isReading)
      .accessibilityLabel("Share")
    }
    ToolbarSpacer(.fixed, placement: .topBarTrailing)
    ToolbarItem(placement: .topBarTrailing) {
      let versions = images.state?.versions(record.familyId) ?? []
      Menu {
        Button("Save to Photos", systemImage: "square.and.arrow.down") { export.save(record, from: images) }
        Button("Copy", systemImage: "square.on.square") { export.copy(record, from: images) }
        Divider()
        if versions.count > 1 {
          Button("Delete this version", systemImage: "trash", role: .destructive) { deleting = .version(record) }
          Button("Delete all \(versions.count) versions", systemImage: "trash", role: .destructive) {
            deleting = .family(ImageFamily(id: record.familyId, versions: versions))
          }
        } else {
          Button("Delete", systemImage: "trash", role: .destructive) {
            deleting = .family(ImageFamily(id: record.familyId, versions: [record]))
          }
        }
      } label: {
        Image(systemName: export.isDone ? "checkmark" : "ellipsis").contentTransition(.symbolEffect(.replace))
      }
      .disabled(export.isReading)
      .accessibilityLabel("More")
    }
  }
}

extension HostSession {
  /// The host can take a run for `task` now.
  func canDraw(_ task: ImageTask) -> Bool {
    guard link.isOnline, let state = images.state else { return false }
    return state.isEngineRunning && state.model(task).isReady && !images.isLineFull
  }
}

private struct FailedStage: View {
  let images: ImagesStore
  let failure: ImageFailure

  var body: some View {
    let words = ImageWords.failure(failure)
    VStack(spacing: 14) {
      IconTile(systemImage: "exclamationmark.triangle", tone: .danger)
      VStack(spacing: 4) {
        Text(words.title).font(.ui(.body, .medium))
        Text(words.note).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      .multilineTextAlignment(.center)
      HStack(spacing: 8) {
        AsyncButton("Try again") { await images.retry(failure) }.buttonStyle(.portato(wide: false))
        AsyncButton("Dismiss") { await images.dismiss(failure) }.buttonStyle(.portato(.secondary, wide: false))
      }
    }
    .padding(20)
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .background(Theme.muted)
  }
}

/// The versions of the open picture, oldest first, and the one that is drawn.
private struct PictureVersions: View {
  let session: HostSession
  @ScaledMetric private var side: CGFloat = 56

  private var images: ImagesStore { session.images }

  var body: some View {
    let versions = images.openFamilyId.flatMap { images.state?.versions($0) } ?? [], jobs = images.familyJobs
    if versions.count + jobs.count > 1 {
      ScrollViewReader { reader in
        ScrollView(.horizontal) {
          HStack(spacing: 8) {
            ForEach(Array(versions.enumerated()), id: \.element.id) { index, version in
              item(version.id, "Version \(index + 1) of \(versions.count)") {
                PictureImage(session: session, id: version.id)
              }
            }
            ForEach(jobs) { job in
              item(job.id, ImageWords.status(job)) {
                ZStack {
                  Theme.muted
                  if job.status == .waiting {
                    Image(systemName: "clock").foregroundStyle(Theme.secondary)
                  } else {
                    Spinner()
                  }
                }
              }
            }
          }
          .padding(3)
        }
        .scrollIndicators(.hidden)
        .scrollClipDisabled()
        .onChange(of: images.openId, initial: true) { _, id in reader.scrollTo(id) }
      }
      .sensoryFeedback(.selection, trigger: images.openId)
      .accessibilityElement(children: .contain)
      .accessibilityLabel("Versions")
    }
  }

  private func item(_ id: String, _ name: String, @ViewBuilder _ picture: () -> some View) -> some View {
    let isPicked = images.openId == id
    return Button {
      images.open(id)
    } label: {
      picture().frame(width: side, height: side)
        .clipShape(.rect(cornerRadius: 12, style: .continuous))
        .overlay {
          RoundedRectangle(cornerRadius: 15, style: .continuous)
            .strokeBorder(isPicked ? Theme.foreground : .clear, lineWidth: 2).padding(-3)
        }
    }
    .buttonStyle(.row)
    .accessibilityLabel(name)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
    .id(id)
  }
}

/// The changes that wait for the picture that is drawn.
private struct HeldChanges: View {
  let images: ImagesStore

  var body: some View {
    let held = images.held.filter { $0.jobId == images.openId }
    if !held.isEmpty {
      VStack(alignment: .leading, spacing: 0) {
        ForEach(held) { change in
          if change.id != held.first?.id { Divider().overlay(Theme.border) }
          HStack(spacing: 10) {
            Text("Next").font(.ui(.caption, .medium)).foregroundStyle(Theme.tertiary)
            Text(PlainText.oneLine(change.text)).font(.ui(.subheadline)).lineLimit(2)
            Spacer(minLength: 0)
            if change.isStarting {
              Spinner().frame(width: 44, height: 44)
            } else {
              IconButton("Remove this change", icon: "xmark") { images.dropHeld(change) }
                .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            }
          }
          .padding(.leading, 14)
        }
      }
      .card(radius: Theme.panelRadius)
      .transition(.opacity)
    }
  }
}

private struct RewrittenPromptCard: View {
  let id: String
  let text: String
  @State private var isOpen = false
  @State private var copies = 0
  @State private var isCopied = false

  var body: some View {
    DisclosureGroup("Rewritten prompt", isExpanded: $isOpen) {
      VStack(alignment: .leading, spacing: 8) {
        ScrollView {
          Text(PlainText.visible(text))
            .font(.ui(.footnote))
            .foregroundStyle(Theme.secondary)
            .textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .scrollBounceBehavior(.basedOnSize)
        .frame(maxHeight: 260)
        HStack {
          Spacer(minLength: 0)
          Button {
            UIPasteboard.general.string = text
            copies += 1
            isCopied = true
          } label: {
            HStack(spacing: 5) {
              Image(systemName: isCopied ? "checkmark" : "square.on.square")
                .contentTransition(.symbolEffect(.replace))
              Text(isCopied ? "Copied" : "Copy")
            }
            .font(.ui(.caption, .medium))
            .foregroundStyle(isCopied ? Theme.success : Theme.secondary)
            .padding(.horizontal, 10)
            .frame(minHeight: 32)
            .background(Theme.muted, in: .capsule)
            .contentShape(.capsule)
          }
          .buttonStyle(.row)
          .motion(Motion.snappy, value: isCopied)
          .sensoryFeedback(.selection, trigger: copies)
          .accessibilityLabel(isCopied ? "Copied rewritten prompt" : "Copy rewritten prompt")
        }
      }
      .padding(.top, 6)
    }
    .font(.ui(.footnote, .medium))
    .foregroundStyle(Theme.secondary)
    .tint(Theme.secondary)
    .padding(.horizontal, 12)
    .padding(.vertical, 10)
    .card(radius: Theme.controlRadius)
    .onChange(of: id) {
      isOpen = false
      isCopied = false
    }
    .task(id: copies) {
      guard copies > 0 else { return }
      try? await Task.sleep(for: .seconds(1.6))
      if !Task.isCancelled { isCopied = false }
    }
  }
}

private struct JobFacts: View {
  let job: ImageJob

  private var rewrittenPrompt: String? {
    guard let text = job.rewrittenPrompt else { return nil }
    return text.allSatisfy(\.isWhitespace) ? nil : text
  }

  private var sizeLabel: String? {
    if (job.status == .rewriting || job.status == .waiting) && job.autoSize { return "Auto" }
    guard job.size.width > 0 && job.size.height > 0 else { return nil }
    return ImageWords.size(job.size)
  }

  private var rows: [(String, String)] {
    var rows: [(String, String)] = []
    if let sizeLabel { rows.append(("Size", sizeLabel)) }
    if job.totalSteps > 0 { rows.append(("Steps", "\(job.totalSteps) · \(job.speed.name)")) }
    return rows
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      if let rewritten = rewrittenPrompt {
        RewrittenPromptCard(id: job.id, text: rewritten)
      }
      VStack(spacing: 0) {
        ForEach(rows, id: \.0) { name, value in
          HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(name).foregroundStyle(Theme.secondary)
            Spacer(minLength: 0)
            Text(value).monospacedDigit().multilineTextAlignment(.trailing)
          }
          .font(.ui(.footnote))
          .padding(.vertical, 9)
          .accessibilityElement(children: .combine)
          if name != rows.last?.0 { Divider().overlay(Theme.borderSubtle) }
        }
      }
    }
  }
}

private struct PictureFacts: View {
  let record: ImageRecord

  private var label: String {
    switch record.kind {
    case .create: "Your words"
    case .edit: "Your change"
    case .variation: "Variation"
    case .given: "Your picture"
    }
  }

  private var rewrittenPrompt: String? {
    guard let text = record.rewrittenPrompt else { return nil }
    return text.allSatisfy(\.isWhitespace) ? nil : text
  }

  private var rows: [(String, String)] {
    var rows = [("Size", ImageWords.size(record.size))]
    if let time = record.elapsedMs { rows.append(("Time", ImageWords.time(ms: time))) }
    if let steps = record.steps, let speed = record.speed { rows.append(("Steps", "\(steps) · \(speed.name)")) }
    if let seed = record.seed { rows.append(("Seed", String(seed))) }
    if let model = record.model { rows.append(("Model", PlainText.oneLine(PlainText.lastPart(model)))) }
    return rows
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 16) {
      VStack(alignment: .leading, spacing: 4) {
        GroupLabel(title: label)
        Text(record.prompt.isEmpty ? "This is a picture that you gave." : PlainText.visible(record.prompt))
          .font(.ui(.subheadline)).textSelection(.enabled)
      }
      if let rewritten = rewrittenPrompt {
        RewrittenPromptCard(id: record.id, text: rewritten)
      }
      if record.kind != .given {
        let license = record.license
        VStack(spacing: 0) {
          ForEach(rows, id: \.0) { name, value in
            HStack(alignment: .firstTextBaseline, spacing: 12) {
              Text(name).foregroundStyle(Theme.secondary)
              Spacer(minLength: 0)
              Text(value).monospacedDigit().multilineTextAlignment(.trailing).textSelection(.enabled)
            }
            .font(.ui(.footnote))
            .padding(.vertical, 9)
            .accessibilityElement(children: .combine)
            if name != rows.last?.0 || license?.url != nil { Divider().overlay(Theme.borderSubtle) }
          }
          if let license, let url = license.url {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
              Text("License").foregroundStyle(Theme.secondary)
              Spacer(minLength: 0)
              Link(destination: url) {
                HStack(spacing: 4) {
                  Text(license.tag)
                  Image(systemName: "arrow.up.right").font(.ui(.caption))
                }
                .foregroundStyle(Tone.warning.ink)
              }
              .accessibilityLabel("Read the \(license.title) on Hugging Face")
            }
            .font(.ui(.footnote))
            .padding(.vertical, 9)
          }
        }
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}

/// The picture before the change on the left of a line, and after it on the right.
private struct PictureCompare: View {
  let session: HostSession
  let before: String
  let after: String
  @State private var at = 0.5

  var body: some View {
    GeometryReader { proxy in
      let width = proxy.size.width, x = width * at
      ZStack(alignment: .topLeading) {
        PictureImage(session: session, id: after)
        PictureImage(session: session, id: before)
          .mask(alignment: .leading) { Rectangle().frame(width: x) }
        Rectangle().fill(.white).frame(width: 2).frame(maxHeight: .infinity).offset(x: x - 1)
        Circle().fill(.white).frame(width: 32, height: 32)
          .overlay {
            Image(systemName: "chevron.left.chevron.right").font(.ui(.caption2, .medium)).foregroundStyle(.black)
          }
          .position(x: x, y: proxy.size.height / 2)
        HStack {
          word("Before").opacity(at > 0.22 ? 1 : 0)
          Spacer()
          word("After").opacity(at < 0.8 ? 1 : 0)
        }
        .padding(10)
        .motion(Motion.exit, value: at > 0.22)
        .motion(Motion.exit, value: at < 0.8)
      }
      .contentShape(.rect)
      .gesture(
        DragGesture(minimumDistance: 0).onChanged { at = min(1, max(0, $0.location.x / max(1, width))) })
    }
    .accessibilityElement()
    .accessibilityLabel("Line between before and after")
    .accessibilityValue(at.formatted(.percent.precision(.fractionLength(0))))
    .accessibilityAdjustableAction { at = min(1, max(0, at + ($0 == .increment ? 0.1 : -0.1))) }
  }

  private func word(_ text: String) -> some View {
    Text(text).font(.ui(.caption, .medium)).padding(.horizontal, 9).frame(minHeight: 26)
      .background(Theme.surface.opacity(0.94), in: .capsule)
  }
}
