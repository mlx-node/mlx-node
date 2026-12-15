import PhotosUI
import PortatoKit
import SwiftUI

enum SendKind { case start, queue, now }

/// The message box. It knows nothing of a conversation: the caller gives the state and takes the message.
struct Composer<Pills: View>: View {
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
  let send: (SendKind) async -> Void
  let stop: () async -> Void
  @ViewBuilder let pills: Pills

  @State private var picked: [PhotosPickerItem] = []
  @State private var isPicking = false
  @State private var isReading = false
  @State private var isSending = false
  @State private var problem: String?
  @State private var sent = 0
  @FocusState private var isFocused: Bool

  private var plans: Bool { mode == .work && (draft.plan ?? isPlanning) }
  private var showsStop: Bool { isBusy && draft.isEmpty }
  private var imageProblem: String? {
    !draft.images.isEmpty && !takesImages
      ? "This model cannot see images. Remove them or pick another model." : nil
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let text = problem ?? imageProblem { ProblemLine(text: text).padding(.horizontal, 4) }
      if !draft.images.isEmpty { thumbnails }
      TextField("", text: $draft.text, prompt: Text(placeholder).foregroundStyle(Theme.tertiary), axis: .vertical)
        .lineLimit(1...6)
        .focused($isFocused)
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
    .motion(Motion.smooth, value: draft.images)
    .motion(Motion.snappy, value: plans)
    .motion(Motion.smooth, value: isDimmed)
    .photosPicker(
      isPresented: $isPicking, selection: $picked,
      maxSelectionCount: max(1, PreparedImage.maxPerMessage - draft.images.count), matching: .images
    )
    .onChange(of: picked) { _, items in read(items) }
    .onChange(of: draft.text) { problem = nil }
    .onChange(of: isDimmed) { _, isDimmed in if isDimmed, draft.isEmpty { isFocused = false } }
    .sensoryFeedback(.impact(weight: .light), trigger: sent)
  }

  // MARK: Pictures

  private var thumbnails: some View {
    ScrollView(.horizontal) {
      HStack(spacing: 8) {
        ForEach(draft.images) { image in
          Thumbnail(image: image) { draft.images.removeAll { $0.id == image.id } }
        }
        if isReading { ProgressView().frame(width: 64, height: 64) }
      }
      .padding(.top, 6)
      .padding(.trailing, 6)
    }
    .scrollIndicators(.hidden)
  }

  private func read(_ items: [PhotosPickerItem]) {
    guard !items.isEmpty else { return }
    picked = []
    isReading = true
    problem = nil
    Task {
      for item in items where draft.images.count < PreparedImage.maxPerMessage {
        do throws(PreparedImage.Problem) {
          guard let data = try? await item.loadTransferable(type: Data.self) else { throw .unreadable }
          draft.images.append(try await PreparedImage.prepare(data))
        } catch {
          switch error {
          case .unreadable: problem = "A picture could not be read."
          case .tooSmall: problem = "A picture is too small for the model to see."
          case .tooLarge: problem = "A picture could not be made small enough to attach."
          }
        }
      }
      isReading = false
    }
  }

  private var plus: some View {
    Menu {
      Button {
        isPicking = true
      } label: {
        Label("Photos", systemImage: "photo.on.rectangle")
        if !takesImages {
          Text("This model cannot see images")
        } else if draft.images.count >= PreparedImage.maxPerMessage {
          Text("Up to 4 pictures per message")
        }
      }
      .disabled(!takesImages || draft.images.count >= PreparedImage.maxPerMessage)
      if mode == .work {
        Toggle(isOn: Binding(get: { plans }, set: { draft.plan = $0 })) {
          Label("Plan first", systemImage: "list.bullet.clipboard")
          Text("The agent writes a plan and waits for your OK. It changes no files.")
        }
      }
    } label: {
      Image(systemName: "plus").font(.ui(.body, .medium)).frame(width: 34, height: 34)
        .overlay { Circle().strokeBorder(Theme.border, lineWidth: 1) }
        .contentShape(.circle)
    }
    .foregroundStyle(Theme.foreground)
    .frame(minWidth: 36, minHeight: 44)
    .accessibilityLabel("Add")
  }

  // MARK: Send

  @ViewBuilder private var sendButton: some View {
    if isBusy, !draft.isEmpty, mode == .work {
      Menu {
        Button("Send now into the answer", systemImage: "arrow.turn.down.right") { submit(.now) }
          .disabled(!draft.images.isEmpty)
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

  private var canSend: Bool { !draft.isEmpty && blocked == nil && imageProblem == nil && !isSending && !isReading }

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
    isSending = true
    Task {
      await action()
      isSending = false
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
