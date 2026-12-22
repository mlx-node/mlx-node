import PortatoKit
import SwiftUI

/// The shape, the size, the speed and the rest of the next picture. They stay for the ones after it.
struct ImageOptions: View {
  let session: HostSession
  var onOpenModels: (() -> Void)?
  @Environment(\.dismiss) private var dismiss

  private var images: ImagesStore { session.images }
  private var isEdit: Bool { images.task == .edit }

  var body: some View {
    @Bindable var images = images
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 24) {
          group("Shape") {
            let canAuto = images.isRewritingPrompt
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: 4), spacing: 8) {
              if isEdit {
                cell(
                  "Same", ratio: nil,
                  isPicked: images.choices.editShape == .same || (!canAuto && images.choices.editShape == .auto)
                ) {
                  images.choices.editShape = .same
                }
              }
              if canAuto {
                cell(
                  "Auto", ratio: nil, icon: "sparkles", accessibility: "Automatic shape chosen by prompt rewriter",
                  isPicked: isEdit ? images.choices.editShape == .auto : images.choices.shape == nil
                ) {
                  if isEdit { images.choices.editShape = .auto } else { images.choices.shape = nil }
                }
              }
              ForEach(ImageShape.all) { shape in
                let picked: Bool =
                  isEdit
                  ? images.choices.editShape == .fixed(shape)
                  : (images.choices.shape == shape || (!canAuto && images.choices.shape == nil && shape == .square))
                cell(shape.id, ratio: shape.ratio.ratio, isPicked: picked) {
                  if isEdit { images.choices.editShape = .fixed(shape) } else { images.choices.shape = shape }
                }
              }
            }
          }
          let isAuto = images.choices.isAutoShape(images.task, promptRewriterReady: images.isPromptRewriterReady)
          let size = images.choices.size(images.task, promptRewriterReady: images.isPromptRewriterReady)
          if isAuto || size != nil {
            group("Size") {
              Picker("Size", selection: $images.choices.isLarge) {
                Text("Standard").tag(false)
                Text("Large").tag(true)
              }
              .pickerStyle(.segmented)
              if let size {
                note("\(ImageWords.size(size)) px")
              } else {
                note("Target \(images.choices.isLarge ? "2048" : "1024") px · aspect ratio chosen from prompt")
              }
            }
          }
          group("Speed") {
            Picker("Speed", selection: $images.choices.speed) {
              ForEach([ImageSpeed.fine, .fast], id: \.self) { Text($0.name).tag($0) }
            }
            .pickerStyle(.segmented)
            note(speedNote)
          }
          group("Prompt") {
            let isReady = images.isPromptRewriterReady
            VStack(alignment: .leading, spacing: 0) {
              Toggle(
                isOn: Binding(
                  get: { isReady && images.choices.rewritePrompt },
                  set: { images.choices.rewritePrompt = $0 }
                )
              ) {
                VStack(alignment: .leading, spacing: 2) {
                  Text("Rewrite prompt").font(.ui(.subheadline, .medium))
                  Text(
                    isReady
                      ? "Expands your prompt for richer detail."
                      : (onOpenModels == nil
                        ? "Download in Picture models"
                        : "Install a prompt rewriter to expand short prompts.")
                  )
                  .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
                }
              }
              .tint(Theme.success)
              .disabled(!isReady)
              .padding(.horizontal, 12)
              .padding(.vertical, 10)
              .frame(minHeight: 44)
              if !isReady, let onOpenModels {
                Divider().overlay(Theme.border)
                Button {
                  onOpenModels()
                  dismiss()
                } label: {
                  HStack(spacing: 8) {
                    Image(systemName: "arrow.down.circle").font(.ui(.subheadline))
                    Text("Download in Picture models").font(.ui(.subheadline, .medium))
                    Spacer(minLength: 0)
                    Image(systemName: "chevron.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
                  }
                  .foregroundStyle(Theme.foreground)
                  .padding(.horizontal, 12)
                  .padding(.vertical, 10)
                  .frame(minHeight: 44)
                  .contentShape(.rect)
                }
                .buttonStyle(.row)
              }
            }
            .card(radius: Theme.panelRadius)
          }
          group("Leave out") {
            TextField(
              "", text: $images.choices.leaveOut,
              prompt: Text("blurry text, extra fingers").foregroundStyle(Theme.tertiary), axis: .vertical
            )
            .lineLimit(1...3)
            .font(.ui(.subheadline))
            .padding(12)
            .card(radius: Theme.controlRadius)
            .accessibilityLabel("Leave out")
            note("Words for things that you do not want to see.")
          }
          if let seed = images.choices.seed ?? images.openRecord?.seed {
            group("Seed") {
              VStack(spacing: 0) {
                ChoiceRow(title: "New each time", isPicked: images.choices.seed == nil) { images.choices.seed = nil }
                Divider().overlay(Theme.border)
                ChoiceRow(
                  title: "Keep \(String(seed))",
                  detail: images.isRewritingPrompt
                    ? "Keeps the same noise seed." : "The same words make the same picture.",
                  isPicked: images.choices.seed != nil
                ) { images.choices.seed = seed }
              }
              .card(radius: Theme.panelRadius)
            }
          }
        }
        .padding(20)
        .motion(Motion.smooth, value: images.choices)
      }
      .scrollDismissesKeyboard(.interactively)
      .background(Theme.surface)
      .navigationTitle("Options")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sensoryFeedback(.selection, trigger: images.choices.shape)
    .sensoryFeedback(.selection, trigger: images.choices.editShape)
    .sensoryFeedback(.selection, trigger: images.choices.rewritePrompt)
    .sensoryFeedback(.selection, trigger: images.choices.seed)
  }

  private var speedNote: String {
    let choices = images.choices, steps = images.task.steps(choices.speed)
    let what = choices.speed == .fast ? "Faster drafts." : "Recommended for quality and detail."
    let time = images.estimateMs.map { " About \(ImageWords.time(ms: $0)) on \(session.host.name)." } ?? ""
    return "\(steps) steps. \(what)\(time)"
  }

  private func note(_ text: String) -> some View {
    Text(text).font(.ui(.footnote)).foregroundStyle(Theme.secondary).monospacedDigit()
  }

  private func group(_ title: String, @ViewBuilder _ content: () -> some View) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      content()
    }
  }

  private func cell(
    _ name: String, ratio: Double?, icon: String = "photo", accessibility: String? = nil, isPicked: Bool,
    pick: @escaping () -> Void
  ) -> some View {
    Button(action: pick) {
      VStack(spacing: 6) {
        Group {
          if let ratio {
            RoundedRectangle(cornerRadius: 3, style: .continuous).strokeBorder(lineWidth: 1.5)
              .aspectRatio(ratio, contentMode: .fit)
          } else {
            Image(systemName: icon).font(.ui(.body))
          }
        }
        .frame(width: 24, height: 24)
        Text(name).font(.ui(.caption, .medium)).monospacedDigit()
      }
      .foregroundStyle(isPicked ? Theme.foreground : Theme.secondary)
      .frame(maxWidth: .infinity, minHeight: 64)
      .background(isPicked ? Theme.picked : .clear, in: .rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
          .strokeBorder(isPicked ? Theme.foreground : Theme.border, lineWidth: 1)
      }
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(accessibility ?? (ratio == nil ? "Same shape as the picture" : "Shape \(name)"))
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }
}
