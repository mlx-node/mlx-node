import PortatoKit
import SwiftUI

/// The agent's plan, as Markdown. It changes nothing until the person approves.
struct PlanAskCard: View {
  let ask: AskContext
  let plan: String
  @State private var document = MarkdownDocument()
  @State private var isWriting = false
  @State private var isOpen = false
  @State private var feedback = ""
  @State private var arm = CardArm()
  @FocusState private var isFocused: Bool

  var body: some View {
    AskCard(icon: "list.bullet.clipboard", title: "Approve this plan?", ask: ask) {
      Button {
        isOpen = true
      } label: {
        Image(systemName: "arrow.up.left.and.arrow.down.right").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          .frame(width: 44, height: 28).contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityLabel("Open the whole plan")
      .padding(.trailing, -10)
    } content: {
      if isWriting {
        TextField("What should change?", text: $feedback, axis: .vertical)
          .lineLimit(2...6)
          .padding(.vertical, 10)
          .field()
          .focused($isFocused)
          .onChange(of: feedback) { if feedback.count > 4_000 { feedback = String(feedback.prefix(4_000)) } }
      } else {
        text
      }
    } buttons: {
      if isWriting {
        AskButtons {
          Button("Back") { isWriting = false }.buttonStyle(.portato(.secondary))
          AsyncButton("Send feedback") {
            _ = await ask.send(
              .plan(approved: false, feedback: feedback.trimmingCharacters(in: .whitespacesAndNewlines)),
              "Feedback sent", .neutral)
          }
          .buttonStyle(.portato())
          .disabled(feedback.allSatisfy(\.isWhitespace))
        }
      } else {
        AskButtons {
          AsyncButton("Keep planning") {
            _ = await ask.send(.plan(approved: false, feedback: nil), "The agent keeps planning", .neutral)
          }
          .buttonStyle(.portato(.secondary))
          AsyncButton("Approve plan") {
            guard arm.isReady else { return }
            _ = await ask.send(.plan(approved: true, feedback: nil), "Plan approved", .success)
          }
          .buttonStyle(.portato())
        }
        Button("Send feedback…") {
          isWriting = true
          isFocused = true
        }
        .buttonStyle(.portato(.plain))
      }
    }
    .motion(Motion.smooth, value: isWriting)
    .task(id: plan) { document.update(plan, isStreaming: false) }
    .sheet(isPresented: $isOpen) { sheet }
  }

  @ViewBuilder private var text: some View {
    if plan.allSatisfy(\.isWhitespace) {
      AskNote("The agent sent no plan text.")
    } else {
      MarkdownView(blocks: document.blocks, font: .ui(.subheadline), spacing: 10)
    }
  }

  private var sheet: some View {
    NavigationStack {
      ScrollView { MarkdownView(blocks: document.blocks).padding(20).readableWidth() }
        .background(Theme.surface)
        .navigationTitle("Plan")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
          ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { isOpen = false } }
        }
    }
    .foregroundStyle(Theme.foreground)
  }
}
