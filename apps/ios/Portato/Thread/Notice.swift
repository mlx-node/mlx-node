import PortatoKit
import SwiftUI

/// The one line above the message box that says how an action ended.
@Observable
final class Notice {
  struct Line: Identifiable, Equatable {
    let id = UUID()
    let text: String
    var tone = Tone.neutral
    var button: String?
    var press: (() -> Void)?
    static func == (a: Line, b: Line) -> Bool { a.id == b.id }
  }
  private(set) var line: Line?

  func say(_ text: String, _ tone: Tone = .neutral, button: String? = nil, press: (() -> Void)? = nil) {
    line = Line(text: text, tone: tone, button: button, press: press)
  }
  func clear() { line = nil }

  /// Runs `action`. A refusal becomes the line, with `lead` before the reason.
  @discardableResult
  func run(_ lead: String? = nil, _ action: () async throws(RemoteError) -> Void) async -> Bool {
    do throws(RemoteError) {
      try await action()
      return true
    } catch {
      say(lead.map { "\($0) \(error.message)" } ?? error.message, .danger)
      return false
    }
  }
}

struct NoticeRow: View {
  let notice: Notice

  var body: some View {
    if let line = notice.line {
      HStack(spacing: 8) {
        if line.tone == .neutral || line.tone == .success {
          HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: line.tone == .success ? "checkmark" : "info.circle")
              .foregroundStyle(line.tone.color).accessibilityHidden(true)
            Text(line.text).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
          }
          .font(.ui(.footnote))
        } else {
          ProblemLine(text: line.text, tone: line.tone)
        }
        if let button = line.button {
          Button(button) {
            line.press?()
            notice.clear()
          }
          .buttonStyle(.plain)
          .font(.ui(.footnote, .medium))
          .frame(minHeight: 44)
        }
      }
      .padding(.horizontal, 12)
      .id(line.id)
      .transition(.opacity)
      .task(id: line.id) {
        AccessibilityNotification.Announcement(line.text).post()
        guard line.tone == .neutral || line.tone == .success else { return }
        try? await Task.sleep(for: .seconds(line.button == nil ? 4 : 8))
        if !Task.isCancelled, notice.line == line { notice.clear() }
      }
    }
  }
}

/// A button that asks first, in the words of its action.
struct ConfirmButton<Label: View>: View {
  let title: String
  let text: String
  let confirm: String
  let keep: String
  let action: () async -> Void
  @ViewBuilder let label: Label
  @State private var isAsking = false
  @State private var isBusy = false

  var body: some View {
    Button {
      isAsking = true
    } label: {
      label.opacity(isBusy ? 0 : 1).overlay { if isBusy { ProgressView().controlSize(.small) } }
    }
    .disabled(isBusy)
    .confirmationDialog(title, isPresented: $isAsking, titleVisibility: .visible) {
      Button(confirm, role: .destructive) {
        isBusy = true
        Task {
          await action()
          isBusy = false
        }
      }
      Button(keep, role: .cancel) {}
    } message: {
      Text(text)
    }
  }
}
