import PortatoKit
import SwiftUI

/// The most tokens one reply may use. It is a setting of the computer, the same as "Max output tokens" there.
struct OutputLimitRow: View {
  let session: HostSession
  @State private var limit: Int?
  /// The computer answered. With no ``limit``, its Portato is too old for this setting.
  @State private var isLoaded = false
  @State private var problem: String?
  @State private var pick = Choice<Int>()

  private static let choices = [8_192, 16_384, 32_768, 65_536, 131_072]
  private var shown: Int? { pick.value ?? limit }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      if isLoaded, limit == nil {
        ProblemLine(text: "Update Portato on \(session.host.name) to change its max output tokens here.", tone: .warning)
          .padding(16)
      } else {
        HStack(spacing: 12) {
          Text("Max output tokens")
          Spacer(minLength: 0)
          if let shown { picker(shown) } else if problem == nil { ProgressView().controlSize(.small) }
        }
        .settingsRow()
        if let problem = pick.problem?.text ?? problem {
          ProblemLine(text: problem).padding([.horizontal, .bottom], 16)
        }
      }
    }
    .sensoryFeedback(.selection, trigger: pick.value) { _, value in value != nil }
    .sensoryFeedback(.error, trigger: pick.failures)
    .onChange(of: limit) { pick.settle() }
    .task(id: session.link.isOnline) { await load() }
  }

  private func picker(_ shown: Int) -> some View {
    // The computer takes any number, so its own can be another one.
    let choices = Self.choices.contains(shown) ? Self.choices : (Self.choices + [shown]).sorted()
    return Picker("Max output tokens", selection: Binding(get: { shown }, set: { save($0) })) {
      ForEach(choices, id: \.self) { Text(Formats.count($0)).tag($0) }
    }
    .pickerStyle(.menu)
    .labelsHidden()
    .monospacedDigit()
    // The row keeps its height: the menu button has its own space around the text.
    .padding(.vertical, -8)
    .padding(.trailing, -12)
    .disabled(!session.link.isOnline)
  }

  private func load() async {
    do throws(RemoteError) {
      limit = try await session.maxOutputTokens()
      isLoaded = true
      problem = nil
    } catch {
      // The task runs again when the link is back.
      if !Task.isCancelled, limit == nil { problem = error.message }
    }
  }

  private func save(_ tokens: Int) {
    pick.pick(tokens) { tokens in
      do throws(RemoteError) {
        limit = try await session.setMaxOutputTokens(tokens) ?? tokens
        return nil
      } catch {
        return error.message
      }
    }
  }
}
