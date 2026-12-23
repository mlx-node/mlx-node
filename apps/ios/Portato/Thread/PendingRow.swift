import PortatoKit
import SwiftUI

/// What the turn does while it has no new text.
struct PendingText: Equatable {
  var text: String
  var progress: Double?

  init?(_ state: ThreadState, host: HostState?, isQuiet: Bool) {
    if state.turn?.phase == .cancelling, state.interactions.isEmpty {
      self.init(text: "Stopping…")
      return
    }
    if state.isCompacting {
      self.init(text: "Compacting the conversation")
      return
    }
    if state.recapping != nil {
      self.init(text: "Writing a recap…")
      return
    }
    guard let turn = state.turn, state.interactions.isEmpty else { return nil }
    if let retry = state.retry, retry.isOpen {
      self.init(text: retry.liveWords)
      return
    }
    let model = host.modelName(state.conversation?.modelId)
    if turn.waitsForModel {
      let load = host?.loading.first { $0.modelId == state.conversation?.modelId }
      self.init(text: "Waiting for \(model) to load", progress: load?.progress)
      return
    }
    switch state.entries.last?.body {
    case .assistant(let text) where !isQuiet && !text.allSatisfy(\.isWhitespace): return nil
    case .thinking: return nil
    case .tool(let call) where call.isRunning: return nil
    case .subagent(let agent) where agent.status == nil: return nil
    case .workflow(let run) where run.status == "active": return nil
    default: break
    }
    let request = host?.requests.first { $0.session == state.conversation?.id }
    if request?.phase == "prefill", let done = request?.prefillDone, let total = request?.prefillTotal, total > 0 {
      self.init(
        text: "Reading \(Formats.count(done)) of \(Formats.count(total)) tokens",
        progress: min(1, Double(done) / Double(total)))
    } else if request?.phase == "queued" || request?.phase == "slot" {
      self.init(text: "Waiting for the model. Another answer runs first.")
    } else {
      self.init(text: turn.phase == .starting ? "Starting…" : "Thinking")
    }
  }

  private init(text: String, progress: Double? = nil) {
    self.text = text
    self.progress = progress
  }
}

struct PendingRow: View {
  let store: ThreadStore
  let session: HostSession

  var body: some View {
    if let pending = PendingText(store.state, host: session.state, isQuiet: store.isQuiet) {
      PendingLine(text: pending.text, progress: pending.progress)
    }
  }
}

struct PendingLine: View {
  let text: String
  var progress: Double?

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary).monospacedDigit().shimmer()
      if let progress {
        Meter(value: progress).frame(maxWidth: 220)
      }
    }
    .padding(.top, 14)
    .frame(maxWidth: .infinity, alignment: .leading)
    .accessibilityElement(children: .combine)
  }
}
