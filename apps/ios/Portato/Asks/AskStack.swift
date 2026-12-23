import PortatoKit
import SwiftUI

/// The open requests above the composer: one card, and for a moment the line of the last answer.
struct AskStack: View {
  let session: HostSession
  let store: ThreadStore
  let room: CGFloat
  @State private var currentId: String?
  @State private var receipt: Receipt?
  @State private var isSending = false
  @State private var problem: String?
  @State private var allowed = 0
  @State private var failed = 0

  private struct Receipt: Equatable {
    let id = UUID()
    let text: String
    let tone: Tone
  }

  private var open: [Interaction] { store.state.interactions }
  /// The card stays while it is open, so that a new request never takes its place under a finger.
  private var current: Interaction? { open.first { $0.id == currentId } ?? open.last }

  var body: some View {
    VStack(spacing: 8) {
      if let receipt {
        HStack(spacing: 6) {
          Image(systemName: receipt.tone == .success ? "checkmark" : "minus").accessibilityHidden(true)
          Text(receipt.text)
        }
        .font(.ui(.footnote, .medium))
        .foregroundStyle(receipt.tone == .success ? Theme.success : Theme.secondary)
        .padding(.horizontal, 12)
        .padding(.vertical, 7)
        .card(radius: 18)
        .transition(.opacity)
        .task(id: receipt.id) {
          try? await Task.sleep(for: .seconds(1.8))
          if !Task.isCancelled { self.receipt = nil }
        }
      }
      if let current {
        card(current).id(current.id).transition(.fromBottom)
      }
    }
    .motion(Motion.smooth, value: current?.id)
    .motion(Motion.smooth, value: receipt)
    .sensoryFeedback(.success, trigger: allowed)
    .sensoryFeedback(.error, trigger: failed)
    .sensoryFeedback(trigger: current?.id) { _, id in id == nil ? nil : .warning }
    .onChange(of: current?.id, initial: true) { _, id in
      currentId = id
      problem = nil
      if let current { AccessibilityNotification.Announcement(current.spoken).post() }
    }
  }

  @ViewBuilder private func card(_ interaction: Interaction) -> some View {
    let ask = context(interaction)
    switch interaction.body {
    case .permission(let body): PermissionCard(ask: ask, body: body)
    case .plan(let plan): PlanAskCard(ask: ask, plan: plan)
    case .question(let body): QuestionCard(ask: ask, body: body)
    case .mcp(let body): McpCard(ask: ask, body: body)
    case .web(let body): WebCard(ask: ask, body: body)
    case .browser(let body): BrowserCard(ask: ask, body: body)
    case .login(let body): LoginCard(ask: ask, body: body)
    case .unknown:
      AskCard(icon: "questionmark.circle", title: "The agent waits for an answer", ask: ask) {
        AskNote("This version of the app cannot show the request. Answer it on \(ask.hostName).")
      } buttons: {
        EmptyView()
      }
    }
  }

  private func context(_ interaction: Interaction) -> AskContext {
    let conversation = store.state.conversation
    let folder = conversation?.noFolder == true ? nil : conversation?.cwd
    return AskContext(
      interaction: interaction, hostName: session.host.name, folder: folder,
      temp: session.state?.tempFolder(for: conversation?.cwd), mode: conversation?.permissionMode ?? .ask,
      count: open.count, room: room, isSending: isSending || !session.link.isOnline, problem: problem
    ) { answer, text, tone in
      await send(interaction, answer, Receipt(text: text, tone: tone))
    }
  }

  private func send(_ interaction: Interaction, _ answer: InteractionAnswer, _ line: Receipt) async -> AnswerResult? {
    guard !isSending else { return nil }
    isSending = true
    defer { isSending = false }
    problem = nil
    do throws(RemoteError) {
      let result = try await store.answer(interaction, answer)
      guard result.fieldErrors.isEmpty else {
        failed += 1
        return result
      }
      receipt = result.neverSaved == false ? Receipt(text: "Denied. The rule was not saved.", tone: .neutral) : line
      if line.tone == .success { allowed += 1 }
      return result
    } catch {
      // The answer may have arrived although the link broke: then the card closes by itself.
      problem =
        error == .unknownOutcome ? "The connection was lost. Check if the request is still open." : error.message
      failed += 1
      return nil
    }
  }
}

extension Interaction {
  /// What VoiceOver says when the request opens.
  var spoken: String {
    switch body {
    case .permission(let ask): "The agent waits for you. \(ask.access.title)"
    case .plan: "The agent wrote a plan and waits for your OK."
    case .question: "The agent has a question for you."
    case .mcp(let ask): "\(PlainText.oneLine(ask.server)) waits for your answer."
    case .web: "Portato asks before it searches the web. Check what it will send."
    case .browser(let ask): BrowserWords(ask).title
    case .login(let ask): "The agent asks to sign in to \(PlainText.oneLine(ask.site))."
    case .unknown: "The agent waits for you."
    }
  }
}

/// The room of a page for a request card.
nonisolated struct CardRoom: Equatable {
  var screen: CGFloat = 874
  /// Between the title bar and the home indicator or the keyboard.
  var free: CGFloat = 700

  /// The most height a card may take: more with large text, less while the keyboard is open.
  func most(isLarge: Bool) -> CGFloat { min(screen * (isLarge ? 0.75 : 0.55), free - (isLarge ? 160 : 130)) }
}

extension View {
  func measuresCards(into room: Binding<CardRoom>) -> some View {
    onGeometryChange(for: CardRoom.self) { geometry in
      let insets = geometry.safeAreaInsets
      return CardRoom(screen: insets.top + geometry.size.height + insets.bottom, free: geometry.size.height)
    } action: {
      room.wrappedValue = $0
    }
  }
}
