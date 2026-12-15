import PortatoKit
import SwiftUI

/// A web search or page after the conversation read mail: what would leave the host, whole.
struct WebCard: View {
  let ask: AskContext
  let request: WebAsk
  @State private var isAlways = false
  @State private var arm = CardArm()

  init(ask: AskContext, body: WebAsk) {
    self.ask = ask
    request = body
  }

  private var title: String {
    if request.isSearch { return "Search the web with \(PlainText.oneLine(request.provider))" }
    return request.host.map { "Open a page on \(PlainText.oneLine($0))" }
      ?? "Open a page with \(PlainText.oneLine(request.provider))"
  }

  var body: some View {
    AskCard(icon: "globe", title: title, ask: ask, showsMeta: ask.interaction.from != nil) {
      if isAlways {
        Text(
          """
          Always allow stops these checks in every conversation for web search, pages and browser actions. A harmful \
          email could then make the model put your mail text in a web search, page address or form. You can turn the \
          checks on again in Settings › Integrations › Gmail on \(ask.hostName).
          """
        )
        .font(.ui(.subheadline))
      } else {
        ProblemLine(
          text:
            """
            This conversation read your mail. Check that nothing from your mail is in this \
            \(request.isSearch ? "search" : "address").
            """,
          tone: .warning)
        AskWell(title: request.isSearch ? "Query" : "Address", text: request.main ?? "")
        if !request.other.isEmpty {
          AskWell(
            title: "Also sent",
            text: request.other.map { "\($0.name): \($0.value)" }.joined(separator: "\n"))
        }
        AskNote("Sent to \(PlainText.oneLine(request.provider)). Nothing is sent until you choose.")
      }
    } buttons: {
      if isAlways {
        AskButtons {
          Button("Back") { isAlways = false }.buttonStyle(.portato(.secondary))
          AsyncButton("Always allow") { await allow(.always, "Always allowed") }.buttonStyle(.portato())
        }
      } else {
        AskButtons {
          AsyncButton("Don’t allow") { _ = await ask.send(.web(.deny), "Not allowed", .neutral) }
            .buttonStyle(.portato(.secondary))
          AsyncButton("Allow once") { await allow(.allow, "Allowed once") }.buttonStyle(.portato())
        }
        Button("Always allow web and browser after mail…") {
          isAlways = true
          arm = CardArm()
        }
        .buttonStyle(.portato(.plain))
      }
    }
    .motion(Motion.smooth, value: isAlways)
  }

  private func allow(_ answer: InteractionAnswer.Web, _ receipt: String) async {
    guard arm.isReady else { return }
    _ = await ask.send(.web(answer), receipt, .success)
  }
}

struct BrowserWords {
  let title: String
  let reason: String
  let note: String
  let allow: String
  let exactTitle: String
  let actionTitle: String

  init(_ ask: BrowserAsk) {
    let host = ToolLabel.host(ask.origin)
    switch ask.ask {
    case .act:
      title = "Let the agent act on \(host)"
      reason = "Web pages can try to steer the agent. Watch it in Peek and stop it if it goes off task."
      note =
        """
        It can click, type and send forms on this site until this turn ends. Its tab has none of your browser’s \
        sign-ins.
        """
      allow = "Allow on \(host)"
      actionTitle = "First action"
    case .open:
      title = "Open a page on \(host)"
      reason = "This conversation read your mail. Check that nothing from your mail is in this address."
      note = "Nothing is sent until you choose."
      allow = "Allow once"
      actionTitle = "Action"
    case .type:
      title = "Type on \(host)"
      reason = "This conversation read your mail. Check that nothing from your mail is in this text."
      note = "Nothing is typed until you choose."
      allow = "Allow once"
      actionTitle = "Action"
    }
    exactTitle = ask.ask == .open ? "Address" : "Text"
  }
}

/// The agent's browser asks before it acts on a site.
struct BrowserCard: View {
  let ask: AskContext
  let request: BrowserAsk
  @State private var arm = CardArm()

  init(ask: AskContext, body: BrowserAsk) {
    self.ask = ask
    request = body
  }

  var body: some View {
    let words = BrowserWords(request)
    AskCard(icon: "macwindow", title: words.title, ask: ask, showsMeta: ask.interaction.from != nil) {
      ProblemLine(text: words.reason, tone: .warning)
      AskWell(title: "Site", text: request.origin)
      if !request.action.isEmpty { AskWell(title: words.actionTitle, text: request.action) }
      if let exact = request.exact { AskWell(title: words.exactTitle, text: exact) }
      AskNote(words.note)
    } buttons: {
      AskButtons {
        AsyncButton("Don’t allow") { _ = await ask.send(.browser(allow: false), "Not allowed", .neutral) }
          .buttonStyle(.portato(.secondary))
        AsyncButton(words.allow) {
          guard arm.isReady else { return }
          _ = await ask.send(.browser(allow: true), "Allowed", .success)
        }
        .buttonStyle(.portato())
      }
    }
  }
}

/// Only the host can fill a login, so this card has no answer here.
struct LoginCard: View {
  let ask: AskContext
  let request: LoginAsk

  init(ask: AskContext, body: LoginAsk) {
    self.ask = ask
    request = body
  }

  var body: some View {
    AskCard(icon: "key", title: "Sign-in waits on your computer", ask: ask, showsMeta: false) {
      Text("Sign in to \(PlainText.oneLine(request.site))?").font(.ui(.subheadline, .medium))
      AskWell(
        title: "Login",
        text: [request.title, request.username].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n"))
      AskNote("For your safety, only \(ask.hostName) can fill this login. Answer it there.")
      AskNote("The agent waits. It gets back only \"signed in\" or \"failed\", never a password or a code.")
    } buttons: {
      EmptyView()
    }
  }
}
