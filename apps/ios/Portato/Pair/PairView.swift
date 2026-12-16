import PortatoKit
import SwiftUI

enum PairRequest: Equatable {
  case nearby(NearbyHost)
  case address(String, Int)
  case code(String)

  var name: String {
    switch self {
    case .nearby(let host): host.name
    case .address(let address, _): address
    case .code: "the other device"
    }
  }
}

/// The name that the computers show for this device.
struct DeviceNameRow: View {
  let vault: HostVault
  @FocusState private var isFocused: Bool

  var body: some View {
    @Bindable var vault = vault
    HStack(spacing: 12) {
      Text("Name of this device").layoutPriority(1)
      TextField("", text: $vault.ownName, prompt: Text(vault.systemName).foregroundStyle(Theme.tertiary))
        .multilineTextAlignment(.trailing)
        .autocorrectionDisabled()
        .submitLabel(.done)
        .focused($isFocused)
        .accessibilityLabel("Name of this device")
    }
    .font(.ui(.subheadline))
    .padding(.horizontal, 16)
    .frame(minHeight: 52)
    .contentShape(.rect)
    .onTapGesture { isFocused = true }
    .onChange(of: isFocused) { if !isFocused { vault.tellName() } }
    .onDisappear { vault.tellName() }
  }
}

/// Finds a host and pairs with it: the first screen of the app, and a sheet from the host menu.
struct PairView: View {
  let vault: HostVault
  let isFirstRun: Bool
  var tryDemo: (() -> Void)?
  let open: (SavedHost) -> Void

  @State private var browser = NearbyBrowser()
  @State private var flow: PairingFlow?
  @State private var request: PairRequest?

  var body: some View {
    PairStart(
      vault: vault, hosts: browser.hosts, isDenied: browser.isDenied, isFirstRun: isFirstRun,
      tryDemo: tryDemo, send: send
    )
    .onAppear { browser.start() }
    .onDisappear { browser.stop() }
    .sheet(isPresented: isPairing) {
      if let flow, let request {
        PairStages(
          stage: flow.stage, asked: request.name, foundCode: flow.foundCode,
          submit: { flow.submit(verificationCode: $0, pin: $1) }, again: { send(request) },
          close: { isPairing.wrappedValue = false },
          start: { _ in isPairing.wrappedValue = false })
      }
    }
  }

  private var isPairing: Binding<Bool> {
    Binding(
      get: { flow != nil },
      set: { isOn in
        guard !isOn, let old = flow else { return }
        flow = nil
        // A swipe closes the last page too: the pairing is done, so its host opens.
        if case .paired(let host) = old.stage { open(host) } else { old.cancel() }
      })
  }

  private func send(_ request: PairRequest) {
    flow?.cancel()
    let flow = PairingFlow(vault: vault)
    self.flow = flow
    self.request = request
    switch request {
    case .nearby(let host): flow.request(host)
    case .address(let address, let port): flow.request(address: address, port: port)
    case .code(let code): flow.pair(code: code)
    }
  }
}

/// The screen itself, on plain values.
struct PairStart: View {
  let vault: HostVault
  let hosts: [NearbyHost]
  let isDenied: Bool
  let isFirstRun: Bool
  var tryDemo: (() -> Void)?
  let send: (PairRequest) -> Void
  @Environment(\.dismiss) private var dismiss
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    NavigationStack {
      ScrollViewReader { scroll in
        ScrollView {
          VStack(alignment: .leading, spacing: 24) {
            heading
            NearbySection(hosts: hosts, isDenied: isDenied) { send(.nearby($0)) }
            PairByHand(send: send) { reveal(scroll) }
            VStack(alignment: .leading, spacing: 8) {
              DeviceNameRow(vault: vault).card()
              Text("Your computer shows this name.").font(.ui(.footnote)).foregroundStyle(
                Theme.secondary)
            }
            .id("end")
            if let tryDemo {
              Button("Try the demo", action: tryDemo).buttonStyle(.portato(.plain))
                .accessibilityHint("Shows the app without a computer")
            }
          }
          .padding(.horizontal, 20)
          .padding(.top, isFirstRun ? 32 : 8)
          .padding(.bottom, 32)
          .readableWidth()
        }
        .scrollDismissesKeyboard(.interactively)
        .onGeometryChange(for: CGFloat.self) { $0.safeAreaInsets.bottom } action: { old, new in
          // The keyboard came: only the parts under the list have text fields.
          if new > old + 100 { reveal(scroll) }
        }
      }
      .background(Theme.background)
      .toolbar {
        if !isFirstRun {
          ToolbarItem(placement: .cancellationAction) {
            Button("Close", systemImage: "xmark") { dismiss() }
          }
        }
      }
    }
    .foregroundStyle(Theme.foreground)
  }

  private func reveal(_ scroll: ScrollViewProxy) {
    withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { scroll.scrollTo("end", anchor: .bottom) }
  }

  private var heading: some View {
    VStack(alignment: .leading, spacing: 12) {
      Image("Mascot").resizable().scaledToFit().frame(width: 96, height: 96)
        .clipShape(.rect(cornerRadius: 22, style: .continuous))
        .accessibilityHidden(true)
        .padding(.bottom, 4)
      Text("Connect to your computer").font(.display(.title2)).accessibilityAddTraits(.isHeader)
      Text(
        """
        Portato on this device uses the models on your own Mac or Spark. Pair them once, then chat, approve work and \
        watch the engine from here.
        """
      )
      .font(.ui(.body)).foregroundStyle(Theme.secondary)
    }
  }
}
