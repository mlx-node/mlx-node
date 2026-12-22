import PortatoPush

/// What this phone does with a notification that comes while the app is in front.
public enum PushShowing: Sendable {
  /// A banner, with its sound.
  case banner
  /// The page has the words already.
  case sound
  case list
  case nothing
}

extension PushNotice {
  /// The computer sends each message of Personal, and only this phone knows what is on its screen. `isSeen`: the page
  /// shows what the notification says. `isUrgent`: a reminder, a problem or a question.
  public func showing(isSeen: Bool, isUrgent: Bool) -> PushShowing {
    switch role {
    case .clear: .nothing
    case .tell where isSeen: isUrgent ? .sound : .nothing
    case .request, .tell, .tells: isSeen ? .nothing : .banner
    case .end: isSeen ? .nothing : .list
    }
  }

  /// Whether nothing waits any more, as `state` says, which came after the notification. An end stays until the person
  /// opens its subject.
  public func isOver(in state: HostState) -> Bool {
    guard role == .request else { return role == .clear }
    let now = state.active[subject]
    // A goal or a workflow run that paused has no open request.
    return kind == "stuck" ? now?.busy == true : now?.waiting != true
  }

  /// The same for a message of Personal: it is over when someone read or answered it on any device.
  public func isOver(in state: PersonalState) -> Bool {
    if role == .tells { return state.unread.isEmpty }
    // A full list does not say what is behind its end.
    guard let messageId, state.unread.count < PersonalState.maxUnread else { return false }
    return !state.unread.contains(messageId)
  }
}
