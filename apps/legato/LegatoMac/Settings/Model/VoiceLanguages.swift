import LegatoDesk
import LegatoKit

extension WritingSettings {
  /// The languages that the page shows: the ones of the person first, then those with a picked voice.
  func voiceLanguages(more: [String], device: [String]) -> [String] {
    var keys: Set<String> = []
    let own = [translateTo, translateBack, explainIn].compactMap(\.self) + device.prefix(3) + mac.recentLanguages
    return (own + mac.voice.systemVoices.keys.sorted() + more).map(SystemVoices.key).filter { keys.insert($0).inserted }
  }
}
