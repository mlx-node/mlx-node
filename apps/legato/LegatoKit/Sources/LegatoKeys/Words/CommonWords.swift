/// Lists that the spelling of iOS does not have: which words people write most, which short forms they mean, and which
/// words they write on purpose.
struct CommonWords: Sendable {
  let often: Set<String>
  /// The typed form and the right one. Only forms that are no word of the language.
  let shortForms: [String: String]

  static func of(_ language: String) -> CommonWords {
    switch language.prefix(2).lowercased() {
    case "en": english
    case "de": german
    case "fr": french
    case "es": spanish
    default: CommonWords(often: [], shortForms: [:])
    }
  }

  /// Words of chats in any language. Nobody wants them corrected.
  static let chat = words(
    """
    lol omg btw idk tbh imo imho brb thx pls plz ok okay gonna wanna gotta kinda sorta lemme gimme dunno yep yup \
    nope nah \
    yeah haha hehe hihi lmao rofl fyi asap wtf ikr nvm ty tysm np bro sis dude hmm mmm aww ugh wow meh psst shh \
    jaja mdr \
    ptdr stp svp vllt hdl lg vg mfg wifi app apps emoji selfie
    """)

  private static func words(_ text: String) -> Set<String> { Set(text.split(separator: " ").map(String.init)) }

  private static func pairs(_ text: String) -> [String: String] {
    Dictionary(
      uniqueKeysWithValues: text.split(separator: " ").map { word in
        (word.replacing("'", with: "").lowercased(), String(word))
      })
  }

  /// Two words that people write as one.
  private static func joined(_ text: String) -> [String: String] {
    let words = text.split(separator: " ").map(String.init)
    return Dictionary(
      uniqueKeysWithValues: words.map { ($0.replacing("_", with: ""), $0.replacing("_", with: " ")) })
  }

  private static let english = CommonWords(
    often: words(
      """
      the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she \
      or an \
      will my one all would there their what so up out if about who get which go me when make can like time no just \
      him \
      know take people into year your good some could them see other than then now look only come its over think \
      also back \
      after use two how our work first well way even new want because any these give day most us is are was were \
      been has \
      had did said more very here much where why should before too down own long right still old need feel every \
      between \
      never last let thought same another while where might great again place around always really something home hand \
      sure thing things life help tell call find keep today tomorrow yesterday tonight morning night week month please \
      thanks thank sorry hello hey maybe next soon later early late meeting email message send sent friend friends \
      family \
      money house school office again without against though through enough quite almost already until since during \
      many \
      few less least both each such those they're better best bad big small little high different important possible \
      problem question answer number name part point case fact world country state city company business group service \
      receive believe their weird separate definitely
      """),
    shortForms: pairs(
      """
      don't can't won't didn't doesn't isn't aren't wasn't weren't hasn't haven't hadn't wouldn't couldn't shouldn't \
      mustn't needn't ain't I'm I've that's what's there's here's where's who's how's he's she's it'll that'll \
      there'll \
      they're they've they'll they'd you're you've you'll you'd we've could've should've would've might've o'clock \
      y'all
      """
    ).merging(joined("a_lot as_well at_least in_fact each_other no_one in_case even_though of_course")) { old, _ in
      old
    })

  private static let german = CommonWords(
    often: words(
      """
      der die das und ist ich nicht ein eine zu in den mit du es sie er wir ihr von auf für dass wie im am an auch \
      so wenn \
      aber noch nur schon hat habe haben war sind bin bist kann können muss müssen will wollen soll werden wird würde \
      mein meine dein deine sein seine uns euch mir mich dir dich ihm ihn bei nach vor aus über unter um oder als mal \
      heute morgen gestern immer nie hier da dann jetzt gut danke bitte ja nein sehr viel mehr was wer wo warum weil \
      gerne vielleicht bis später schön tschüss grüße möchte natürlich bzw
      """), shortForms: [:])

  private static let french = CommonWords(
    often: words(
      """
      le la les un une des de du et est je tu il elle on nous vous ils elles ne pas que qui quoi dans en sur pour avec \
      sans par plus mais ou où donc car ce cette ces mon ma mes ton ta tes son sa ses notre votre leur être avoir fait \
      faire suis es sont ai as avons avez ont était très bien bon bonne merci bonjour salut oui non aujourd'hui demain \
      hier toujours jamais ici là quand comment pourquoi parce peut peux veux veut voir aller va vais même aussi \
      encore \
      déjà après avant s'il c'est j'ai d'accord
      """), shortForms: pairs("c'est j'ai d'accord aujourd'hui qu'il n'est j'étais"))

  private static let spanish = CommonWords(
    often: words(
      """
      el la los las un una de del y es yo tú él ella que en no a por para con sin se me te lo le su sus mi mis tu \
      tus nos \
      pero o si sí como más muy bien ya también hay ser estar estoy está están soy eres son fue ha he has tener tengo \
      tiene hacer hace puede puedo quiero gracias hola buenos buenas días mañana hoy ayer siempre nunca aquí allí \
      cuando \
      cómo qué dónde porque entonces después antes todo todos nada algo vamos bueno
      """), shortForms: [:])
}
