using System.Runtime.CompilerServices;
using LegatoCore.Model;
using LegatoCore.Text;

namespace LegatoCore.Engine;

/// <summary>Canned answers with short waits, for previews, demos and tests. No network.</summary>
public sealed class PreviewWritingEngine : IWritingEngine
{
    public const string SampleText =
        "Hi Sam, I have went to the store yesterday but they was closed. Can you send me there address so I can try again " +
        "tomorow? Thanks for you're help!";

    private static readonly (string Wrong, string Right, string Reason)[] SampleFixes =
    [
        ("have went", "went", "“Yesterday” needs the simple past."),
        ("they was", "they were", "“They” takes “were”."),
        ("there address", "their address", "“Their” says whose address it is."),
        ("tomorow", "tomorrow", "“Tomorrow” has two r."),
        ("you're help", "your help", "“Your” says whose help it is."),
        ("would of", "would have", "It sounds like “of”, and it is “have”."),
        ("definately", "definitely", "It is written with an i."),
        ("alot", "a lot", "These are two words."),
        ("dont ", "don't ", "The apostrophe stands for the missing o.")
    ];

    private static readonly Dictionary<string, string> SampleDefinitions = new(StringComparer.Ordinal)
    {
        ["harbor"] =
            "harbor /ˈhɑːrbər/, noun\n" +
            "A place on the coast where ships are safe from wind and waves.\n" +
            "The ferry waits in the harbor.\n" +
            "We ate fish at the harbor.",
        ["hafen"] =
            "der Hafen /ˈhaːfn̩/, noun\n" +
            "A harbor or a port: the place where ships arrive and leave.\n" +
            "Das Schiff liegt im Hafen. (The ship is in the harbor.)\n" +
            "Wir treffen uns am Hafen. (We meet at the harbor.)",
        ["港"] =
            "港 みなと, noun\n" +
            "A harbor or a port: the place where ships arrive and leave.\n" +
            "船が港に着いた。(The ship arrived at the harbor.)\n" +
            "港で魚を食べた。(We ate fish at the harbor.)"
    };

    private static readonly Dictionary<string, string[]> SampleTranslations = new(StringComparer.Ordinal)
    {
        ["zh-Hans"] =
        [
            "你好 Sam，我昨天去了那家店，可是已经关门了。你能把他们的地址发给我吗？我明天再去一次。谢谢你的帮助！",
            "嗨 Sam，昨天我去店里，结果他们关门了。能发一下地址吗？我明天再试试。谢谢！"
        ],
        ["zh-Hant"] = ["你好 Sam，我昨天去了那家店，可是已經關門了。你能把他們的地址傳給我嗎？我明天再去一次。謝謝你的幫忙！"],
        ["en"] = ["Hi Sam, I went to the store yesterday, but it was closed. Can you send me the address so I can try again tomorrow? Thanks for your help!"],
        ["ja"] = ["こんにちは、Samさん。昨日お店に行ったのですが、閉まっていました。明日また行きたいので、住所を送ってもらえますか。よろしくお願いします。"],
        ["ko"] = ["안녕하세요 Sam, 어제 가게에 갔는데 문이 닫혀 있었어요. 내일 다시 가 보려고 하는데 주소를 보내 주실 수 있나요? 도와주셔서 감사합니다!"],
        ["de"] = ["Hallo Sam, ich war gestern beim Laden, aber er war geschlossen. Kannst du mir die Adresse schicken, damit ich es morgen noch einmal versuchen kann? Danke für deine Hilfe!"],
        ["fr"] = ["Salut Sam, je suis allé au magasin hier, mais il était fermé. Tu peux m'envoyer l'adresse pour que je réessaie demain ? Merci pour ton aide !"],
        ["es"] = ["Hola, Sam: ayer fui a la tienda, pero estaba cerrada. ¿Me puedes mandar la dirección para volver a intentarlo mañana? ¡Gracias por tu ayuda!"],
        ["pt"] = ["Oi, Sam! Fui à loja ontem, mas estava fechada. Você pode me mandar o endereço para eu tentar de novo amanhã? Obrigado pela ajuda!"],
        ["it"] = ["Ciao Sam, ieri sono andato al negozio, ma era chiuso. Puoi mandarmi l'indirizzo, così riprovo domani? Grazie per l'aiuto!"],
        ["ru"] = ["Привет, Сэм! Вчера я ходил в магазин, но он был закрыт. Пришли мне, пожалуйста, адрес: завтра попробую ещё раз. Спасибо!"],
        ["ar"] = ["مرحبًا سام، ذهبت إلى المتجر أمس لكنه كان مغلقًا. هل يمكنك إرسال العنوان لأحاول مرة أخرى غدًا؟ شكرًا على مساعدتك!"],
        ["hi"] = ["नमस्ते Sam, मैं कल दुकान गया था, लेकिन वह बंद थी। क्या आप मुझे पता भेज सकते हैं ताकि मैं कल फिर कोशिश कर सकूँ? मदद के लिए धन्यवाद!"]
    };

    public WritingProblem? Problem { get; set; }
    public TimeSpan Pace { get; set; }

    private readonly HashSet<string> _dismissed = new(StringComparer.Ordinal);

    public PreviewWritingEngine(WritingProblem? problem = null, TimeSpan? pace = null)
    {
        Problem = problem;
        Pace = pace ?? TimeSpan.FromMilliseconds(350);
    }

    public WritingProblem? ProblemOf(EnginePick? pick) => Problem;

    public void Dismiss(Correction correction) => _dismissed.Add(correction.Id);

    public void WarmUp() { }

    public AnswerSource? SourceOf(EnginePick? pick = null, bool isCheck = false)
    {
        var provider = pick?.Provider ?? Provider.Portato;
        var model = SampleModels(provider).FirstOrDefault(m =>
            pick?.Model is not null ? m.Id == pick.Model : (isCheck ? m.IsDefaultForChecks : m.IsDefaultForRewrites));
        return new AnswerSource(provider, model?.Name ?? pick?.Model, model?.Build);
    }

    public async IAsyncEnumerable<CheckResult> CheckAsync(
        string text,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        yield return new CheckResult(text, ComputeCorrections(text, [CorrectionKind.Spelling]), IsComplete: false);
        await PauseAsync(cancellationToken);
        if (Problem is not null) throw Problem.ToException();
        yield return new CheckResult(text, ComputeCorrections(text, [CorrectionKind.Spelling, CorrectionKind.Mistake]), IsComplete: true);
    }

    public async IAsyncEnumerable<string> RunAsync(
        WritingAction action,
        string text,
        IReadOnlyList<string>? earlier = null,
        RunOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await PauseAsync(cancellationToken);
        if (Problem is not null) throw Problem.ToException();

        var words = Answer(action, text, earlier?.Count ?? 0, options ?? new RunOptions()).Split(' ');
        var sofar = "";
        foreach (var word in words)
        {
            sofar = sofar.Length == 0 ? word : $"{sofar} {word}";
            yield return sofar;
            if (Pace > TimeSpan.Zero)
                await Task.Delay(Pace / 8, cancellationToken);
        }
    }

    public async Task<IReadOnlyList<ModelInfo>> ModelsOfAsync(Provider provider, CancellationToken cancellationToken = default)
    {
        await PauseAsync(cancellationToken);
        if (Problem is not null) throw Problem.ToException();
        return SampleModels(provider);
    }

    public async Task TestKeyAsync(string key, Provider provider, CancellationToken cancellationToken = default)
    {
        await PauseAsync(cancellationToken);
        if (string.IsNullOrEmpty(key) || key.Contains("wrong", StringComparison.Ordinal))
            throw WritingProblem.WrongKey(provider).ToException();
        if (Problem is not null) throw Problem.ToException();
    }

    private List<Correction> ComputeCorrections(string text, HashSet<CorrectionKind> kinds)
    {
        var result = new List<Correction>();
        foreach (var sentence in Sentence.Split(text))
        {
            var found = SampleFixes.Where(f => sentence.Text.Contains(f.Wrong, StringComparison.Ordinal)).ToList();
            if (found.Count == 0) continue;
            var kind = found[0].Wrong.Contains(' ') ? CorrectionKind.Mistake : CorrectionKind.Spelling;
            if (!kinds.Contains(kind)) continue;
            var corrected = found.Aggregate(sentence.Text, (acc, f) => acc.Replace(f.Wrong, f.Right, StringComparison.Ordinal));
            var reason = kind == CorrectionKind.Mistake ? string.Join(' ', found.Select(f => f.Reason)) : "";
            var correction = Correction.FromSentence(sentence, corrected, kind, reason);
            if (!_dismissed.Contains(correction.Id)) result.Add(correction);
        }
        return result;
    }

    private static string Answer(WritingAction action, string text, int turn, RunOptions options)
    {
        var fixedText = SampleFixes.Aggregate(text, (acc, f) => acc.Replace(f.Wrong, f.Right, StringComparison.Ordinal));
        string[] samples = action.Builtin switch
        {
            ActionBuiltin.Translate => SampleTranslations.GetValueOrDefault(Languages.Base(options.To ?? "zh-Hans")) ?? [fixedText],
            ActionBuiltin.Shorten =>
            [
                "Hi Sam, the store was closed yesterday. Can you send me the address? I'll try tomorrow.",
                "Hi Sam, the store was closed. What's the address? I'll go again tomorrow."
            ],
            ActionBuiltin.Tone =>
                ["Friendly and a little rushed. The question is clear, and the thanks at the end sounds warm."],
            ActionBuiltin.Formal =>
                ["Hello Sam, I went to the store yesterday, but it was closed. Could you please send me the address so that I can try again tomorrow? Thank you for your help."],
            ActionBuiltin.Explain =>
            [
                "Somebody went to a store and found it closed. They ask Sam for its address, because they want to go again tomorrow.\n\n“There” is a slip for “their”: the address of the store. The thanks at the end is for the help that they still hope for.",
                "The writer asks Sam for the address of a store. It was closed yesterday, and they want to return tomorrow."
            ],
            ActionBuiltin.Define => [Definition(text)],
            _ => [fixedText, fixedText.Replace("Can you", "Could you", StringComparison.Ordinal)]
        };

        var other = options.By is null || options.By.Provider == Provider.Portato ? 0 : 1;
        return samples[(turn + other) % samples.Length];
    }

    private static string Definition(string text)
    {
        var letters = new string(text.SkipWhile(c => !char.IsLetter(c)).TakeWhile(char.IsLetter).ToArray()).ToLowerInvariant();
        if (SampleDefinitions.TryGetValue(letters, out var def)) return def;
        return "store /stɔːr/, noun\n" +
               "A place where people buy things. As a verb, it means to keep something for later.\n" +
               "The store opens at nine.\n" +
               "We store the blankets under the bed.";
    }

    private static IReadOnlyList<ModelInfo> SampleModels(Provider provider) => provider switch
    {
        Provider.Portato =>
        [
            new("Qwen4-35B-A3B-UD-Q4_K_XL", "Qwen 4 35B-A3B", "UD-Q4_K_XL", "Loaded now", true, true),
            new("Muse-Glimmer-1.5-30B-UD-Q4_K_XL", "Muse Glimmer 1.5 30B", "UD-Q4_K_XL")
        ],
        Provider.Claude =>
        [
            new("claude-haiku-5-5", "Claude Haiku 5.5", Detail: "Fast", IsDefaultForChecks: true),
            new("claude-sonnet-5-6", "Claude Sonnet 5.6", Detail: "Balanced", IsDefaultForRewrites: true),
            new("claude-opus-5-6", "Claude Opus 5.6", Detail: "Best")
        ],
        Provider.OpenAI =>
        [
            new("gpt-6-luna", "GPT-6 Luna", Detail: "Fast", IsDefaultForChecks: true),
            new("gpt-6.1-terra", "GPT-6.1 Terra", Detail: "Balanced", IsDefaultForRewrites: true)
        ],
        Provider.Gemini =>
        [
            new("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite", Detail: "Fast", IsDefaultForChecks: true),
            new("gemini-helium", "Gemini Helium", Detail: "Balanced", IsDefaultForRewrites: true)
        ],
        _ => []
    };

    private async Task PauseAsync(CancellationToken ct)
    {
        if (Pace > TimeSpan.Zero) await Task.Delay(Pace, ct);
    }
}
