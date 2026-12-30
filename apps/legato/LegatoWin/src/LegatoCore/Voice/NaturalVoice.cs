using System.Runtime.CompilerServices;
using System.Text;
using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Providers;
using LegatoCore.Store;
using LegatoCore.Text;

namespace LegatoCore.Voice;

/// <summary>
/// Reads a text aloud with Gemini (<c>gemini-3.8-flash-lite-tts</c>) and the person's own key.
/// Streams 24kHz mono 16-bit little-endian PCM chunks via <c>/v1beta/interactions</c>.
/// </summary>
public sealed class NaturalVoice
{
    public sealed record Speaker(string Id, string Detail);

    public const int SampleRate = 24_000;
    public const string Model = "gemini-3.8-flash-lite-tts";
    private const int DefaultLargest = 4000;

    /// <summary>In the order of Google's list, with the one that Legato starts with first.</summary>
    public static IReadOnlyList<Speaker> Speakers { get; } =
    [
        new("Kore", "Firm"), new("Zephyr", "Bright"), new("Puck", "Upbeat"), new("Charon", "Informative"),
        new("Fenrir", "Excitable"), new("Leda", "Youthful"), new("Orus", "Firm"), new("Aoede", "Breezy"),
        new("Callirrhoe", "Easy-going"), new("Autonoe", "Bright"), new("Enceladus", "Breathy"),
        new("Iapetus", "Clear"), new("Umbriel", "Easy-going"), new("Algieba", "Smooth"), new("Despina", "Smooth"),
        new("Erinome", "Clear"), new("Algenib", "Gravelly"), new("Rasalgethi", "Informative"),
        new("Laomedeia", "Upbeat"), new("Achernar", "Soft"), new("Alnilam", "Firm"), new("Schedar", "Even"),
        new("Gacrux", "Mature"), new("Pulcherrima", "Forward"), new("Achird", "Friendly"),
        new("Zubenelgenubi", "Casual"), new("Vindemiatrix", "Gentle"), new("Sadachbia", "Lively"),
        new("Sadaltager", "Knowledgeable"), new("Sulafat", "Warm")
    ];

    private readonly ISecretVault _keys;
    private readonly SettingsStore _settings;
    private readonly IModelTransport _transport;

    public NaturalVoice(ISecretVault keys, SettingsStore settings, IModelTransport? transport = null)
    {
        _keys = keys;
        _settings = settings;
        _transport = new ConsentTransport(transport ?? new WebTransport(GeminiModel.Address), Provider.Gemini, settings);
    }

    public WritingProblem? Problem
    {
        get
        {
            if (!_keys.HasKey(Provider.Gemini)) return WritingProblem.NotSetUp();
            return !_settings.Settings.HasConsent(Provider.Gemini) ? WritingProblem.NeedsConsent(Provider.Gemini) : null;
        }
    }

    /// <summary>Streams whole 16-bit PCM samples (even byte counts) of <paramref name="text"/>.</summary>
    public async IAsyncEnumerable<byte[]> SpeechAsync(
        string text,
        string voice,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var key = _keys.ReadKey(Provider.Gemini);
        var problem = Problem ?? (WebProblem.IsUsable(key) ? null : WritingProblem.WrongKey(Provider.Gemini));
        if (problem is not null) throw problem.ToException();

        var parts = Parts(text);
        var speaker = Speakers.FirstOrDefault(s => s.Id == voice) ?? Speakers[0];

        foreach (var part in parts)
        {
            var hasSound = false;
            byte? trailingByte = null;

            await foreach (var b64 in StreamPartAsync(part, speaker.Id, key!, _transport, cancellationToken))
            {
                byte[] decoded;
                try { decoded = Convert.FromBase64String(b64); }
                catch { throw WritingProblem.BadAnswer().ToException(); }

                if (decoded.Length == 0) continue;

                byte[] combined;
                if (trailingByte.HasValue)
                {
                    combined = new byte[decoded.Length + 1];
                    combined[0] = trailingByte.Value;
                    Buffer.BlockCopy(decoded, 0, combined, 1, decoded.Length);
                    trailingByte = null;
                }
                else
                {
                    combined = decoded;
                }

                var wholeLen = combined.Length / 2 * 2;
                if (combined.Length > wholeLen)
                    trailingByte = combined[^1];

                if (wholeLen == 0) continue;
                hasSound = true;
                yield return wholeLen == combined.Length ? combined : combined[..wholeLen];
            }

            cancellationToken.ThrowIfCancellationRequested();
            if (!hasSound) throw WritingProblem.BadAnswer().ToException();
        }
    }

    private static IAsyncEnumerable<string> StreamPartAsync(
        string text,
        string voice,
        string key,
        IModelTransport transport,
        CancellationToken cancellationToken)
    {
        return Asking.StreamAsync(
            model: Model,
            thinking: ThinkingConfig.Unsaid,
            memory: new ThinkingMemory(),
            transport: transport,
            events: new SpeechEvents(),
            buildRequest: _ =>
            {
                var content = new JsonObject
                {
                    ["type"] = "user_input",
                    ["content"] = new JsonArray(new JsonObject
                    {
                        ["type"] = "text",
                        ["text"] = text
                    })
                };
                var body = new JsonObject
                {
                    ["model"] = Model,
                    ["input"] = new JsonArray(content),
                    ["store"] = false,
                    ["stream"] = true,
                    ["response_format"] = new JsonObject
                    {
                        ["type"] = "audio",
                        ["mime_type"] = "audio/l16",
                        ["sample_rate"] = SampleRate
                    },
                    ["generation_config"] = new JsonObject
                    {
                        ["speech_config"] = new JsonArray(new JsonObject { ["voice"] = voice })
                    }
                };
                return new ModelRequest(
                    Path: "/v1beta/interactions",
                    Headers: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["x-goog-api-key"] = key },
                    Body: body,
                    Limit: TimeSpan.FromSeconds(30));
            },
            mapProblem: (status, headers, body) =>
            {
                var first = body is JsonArray arr && arr.Count > 0 ? arr[0] : body;
                return InteractionEvents.MapProblem(Model, status, headers, first?["error"]);
            },
            cancellationToken: cancellationToken);
    }

    private static int Weight(Rune rune) =>
        Script.IsEastAsian(rune) || Script.Family(rune) == "hangul" ? 3 : 1;

    /// <summary>Splits text into chunks up to 4000 weighted chars, ending on sentence boundaries, stripping &lt;&gt;|.</summary>
    public static List<string> Parts(string text, int largest = DefaultLargest)
    {
        var parts = new List<string>();
        var part = new StringBuilder();
        var size = 0;

        void Close()
        {
            var s = part.ToString();
            if (s.Any(char.IsLetterOrDigit)) parts.Add(s);
            part.Clear();
            size = 0;
        }

        foreach (var sentence in Sentence.Split(Spoken(text)))
        {
            var space = sentence.StartsLine ? "\n" : " ";
            foreach (var piece in Pieces(sentence.Mark + sentence.Text, largest))
            {
                var more = 1;
                foreach (var rune in piece.EnumerateRunes()) more += Weight(rune);
                if (size + more > largest) Close();
                if (part.Length > 0) part.Append(space);
                part.Append(piece);
                size += more;
                space = " ";
            }
        }
        Close();
        return parts;
    }

    /// <summary>Google reads &lt;…&gt; as stage directions and |…| as a listener voice.</summary>
    private static string Spoken(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var c in text) sb.Append(c is '<' or '>' or '|' ? ' ' : c);
        return sb.ToString();
    }

    private static List<string> Pieces(string sentence, int largest)
    {
        var pieces = new List<string>();
        var piece = new StringBuilder();
        var size = 0;

        foreach (var rune in sentence.EnumerateRunes())
        {
            var more = Weight(rune);
            if (size + more > largest)
            {
                var current = piece.ToString();
                var cut = -1;
                for (var i = current.Length - 1; i >= 0; i--)
                {
                    if (char.IsWhiteSpace(current[i])) { cut = i; break; }
                }
                if (cut >= 0)
                {
                    pieces.Add(current[..cut]);
                    var rest = current[cut..].TrimStart();
                    piece.Clear();
                    piece.Append(rest);
                    size = 0;
                    foreach (var r in rest.EnumerateRunes()) size += Weight(r);
                }
                else
                {
                    pieces.Add(current);
                    piece.Clear();
                    size = 0;
                }
            }
            piece.Append(rune.ToString());
            size += more;
        }
        pieces.Add(piece.ToString());
        return pieces;
    }

    private sealed class SpeechEvents : IAnswerEvents
    {
        public bool IsWhole { get; private set; }

        public string? Read(ServerEvent ev)
        {
            JsonNode? json;
            try { json = JsonNode.Parse(ev.Data); }
            catch { return null; }

            switch (json?["event_type"]?.GetValue<string>())
            {
                case "step.delta":
                    return json["delta"]?["type"]?.GetValue<string>() == "audio"
                        ? json["delta"]?["data"]?.GetValue<string>()
                        : null;
                case "interaction.completed":
                    var status = json["interaction"]?["status"]?.GetValue<string>();
                    if (status is "completed" or null) IsWhole = true;
                    else if (status == "incomplete") throw WritingProblem.TextTooLong().ToException();
                    else throw WritingProblem.BadAnswer().ToException();
                    return null;
                case "error":
                    throw InteractionEvents.MapProblem(Model, 200, new Dictionary<string, string>(), json["error"]).ToException();
                default:
                    return null;
            }
        }
    }
}
