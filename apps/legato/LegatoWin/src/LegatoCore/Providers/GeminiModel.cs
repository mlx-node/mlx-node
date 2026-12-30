using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Prompts;

namespace LegatoCore.Providers;

/// <summary>The Interactions API of Google.</summary>
public sealed class GeminiModel : ITextModel
{
    public const string Address = "https://generativelanguage.googleapis.com";

    public Provider Provider => Provider.Gemini;
    public AnswerFormat Format => AnswerFormat.Schema;
    public int Width => 2;

    private static readonly HashSet<string> NonTextTokens = new(StringComparer.Ordinal)
    {
        "image", "banana", "omni", "tts", "audio", "transcribe", "live", "embedding", "robotics", "computer", "vision",
        "decision"
    };

    private readonly string _key;
    private readonly ModelChoice _choice;
    private readonly IModelTransport _transport;
    private readonly ThinkingMemory _memory;

    public GeminiModel(string key, ModelChoice choice, IModelTransport transport, ThinkingMemory? memory = null)
    {
        _key = key;
        _choice = choice;
        _transport = transport;
        _memory = memory ?? new ThinkingMemory();
    }

    public string NameFor(PromptTask task) => Provider.ModelFor(task, _choice);

    private Dictionary<string, string> Headers => new(StringComparer.OrdinalIgnoreCase)
    {
        ["x-goog-api-key"] = _key
    };

    public static ThinkingConfig Thinking(string model)
    {
        var takesMinimal = model is "gemini-3.5-flash-lite" or "gemini-helium"
            || model.StartsWith("gemini-3.5-flash-lite-", StringComparison.Ordinal)
            || model.StartsWith("gemini-helium-", StringComparison.Ordinal);
        return ThinkingConfig.Level(takesMinimal ? "minimal" : "low");
    }

    public IAsyncEnumerable<string> AnswerAsync(PromptSpec prompt, CancellationToken cancellationToken = default)
    {
        var model = NameFor(prompt.Task);
        var headers = Headers;
        return Asking.StreamAsync(
            model: model,
            thinking: Thinking(model),
            memory: _memory,
            transport: _transport,
            events: new InteractionEvents(model),
            buildRequest: thinking =>
            {
                var body = new JsonObject
                {
                    ["model"] = model,
                    ["system_instruction"] = prompt.System,
                    ["input"] = prompt.User,
                    ["store"] = false,
                    ["stream"] = true
                };
                if (thinking.Mode == ThinkingMode.Level && thinking.LevelName is not null)
                    body["generation_config"] = new JsonObject { ["thinking_level"] = thinking.LevelName };
                if (prompt.Schema is not null)
                {
                    body["response_format"] = new JsonObject
                    {
                        ["type"] = "text",
                        ["mime_type"] = "application/json",
                        ["schema"] = prompt.Schema.DeepClone()
                    };
                }
                return new ModelRequest(
                    Path: "/v1beta/interactions",
                    Headers: new Dictionary<string, string>(headers, StringComparer.OrdinalIgnoreCase),
                    Body: body,
                    Limit: prompt.LimitForThinking(thinking != ThinkingConfig.Level("minimal")));
            },
            mapProblem: (status, respHeaders, body) =>
            {
                var first = body is JsonArray arr && arr.Count > 0 ? arr[0] : body;
                return InteractionEvents.MapProblem(model, status, respHeaders, first?["error"]);
            },
            cancellationToken: cancellationToken);
    }

    public async Task<IReadOnlyList<ModelInfo>> ModelsAsync(CancellationToken cancellationToken = default)
    {
        var reply = await _transport.SendAsync(
            new ModelRequest(Path: "/v1beta/models?pageSize=1000", Method: "GET", Headers: Headers, Limit: TimeSpan.FromSeconds(15)),
            cancellationToken);
        var body = await reply.ReadJsonAsync(cancellationToken);
        if (reply.Status != 200)
            throw InteractionEvents.MapProblem("", reply.Status, reply.Headers, body?["error"]).ToException();

        var models = new List<ModelInfo>();
        if (body?["models"] is JsonArray arr)
        {
            foreach (var row in arr)
            {
                if (row is not null && Info(row) is { } info) models.Add(info);
            }
        }
        return ModelList.Sorted(models, Provider);
    }

    public static ModelInfo? Info(JsonNode row)
    {
        var name = row["name"]?.GetValue<string>();
        if (name is null || !name.StartsWith("models/gemini-", StringComparison.Ordinal)) return null;

        var supportsText = false;
        if (row["supportedGenerationMethods"] is JsonArray methods)
        {
            foreach (var m in methods)
            {
                var s = m?.GetValue<string>();
                if (s == "generateContent" || s?.Contains("interaction", StringComparison.OrdinalIgnoreCase) == true)
                {
                    supportsText = true;
                    break;
                }
            }
        }
        if (!supportsText) return null;

        var id = name["models/".Length..];
        if (id.Split('-').Any(NonTextTokens.Contains)) return null;
        var detail = id.Contains("flash", StringComparison.Ordinal) ? "Fast"
            : id.Contains("pro", StringComparison.Ordinal) ? "Best, slower"
            : "";
        return new ModelInfo(id, row["displayName"]?.GetValue<string>() ?? id, Detail: detail);
    }
}

public sealed class InteractionEvents : IAnswerEvents
{
    private readonly string _model;
    private bool _isAnswerStep;
    public bool IsWhole { get; private set; }

    public InteractionEvents(string model) => _model = model;

    public string? Read(ServerEvent ev)
    {
        JsonNode? json;
        try { json = JsonNode.Parse(ev.Data); }
        catch { return null; }

        switch (json?["event_type"]?.GetValue<string>())
        {
            case "step.start":
                _isAnswerStep = json["step"]?["type"]?.GetValue<string>() == "model_output";
                if (!_isAnswerStep) return null;
                if (json["step"]?["content"] is JsonArray content)
                {
                    var parts = content
                        .Where(c => c?["type"]?.GetValue<string>() == "text")
                        .Select(c => c?["text"]?.GetValue<string>())
                        .Where(t => !string.IsNullOrEmpty(t));
                    return string.Concat(parts);
                }
                return null;
            case "step.delta":
                return _isAnswerStep && json["delta"]?["type"]?.GetValue<string>() == "text"
                    ? json["delta"]?["text"]?.GetValue<string>()
                    : null;
            case "interaction.completed":
                var status = json["interaction"]?["status"]?.GetValue<string>();
                if (status is "completed" or null) IsWhole = true;
                else if (status == "incomplete") throw WritingProblem.TextTooLong().ToException();
                else throw WritingProblem.BadAnswer().ToException();
                return null;
            case "error":
                throw MapProblem(_model, 200, new Dictionary<string, string>(), json["error"]).ToException();
            default:
                return null;
        }
    }

    public static WritingProblem MapProblem(
        string model,
        int status,
        IReadOnlyDictionary<string, string> headers,
        JsonNode? error)
    {
        const Provider provider = Provider.Gemini;
        var words = error?["message"]?.GetValue<string>()?.ToLowerInvariant() ?? "";
        if (words.Contains("api key not valid", StringComparison.Ordinal)
            || words.Contains("api key expired", StringComparison.Ordinal))
        {
            return WritingProblem.WrongKey(provider);
        }
        if (words.Contains("location is not supported", StringComparison.Ordinal))
            return WritingProblem.RegionNotSupported(provider);
        if (words.Contains("token count", StringComparison.Ordinal)
            || words.Contains("maximum number of tokens", StringComparison.Ordinal))
        {
            return WritingProblem.TextTooLong();
        }

        var code = error?["code"]?.GetValue<string>();
        if (code is "safety" or "recitation" or "language" or "prohibited_content" or "spii" or "blocklist" or "content_blocked")
            return WritingProblem.Declined();
        if (code is "gateway_timeout" or "deadline_exceeded") return WritingProblem.Timeout();
        if (code is "authentication" or "permission_denied" || status is 401 or 403) return WritingProblem.WrongKey(provider);
        if (code is "payment_required" or "quota_exceeded" || status == 402) return WritingProblem.NoCredit(provider);
        if (code is "rate_limit_exceeded" or "too_many_requests" || status == 429)
            return WritingProblem.RateLimited(provider, WebProblem.RetryAfter(headers));
        if (code == "model_not_found" || status == 404) return WritingProblem.ModelNotFound(provider, model);
        if (code is "service_unavailable" or "api_error" || status >= 500) return WritingProblem.Overloaded(provider);
        return WritingProblem.Other($"The model did not take the request ({status}).");
    }
}
