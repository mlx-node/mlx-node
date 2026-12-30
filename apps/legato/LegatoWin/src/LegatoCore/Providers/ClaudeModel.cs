using System.Text.Json.Nodes;
using LegatoCore.Model;
using LegatoCore.Prompts;

namespace LegatoCore.Providers;

/// <summary>The Messages API of Anthropic.</summary>
public sealed class ClaudeModel : ITextModel
{
    public const string Address = "https://api.anthropic.com";

    public Provider Provider => Provider.Claude;
    public AnswerFormat Format => AnswerFormat.Schema;
    public int Width => 2;

    /// <summary>How each model turns its thinking down, as reported by GET /v1/models.</summary>
    public sealed class Traits
    {
        private readonly object _lock = new();
        private readonly Dictionary<string, ThinkingConfig> _known = new(StringComparer.Ordinal);

        public void Learn(string id, ThinkingConfig thinking)
        {
            lock (_lock) _known[id] = thinking;
        }

        public ThinkingConfig Thinking(string id)
        {
            lock (_lock)
            {
                if (_known.TryGetValue(id, out var known)) return known;
            }
            return id.StartsWith("claude-haiku-5-5", StringComparison.Ordinal)
                ? ThinkingConfig.Off
                : ThinkingConfig.Level("low");
        }
    }

    private readonly string _key;
    private readonly ModelChoice _choice;
    private readonly IModelTransport _transport;
    private readonly ThinkingMemory _memory;
    private readonly Traits _traits;

    public ClaudeModel(
        string key,
        ModelChoice choice,
        IModelTransport transport,
        ThinkingMemory? memory = null,
        Traits? traits = null)
    {
        _key = key;
        _choice = choice;
        _transport = transport;
        _memory = memory ?? new ThinkingMemory();
        _traits = traits ?? new Traits();
    }

    public string NameFor(PromptTask task) => Provider.ModelFor(task, _choice);

    private Dictionary<string, string> Headers => new(StringComparer.OrdinalIgnoreCase)
    {
        ["Authorization"] = $"Bearer {_key}",
        ["anthropic-version"] = "2026-10-21"
    };

    public IAsyncEnumerable<string> AnswerAsync(PromptSpec prompt, CancellationToken cancellationToken = default)
    {
        var model = NameFor(prompt.Task);
        var headers = Headers;
        return Asking.StreamAsync(
            model: model,
            thinking: _traits.Thinking(model),
            memory: _memory,
            transport: _transport,
            events: new MessageEvents(Provider, model),
            buildRequest: thinking =>
            {
                var room = thinking.Mode == ThinkingMode.Off ? 0 : 8000;
                var body = new JsonObject
                {
                    ["model"] = model,
                    ["max_tokens"] = prompt.OutputTokens + room,
                    ["system"] = prompt.System,
                    ["stream"] = true,
                    ["messages"] = new JsonArray(new JsonObject
                    {
                        ["role"] = "user",
                        ["content"] = prompt.User
                    })
                };

                var output = new JsonObject();
                if (thinking.Mode == ThinkingMode.Off)
                {
                    body["thinking"] = new JsonObject { ["type"] = "disabled" };
                }
                else if (thinking.Mode == ThinkingMode.Level && thinking.LevelName is not null)
                {
                    output["effort"] = thinking.LevelName;
                }

                if (prompt.Schema is not null)
                {
                    output["format"] = new JsonObject
                    {
                        ["type"] = "json_schema",
                        ["schema"] = prompt.Schema.DeepClone()
                    };
                }
                if (output.Count > 0) body["output_config"] = output;

                return new ModelRequest(
                    Path: "/v1/messages",
                    Headers: new Dictionary<string, string>(headers, StringComparer.OrdinalIgnoreCase),
                    Body: body,
                    Limit: prompt.LimitForThinking(thinking.Mode != ThinkingMode.Off));
            },
            mapProblem: (status, respHeaders, body) =>
                MessageEvents.MapProblem(Provider, model, status, respHeaders, body?["error"]),
            cancellationToken: cancellationToken);
    }

    public async Task<IReadOnlyList<ModelInfo>> ModelsAsync(CancellationToken cancellationToken = default)
    {
        var reply = await _transport.SendAsync(
            new ModelRequest(
                Path: "/v1/models?limit=1000",
                Method: "GET",
                Headers: Headers,
                Limit: TimeSpan.FromSeconds(15)),
            cancellationToken);
        var body = await reply.ReadJsonAsync(cancellationToken);
        if (reply.Status != 200)
            throw MessageEvents.MapProblem(Provider, "", reply.Status, reply.Headers, body?["error"]).ToException();

        var models = new List<ModelInfo>();
        if (body?["data"] is JsonArray arr)
        {
            foreach (var row in arr)
            {
                var id = row?["id"]?.GetValue<string>();
                if (id is null || !id.StartsWith("claude-", StringComparison.Ordinal)) continue;
                var caps = row?["capabilities"];
                if (caps is not null)
                {
                    var canTurnOff = Supports(caps["thinking"]?["types"]?["disabled"]);
                    var hasEffort = Supports(caps["effort"]?["low"]);
                    _traits.Learn(id, canTurnOff ? ThinkingConfig.Off : hasEffort ? ThinkingConfig.Level("low") : ThinkingConfig.Unsaid);
                }
                var name = row?["display_name"]?.GetValue<string>() ?? id;
                models.Add(new ModelInfo(id, name, Detail: Detail(id)));
            }
        }
        return ModelList.Sorted(models, Provider);
    }

    private static bool Supports(JsonNode? field)
    {
        if (field is null) return false;
        if (field is JsonValue v && v.TryGetValue<bool>(out var b)) return b;
        if (field["supported"] is JsonValue sv && sv.TryGetValue<bool>(out var sb)) return sb;
        return false;
    }

    private static string Detail(string id)
    {
        if (id.Contains("haiku", StringComparison.Ordinal)) return "Fast";
        if (id.Contains("sonnet", StringComparison.Ordinal)) return "Balanced";
        return id.Contains("opus", StringComparison.Ordinal) || id.Contains("fable", StringComparison.Ordinal)
            ? "Best, slower"
            : "";
    }
}

/// <summary>The SSE events of a Messages answer, from Anthropic or from Portato's engine.</summary>
public sealed class MessageEvents : IAnswerEvents
{
    private readonly Provider _provider;
    private readonly string _model;
    public bool IsWhole { get; private set; }

    public MessageEvents(Provider provider, string model)
    {
        _provider = provider;
        _model = model;
    }

    public string? Read(ServerEvent ev)
    {
        JsonNode? json;
        try { json = JsonNode.Parse(ev.Data); }
        catch { return null; }

        switch (json?["type"]?.GetValue<string>())
        {
            case "content_block_delta":
                return json["delta"]?["type"]?.GetValue<string>() == "text_delta"
                    ? json["delta"]?["text"]?.GetValue<string>()
                    : null;
            case "message_delta":
                switch (json["delta"]?["stop_reason"]?.GetValue<string>())
                {
                    case "refusal": throw WritingProblem.Declined().ToException();
                    case "max_tokens" or "model_context_window_exceeded": throw WritingProblem.TextTooLong().ToException();
                    case "schema_enforcement_failed": throw WritingProblem.BadAnswer().ToException();
                    default: return null;
                }
            case "message_stop":
                IsWhole = true;
                return null;
            case "error":
                throw MapProblem(_provider, _model, 200, new Dictionary<string, string>(), json["error"]).ToException();
            default:
                return null;
        }
    }

    public static WritingProblem MapProblem(
        Provider provider,
        string model,
        int status,
        IReadOnlyDictionary<string, string> headers,
        JsonNode? error)
    {
        var words = error?["message"]?.GetValue<string>()?.ToLowerInvariant() ?? "";
        var errorCode = error?["details"]?["error_code"]?.GetValue<string>();
        if (words.Contains("credit balance", StringComparison.Ordinal)
            || words.Contains("api usage limits", StringComparison.Ordinal)
            || errorCode == "enforced_spend_limit_reached")
        {
            return WritingProblem.NoCredit(provider);
        }

        if (words.Contains("prompt is too long", StringComparison.Ordinal)
            || words.Contains("context window", StringComparison.Ordinal)
            || words.Contains("context length", StringComparison.Ordinal))
        {
            return WritingProblem.TextTooLong();
        }

        if (words.Contains("not scoped to a workspace", StringComparison.Ordinal))
        {
            return WritingProblem.Other("This key is for a whole organization. Make one for a single workspace.");
        }

        var type = error?["type"]?.GetValue<string>();
        if (status == 401 || type == "authentication_error") return WritingProblem.WrongKey(provider);
        if (status == 402 || type == "billing_error") return WritingProblem.NoCredit(provider);
        if (status == 403 || type == "permission_error")
        {
            return words.Contains("region", StringComparison.Ordinal) || words.Contains("country", StringComparison.Ordinal)
                ? WritingProblem.RegionNotSupported(provider)
                : WritingProblem.Other("The key has no access to this model.");
        }
        if (status == 404 || type == "not_found_error") return WritingProblem.ModelNotFound(provider, model);
        if (status == 413 || type == "request_too_large") return WritingProblem.TextTooLong();
        if (status == 429 || type == "rate_limit_error") return WritingProblem.RateLimited(provider, WebProblem.RetryAfter(headers));
        if (status == 504 || type == "timeout_error") return WritingProblem.Timeout();
        if (status >= 500 || type is "overloaded_error" or "api_error") return WritingProblem.Overloaded(provider);
        return WritingProblem.Other($"The model did not take the request ({status}).");
    }
}
